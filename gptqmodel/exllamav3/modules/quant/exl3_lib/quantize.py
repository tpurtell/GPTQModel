# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

import contextlib
import math
import threading
from functools import lru_cache

import torch

from ....ext import exllamav3_ext as ext
from ....util.hadamard import get_hadamard_dt
from ....util.progress import ProgressBar
from ....util.tensor import save_tensor_image
from .codebooks import TileWorkspace, codebook_for_quant_args, codebook_for_tensors
from .codebooks.trellis import (
    canonical_trellis_bits,
    frac_k,
    pack_trellis_frac_torch,
    trellis_tile_words,
)
from .host_memory import exl3_host_reservation
from .refit import PLAIN_PREFIX, plain_scales_requested, refit_exl3_scales, scale_refit_iterations


# The classic EXL3 layout (MCG / MUL1 / 3INST) rotates in 128 x 128 Hadamard blocks: its packed tensors imply it. FITQ
# states its rotation per matrix instead (``quant_args["rotation"]``, ``rotation_of``).
had_k, had_n = 128, 128

EXL3_HESSIAN_NUMERICAL_CONTRACT = "signed-block-hadamard-congruence-fp64-v1"
EXL3_HESSIAN_SYMMETRY_CONTRACT = "mean-with-transpose-fp64"
EXL3_OUT_SCALE_SKEW_CUTOFF = 0.15
EXL3_OUT_SCALE_LIVE_RATIO = 0.10
EXL3_OUT_SCALE_MIN = 0.10
EXL3_UNDAMPED_CANCEL_REL_TOL = 1e-4
codebook_scale = 1.24371088
EXL3_LDLQ_NONFINITE = "EXL3 ldlq encountered non-finite (NaN/Inf) weights during quantization."

@lru_cache
def tensor_core_perm(device):
    perm_a = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm_a[t * 8 + 0] = r0 * 16 + c0
        perm_a[t * 8 + 1] = r1 * 16 + c0
        perm_a[t * 8 + 2] = r2 * 16 + c0
        perm_a[t * 8 + 3] = r3 * 16 + c0
        perm_a[t * 8 + 4] = r0 * 16 + c1
        perm_a[t * 8 + 5] = r1 * 16 + c1
        perm_a[t * 8 + 6] = r2 * 16 + c1
        perm_a[t * 8 + 7] = r3 * 16 + c1
    return torch.tensor(perm_a, dtype = torch.int, device = device)


@lru_cache
def tensor_core_perm_i(device):
    return torch.argsort(tensor_core_perm(device))


def tile_core_permute(rows: torch.Tensor, tiles_n: int) -> torch.Tensor:
    """Move consecutive (16, tiles_n * 16) row blocks into the tensor core tile layout.

    ``tensor_core_perm`` reorders each 16x16 tile so that the source element
    ``r = 8*n + 2*a + m``, ``c = 8*q + b`` lands at ``p = 32*b + 8*a + 4*q + 2*n + m``.
    That mapping is a pure dimension permutation of the block, so it is expressed
    as a view plus a transpose rather than an index gather. The copy kernel this
    produces is coalesced and vectorized, where the gather reads one scattered
    element per thread. Both forms move the same values and are bit-identical.
    """

    return rows.reshape(-1, 2, 4, 2, tiles_n, 2, 8).permute(0, 4, 6, 2, 5, 1, 3).reshape(-1, 256)


def tile_core_permute_i(tiles: torch.Tensor, tiles_n: int, size_n: int) -> torch.Tensor:
    """Undo :func:`tile_core_permute`, back to a (16, size_n) row block."""

    return tiles.reshape(-1, tiles_n, 8, 4, 2, 2, 2).permute(0, 5, 3, 6, 1, 4, 2).reshape(-1, size_n)


_DEFAULT_TILE_BATCH = 256


def _tile_batch_size() -> int:
    """Tile slots per quantization launch.

    The scratch buffer below is ``batch x 256 x (65536 >> K)`` int16, i.e. 2 GiB
    at the default batch of 256. That is allocated once per CUDA stream, and the
    quantization pool runs one stream per worker thread, so a wide run can hold
    several GiB of pure scratch per device. ``GPTQMODEL_EXL3_TILE_BATCH`` lowers
    the slot count for memory-constrained hosts; tiles are quantized
    independently, so a smaller batch only means more launches.
    """

    import os

    try:
        batch = int(os.environ.get("GPTQMODEL_EXL3_TILE_BATCH", _DEFAULT_TILE_BATCH))
    except ValueError:
        batch = _DEFAULT_TILE_BATCH
    return max(1, min(_DEFAULT_TILE_BATCH, batch))


def _edge_row_bytes(K: int) -> int:
    """Compact packed edge-history row width in bytes for bitrate *K*.

    Each trellis transition only needs its K-bit symbol ``k`` (reconstructing
    ``prev_edge = ((k << (16 - K)) | edge) >> K`` during backward walk):
    K <= 4 packs 2 symbols per byte (4x smaller than uint16); K >= 5 stores
    1 uint8 per symbol (2x smaller than uint16).
    """
    edges = 65536 >> K
    return (edges >> 1) if K <= 4 else edges


def _allocate_temp_buffers(device, K: int, batch: int):
    """Allocate one stream's worth of writable tile scratch.

    Both buffers are pure scratch that ``quantize_tiles_kernel`` fills before it
    reads anything back. Each launch covers every trellis position of every
    ``edges`` state of every tile slot it is given, so no element can be
    observed before it is written; zero-filling only costs a 537 MB memset per
    stream (measured 43.1 ms against 0.3 ms for the uninitialized allocation).
    """

    max_batch_size = batch
    temp_costs = torch.empty((max_batch_size, 2, 65536 >> K), dtype = torch.half, device = device)
    temp_edges = torch.empty((max_batch_size, 256, _edge_row_bytes(K)), dtype = torch.uint8, device = device)
    return temp_costs, temp_edges


def _allocate_temp_buffers_frac(device, ka: int, batch: int):
    """Allocate one stream's worth of writable half-rate tile scratch."""

    edges_b = 65536 >> (ka + 1)
    temp_costs = torch.empty((batch, 3, edges_b), dtype = torch.half, device = device)
    temp_edges = torch.empty((batch, 128, 3 * (edges_b >> 1)), dtype = torch.uint8, device = device)
    return temp_costs, temp_edges


_workspace_registry_lock = threading.Lock()
_workspace_buffers = {}


def _stream_temp_buffers(device, K: int | float, stream):
    """Return the writable tile scratch owned by *stream*.

    A launch indexes the scratch by tile slot, so launches that may run at the
    same time must never share it. The lifecycle quantizes several modules
    concurrently (one per device-pool worker thread) and each thread drives its
    own serial chain of tile launches; keying the scratch by stream keeps those
    chains independent so they can overlap on the device. Launches on a single
    stream stay ordered by the stream itself, so no event handshake is needed.
    """

    batch = _tile_batch_size()
    canonical_k = canonical_trellis_bits(K)
    key = (torch.device(device), canonical_k, stream, batch)
    with _workspace_registry_lock:
        buffers = _workspace_buffers.get(key)
        if buffers is None:
            fk = frac_k(canonical_k)
            if fk is not None:
                buffers = _allocate_temp_buffers_frac(key[0], fk[0], batch)
            else:
                buffers = _allocate_temp_buffers(key[0], int(canonical_k), batch)
            _workspace_buffers[key] = buffers
        return buffers


def _quantize_tiles_with_workspace(tiles, output, indices, K, mcg, mul1):
    """Quantize every tile using the stream-private scratch buffer.

    The native kernel runs as a persistent-CTA grid bounded by
    ``min(scratch_slots, num_sms)`` so arbitrary tile counts execute in one
    launch with an L2-resident edge workspace. When ``GPTQMODEL_EXL3_TILE_BATCH``
    is explicitly set, preserve explicit host-side batch splitting.
    """

    import os

    stream = torch.cuda.current_stream(tiles.device)
    temp_costs, temp_edges = _stream_temp_buffers(tiles.device, K, stream)
    rows = tiles.shape[0]
    fk = frac_k(K)
    if fk is not None:
        if not mul1 or mcg:
            raise ValueError(f"EXL3 half-rate quantization (K={K}) requires the MUL1 codebook")
        ka, mask = fk
        if "GPTQMODEL_EXL3_TILE_BATCH" not in os.environ:
            ext.quantize_tiles_frac(tiles, output, indices, temp_costs, temp_edges, ka, mask)
            return
        batch = _tile_batch_size()
        if rows <= batch:
            ext.quantize_tiles_frac(tiles, output, indices, temp_costs, temp_edges, ka, mask)
            return
        for start in range(0, rows, batch):
            stop = min(start + batch, rows)
            ext.quantize_tiles_frac(tiles[start:stop], output[start:stop], indices[start:stop],
                                    temp_costs, temp_edges, ka, mask)
        return

    k_int = int(K)
    if "GPTQMODEL_EXL3_TILE_BATCH" not in os.environ:
        ext.quantize_tiles(tiles, output, indices, temp_costs, temp_edges, k_int, mcg, mul1)
        return
    batch = _tile_batch_size()
    if rows <= batch:
        ext.quantize_tiles(tiles, output, indices, temp_costs, temp_edges, k_int, mcg, mul1)
        return
    for start in range(0, rows, batch):
        stop = min(start + batch, rows)
        ext.quantize_tiles(tiles[start:stop], output[start:stop], indices[start:stop],
                           temp_costs, temp_edges, k_int, mcg, mul1)


def quantize_tiles(tiles, quant_args: dict):
    tiles = tiles.contiguous()
    assert tiles.shape[1] == 256
    assert tiles.dtype == torch.float

    K = quant_args["K"]
    codebook = codebook_for_quant_args(quant_args)
    # ``quantize_tiles_kernel`` writes every one of the 256 entries of each
    # output tile (the final backward pass walks all 256 positions with
    # ``write = true``), so zero-filling the buffers first only costs a
    # separate memset launch per tile set -- one per 16-row block, i.e. up to
    # a few hundred extra launches per weight matrix.
    quantized_tiles = torch.empty_like(tiles)
    quantized_idx = torch.empty_like(tiles, dtype = torch.short)
    codebook.encode_tiles(tiles, K, TileWorkspace(quantized_tiles, quantized_idx))
    if tiles.shape[0] > 0 and not torch.isfinite(quantized_tiles[:, 0]).all():
        raise RuntimeError("EXL3 quantize_tiles received non-finite (NaN/Inf) input weights.")
    return quantized_tiles, quantized_idx


EXL3_TILE_STATUS_NONFINITE = 1          # a tile had non-finite input (written NaN): terminal
EXL3_TILE_STATUS_SATURATED = 2          # a tile was re-solved by the rescaled fallback: informational
EXL3_TILE_STATUS_FALLBACK_FAILED = 4    # the rescaled fallback could not settle a tile (left NaN): terminal
EXL3_TILE_STATUS_TERMINAL = EXL3_TILE_STATUS_NONFINITE | EXL3_TILE_STATUS_FALLBACK_FAILED


def _quantize_rows_batch_reference(rows, out_rows, out_indices, K, codebook, status=None):
    """One 16-row LDLQ step of each projection in turn, exactly as the single-GPU ``ldlq`` inner step does it.

    The byte oracle of :func:`quantize_rows_batch` (and a drop-in for it). ``status`` gets bit 1 for a
    projection with a non-finite input row value, without a host sync.
    """
    count, _, size_n = rows.shape
    tiles_n = size_n // 16
    if count == 0 or tiles_n == 0:
        return
    quant_w_buf = torch.empty((tiles_n, 256), dtype = torch.float, device = rows.device)
    tiles_buf = torch.empty((tiles_n, 256), dtype = torch.float, device = rows.device)
    for m in range(count):
        tiles_buf.view(tiles_n, 8, 4, 2, 2, 2).copy_(
            rows[m].view(2, 4, 2, tiles_n, 2, 8).permute(3, 5, 1, 4, 0, 2)
        )
        codebook.encode_tiles(tiles_buf, K, TileWorkspace(quant_w_buf, out_indices[m]))
        out_rows[m].view(2, 4, 2, tiles_n, 2, 8).copy_(
            quant_w_buf.view(tiles_n, 8, 4, 2, 2, 2).permute(4, 2, 5, 0, 3, 1)
        )
        if status is not None:
            status[m : m + 1] |= (~torch.isfinite(rows[m])).any().to(torch.int32)


def quantize_rows_batch(rows, out_rows, out_indices, K, codebook, status):
    """One 16-row LDLQ step of M independent projections of one width, in one native launch pair.

    ``rows`` / ``out_rows``: float32 ``[M, 16, n]`` (unit column stride, any row and projection stride,
    not aliased); ``out_indices``: int16 ``[M, n / 16, 256]`` (contiguous tiles, any projection stride);
    ``status``: int32 ``[M]``, a sticky per-projection OR of 1 (non-finite input: terminal), 2 (saturated
    tile re-solved by the rescaled fallback: informational) and 4 (fallback failed: terminal). No host
    sync; runs on the current stream with that stream's tile scratch.

    Bytes are identical to :func:`_quantize_rows_batch_reference` (the per-projection ``ldlq`` step).
    """
    import os

    if not (hasattr(codebook, "kernel_mcg") and hasattr(codebook, "kernel_mul1")):
        raise TypeError(f"EXL3 codebook `{getattr(codebook, 'name', codebook)}` has no trellis tile kernel")
    count, _, size_n = rows.shape
    tiles_n = size_n // 16
    if count == 0 or tiles_n == 0:
        return
    stream = torch.cuda.current_stream(rows.device)
    temp_costs, temp_edges = _stream_temp_buffers(rows.device, K, stream)
    mcg, mul1 = codebook.kernel_mcg, codebook.kernel_mul1
    fk = frac_k(K)
    if fk is not None:
        if not mul1 or mcg:
            raise ValueError(f"EXL3 half-rate quantization (K={K}) requires the MUL1 codebook")
        ka, mask = fk
        if "GPTQMODEL_EXL3_TILE_BATCH" not in os.environ:
            ext.quantize_tiles_frac_batch(rows, out_rows, out_indices, temp_costs, temp_edges, status, ka, mask)
            return
        batch = _tile_batch_size()
        if tiles_n > batch:
            _quantize_rows_batch_reference(rows, out_rows, out_indices, K, codebook, status)
            return
        step = max(1, batch // tiles_n)
        for start in range(0, count, step):
            stop = min(start + step, count)
            ext.quantize_tiles_frac_batch(rows[start:stop], out_rows[start:stop], out_indices[start:stop],
                                          temp_costs, temp_edges, status[start:stop], ka, mask)
        return
    k_int = int(K)
    if "GPTQMODEL_EXL3_TILE_BATCH" not in os.environ:
        ext.quantize_tiles_batch(rows, out_rows, out_indices, temp_costs, temp_edges, status, k_int, mcg, mul1)
        return
    # An explicit tile cap bounds the tiles of each launch, as it does for quantize_tiles.
    batch = _tile_batch_size()
    if tiles_n > batch:
        _quantize_rows_batch_reference(rows, out_rows, out_indices, K, codebook, status)
        return
    step = max(1, batch // tiles_n)
    for start in range(0, count, step):
        stop = min(start + step, count)
        ext.quantize_tiles_batch(rows[start:stop], out_rows[start:stop], out_indices[start:stop],
                                 temp_costs, temp_edges, status[start:stop], k_int, mcg, mul1)


_quant_stream_tls = threading.local()
_quant_stream_pool_lock = threading.Lock()
_quant_stream_pool: dict[torch.device, list[torch.cuda.Stream]] = {}


def _checkout_quant_stream(device: torch.device) -> torch.cuda.Stream:
    with _quant_stream_pool_lock:
        pool = _quant_stream_pool.get(device)
        if pool:
            return pool.pop()
    return torch.cuda.Stream(device=device)


def _checkin_quant_stream(device: torch.device, stream: torch.cuda.Stream) -> None:
    with _quant_stream_pool_lock:
        _quant_stream_pool.setdefault(device, []).append(stream)


@contextlib.contextmanager
def quant_stream_scope(device):
    """Check out a reusable quantization CUDA stream for *device* for the duration of a quantize call.

    Reusing streams across short-lived worker threads bounds the number of live CUDA streams
    and prevents unbounded growth of per-(device, stream) C++ kernel workspaces.
    """
    device = torch.device(device)
    active = getattr(_quant_stream_tls, "active", None)
    if active is None:
        active = _quant_stream_tls.active = {}
    existing = active.get(device)
    if existing is not None:
        yield existing
        return
    stream = _checkout_quant_stream(device)
    active[device] = stream
    try:
        yield stream
    finally:
        active.pop(device, None)
        _checkin_quant_stream(device, stream)


def get_quant_stream(device):
    """Return this thread's quantization stream for *device*.

    When called inside :func:`quant_stream_scope`, returns the checked-out pooled stream;
    otherwise falls back to a thread-local stream.
    """

    device = torch.device(device)
    active = getattr(_quant_stream_tls, "active", None)
    if active is not None:
        pooled = active.get(device)
        if pooled is not None:
            return pooled
    streams = getattr(_quant_stream_tls, "streams", None)
    if streams is None:
        streams = _quant_stream_tls.streams = {}
    stream = streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device = device)
        streams[device] = stream
    return stream


_pinned_tls = threading.local()


def get_pinned(num_tiles: int):
    """Return this thread's pinned host staging buffers for multi-GPU tile splits.

    Thread-local ownership keeps concurrent free-threaded (GIL=0) workers from
    racing on buffer reallocation or aliasing each other's DMA staging buffers.
    """
    pinned_tiles = getattr(_pinned_tls, "tiles", None)
    pinned_q_tiles = getattr(_pinned_tls, "q_tiles", None)
    pinned_q_idx = getattr(_pinned_tls, "q_idx", None)
    if pinned_tiles is None or pinned_tiles.shape[0] < num_tiles:
        pinned_tiles = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.float, pin_memory = True)
        pinned_q_tiles = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.float, pin_memory = True)
        pinned_q_idx = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.int16, pin_memory = True)
        _pinned_tls.tiles = pinned_tiles
        _pinned_tls.q_tiles = pinned_q_tiles
        _pinned_tls.q_idx = pinned_q_idx
    return pinned_tiles[:num_tiles, :], pinned_q_tiles[:num_tiles, :], pinned_q_idx[:num_tiles, :]


def quantize_tiles_multigpu(tiles, quant_args: dict):
    devices = quant_args["devices"]
    if len(devices) == 1:
        return quantize_tiles(tiles, quant_args)

    primary = torch.device(devices[0])
    if not tiles.is_cuda or tiles.device != primary:
        raise ValueError("tiles must be on the first quantization device")

    # Create split slices for input tiles, output tiles and output indices
    ratios = quant_args.get("device_ratios")
    if ratios:
        s = sum(ratios)
        split_sizes = [tiles.shape[0] * r / s for r in ratios]
        split_sizes = [round(s / 16) * 16 for s in split_sizes]
        split_sizes[-1] += tiles.shape[0] - sum(split_sizes)
    else:
        split_sizes = [tiles.shape[0] // len(devices)] * len(devices)
        split_sizes[-1] += tiles.shape[0] - sum(split_sizes)

    # Account for negative splits (edge case if too many GPUs and/or tensor too small)
    for i in range(len(split_sizes) - 2, -1, -1):
        if split_sizes[i + 1] < 0:
            split_sizes[i] += split_sizes[i + 1]
            split_sizes[i + 1] = 0

    # Only the remote suffix takes the host round trip. Keep staging thread-local
    # and order its reuse on the same quant stream as the previous gather.
    local = split_sizes[0]
    remote = tiles.shape[0] - local
    main_stream = get_quant_stream(devices[0])
    outer_stream = torch.cuda.current_stream(devices[0])
    if main_stream != outer_stream:
        main_stream.wait_stream(outer_stream)
        tiles.record_stream(main_stream)
    with torch.cuda.stream(main_stream):
        tiles = tiles.contiguous()
        q_tiles = torch.empty_like(tiles)
        q_idx = torch.empty_like(tiles, dtype=torch.short)
        if remote:
            previous = getattr(_pinned_tls, "last_stream", None)
            if previous is not None and previous != main_stream:
                main_stream.wait_stream(previous)
            _pinned_tls.last_stream = main_stream
            pin_tiles, pin_q_tiles, pin_q_idx = get_pinned(remote)
            pin_tiles.copy_(tiles[local:], non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(main_stream)

        codebook = codebook_for_quant_args(quant_args)
        K = quant_args["K"]
        if local:
            codebook.encode_tiles(tiles[:local], K, TileWorkspace(q_tiles[:local], q_idx[:local]))

        offset = 0
        for device, size in zip(devices[1:], split_sizes[1:]):
            if not size:
                continue
            part = slice(offset, offset + size)
            offset += size
            stream = get_quant_stream(device)
            try:
                with torch.cuda.device(device), torch.cuda.stream(stream):
                    stream.wait_event(ready)
                    dev_tiles = pin_tiles[part].to(device, non_blocking=True)
                    dev_q_tiles = torch.empty_like(dev_tiles)
                    dev_q_idx = torch.empty_like(dev_tiles, dtype=torch.short)
                    codebook.encode_tiles(dev_tiles, K, TileWorkspace(dev_q_tiles, dev_q_idx))
                    pin_q_tiles[part].copy_(dev_q_tiles, non_blocking=True)
                    pin_q_idx[part].copy_(dev_q_idx, non_blocking=True)
            finally:
                # Pinned input may still be in flight if remote allocation or encoding failed.
                main_stream.wait_stream(stream)
        if remote:
            q_tiles[local:].copy_(pin_q_tiles, non_blocking=True)
            q_idx[local:].copy_(pin_q_idx, non_blocking=True)
    if main_stream != outer_stream:
        outer_stream.wait_stream(main_stream)
        q_tiles.record_stream(outer_stream)
        q_idx.record_stream(outer_stream)
    return q_tiles, q_idx


def quantize_tiles_multigpu_sync(tiles, quant_args: dict):
    devices = quant_args["devices"]
    if len(devices) == 1:
        return quantize_tiles(tiles, quant_args)

    tiles = tiles.contiguous()

    split_sizes = [tiles.shape[0] // len(devices)] * len(devices)
    split_sizes[-1] += tiles.shape[0] - sum(split_sizes)
    split_tiles = torch.split(tiles, split_sizes)
    tiles_per_device = [chunk.to(device) for chunk, device in zip(split_tiles, devices)]
    torch.cuda.synchronize()

    q_tiles_per_device = []
    q_idx_per_device = []
    for dev_tiles, device in zip(tiles_per_device, devices):
        with torch.cuda.stream(get_quant_stream(device)):
            dev_q_tiles, dev_q_idx = quantize_tiles(dev_tiles, quant_args)
            q_tiles_per_device.append(dev_q_tiles)
            q_idx_per_device.append(dev_q_idx)

    for device in devices:
        torch.cuda.synchronize(device)

    q_tiles_per_device = [x.to(devices[0]) for x in q_tiles_per_device]
    q_idx_per_device = [x.to(devices[0]) for x in q_idx_per_device]
    quantized_tiles = torch.cat(q_tiles_per_device, dim = 0)
    quantized_idx = torch.cat(q_idx_per_device, dim = 0)
    return quantized_tiles, quantized_idx


# Every rotation is a Sylvester Hadamard block of a power-of-two width R >= 128. Sylvester's construction gives
# H_R = H_(R/128) kron H_128, so one block is applied as the H128 rotation of each 128-wide slice (exactly the classic
# arithmetic) followed by an (R/128)-point mix across those slices: O(128 + R/128) per value instead of the O(R) of a
# dense R x R product, and at R = 128 no mix at all, so the 128 rotation stays byte-identical. A kernel can apply it
# the same way (its H128 stage, then the cross-slice butterfly).
ROTATION_BASE = 128


def rotation_width(width: int, rotation) -> int:
    """A rotation block width checked against the axis it rotates: a power of two, at least 128, dividing ``width``."""
    if (isinstance(rotation, bool) or not isinstance(rotation, int) or rotation < ROTATION_BASE
            or rotation & (rotation - 1) or width % rotation):
        raise ValueError(f"a Hadamard rotation block is a power of two >= {ROTATION_BASE} that divides the rotated "
                         f"width {width}, not {rotation!r}")
    return rotation


def rotation_of(quant_args: dict, k: int, n: int | None = None) -> tuple[int, int | None]:
    """The (input, output) rotation block widths of one [k, n] matrix: ``quant_args["rotation"]`` when the caller
    states it (FITQ always does), else the classic H128 x H128 (``had_k``, ``had_n``). ``n`` None checks the input
    width only (the Hessian's congruence)."""
    rotation = quant_args.get("rotation", (had_k, had_n))
    if not isinstance(rotation, (tuple, list)) or len(rotation) != 2:
        raise ValueError(f"rotation is an (input, output) pair of block widths, not {rotation!r}")
    return rotation_width(k, rotation[0]), None if n is None else rotation_width(n, rotation[1])


def _mix_slices_(x: torch.Tensor, had_dim: int, *, right: bool) -> None:
    """The cross-slice stage of an R-wide rotation, in place, after the H128 stage (``had_dim`` = R)."""
    m = rotation_width(x.shape[1] if right else x.shape[0], had_dim) // ROTATION_BASE
    if m == 1:
        return
    k, n = x.shape
    mix = get_hadamard_dt(m, x.device, x.dtype, 1 / math.sqrt(m))
    # H_m is symmetric, so the left and the right product are the same mix over the slice index.
    view = x.view(k * (n // had_dim), m, ROTATION_BASE) if right else x.view(k // had_dim, m, ROTATION_BASE * n)
    view.copy_(torch.matmul(mix, view))


def preapply_had_l(x: torch.Tensor, had_dim):
    k, n = x.shape
    rotation_width(k, had_dim)
    x_dtype = x.dtype
    x = x.to(torch.float)
    had = get_hadamard_dt(ROTATION_BASE, x.device, x.dtype, 1 / math.sqrt(ROTATION_BASE))
    x = (had @ x.view(-1, ROTATION_BASE, n)).view(k, n)
    _mix_slices_(x, had_dim, right=False)
    x = x.to(x_dtype)
    return x


def preapply_had_r(x: torch.Tensor, had_dim):
    k, n = x.shape
    rotation_width(n, had_dim)
    x_dtype = x.dtype
    x = x.to(torch.float)
    had = get_hadamard_dt(ROTATION_BASE, x.device, x.dtype, 1 / math.sqrt(ROTATION_BASE))
    x = (x.view(k, -1, ROTATION_BASE) @ had).view(k, n)
    _mix_slices_(x, had_dim, right=True)
    x = x.to(x_dtype)
    return x


def blockwise_preapply_had_l_(x: torch.Tensor, had_dim):
    k, n = x.shape
    rotation_width(k, had_dim)
    _blockwise_had128_l_(x)
    _mix_slices_(x, had_dim, right=False)


def blockwise_preapply_had_r_(x: torch.Tensor, had_dim):
    k, n = x.shape
    rotation_width(n, had_dim)
    _blockwise_had128_r_(x)
    _mix_slices_(x, had_dim, right=True)


def _blockwise_had128_l_(x: torch.Tensor):
    had_dim = ROTATION_BASE
    k, n = x.shape
    assert k % had_dim == 0
    assert x.dtype in (torch.float32, torch.float64)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    try:
        transformed = had @ x.view(k // had_dim, had_dim, n)
    except torch.OutOfMemoryError:
        pass  # Release the failed allocation's traceback before retrying one block at a time.
    else:
        x.copy_(transformed.reshape(k, n))
        return
    num_blocks = k // had_dim
    for i in range(num_blocks):
        start = i * had_dim
        end = start + had_dim
        block = x[start:end, :]  # shape (had_dim, n)
        block_transformed = had @ block.view(had_dim, n)
        x[start:end, :] = block_transformed


def _blockwise_had128_r_(x: torch.Tensor):
    had_dim = ROTATION_BASE
    k, n = x.shape
    assert n % had_dim == 0
    assert x.dtype in (torch.float32, torch.float64)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    try:
        transformed = x.view(k, n // had_dim, had_dim) @ had
    except torch.OutOfMemoryError:
        pass  # Release the failed allocation's traceback before retrying one block at a time.
    else:
        x.copy_(transformed.reshape(k, n))
        return
    num_blocks = n // had_dim
    for i in range(num_blocks):
        start = i * had_dim
        end = start + had_dim
        block = x[:, start:end]  # shape (k, had_dim)
        block_transformed = block @ had
        x[:, start:end] = block_transformed


_cuda_linalg_init_lock = threading.Lock()
_cuda_linalg_initialized = False


def _ensure_cuda_linalg_initialized(device: torch.device) -> None:
    """Serialize PyTorch's one-time lazy load of libtorch_cuda_linalg.so.

    PyTorch lazily loads its CUDA linalg library via a non-thread-safe
    dispatcher wrapper; concurrent first calls from worker threads fail with
    ``RuntimeError: lazy wrapper should be called at most once``. Running a
    tiny 1x1 probe once under a process-wide lock avoids the cold-start race
    with zero steady-state contention.

    ``_cuda_linalg_initialized`` is only set to ``True`` after the
    ``cholesky_ex``, ``cholesky_solve`` and ``inv_ex`` probes succeed and synchronize; if any
    fails (e.g., ``OutOfMemoryError`` under low VRAM), it stays ``False``.
    """
    global _cuda_linalg_initialized
    if _cuda_linalg_initialized:
        return
    with _cuda_linalg_init_lock:
        if _cuda_linalg_initialized:
            return
        with torch.cuda.device(device):
            eye = torch.eye(1, device=device, dtype=torch.float32)
            factor, _ = torch.linalg.cholesky_ex(eye)
            _ = torch.cholesky_solve(eye, factor)
            _ = torch.linalg.inv_ex(eye.unsqueeze(0))
            torch.cuda.current_stream(device).synchronize()
        _cuda_linalg_initialized = True


def _host_copy(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor.cpu()``, copied into host pages the CPU has already faulted in.

    A device-to-host copy into fresh pageable memory is very slow on unified-memory
    hosts (GB10: ~0.6 s for a 64 MiB Hessian, against ~2 ms when the pages exist),
    and a lockstep cohort keeps every prepared Hessian on the host, so its pages are
    always fresh. Filling the buffer on the CPU first makes the copy cheap; the bytes
    are those of ``tensor.cpu()``.
    """
    if not tensor.is_cuda:
        return tensor
    out = torch.empty_like(tensor, device="cpu")
    out.zero_()
    out.copy_(tensor)
    return out


def block_ldl(H: torch.Tensor, b: int, verbose: bool, *, keep_H_on_device: bool = False):

    n, _ = H.shape
    assert (n % b == 0)
    m = n // b

    # Cholesky factorization: H = L @ L.T
    # Try on GPU first
    try:
        retry_cpu = False
        if H.is_cuda:
            _ensure_cuda_linalg_initialized(H.device)
        L = torch.linalg.cholesky(H)
        if not (keep_H_on_device and H.is_cuda):
            # H is not needed after this, move to CPU. Then overwrite H's GPU storage with L, since we can't otherwise
            # free up that VRAM as the tensor is referenced by the parent frame. A CPU input keeps its own copy:
            # ``_host_copy(H)`` would alias it and the overwrite below would return L as H.
            H_cpu = _host_copy(H) if H.is_cuda else H.clone()
            H.copy_(L)  # VRAM copy, tiny overhead
            L = H
            H = H_cpu

    # Fall back on CPU factorization
    except Exception as e:
        if e.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(e) or "HIP out of memory" in str(e):
            retry_cpu = True
        else:
            raise e
    if retry_cpu:
        print(f" !! Out of memory on {str(H.device)}, trying CPU fallback")
        # Do not invoke global free_mem() (gc.collect() + torch.cuda.empty_cache()) here:
        # block_ldl can execute under finalize_capture_H_mutex (shared H_data) or
        # concurrently across worker streams (single_use), where stop-the-world GC
        # risks finalizer deadlocks and empty_cache() serializes/thrashes peer streams.
        # PyTorch's caching allocator already reclaims cached blocks before raising OOM,
        # and H.copy_(L_cpu) reuses H's existing GPU buffer in place.
        H_cpu = H.cpu()
        L_cpu = torch.linalg.cholesky(H_cpu)
        # Also invert diagonal blocks on CPU so the OOM fallback never invokes
        # CUDA linalg (which may still be uninitialized if the cold probe OOMed,
        # or OOM again in cuSOLVER/hipSOLVER workspace allocation).
        DL_cpu = torch.diagonal(L_cpu.reshape(m, b, m, b), dim1 = 0, dim2 = 2).permute(2, 0, 1).contiguous()
        DL = torch.linalg.inv(DL_cpu).to(H.device)
        del DL_cpu
        # Overwrite H in VRAM to avoid allocating a new tensor, then replace reference with CPU copy
        H.copy_(L_cpu)
        del L_cpu
        L = H
        H = H_cpu
    else:
        # Get blocks along diagonal of L: DL.shape = (m, b, b)
        DL = torch.diagonal(L.reshape(m, b, m, b), dim1 = 0, dim2 = 2).permute(2, 0, 1)

        # Compute D as D[i] = DL[i] @ DL[i].T for each diagonal block i (don't actually end up needing this)
        # D = DL @ DL.transpose(1, 2)

        # Invert each diagonal block
        DL = torch.linalg.inv(DL)

    # Multiply each block's column with its inverse using bounded batched GEMM
    # chunks (caps combined src + prod temporaries at <= 64 MiB, excluding
    # cuBLAS/hipBLAS workspace, while avoiding m tiny Python launches).
    L_3d = L.view(n, m, b)
    elem_bytes = max(L.element_size(), 1)
    max_chunk_bytes = 64 * 1024 * 1024
    chunk_m = max(1, min(m, max_chunk_bytes // max(2 * n * b * elem_bytes, 1)))
    for c0 in range(0, m, chunk_m):
        c1 = min(c0 + chunk_m, m)
        src = L_3d[:, c0:c1, :].transpose(0, 1).contiguous()
        prod = torch.bmm(src, DL[c0:c1])
        L_3d[:, c0:c1, :].copy_(prod.transpose(0, 1))
        del src, prod
    L = L_3d.reshape(n, n).contiguous()

    # Insert block identity matrices along the diagonal.
    L_block = L.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device = L.device)
    L_block[dr, dr] = torch.eye(b, device = L.device, dtype = L.dtype).unsqueeze(0).expand(m, b, b)

    return L, H  # , D.to(DL.device)


def ldlq(
    weight: torch.Tensor,
    L: torch.Tensor,
    quant_args: dict,
    pb: ProgressBar | None = None
):
    """
    :param weight:
        Input weights, shape (k, n). If device is "cpu", result is collected on CPU as well, saving a bunch of
        VRAM but adding a little PCIe overhead and many sync points

    :param L:
        LDL decomposition of regularized H

    :param quant_args:
        dict:
         - K: bitrate
         - buf_size_k: buffer size for LDLQ, along k

    :param pb:
        Optional ProgressPar to update, k // 16 steps

    :return:
        tuple:
         - quantized weight, shape (k, n)
         - indices (unpacked), shape (k // 16, n // 16, 256), uint16_t
    """

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    # Hand the caller's stream ordering over to the per-thread quant stream
    # instead of draining the whole device: other modules are quantized
    # concurrently on their own streams and a device sync would convoy them.
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream:
        if weight.is_cuda and weight.device == torch.device(devices[0]):
            weight.record_stream(main_stream)
        if L.is_cuda and L.device == torch.device(devices[0]):
            L.record_stream(main_stream)
    with torch.cuda.stream(main_stream):

        devices = quant_args["devices"]
        device = L.device
        assert device == torch.device(devices[0])

        buffer_device = weight.device
        size_k, size_n = weight.shape  # Row-major
        assert size_k % 16 == 0
        assert size_n % 128 == 0
        tiles_k = size_k // 16
        tiles_n = size_n // 16

        buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
        assert buf_size_k % 16 == 0
        assert size_n % buf_size_k == 0

        p_row = 0

        # Work buffers. ``prod_cache`` is accumulated into with ``beta = 1.0``
        # from a zero starting point, so it has to be zero-filled. ``weight_q``
        # and ``encoded`` are write-only scratch: the span loop covers every row
        # exactly once and the inner loop covers every row block of the span, so
        # every element is written before the only reads (``b_weight_q[bj:]``,
        # which looks at rows already quantized in this span) or before the
        # values leave the function.
        prod_cache = torch.zeros((size_k, size_n), dtype = torch.float, device = device)
        weight_q = torch.empty((size_k, size_n), dtype = torch.float, device = buffer_device)
        encoded = torch.empty((tiles_k, tiles_n, 256), dtype = torch.short, device = buffer_device)
        single_gpu = (len(devices) == 1)
        if single_gpu:
            K = quant_args["K"]
            codebook = codebook_for_quant_args(quant_args)
            quant_w_buf = torch.empty((tiles_n, 256), dtype = torch.float, device = device)
            tiles_buf = torch.empty((tiles_n, 256), dtype = torch.float, device = device)

        for j in range(size_k, 0, -buf_size_k):
            i = j - buf_size_k

            # Current span is rows i:j
            b_weight = weight[i:j].to(device)
            b_weight_q = weight_q[i:j] if device == buffer_device else \
                torch.empty_like(weight_q[i:j], device = device)
            b_encoded = encoded[i // 16 : j // 16] if device == buffer_device else \
                torch.empty_like(encoded[i // 16 : j // 16], device = device)
            b_prod_cache = prod_cache[i:j]
            b_L = L[i:j]

            # Iterate over rows of blocks in current span
            for bj in range(buf_size_k, 0, -16):
                bi = bj - 16

                # Input tiles for quantization
                compensation_term = b_prod_cache[bi:bj]
                if bj < buf_size_k:
                    # Error so far for the current span
                    bb_err = b_weight[bj:] - b_weight_q[bj:]
                    # Corresponding slice of LDL decomposition of H
                    bb_L = b_L[bj:, i + bi:i + bj]
                    compensation_term.addmm_(bb_L.T, bb_err, alpha = 1.0, beta = 1.0)
                rows = b_weight[bi:bj] + compensation_term

                # Quantize (on single GPU, permute directly into reusable tiles_buf and
                # write output indices directly into b_encoded slice with zero extra copies)
                if single_gpu:
                    tiles_buf.view(tiles_n, 8, 4, 2, 2, 2).copy_(
                        rows.view(2, 4, 2, tiles_n, 2, 8).permute(3, 5, 1, 4, 0, 2)
                    )
                    quant_i_dst = b_encoded[bi // 16]
                    codebook.encode_tiles(tiles_buf, K, TileWorkspace(quant_w_buf, quant_i_dst))
                    b_weight_q[bi:bj].view(2, 4, 2, tiles_n, 2, 8).copy_(
                        quant_w_buf.view(tiles_n, 8, 4, 2, 2, 2).permute(4, 2, 5, 0, 3, 1)
                    )
                else:
                    tiles = tile_core_permute(rows, tiles_n)
                    quant_w, quant_i = quantize_tiles_multigpu(tiles, quant_args)
                    quant_w = tile_core_permute_i(quant_w, tiles_n, size_n)
                    b_weight_q[bi:bj] = quant_w
                    b_encoded[bi // 16 : bj // 16] = quant_i.unsqueeze(0)

                # Update progress
                if pb:
                    p_row += 1
                    pb.update(p_row)

            # Collect output
            if device != buffer_device:
                weight_q[i:j] = b_weight_q.to(buffer_device)
                encoded[i // 16 : j // 16] = b_encoded.to(buffer_device)

            # Cache error term for remaining earlier spans 0:i (L is strictly lower-triangular
            # and spans >= i are already quantized and never read from prod_cache again).
            if i > 0:
                b_err = b_weight - b_weight_q
                prod_cache[:i].addmm_(b_L[:, :i].T, b_err, alpha = 1.0, beta = 1.0)

        if not _all_finite(weight_q):
            raise RuntimeError(EXL3_LDLQ_NONFINITE)

    outer_stream.wait_stream(main_stream)
    return weight_q, encoded


@torch.no_grad()
def ldlq_many(weights: list, Ls: list, quant_args: dict):
    """Block LDLQ of several matrices of one shape in lockstep, bit-identical to :func:`ldlq` on each.

    Each matrix keeps its own product cache. In-span feedback is batched across matrices in the step order
    of :func:`ldlq`. Its reconstruction and indices are the ``m``-th slices of ``[M, k, n]`` /
    ``[M, k/16, n/16, 256]`` stacks. At each 16-row step the rows of all matrices go to
    :func:`quantize_rows_batch` in one call (tiles are independent, so every tile's values and indices are the
    ones the per-matrix step produces).

    weights: regularized ``[k, n]`` FP32 matrices on one CUDA device, one shape for all; L: their block-LDL
    factors ``[k, k]`` with a zero diagonal. quant_args: ``K``, the codebook and ``buf_size_k``, shared by all.

    Runs on the current stream and never waits on the host. Returns ``(weights_q, encoded, ok)``: the FP32
    reconstructions, the int16 indices, and a device bool vector, one entry per matrix, that is False when the
    reconstruction holds a NaN/Inf (the condition on which :func:`ldlq` raises) or the tile encoder reported a
    terminal status. The caller reads ``ok`` once for the whole batch.
    """
    count = len(weights)
    if count == 0 or len(Ls) != count:
        raise ValueError("ldlq_many needs one L per weight")
    device = Ls[0].device
    size_k, size_n = weights[0].shape
    for weight, L in zip(weights, Ls):
        if (weight.device != device or L.device != device or weight.dtype != torch.float
                or tuple(weight.shape) != (size_k, size_n) or tuple(L.shape) != (size_k, size_k)):
            raise ValueError("ldlq_many needs FP32 matrices of one shape and their L on one device")
    assert size_k % 16 == 0
    assert size_n % 128 == 0
    tiles_k = size_k // 16
    tiles_n = size_n // 16
    buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
    assert buf_size_k % 16 == 0
    assert size_n % buf_size_k == 0
    K = quant_args["K"]
    codebook = codebook_for_quant_args(quant_args)

    # ``prod`` is accumulated into from zero, as in ``ldlq``; ``quant`` and ``encoded`` are write-once (every
    # row block of every matrix is written by its step before any read), ``rows`` is per-step staging.
    prod = torch.zeros((count, size_k, size_n), dtype = torch.float, device = device)
    quant = torch.empty((count, size_k, size_n), dtype = torch.float, device = device)
    encoded = torch.empty((count, tiles_k, tiles_n, 256), dtype = torch.short, device = device)
    rows = torch.empty((count, 16, size_n), dtype = torch.float, device = device)
    status = torch.zeros((count,), dtype = torch.int32, device = device)

    # Stack only the live span and diagonal L blocks. The long cross-span update
    # stays per matrix, avoiding a second copy of the full factors.
    for j in range(size_k, 0, -buf_size_k):
        i = max(0, j - buf_size_k)
        span = torch.stack([w[i:j] for w in weights])
        diagonal = torch.stack([L[i:j, i:j] for L in Ls])
        for bj in range(j - i, 0, -16):
            bi = bj - 16
            comp = prod[:, i + bi:i + bj]
            if i + bj < j:
                error = span[:, bj:] - quant[:, i + bj:j]
                torch.baddbmm(comp, diagonal[:, bj:, bi:bj].transpose(1, 2), error, out=comp)
            torch.add(span[:, bi:bj], comp, out=rows)
            quantize_rows_batch(rows, quant[:, i + bi:i + bj], encoded[:, (i + bi) // 16], K, codebook, status)

        if i > 0:
            for m, L in enumerate(Ls):
                prod[m, :i].addmm_(L[i:j, :i].T, span[m] - quant[m, i:j])

    del prod, rows
    ok = torch.isfinite(quant).view(count, -1).all(dim = 1) & ((status & EXL3_TILE_STATUS_TERMINAL) == 0)
    return list(quant.unbind(0)), list(encoded.unbind(0)), ok


def fallback_quant(
    weight: torch.Tensor,
    q_device: torch.Tensor,
    quant_args: dict,
    pb: ProgressBar | None = None
):
    """
    Perform the same quantization as ldlq() but without an LDL decomposition

    :param weight:
        Input weights, shape (k, n), on the first quantization device.

    :param q_device:
        Target device

    :param quant_args:
        dict:
         - K: bitrate
         - devices: ordered quantization devices

    :param pb:
        Optional ProgressPar to update, k // 16 steps

    :return:
        tuple:
         - quantized weight, shape (k, n)
         - indices (unpacked), shape (k // 16, n // 16, 256), uint16_t
    """

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream and weight.is_cuda and weight.device == torch.device(devices[0]):
        weight.record_stream(main_stream)
    with torch.cuda.stream(main_stream):

        devices = quant_args["devices"]
        device = weight.device
        assert device == torch.device(devices[0])

        buffer_device = weight.device
        size_k, size_n = weight.shape  # Row-major
        assert size_k % 16 == 0
        assert size_n % 128 == 0
        tiles_k = size_k // 16
        tiles_n = size_n // 16

        # No feedback dependency. Batch whole tile rows; the encoder independently
        # caps scratch usage via _tile_batch_size even for a wide single row.
        batch_rows = max(1, 4096 // max(1, tiles_n))
        weight_q = torch.empty((size_k, size_n), dtype=torch.float, device=buffer_device)
        encoded = torch.empty((tiles_k, tiles_n, 256), dtype=torch.short, device=buffer_device)
        for first in range(0, tiles_k, batch_rows):
            stop = min(first + batch_rows, tiles_k)
            rows = slice(first * 16, stop * 16)
            tiles = tile_core_permute(weight[rows], tiles_n)
            values, indices = quantize_tiles_multigpu(tiles, quant_args)
            weight_q[rows] = tile_core_permute_i(values, tiles_n, size_n)
            encoded[first:stop] = indices.view(stop - first, tiles_n, 256)
            if pb:
                pb.update(stop)

    outer_stream.wait_stream(main_stream)
    return weight_q, encoded


finalize_capture_H_mutex = threading.Lock()


def _capture_H_lock(H_data: dict):
    """Serialize shared H_data transitions while letting private single_use Hessians run concurrently."""
    return contextlib.nullcontext() if H_data.get("single_use") else finalize_capture_H_mutex


@torch.no_grad()
def restore_hessian_symmetry_(H: torch.Tensor, quant_args: dict) -> None:
    """Restore symmetry lost to independent finite-precision Hadamard GEMMs."""

    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("EXL3 Hessian symmetry restoration requires a square matrix")
    if H.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            "EXL3 Hessian symmetry restoration requires FP32 or FP64 input"
        )
    _record_symmetry(quant_args, H.dtype, _symmetrize_(H).item())


def _symmetrize_(H):
    symmetric = (H + H.mT) * 0.5
    correction = (H - symmetric).abs().amax((-2, -1))
    H.copy_(symmetric)
    return correction


def _record_symmetry(quant_args, dtype, correction_max_abs):
    quant_args["hessian_symmetry_restoration"] = (
        "mean-with-transpose-fp64"
        if dtype == torch.float64
        else "mean-with-transpose-fp32"
    )
    quant_args["hessian_symmetry_correction_max_abs"] = correction_max_abs


@torch.no_grad()
def regularize_and_transform_hessian_(
    H: torch.Tensor,
    *,
    su: torch.Tensor,
    diag_mean: torch.Tensor,
    quant_args: dict,
) -> None:
    """Apply EXL3's regularized signed-Hadamard congruence in FP64.

    The diagonal regularizer makes the captured covariance positive-definite
    before the congruence. Applying the independent left/right block-Hadamard
    GEMMs in FP32 can consume that positive margin for highly correlated expert
    activations, even after the represented matrix is made exactly symmetric.
    FP64 preserves the intended mathematical operation without increasing
    ``sigma_reg`` or introducing data-dependent damping.
    """

    if (
        H.ndim != 2
        or H.shape[0] != H.shape[1]
        or H.dtype != torch.float32
        or not isinstance(su, torch.Tensor)
        or su.shape != (H.shape[0], 1)
        or su.device != H.device
        or not isinstance(diag_mean, torch.Tensor)
        or diag_mean.numel() != 1
        or diag_mean.device != H.device
    ):
        raise ValueError("EXL3 FP64 Hessian congruence received invalid input")

    sigma_reg = _hessian_sigma(quant_args)
    regularization = float(sigma_reg) * float(diag_mean.item())
    rotation, _ = rotation_of(quant_args, H.shape[0])

    if (
        H.is_cuda
        and H.is_contiguous()
        and su.dtype == torch.float32
        and su.is_contiguous()
        and H.shape[0] % rotation == 0
    ):
        from ..... import extension
        from ....ext import exllamav3_runtime_available

        if not extension._host_is_rocm() and exllamav3_runtime_available():
            k = H.shape[0]
            try:
                buf_a = torch.empty((k, k), dtype=torch.float64, device=H.device)
                buf_b = torch.empty((k, k), dtype=torch.float64, device=H.device)
            except torch.OutOfMemoryError:
                pass
            else:
                ext.fitq_hessian_scale_diag_f64(H, su, regularization, buf_a)
                had = get_hadamard_dt(ROTATION_BASE, H.device, torch.float64, 1 / math.sqrt(ROTATION_BASE))
                torch.matmul(
                    buf_a.view(k, k // ROTATION_BASE, ROTATION_BASE),
                    had,
                    out=buf_b.view(k, k // ROTATION_BASE, ROTATION_BASE),
                )
                cur, nxt = buf_b, buf_a
                m = rotation // ROTATION_BASE
                mix = get_hadamard_dt(m, H.device, torch.float64, 1 / math.sqrt(m)) if m > 1 else None
                if mix is not None:
                    torch.matmul(
                        mix,
                        cur.view(k * (k // rotation), m, ROTATION_BASE),
                        out=nxt.view(k * (k // rotation), m, ROTATION_BASE),
                    )
                    cur, nxt = nxt, cur
                torch.matmul(
                    had,
                    cur.view(k // ROTATION_BASE, ROTATION_BASE, k),
                    out=nxt.view(k // ROTATION_BASE, ROTATION_BASE, k),
                )
                cur, nxt = nxt, cur
                if mix is not None:
                    torch.matmul(
                        mix,
                        cur.view(k // rotation, m, ROTATION_BASE * k),
                        out=nxt.view(k // rotation, m, ROTATION_BASE * k),
                    )
                    cur, nxt = nxt, cur
                del nxt, buf_a, buf_b
                max_sym_t = ext.fitq_hessian_sym_cast_f32(cur, H)
                del cur
                _record_symmetry(quant_args, torch.float64, float(max_sym_t.item()))
                _record_congruence(quant_args, regularization)
                return

    transformed = H.to(dtype=torch.float64)
    su_fp64 = su.to(dtype=torch.float64)
    # Conjugate H by signed input channel scales (D_u S_u H S_u D_u) before
    # adding the search-space diagonal regularizer and applying the FP64
    # block-Hadamard congruence Q_k (...) Q_k. When |su| == 1 (sign-only),
    # diagonal entries are unchanged so this is identical to adding before sign
    # flips; when |su| carries channel magnitudes, adding the regularizer after
    # D_u scaling keeps the search-space Hessian strictly positive-definite
    # (cond <= k / sigma_reg + 1) even for zero or 1e-6 dead input rows.
    transformed *= su_fp64.transpose(0, 1)
    transformed *= su_fp64
    # ``diagonal()`` is a view, so this avoids the index tensors and the
    # gather/scatter pair that advanced indexing performs.
    transformed.diagonal().add_(regularization)
    blockwise_preapply_had_r_(transformed, rotation)
    blockwise_preapply_had_l_(transformed, rotation)
    restore_hessian_symmetry_(transformed, quant_args)
    if quant_args["hessian_symmetry_restoration"] != EXL3_HESSIAN_SYMMETRY_CONTRACT:
        raise RuntimeError("EXL3 FP64 Hessian symmetry contract was not recorded")
    H.copy_(transformed)
    _record_congruence(quant_args, regularization)


def _hessian_sigma(quant_args):
    sigma_reg = quant_args.get("sigma_reg", 0.025)
    if (
        isinstance(sigma_reg, bool)
        or not isinstance(sigma_reg, (int, float))
        or not math.isfinite(float(sigma_reg))
        or float(sigma_reg) < 0.0
    ):
        raise ValueError(
            "EXL3 Hessian regularization sigma must be finite and non-negative"
        )

    return float(sigma_reg)


def _record_congruence(quant_args, regularization):
    quant_args["hessian_numerical_contract"] = EXL3_HESSIAN_NUMERICAL_CONTRACT
    quant_args["hessian_transform_compute_dtype"] = "torch.float64"
    quant_args["hessian_storage_dtype"] = "torch.float32"
    quant_args["hessian_regularization_placement"] = "before-fp64-congruence"
    quant_args["hessian_regularization_diagonal_addend"] = regularization


def _is_oom(exc):
    return isinstance(exc, torch.OutOfMemoryError) or any(
        msg in str(exc) for msg in ("CUDA out of memory", "HIP out of memory")
    )


def block_ldl_batch(H: torch.Tensor, b: int = 16):
    """Factor a batch without modifying H. None marks a non-positive-definite member.

    Preserve the FP64 factor through block normalization. Never feed a failed
    Cholesky result to inv. The caller owns the smaller scalar retry on OOM.
    """
    batch, n, width = H.shape
    if not batch or n != width or not n or b <= 0 or n % b or H.dtype not in (torch.float32, torch.float64):
        raise ValueError("EXL3 block LDL requires square, block-aligned Hessians")
    if not torch.isfinite(H).all():
        raise ValueError("EXL3 cannot factor a non-finite Hessian")
    if H.is_cuda:
        _ensure_cuda_linalg_initialized(H.device)
    factors, info = torch.linalg.cholesky_ex(H.double())
    status = info.tolist()
    if any(code < 0 for code in status):
        raise RuntimeError(f"EXL3 invalid Cholesky argument: {status}")
    m = n // b
    # Bound the two contiguous GEMM temporaries together to 64 MiB.
    chunk = max(1, (64 << 20) // (2 * batch * n * b * factors.element_size()))
    for i, code in enumerate(status):
        if code:
            factors[i].zero_().diagonal().fill_(1)
    blocks = factors.view(batch, m, b, m, b)
    diagonal = blocks.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
    inverse = torch.linalg.inv(diagonal)
    columns = factors.view(batch, n, m, b).transpose(1, 2)
    for start in range(0, m, chunk):
        target = columns[:, start:start + chunk]
        source = target.contiguous().view(-1, n, b)
        product = torch.bmm(source, inverse[:, start:start + chunk].reshape(-1, b, b))
        target.copy_(product.view_as(target))
        del source, product
    diagonal.copy_(torch.eye(b, device=H.device, dtype=factors.dtype))
    return [None if code else factors[i].to(dtype=H.dtype, copy=True, memory_format=torch.contiguous_format)
            for i, code in enumerate(status)]


def _batch_congruence(captures, scales, arguments):
    """Work on private copies so any workspace OOM can retry from normalized H."""
    H = torch.stack([data["H"] for data in captures]).double()
    if not torch.isfinite(H).all():
        raise ValueError("EXL3 cannot transform a non-finite Hessian")
    su = torch.stack(scales).double()
    sigmas = [_hessian_sigma(args) for args in arguments]
    means = (H.diagonal(dim1=-2, dim2=-1) * su.squeeze(-1).square()).mean(-1)
    addends = means * torch.tensor(sigmas, dtype=H.dtype, device=H.device)
    H.mul_(su.mT).mul_(su)
    H.diagonal(dim1=-2, dim2=-1).add_(addends[:, None])
    batch, n, _ = H.shape
    rotations = {rotation_of(args, n)[0] for args in arguments}
    if len(rotations) != 1:
        raise ValueError(f"one batched Hessian congruence takes one input rotation, not {sorted(rotations)}")
    rotation, = rotations
    had = get_hadamard_dt(ROTATION_BASE, H.device, H.dtype, 1 / math.sqrt(ROTATION_BASE))
    H = (H.view(-1, ROTATION_BASE) @ had).view(batch, n, n)
    # The same order as the one-matrix congruence: the right rotation whole, then the left.
    _mix_slices_(H.view(batch * n, n), rotation, right=True)
    H = (had @ H.view(-1, ROTATION_BASE, n)).view(batch, n, n)
    _mix_slices_(H.view(batch * n, n), rotation, right=False)      # blocks of rows never cross two matrices
    corrections = _symmetrize_(H)
    for args, correction, addend in zip(arguments, corrections.tolist(), addends.tolist()):
        _record_symmetry(args, H.dtype, correction)
        _record_congruence(args, addend)
    return H.float(), means.tolist()


def _factor_captures(captures, scales, arguments):
    matrices, means = _batch_congruence(captures, scales, arguments)
    factors = block_ldl_batch(matrices)
    host = _host_copy(matrices)
    result = []
    for i, (data, mean, factor) in enumerate(zip(captures, means, factors)):
        if data["raw_q_fallback"] or mean < 1e-20:
            factor = None
        if factor is not None:
            factor.diagonal().zero_()
        result.append((host[i].clone(), factor))
    return result


def _prefactor_private(captures, scales, arguments):
    """Populate only private, fresh captures, leaving shared cache semantics intact."""
    eligible = [i for i, data in enumerate(captures)
                if arguments[i].get("batch_ldl", False) and data.get("single_use")
                and not data["finalized"] and data["H"].device == scales[i].device]
    if not eligible:
        return
    if any(captures[i]["H"].dtype != torch.float32 for i in eligible):
        raise ValueError("EXL3 batch Hessian storage must be FP32")
    try:
        pairs = _factor_captures([captures[i] for i in eligible], [scales[i] for i in eligible],
                                 [arguments[i] for i in eligible])
    except RuntimeError as exc:
        if not _is_oom(exc):
            raise
        # The existing scalar path handles GPU-to-CPU retry. No capture was mutated.
        return
    for i, (H, L) in zip(eligible, pairs):
        captures[i].update(H=H, L=L, finalized=True, su_scale=None, q_fallback=L is None,
                           _cached_q_fallback=L is None, rotation=rotation_of(arguments[i], H.shape[0])[0])


def _normalize_su_for_hessian(
    su: torch.Tensor,
    fallback_signs: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Scale signed input channel scales to unit RMS so H_t stays well-scaled
    and invariant to the global scalar ``g_scale``."""
    su_fp64 = su.to(dtype=torch.float64)
    su_rms = float(su_fp64.square().mean().sqrt().item())
    if math.isfinite(su_rms) and su_rms > 1e-30:
        su_norm = (su_fp64 / su_rms).to(dtype=torch.float32)
        return su_norm, su_rms
    return fallback_signs.to(device=su.device, dtype=torch.float32), 1.0


def _prepare_capture_H_locked(
    H_data: dict,
    quant_args: dict,
    verbose: bool,
    generator: torch.Generator | None = None,
) -> None:
    """Normalize raw captured H into H_mean, diagonal stats, and input signs.

    Must be called while holding ``finalize_capture_H_mutex`` for shared
    ``H_data``, or on a private ``single_use`` ``H_data``. Separated from
    the FP64 congruence + block-LDL factorization so ``quantize_exl3`` can run
    ``regularize()`` first and supply channel magnitudes ``D_u = |su|`` when
    building ``H_t`` and ``L``.
    """
    if "H_swap_device" in H_data:
        H_data["H"] = H_data["H"].to(H_data["H_swap_device"])
        del H_data["H_swap_device"]

    if H_data["finalized"] or H_data.get("_prepared"):
        return

    H = H_data["H"]
    if H.is_cuda:
        H.record_stream(torch.cuda.current_stream(H.device))

    # Mean of samples summed up during forward pass
    # Switch to uncalibrated fallback if no input activations or diagonal is too small (few activations)
    count = H_data["count"]
    if count == 0:
        raw_q_fallback = True
        diag_mean = torch.diag(H).mean()
    else:
        H /= count
        diag_mean = torch.diag(H).mean()
        raw_q_fallback = diag_mean.item() < 1e-20

    # Preserve both the raw unregularized diagonal (for energy-based input skew)
    # and the regularized original-channel diagonal (retained for callers of
    # finalize_capture_H).
    raw_diag = H.diagonal().clone()
    regularization = quant_args.get("sigma_reg", 0.025) * diag_mean
    diag = raw_diag + regularization

    if verbose:
        print(f"     - H min/max: {H.min().item():.6f}   {H.max().item():.6f}")
        print(f"     - H mean/std: {H.mean().item():.6f}   {H.std().item():.6f}")
        print(f"     - H diag min/max: {diag.min():.6f}   {diag.max():.6f} ")

    # Random sign flips for input channel, fixed for the first linear layer to quantize with this H
    k = H.shape[0]
    su = (
        (torch.randn(k, device=H.device, generator=generator).sign() + 1e-5)
        .sign()
        .to(torch.float)
        .unsqueeze(1)
    )

    if not H_data.get("single_use"):
        # Retain a CPU copy of normalized H_mean so subsequent projections that
        # reuse H_data (e.g. Q/K/V) can conjugate H_mean with their own D_u.
        H_data["H_mean"] = H.detach().cpu().clone()

    H_data["su"] = su
    H_data["raw_diag"] = raw_diag
    H_data["diag"] = diag
    H_data["diag_mean"] = diag_mean
    H_data["raw_q_fallback"] = raw_q_fallback
    H_data["q_fallback"] = raw_q_fallback
    H_data["_prepared"] = True


def prepare_capture_H(
    H_data: dict,
    quant_args: dict,
    verbose: bool,
    generator: torch.Generator | None = None,
):
    """Prepare H_data before ``regularize()`` without finalizing ``H_t``/``L``."""
    with _capture_H_lock(H_data):
        _prepare_capture_H_locked(H_data, quant_args, verbose, generator=generator)
        raw_diag = H_data.get("raw_diag", H_data["diag"])
        raw_q_fallback = bool(H_data.get("raw_q_fallback", H_data["q_fallback"]))
        return raw_q_fallback, H_data["su"], raw_diag, H_data["diag"]


_HESSIAN_META_KEYS = (
    "hessian_numerical_contract",
    "hessian_transform_compute_dtype",
    "hessian_storage_dtype",
    "hessian_regularization_placement",
    "hessian_regularization_diagonal_addend",
    "hessian_symmetry_restoration",
    "hessian_symmetry_correction_max_abs",
)


def _snapshot_hessian_meta(quant_args: dict) -> dict:
    return {key: quant_args[key] for key in _HESSIAN_META_KEYS if key in quant_args}


def _restore_hessian_meta(H_data: dict, quant_args: dict) -> None:
    meta = H_data.get("_hessian_meta")
    if isinstance(meta, dict):
        for key, value in meta.items():
            quant_args[key] = value


def _random_signs(size, *, device, seed=None, stream=0):
    """Generate independent task-local signs without changing global RNG state.

    The calibrated CUDA quantizer retains its established projection-local
    generator sequence; this helper provides the independent streams used by
    the upstream backends.
    """
    generator = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("EXL3 quantizer seed must be an integer")
        generator = torch.Generator(device=device).manual_seed(seed + stream)
    return (torch.randn(size, device=device, generator=generator).sign() + 1e-5).sign().float()


def finalize_capture_H(
    H_data: dict,
    quant_args: dict,
    verbose: bool,
    generator: torch.Generator | None = None,
    su_scale: torch.Tensor | None = None,
    *,
    keep_H_on_device: bool = False,
    skip_ldl: bool = False,
):
    with _capture_H_lock(H_data):
        _prepare_capture_H_locked(H_data, quant_args, verbose, generator=generator)
        raw_q_fallback = bool(H_data.get("raw_q_fallback", H_data["q_fallback"]))
        rotation, _ = rotation_of(quant_args, H_data["H"].shape[0])

        if H_data["finalized"]:
            # A capture finalized without a record predates stated rotations: it was conjugated at H128.
            if H_data.get("rotation", had_k) != rotation:
                raise ValueError(f"this Hessian was finalized for a {H_data.get('rotation', had_k)}-wide input "
                                 f"rotation, not {rotation}")
            cached_q_fallback = bool(H_data.get("_cached_q_fallback", H_data["q_fallback"]))
            cached_scale = H_data.get("su_scale")

            if su_scale is None:
                if cached_scale is None or "H_mean" not in H_data:
                    _restore_hessian_meta(H_data, quant_args)
                    return cached_q_fallback, H_data["H"], H_data["L"], H_data["su"], H_data["diag"]

                su_for_H = H_data["su"]
                H_work = H_data["H_mean"].to(
                    device=su_for_H.device,
                    dtype=torch.float32,
                    copy=True,
                )
                diag_mean = H_data["diag_mean"].to(device=H_work.device)
                regularize_and_transform_hessian_(
                    H_work,
                    su=su_for_H,
                    diag_mean=diag_mean,
                    quant_args=quant_args,
                )
                if raw_q_fallback:
                    L = None
                else:
                    L, H_work = block_ldl(H_work, 16, verbose)
                    L.diagonal().zero_()
                H_work = _host_copy(H_work)
                return raw_q_fallback, H_work, L, H_data["su"], H_data["diag"]

            su_scale_cpu = su_scale.detach().cpu()
            if cached_scale is not None and torch.equal(cached_scale, su_scale_cpu):
                _restore_hessian_meta(H_data, quant_args)
                return cached_q_fallback, H_data["H"], H_data["L"], H_data["su"], H_data["diag"]

            if "H_mean" in H_data:
                H_work = H_data["H_mean"].to(
                    device=su_scale.device,
                    dtype=torch.float32,
                    copy=True,
                )
                su_for_H = su_scale.to(device=H_work.device, dtype=torch.float32)
                eff_diag_mean = (
                    H_work.diagonal().to(dtype=torch.float64)
                    * su_for_H.squeeze(1).to(dtype=torch.float64).square()
                ).mean()
                q_fallback = raw_q_fallback or eff_diag_mean.item() < 1e-20
                regularize_and_transform_hessian_(
                    H_work,
                    su=su_for_H,
                    diag_mean=eff_diag_mean,
                    quant_args=quant_args,
                )
                if q_fallback:
                    L = None
                else:
                    L, H_work = block_ldl(H_work, 16, verbose)
                    L.diagonal().zero_()
                H_work = _host_copy(H_work)
                return q_fallback, H_work, L, H_data["su"], H_data["diag"]

            _restore_hessian_meta(H_data, quant_args)
            return cached_q_fallback, H_data["H"], H_data["L"], H_data["su"], H_data["diag"]

        H = H_data["H"]
        su = H_data["su"]
        diag = H_data["diag"]
        q_fallback = raw_q_fallback

        if su_scale is not None:
            su_for_H = su_scale.to(device=H.device, dtype=torch.float32)
            diag_mean_for_H = (
                H.diagonal().to(dtype=torch.float64)
                * su_for_H.squeeze(1).to(dtype=torch.float64).square()
            ).mean()
            q_fallback = raw_q_fallback or diag_mean_for_H.item() < 1e-20
        else:
            su_for_H = su
            diag_mean_for_H = H_data["diag_mean"]

        # Input signed-Hadamard congruence. FP64 preserves the positive margin
        # supplied by sigma_reg for cold/highly-correlated experts; exact
        # symmetry is restored before the result is stored back in FP32.
        regularize_and_transform_hessian_(
            H,
            su=su_for_H,
            diag_mean=diag_mean_for_H,
            quant_args=quant_args,
        )

        # Get block LDL decomposition of H, zero diagonal
        single_use = bool(H_data.get("single_use"))
        keep_dev = bool(keep_H_on_device and single_use and H.is_cuda)
        if q_fallback or skip_ldl:
            L = None
        else:
            L, H = block_ldl(H, 16, verbose, keep_H_on_device=keep_dev)
            L.diagonal().zero_()

        H_data["L"] = L

        # H is no longer needed except to compute proxy error so move to CPU unless caller keeps it on device.
        if not keep_dev:
            H = _host_copy(H)
        H_data["H"] = H

        H_data["su_scale"] = None if (single_use or su_scale is None) else su_for_H.detach().cpu()
        if not single_use:
            H_data["_hessian_meta"] = _snapshot_hessian_meta(quant_args)

        H_data["finalized"] = True
        H_data["rotation"] = rotation
        H_data["raw_q_fallback"] = raw_q_fallback
        H_data["_cached_q_fallback"] = q_fallback
        # Keep raw capture fallback isolated from projection-specific effective-energy
        # fallbacks so a degenerate first projection cannot poison shared H_data.
        H_data["q_fallback"] = q_fallback if (single_use or su_scale is None) else raw_q_fallback
        return q_fallback, H, L, su, diag


def pack_trellis(encoded: torch.Tensor, quant_args: dict) -> torch.Tensor:
    K = quant_args["K"]
    shape = encoded.shape
    assert len(shape) == 3 and shape[2] == 256
    assert encoded.dtype == torch.int16
    fk = frac_k(K)
    if fk is not None:
        if encoded.device.type != "cuda":
            return pack_trellis_frac_torch(encoded.contiguous(), fk[0], fk[1])
        packed_shape = (shape[0], shape[1], trellis_tile_words(K))
        packed = torch.empty(packed_shape, dtype = torch.int16, device = encoded.device)
        ext.pack_trellis_frac(packed, encoded.contiguous(), fk[0], fk[1])
        return packed
    k_int = int(K)
    packed_shape = (shape[0], shape[1], 256 * k_int // 16)
    # ``pack_trellis_kernel`` writes the whole tile: thread ``t < packed_size / 2``
    # stores one ``uint32`` each, which covers all ``packed_size`` entries, so the
    # zero fill only costs a memset of the packed tensor.
    packed = torch.empty(packed_shape, dtype = torch.int16, device = encoded.device)
    ext.pack_trellis(packed, encoded.contiguous(), k_int)
    # unpacked = torch.zeros_like(encoded)
    # ext.unpack_trellis(unpacked, packed, k_int)
    # assert torch.equal(unpacked, encoded)
    return packed


def reconstruct_exl3_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct the exact runtime EXL3 weight represented by packed tensors.

    The codebook is the one whose marker or extra tensors the set carries.
    """

    required = {"trellis", "suh", "svh"}
    if not required.issubset(tensors):
        raise ValueError("EXL3 reconstruction is missing trellis/suh/svh tensors")
    stored = {name: tensor for name, tensor in tensors.items() if tensor is not None}
    return codebook_for_tensors(stored).reconstruct(tensors, device=device, dtype=dtype)


def pack_signs(signs: torch.Tensor, quant_args: dict) -> torch.Tensor:
    signs = signs.half().flatten().contiguous()
    assert signs.shape[0] % 16 == 0
    packed = torch.zeros(signs.shape[0] // 16, dtype = torch.int16, device = signs.device)
    ext.pack_signs(packed, signs)
    return packed


def _sample_gss_tiles(weight_r: torch.Tensor, width: int = 3) -> torch.Tensor:
    """Gather the wrapped-diagonal 16x16 tile sample used by the global scale search.

    This mirrors the original per-tile ``clone().view(256)[perm]`` loop exactly
    (bit-identical ordering and values) but builds the tile set with a handful of
    vectorized gathers instead of a Python double loop launching one small kernel
    per tile. On large projection shapes this removes hundreds of tiny launches
    per layer, which dominates the global-scale search on otherwise fast devices.
    """
    rows = weight_r.shape[0]
    cols = weight_r.shape[1]
    tiles_k = rows // 16
    tiles_n = cols // 16
    count = max(tiles_k, tiles_n)

    index = torch.arange(count, device = weight_r.device)
    k_base = (index % tiles_k) * 16
    w_offsets = torch.arange(width, device = weight_r.device).unsqueeze(0) + index.unsqueeze(1)
    n_base = (w_offsets % tiles_n) * 16

    row_offsets = torch.arange(16, device = weight_r.device)
    col_offsets = torch.arange(16, device = weight_r.device)
    flat = (
        (k_base[:, None, None, None] + row_offsets[None, None, :, None]) * cols
        + (n_base[:, :, None, None] + col_offsets[None, None, None, :])
    )
    flat = flat.reshape(count, width, 256)
    flat = flat[..., tensor_core_perm(weight_r.device)]
    return weight_r.reshape(-1)[flat].reshape(count * width, 256)


# Centers in regularize()'s normalized weight space, with equally spaced probes.
_SCALE_PRIORS = {"mcg": (0.95, 0.15), "mul1": (1.0, 0.15)}
_LDLQ_DRIFT = {2: 1.018, 3: 1.004}


def _stratified_tiles(weight, seed):
    """Sample ordinary tiles by RMS rank, including every extreme tile at unit weight.

    One independent uniform draw per rank interval represents its entire
    population. Retain the maximum and all tiles above twice global RMS.
    """
    k, n = weight.shape
    layout = weight.view(k // 16, 16, n // 16, 16).transpose(1, 2)
    energy = layout.square().mean((-1, -2)).flatten()
    order = torch.argsort(energy, stable=True)
    ordinary = min(len(order) - 1, int((energy <= 4 * energy.mean()).sum().item()))
    strata = min(ordinary, max(k, n) // 16)
    extremes = order[ordinary:]
    counts = torch.ones_like(extremes)
    selected = extremes
    if strata:
        bounds = torch.arange(strata + 1, device=weight.device) * ordinary // strata
        sizes = bounds[1:] - bounds[:-1]
        generator = torch.Generator(device=weight.device).manual_seed(seed)
        draws = torch.rand(strata, device=weight.device, generator=generator, dtype=torch.float64)
        ranks = bounds[:-1] + (draws * sizes).long()
        selected = torch.cat((order[ranks], extremes))
        counts = torch.cat((sizes, counts))
    tiles = layout[selected // (n // 16), selected % (n // 16)].reshape(-1, 256)
    # The same tile layout as tile_core_permute, with no cross-stream index cache.
    tiles = tiles.view(-1, 2, 4, 2, 2, 8).permute(0, 5, 2, 4, 1, 3).reshape(-1, 256)
    return tiles, counts


def _scale_fit(errors, center, step):
    """Use the convex stationary point inside the bracket, else the best probe."""
    left, middle, right = errors
    if not all(math.isfinite(value) for value in errors):
        raise RuntimeError("EXL3 fast scale search encountered non-finite tile errors")
    curvature = left + right - 2 * middle
    if curvature > 0:
        offset = (left - right) / (2 * curvature)
        if abs(offset) <= 1:
            return center + step * offset
    if middle <= min(left, right):
        return center
    return center - step if left <= right else center + step


def g_scale_search_batch(weights, arguments):
    """One encode for three probes across same-codebook, same-K projections."""
    if not weights or len(weights) != len(arguments):
        raise ValueError("EXL3 scale search requires equal, non-empty weights and arguments")
    args = arguments[0]
    codebook = codebook_for_quant_args(args)
    if codebook.name not in _SCALE_PRIORS:
        raise ValueError("EXL3 fast scale search requires mcg or mul1")
    for weight, entry in zip(weights, arguments):
        bits = entry.get("K")
        if (not isinstance(bits, int) or not codebook.supports(bits) or bits != args.get("K")
                or codebook_for_quant_args(entry).name != codebook.name or weight.device != weights[0].device):
            raise ValueError("EXL3 scale search requires a uniform supported K, codebook and device")
    center, step = _SCALE_PRIORS[codebook.name]
    samples, counts = zip(*[_stratified_tiles(w, a.get("seed", 787)) for w, a in zip(weights, arguments)])
    tiles = torch.cat(samples)
    probes = tiles.new_tensor([center - step, center, center + step])[:, None, None]
    inputs = (tiles * probes).view(-1, 256)
    workspace = TileWorkspace(torch.empty_like(inputs), torch.empty_like(inputs, dtype=torch.short))
    quant, _ = codebook.encode_tiles(inputs, args["K"], workspace)
    errors = (quant.view(3, -1, 256) / probes - tiles).square().mean(-1)
    errors = errors.double() * torch.cat(counts)
    chunks = errors.split([len(c) for c in counts], dim=1)
    mse = torch.stack([e.sum(1) / (w.numel() // 256) for e, w in zip(chunks, weights)])
    return [(_scale_fit(row, center, step), min(row)) for row in mse.tolist()]


def _search_scales(weights, arguments, pb=None):
    args = arguments[0]
    mode = args.get("g_scale_mode", "gss")
    if mode not in ("gss", "fast_batch"):
        raise ValueError("EXL3 g_scale_mode must be gss or fast_batch")
    result = None
    if any((mode == "fast_batch" or a.get("ldlq_drift")) and codebook_for_quant_args(a).name not in _SCALE_PRIORS
           for a in arguments):
        raise ValueError("EXL3 fast_batch and ldlq_drift require mcg or mul1")
    if mode == "fast_batch" and len(args["devices"]) == 1:
        try:
            result = g_scale_search_batch(weights, arguments)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
    if result is None:
        result = [(scale, mse.item()) for scale, mse in
                  (g_scale_gss(w, False, a, pb=pb) for w, a in zip(weights, arguments))]
    return [(scale * (_LDLQ_DRIFT.get(a["K"], 1.0) if a.get("ldlq_drift") else 1.0), mse)
            for (scale, mse), a in zip(result, arguments)]


def g_scale_gss(
    weight_r: torch.Tensor,
    verbose: bool,
    quant_args: dict,
    width: int = 3,
    pb: ProgressBar = None
):
    # Select a sample of tiles along a wrapped diagonal (sampling from every row and column of tiles, hopefully
    # representative) and search for the global scale within given range that minimizes the direct quantization
    # error
    tiles = _sample_gss_tiles(weight_r, width)

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream and tiles.is_cuda and tiles.device == torch.device(devices[0]):
        tiles.record_stream(main_stream)
    # TODO: Figure out why Torch always initializes cuda:0 when exiting this CM, even when it's not used
    with torch.cuda.stream(main_stream):
        single_gpu = (len(devices) == 1)
        if single_gpu:
            K = quant_args["K"]
            codebook = codebook_for_quant_args(quant_args)
            scaled_tiles = torch.empty_like(tiles)
            quant_w_buf = torch.empty_like(tiles)
            quant_i_buf = torch.empty_like(tiles, dtype = torch.short)

        def test_scale(scale: float):
            if single_gpu:
                torch.mul(tiles, scale, out = scaled_tiles)
                codebook.encode_tiles(scaled_tiles, K, TileWorkspace(quant_w_buf, quant_i_buf))
                mse = ((quant_w_buf / scale - tiles) ** 2).mean()
                if not torch.isfinite(mse):
                    raise RuntimeError("EXL3 g_scale_gss encountered non-finite (NaN/Inf) weights.")
                return mse
            quant_w, quant_i = quantize_tiles_multigpu(tiles * scale, quant_args)
            mse = ((quant_w / scale - tiles) ** 2).mean()
            return mse

        # Assume quantization error is a unimodal function of scale, golden section search to find minimum
        phi = (1 + math.sqrt(5)) / 2
        resphi = 2 - phi

        a, b = 0.1, 1.9
        tol = 0.01
        delta1 = abs(b - a)

        x1 = a + resphi * (b - a)
        x2 = b - resphi * (b - a)
        f1 = test_scale(x1)
        f2 = test_scale(x2)
        while abs(b - a) > tol:
            # if verbose:
                # print(f"     - gss: a = {a:.6f}, b = {b:.6f}")
            if f1 < f2:
                b = x2
                x2 = x1
                f2 = f1
                x1 = a + resphi * (b - a)
                f1 = test_scale(x1)
            else:
                a = x1
                x1 = x2
                f1 = f2
                x2 = b - resphi * (b - a)
                f2 = test_scale(x2)
            delta2 = abs(b - a)
            if pb:
                pb.update(100 - 100 * int(delta2 / delta1))

        best_scale = (a + b) / 2
        if verbose:
            print(f"     - gss: min = {best_scale:.6f}, mse: {(f1 + f2) / 2:.6f}")

    outer_stream.wait_stream(main_stream)
    return best_scale, (f1 + f2) / 2


def block_rms(x: torch.Tensor, dim: int, keepdim: bool = False, blocksize: int = 32):
    # Compute blockwise x.square().mean(dim, keepdim).sqrt()
    n = x.size(dim)
    sq = None
    for block in torch.split(x, blocksize, dim = dim):
        block_sq = block.square().sum(dim = dim, keepdim = keepdim)
        if sq is None:
            sq = block_sq
        else:
            sq += block_sq
    mean_sq = sq / n
    return mean_sq.sqrt()


def block_rms_n(x: torch.Tensor, dim: int = 0, blocksize: int = 32):
    # Compute blockwise x.square().mean().sqrt()
    n = 0
    sq = None
    for block in torch.split(x, blocksize, dim = dim):
        block_sq = block.square().sum()
        n += block.numel()
        if sq is None:
            sq = block_sq
        else:
            sq += block_sq
    mean_sq = sq / n
    return mean_sq.sqrt()


def block_nmse(x: torch.Tensor, y: torch.Tensor, dim: int = 0, blocksize: int = 32):
    # Compute blockwise (x - y).square().mean().item() / y.square().mean().item()
    sq = None
    diff_sq = None
    for block_x, block_y in zip(torch.split(x, blocksize, dim = dim), torch.split(y, blocksize, dim = dim)):
        block_sq = block_y.square().sum()
        block_diff_sq = (block_x - block_y).square().sum()
        if sq is None:
            sq = block_sq
            diff_sq = block_diff_sq
        else:
            sq += block_sq
            diff_sq += block_diff_sq
    return diff_sq.item() / (sq.item() + 1e-20)


def exl3_uses_cpu_offload(input_rows: int, output_columns: int) -> bool:
    """Whether the regularized EXL3 matrix uses host work buffers."""
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in (input_rows, output_columns)):
        raise TypeError("EXL3 projection dimensions must be integers")
    if input_rows < 0 or output_columns < 0:
        raise ValueError("negative EXL3 projection dimension")
    return input_rows * output_columns > 500_000_000


def exl3_cpu_offload_scratch_bytes(
    input_rows: int, output_columns: int, *, single_use: bool = False,
    verbose: bool = False, cpu_hessian: bool = False, return_weight_q: bool = False,
) -> int:
    """Peak named host tensors for one offloaded FP32 quantization.

    Pass the stored (padded) projection shape. Caller-owned source weights,
    input Hessians and retained outputs are additional to this reservation.
    """
    offload = exl3_uses_cpu_offload(input_rows, output_columns)
    if not offload and not cpu_hessian:
        return 0

    cells = input_rows * output_columns
    host_cells = cells if offload else 0
    weight_r = weight_q = residual = diagnostic_scratch = 4 * host_cells
    encoded_indices = 2 * host_cells
    # The tile reduction creates this vector before releasing the squared
    # residual. Quantile sorting only uses tile-sized buffers after its release.
    tile_sse = 4 * (input_rows // 16) * (output_columns // 16) if offload else 0
    transformed_hessian = 4 * input_rows * input_rows
    hessian_caches = 0 if single_use else 2 * transformed_hessian  # H_mean and L
    verbose_weight_copy = 4 * cells if verbose else 0
    # E = weight_r - weight_q first needs both matrices. The packed-only
    # path drops weight_q before starting diagnostics.
    retained_q = weight_q if return_weight_q or verbose else 0
    residual_creation = weight_r + weight_q + residual + encoded_indices
    diagnostics = weight_r + retained_q + residual + diagnostic_scratch + encoded_indices + tile_sse
    reconstruction = max(residual_creation, diagnostics) + transformed_hessian + hessian_caches
    # CPU Cholesky fallback holds H_cpu, L_cpu and two block diagonals.
    retained_mean = 0 if single_use else transformed_hessian
    factorization = retained_mean + 2 * transformed_hessian + 2 * 16 * input_rows * 4
    if cpu_hessian:
        # restore_hessian_symmetry_ on the FP64 transformed matrix can also hold
        # its symmetric result, the difference, and its absolute value.
        cpu_congruence = retained_mean + transformed_hessian + 4 * 8 * input_rows**2
        factorization = max(factorization, cpu_congruence)
    return verbose_weight_copy + max(reconstruction, factorization)


def _all_finite(tensor: torch.Tensor, max_elements: int = 1 << 20) -> bool:
    # The CPU isfinite kernel can materialize both FP32 and boolean temporaries.
    # Partition only the boolean predicate. Each floating-point reduction uses
    # its original full tensor and layout.
    if tensor.device.type != "cpu" or tensor.numel() <= max_elements:
        return bool(torch.isfinite(tensor).all().item())
    rows, columns = tensor.shape
    rows_per_block = max(1, max_elements // columns)
    return all(
        torch.isfinite(tensor[i:i + rows_per_block, j:j + max_elements]).all().item()
        for i in range(0, rows, rows_per_block)
        for j in range(0, columns, max_elements)
    )


_QUANTILE_LEVELS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_quantile_levels(device: torch.device) -> torch.Tensor:
    t = _QUANTILE_LEVELS_CACHE.get(device)
    if t is None:
        with _workspace_registry_lock:
            t = _QUANTILE_LEVELS_CACHE.get(device)
            if t is None:
                t = torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float32, device=device)
                _QUANTILE_LEVELS_CACHE[device] = t
    return t


def reconstruction_error_metrics(
    error: torch.Tensor,
    reference: torch.Tensor,
    *,
    tile_rows: int = 16,
    tile_cols: int = 16,
    worst_tiles: int = 16,
):
    """Return bounded, JSON-compatible reconstruction diagnostics.

    EXL3 optimizes the regularized/Hadamard search-space matrix, so these
    values deliberately describe that domain.  Keeping the domain explicit is
    important: downstream source-space and activation-output errors are
    separate measurements and must not be compared as if they were the same
    loss.
    """

    if error.shape != reference.shape:
        raise ValueError("EXL3 error and reference tensors must have identical shapes")
    if error.ndim != 2:
        raise ValueError("EXL3 reconstruction diagnostics require rank-2 tensors")

    rows, columns = error.shape
    if rows % tile_rows or columns % tile_cols:
        raise ValueError(
            "EXL3 reconstruction diagnostics require dimensions divisible by "
            f"{tile_rows}x{tile_cols}, got {rows}x{columns}"
        )

    reference_sum_sq_t = reference.square().sum()
    error_sq = error.square()
    element_count = error.numel()
    error_sum_sq_t = error_sq.sum()

    tile_sse = (
        error_sq.reshape(rows // tile_rows, tile_rows, columns // tile_cols, tile_cols)
        .sum(dim=(1, 3))
        .flatten()
    )
    del error_sq
    absolute_error = error.abs()
    mean_abs_error_t = absolute_error.mean()
    max_abs_error_t = absolute_error.max()
    del absolute_error

    quantile_levels = _get_quantile_levels(tile_sse.device)
    quantiles_t = torch.quantile(tile_sse.float(), quantile_levels)
    tile_sse_sum_t = tile_sse.sum()
    tile_sse_max_t = tile_sse.max()
    worst_count = min(max(int(worst_tiles), 0), tile_sse.numel())
    if worst_count:
        worst_values_t, worst_indices_t = torch.topk(tile_sse, worst_count)
    else:
        worst_values_t = worst_indices_t = None

    if error.is_cuda:
        # Coalesce all scalar reductions, finiteness checks, and worst-tile topk into one host transfer.
        ref_fin_t = torch.isfinite(reference).all().to(torch.float64)
        err_fin_t = torch.isfinite(error).all().to(torch.float64)
        parts = [
            torch.stack([
                reference_sum_sq_t.to(torch.float64),
                error_sum_sq_t.to(torch.float64),
                mean_abs_error_t.to(torch.float64),
                max_abs_error_t.to(torch.float64),
                tile_sse_sum_t.to(torch.float64),
                tile_sse_max_t.to(torch.float64),
                ref_fin_t,
                err_fin_t,
            ]),
            quantiles_t.to(torch.float64),
        ]
        if worst_count:
            parts.append(worst_values_t.to(torch.float64))
            parts.append(worst_indices_t.to(torch.float64))
        packed_stats = torch.cat(parts).tolist()
        (
            reference_sum_sq,
            error_sum_sq,
            mean_abs_error,
            max_abs_error,
            tile_sse_sum,
            tile_sse_max,
            ref_fin_val,
            err_fin_val,
        ) = packed_stats[:8]
        quantiles = packed_stats[8:12]
        reference_finite = bool(ref_fin_val)
        error_finite = bool(err_fin_val)
        if worst_count:
            worst_values = packed_stats[12:12 + worst_count]
            worst_indices = [int(v) for v in packed_stats[12 + worst_count:12 + 2 * worst_count]]
        else:
            worst_values = []
            worst_indices = []
    else:
        reference_sum_sq = reference_sum_sq_t.item()
        error_sum_sq = error_sum_sq_t.item()
        mean_abs_error = mean_abs_error_t.item()
        max_abs_error = max_abs_error_t.item()
        tile_sse_sum = tile_sse_sum_t.item()
        tile_sse_max = tile_sse_max_t.item()
        quantiles = quantiles_t.tolist()
        reference_finite = _all_finite(reference)
        error_finite = _all_finite(error)
        if worst_count:
            worst_values = worst_values_t.tolist()
            worst_indices = worst_indices_t.tolist()
        else:
            worst_values = []
            worst_indices = []

    mse = error_sum_sq / max(element_count, 1)
    nmse = error_sum_sq / max(reference_sum_sq, 1e-20)
    tile_columns = columns // tile_cols

    return {
        "domain": "regularized_exl3_search_space",
        "shape": [rows, columns],
        "element_count": element_count,
        "error_sum_sq": error_sum_sq,
        "reference_sum_sq": reference_sum_sq,
        "mse": mse,
        "nmse": nmse,
        "relative_frobenius": math.sqrt(max(nmse, 0.0)),
        "mean_abs_error": mean_abs_error,
        "max_abs_error": max_abs_error,
        "reference_finite": reference_finite,
        "error_finite": error_finite,
        "tile_shape": [tile_rows, tile_cols],
        "tile_count": tile_sse.numel(),
        "tile_sse_sum": tile_sse_sum,
        "tile_sse_max": tile_sse_max,
        "tile_sse_percentiles": {
            "p50": quantiles[0],
            "p90": quantiles[1],
            "p99": quantiles[2],
            "p99_9": quantiles[3],
        },
        "worst_tiles": [
            {
                "row": index // tile_columns,
                "column": index % tile_columns,
                "sse": value,
            }
            for index, value in zip(worst_indices, worst_values)
        ],
    }


def block_trace(A: torch.Tensor, B: torch.Tensor, block_size: int = 1024):
    """Compute trace(A.T @ B @ A), keeping the scalar reduction on device."""
    try:
        return (B @ A).mul_(A).sum(dtype=torch.float64)
    except torch.OutOfMemoryError:
        pass  # Stream columns of B when the full product does not fit.
    total = None
    for j_start in range(0, B.shape[1], block_size):
        j_end = min(j_start + block_size, B.shape[1])
        B_block = B[:, j_start:j_end]
        A_j_block = A[j_start:j_end, :]
        partial = torch.einsum("ik,ij,jk->", A, B_block, A_j_block).double()
        total = partial if total is None else total + partial
    if total is None:
        return torch.zeros((), dtype=torch.float64, device=A.device)
    return total


def _chunked_frobenius_sq(tensor: torch.Tensor, block_rows: int = 1024) -> torch.Tensor:
    """Accumulate sum(tensor**2) in FP64 across bounded row blocks.

    Bounds peak temporary storage to ``min(block_rows, k) * n`` elements while
    keeping accumulation on-device with a single scalar readback by the caller.
    """
    total = None
    rows = tensor.shape[0]
    for start in range(0, rows, block_rows):
        chunk = tensor[start : min(start + block_rows, rows)]
        partial = chunk.square().sum(dtype=torch.float64)
        total = partial if total is None else total + partial
    if total is None:
        return torch.zeros((), dtype=torch.float64, device=tensor.device)
    return total


def _resolve_hessian_proxy_metrics(
    *,
    num_reg_val: float,
    den_reg_val: float,
    reg_addend: float,
    hessian_uses_su_scale: bool,
    su_rms: float,
    e_sq_val: float | None = None,
    w_sq_val: float | None = None,
) -> tuple[str, str, float | None, float | None, float | None, float]:
    """Resolve pre-FP16-cast weight-space proxy metrics fail-closed.

    Returns ``(hessian_status, hessian_domain, hessian_num, hessian_den,
    hessian_ratio, proxy_err)``. When undamped subtraction suffers cancellation
    (``den_unreg <= EXL3_UNDAMPED_CANCEL_REL_TOL * den_reg``) or produces a
    negative numerator (``num_unreg < 0``), this never silently substitutes the
    regularized trace under ``status="ok"`` and ``domain="dequantized_weight_space"``;
    instead it reports a distinct non-``"ok"`` status (``"regularized_fallback"``
    or ``"unreliable_trace"``) and regularized domain so calibrated verifiers
    fail closed.
    """
    su_rms_sq = (su_rms * su_rms) if hessian_uses_su_scale else 1.0
    reg_valid = (
        math.isfinite(num_reg_val)
        and math.isfinite(den_reg_val)
        and math.isfinite(su_rms_sq)
        and num_reg_val >= 0.0
        and den_reg_val > 0.0
    )
    if reg_addend > 0.0 and hessian_uses_su_scale:
        if (
            e_sq_val is not None
            and w_sq_val is not None
            and math.isfinite(e_sq_val)
            and math.isfinite(w_sq_val)
            and math.isfinite(reg_addend)
        ):
            num_unreg_val = num_reg_val - reg_addend * e_sq_val
            den_unreg_val = den_reg_val - reg_addend * w_sq_val
        else:
            num_unreg_val = float("nan")
            den_unreg_val = float("nan")

        undamped_den_ok = (
            math.isfinite(den_reg_val)
            and math.isfinite(den_unreg_val)
            and den_reg_val > 0.0
            and den_unreg_val > EXL3_UNDAMPED_CANCEL_REL_TOL * den_reg_val
        )
        undamped_num_ok = (
            math.isfinite(num_reg_val)
            and math.isfinite(num_unreg_val)
            and num_unreg_val >= 0.0
        )
        if undamped_den_ok and undamped_num_ok and math.isfinite(su_rms_sq):
            hessian_num = num_unreg_val * su_rms_sq
            hessian_den = den_unreg_val * su_rms_sq
            hessian_ratio = num_unreg_val / den_unreg_val
            return (
                "ok",
                "dequantized_weight_space",
                hessian_num,
                hessian_den,
                hessian_ratio,
                hessian_ratio,
            )
        if reg_valid:
            hessian_num = num_reg_val * su_rms_sq
            hessian_den = den_reg_val * su_rms_sq
            hessian_ratio = num_reg_val / den_reg_val
            return (
                "regularized_fallback",
                "regularized_dequantized_weight_space",
                hessian_num,
                hessian_den,
                hessian_ratio,
                hessian_ratio,
            )
        return (
            "unreliable_trace",
            "regularized_dequantized_weight_space",
            None,
            None,
            None,
            -1.0,
        )

    hessian_domain = (
        "dequantized_weight_space"
        if hessian_uses_su_scale
        else "regularized_exl3_search_space"
    )
    if reg_valid:
        hessian_num = num_reg_val * su_rms_sq
        hessian_den = den_reg_val * su_rms_sq
        hessian_ratio = num_reg_val / den_reg_val
        return (
            "ok",
            hessian_domain,
            hessian_num,
            hessian_den,
            hessian_ratio,
            hessian_ratio,
        )
    return (
        "unreliable_trace",
        hessian_domain,
        None,
        None,
        None,
        -1.0,
    )


def regularize(
    weight: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    quant_args: dict,
    verbose: bool,
    H_diag: torch.Tensor | None,
    pb: ProgressBar | None,
    skip_g_scale: bool = False,
    q_fallback: bool = False,
    fixed_out_scales: bool | None = None
):
    """``fixed_out_scales`` is a codebook's fixed policy (``ScalePlan.out_scales``):
    when it is not ``None`` it decides, over the caller's request, the skew
    heuristic, the fallback default and the all-zero-matrix rule."""
    force_out_scales = quant_args["apply_out_scales"]

    # Decide whether output-channel scaling is beneficial from the true input
    # activation energy distribution H_diag (variance / squared activations), not
    # sqrt(H_diag). Taking sqrt compresses a massive single-channel variance spike
    # by 1/sqrt(k) and erroneously enables out_scales on highly skewed inputs.
    if not q_fallback and H_diag is not None:
        diag = H_diag.to(dtype=torch.float64).clamp_min(0.0)
        diag, _ = torch.sort(diag, descending = True)
        cutoff = max(1, diag.shape[0] // 50)
        total_energy = diag.sum()
        if total_energy.item() > 0.0:
            skew_factor = diag[:cutoff].sum() / total_energy
        else:
            skew_factor = torch.zeros((), dtype=torch.float64, device=diag.device)
        if verbose:
            print(f"     - input state skew (energy top-2%): {skew_factor.item():.6f}")

        if force_out_scales is None:
            apply_out_scales = skew_factor.item() < EXL3_OUT_SCALE_SKEW_CUTOFF
        else:
            apply_out_scales = bool(force_out_scales)

    else:
        apply_out_scales = True if force_out_scales is None else bool(force_out_scales)

    if q_fallback:
        apply_out_scales = bool(force_out_scales) if force_out_scales is not None else False

    # Apply output scales. Normalize by the mean of live output columns so dead
    # ReLU^2 or zero-padded columns neither drag down the mean (inflating live sv)
    # nor get amplified by 1e3..1e5x before Hadamard-R smears them into live columns.
    out_channel_scales = block_rms(weight, dim = 0, keepdim = True)
    zero_out_scales = out_channel_scales <= 1e-30
    max_out_scale = out_channel_scales.max().item()
    if max_out_scale > 1e-30:
        quant_args["zeros"] = False
        out_fp64 = out_channel_scales.to(dtype=torch.float64)
        ref_scale = (out_fp64.square().sum() / out_fp64.sum().clamp_min(1e-30)).item()
        live_mask = out_channel_scales >= (EXL3_OUT_SCALE_LIVE_RATIO * ref_scale)
        live_mean = out_channel_scales[live_mask].mean().item()
        out_channel_scales /= live_mean
    else:
        quant_args["zeros"] = True
        if force_out_scales is not None:
            apply_out_scales = True

    if fixed_out_scales is not None:
        apply_out_scales = fixed_out_scales

    if apply_out_scales:
        out_channel_scales = out_channel_scales.clamp(min=EXL3_OUT_SCALE_MIN)
        out_channel_scales[zero_out_scales] = EXL3_OUT_SCALE_MIN
        sv = (sv * out_channel_scales + 1e-10).float()
        if verbose:
            out_channel_std = out_channel_scales.std().item()
            out_channel_mean = out_channel_scales.mean().item()
            print(f"     - out ch scales std/mean: {out_channel_std:.6f}   {out_channel_mean:.6f}")

    # Output sign flips (and scales)
    weight /= sv

    # Force zero output channels to zero
    sv[zero_out_scales] = 0.0

    # Output hadamard transform
    blockwise_preapply_had_r_(weight, had_n)

    # Input sign flips and scales
    in_channel_scales = block_rms(weight, dim = 1, keepdim = True)
    in_channel_scales[in_channel_scales.abs() < 1e-30] = 0.1
    su = (su * in_channel_scales / (-codebook_scale) + 1e-10).float()  # mustn't be inplace
    weight /= su
    blockwise_preapply_had_l_(weight, had_k)

    # Search now unless a joint search has been deferred until all projections are rotated.
    if not skip_g_scale:
        (g_scale, mse_scale), = _search_scales([weight], [quant_args], pb)
        weight *= g_scale
        su /= g_scale
    else:
        g_scale = 1.0
        mse_scale = None

    # ext.test_distribution(weight_os, dist_r, dist_ref, -3.8, 3.8)
    # js_os = jsd(dist_r, dist_ref)

    if verbose:
        print(f"     - su/sv std: {su.std().item():.6f}   {sv.std().item():.6f}")
        print(f"     - global scale: {g_scale:.6f}")
        if mse_scale is not None:
            print(f"     - sample mse: {mse_scale:.6f}")
        print(f"     - apply_out_scales: {str(apply_out_scales)}")

    return (
        apply_out_scales,
        weight,
        g_scale,
        mse_scale,
        su,
        sv,
    )


def quantize_exl3(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    return_weight_q: bool,
    progress_str: str | None = None,
    verbose: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str = None
):
    """Quantize one weight matrix against a captured Hessian.

    The whole body runs on this worker thread's quantization stream instead of
    the ambient (device-shared) stream. ``ldlq``, ``fallback_quant`` and
    ``g_scale_gss`` each bracket their work with
    ``stream.wait_stream(current)`` / ``current.wait_stream(stream)`` pairs, and
    when ``current`` is the shared default stream those brackets chain every
    worker's tile launches behind every other worker's through the wait events
    they leave on it. That serialized the tile chains (one launch in flight at a
    time, measured 1.19x overlap across four workers) even though the kernel is
    latency-bound and a single 56-block launch fills under a quarter of the
    device. Hoisting the bracket to this boundary keeps the same ordering
    guarantees against the caller, while the nested pairs become waits on their
    own stream, i.e. no-ops.

    :param weight:
        Input tensor, row major shape (in_features, out_features)

    :param H_data:
        Dictionary of hessian tensor and related data, as collected by Linear wrapper class. May be reused between
        linear layers with the same input (e.g. Q, K and V projections)

    :param quant_args:
        dict:
         - K: bitrate
         - codebook: registered codebook name (see ``exl3_lib/codebooks``)
         - seed: integer seed for random sign flips etc.
         - sigma_reg: regularization factor

    :param return_weight_q:
        Return quantized weight

    :param progress_str:
        Show progress bar during quantization

    :param verbose:
        Dump extra stats

    :param swap_to_device:
        If input tensor is on CPU, move to this device before quantization

    :param save_reg:
        Save regularized tensor as image to the provided path

    :return:
        tuple:
          - quantized weight
          - proxy error: trace(err @ H @ err.T) / (W @ H @ W.T)
          - quantized and packed tensors
    """

    codebook = codebook_for_quant_args(quant_args)
    if not codebook.supports(quant_args["K"]):
        raise ValueError(f"EXL3 codebook `{codebook.name}` does not support K={quant_args['K']!r}")

    hessian = H_data.get("H")
    hessian_device = H_data.get("H_swap_device")
    if hessian_device is None:
        hessian_device = getattr(hessian, "device", None)
    host_bytes = exl3_cpu_offload_scratch_bytes(
        *weight.shape, single_use=bool(H_data.get("single_use")), verbose=verbose,
        return_weight_q=return_weight_q,
        cpu_hessian=hessian_device is not None and torch.device(hessian_device).type == "cpu",
    )
    with exl3_host_reservation(host_bytes):
        device = torch.device(quant_args["devices"][0])
        with quant_stream_scope(device) as quant_stream:
            outer_stream = torch.cuda.current_stream(device)
            quant_stream.wait_stream(outer_stream)
            if quant_stream != outer_stream:
                if weight.is_cuda and weight.device == device:
                    weight.record_stream(quant_stream)
                h_tensor = H_data.get("H")
                if isinstance(h_tensor, torch.Tensor) and h_tensor.is_cuda and h_tensor.device == device:
                    h_tensor.record_stream(quant_stream)
            with torch.cuda.stream(quant_stream):
                try:
                    return codebook.quantize(
                        weight,
                        H_data,
                        quant_args,
                        return_weight_q,
                        progress_str=progress_str,
                        verbose=verbose,
                        swap_to_device=swap_to_device,
                        save_reg=save_reg,
                    )
                finally:
                    outer_stream.wait_stream(quant_stream)


def quantize_exl3_many(entries: list, return_weight_q: bool = False, verbose: bool = False, *,
                       swap_to_device: torch.device | None = None, save_reg: str | None = None,
                       max_batch: int | None = None) -> list:
    """``quantize_exl3`` of several matrices that share one device and codebook, in one call.

    entries: ``[(weight, H_data, quant_args)]`` as ``quantize_exl3`` takes them; a batched codebook clears the
    list's items as it takes them. A codebook that defines
    ``quantize_many`` (FITQ: one fused encoder launch per LDLQ block for all matrices; MCG / MUL1 / 3INST:
    :func:`quantize_trellis_many`, one :func:`quantize_rows_batch` per LDLQ block) gets the whole list on
    this thread's quantization stream; any other codebook quantizes each entry in order. Either way the packed
    tensors and every ``quant_args`` are bit-identical to calling ``quantize_exl3`` on each entry in order.
    ``swap_to_device`` and ``save_reg`` are ``quantize_exl3``'s; when either is given, no entry is batched:
    each goes through ``quantize_exl3`` with them, in order.
    Returns ``[(weight_q or None, proxy_err, packed tensors)]`` in entry order.
    """
    if not isinstance(entries, list):
        entries = list(entries)
    if not entries:
        return []
    codebooks = {codebook_for_quant_args(args).name for _, _, args in entries}
    devices = {str(torch.device(args["devices"][0])) for _, _, args in entries}
    codebook = codebook_for_quant_args(entries[0][2])
    if (len(codebooks) != 1 or len(devices) != 1 or not hasattr(codebook, "quantize_many")
            or swap_to_device is not None or save_reg):
        out = []
        for index in range(len(entries)):
            weight, H_data, args = entries[index]
            entries[index] = None
            out.append(quantize_exl3(weight, H_data, args, return_weight_q, verbose=verbose,
                                     swap_to_device=swap_to_device, save_reg=save_reg))
            del weight, H_data, args
        return out
    unsupported = [args["K"] for _, _, args in entries if not codebook.supports(args["K"])]
    if unsupported:
        raise ValueError(f"EXL3 codebook `{codebook.name}` does not support K={unsupported[0]!r}")

    def host_scratch(weight, H_data):
        hessian_device = H_data.get("H_swap_device")
        if hessian_device is None:
            hessian_device = getattr(H_data.get("H"), "device", None)
        return exl3_cpu_offload_scratch_bytes(
            *weight.shape, single_use=bool(H_data.get("single_use")), verbose=verbose,
            return_weight_q=return_weight_q,
            cpu_hessian=hessian_device is not None and torch.device(hessian_device).type == "cpu",
        )

    def record(weight, H_data, device, stream):
        if weight.is_cuda and weight.device == device:
            weight.record_stream(stream)
        h_tensor = H_data.get("H")
        if isinstance(h_tensor, torch.Tensor) and h_tensor.is_cuda and h_tensor.device == device:
            h_tensor.record_stream(stream)

    # No loop variable may hold a matrix while the batch runs: the quantizer releases each one in turn.
    host_bytes = sum(host_scratch(entry[0], entry[1]) for entry in entries)
    with exl3_host_reservation(host_bytes):
        device = torch.device(entries[0][2]["devices"][0])
        with quant_stream_scope(device) as quant_stream:
            outer_stream = torch.cuda.current_stream(device)
            quant_stream.wait_stream(outer_stream)
            if quant_stream != outer_stream:
                for index in range(len(entries)):
                    record(entries[index][0], entries[index][1], device, quant_stream)
            with torch.cuda.stream(quant_stream):
                try:
                    if max_batch is not None and codebook.name == "fitq":
                        return codebook.quantize_many(entries, return_weight_q, verbose=verbose, max_batch=max_batch)
                    return codebook.quantize_many(entries, return_weight_q, verbose=verbose)
                finally:
                    outer_stream.wait_stream(quant_stream)


TRELLIS_MANY_MAX_BATCH = 64             # matrices per lockstep LDLQ batch


def trellis_batch_entry_bytes(k: int, n: int) -> int:
    """Device bytes one prepared matrix holds through a lockstep LDLQ: the regularized weight, its
    reconstruction and product cache ([k, n] FP32 each), its indices ([k, n] int16), its 16-row step
    staging ([16, n] FP32) and its block-LDL factor ([k, k] FP32)."""
    return 3 * 4 * k * n + 2 * k * n + 4 * 16 * n + 4 * k * k


def _trellis_batch_key(weight: torch.Tensor, quant_args: dict):
    """The lockstep batch a matrix can join, from its arguments alone (before any mutation); None = alone.

    Lockstep needs one device per matrix, the device-resident work buffers (no CPU offload), the
    projection-local seeded generator (an unseeded matrix draws from the process generator, whose
    order the batch would change) and one shape and 16-row step plan (``k``, ``n`` and ``buf_size_k``):
    a batched tile step takes ``[M, 16, n]`` rows."""
    devices = quant_args.get("devices") or ()
    if len(devices) != 1 or "seed" not in quant_args or weight.ndim != 2:
        return None
    device = torch.device(devices[0])
    k, n = weight.shape
    buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
    if (device.type != "cuda" or k % 16 or n % 128 or buf_size_k % 16 or n % buf_size_k or k % buf_size_k
            or exl3_uses_cpu_offload(k, n)):
        return None
    return (canonical_trellis_bits(quant_args["K"]), k, n, buf_size_k, str(device),
            quant_args["codebook"], quant_args.get("g_scale_mode", "gss"))


@torch.no_grad()
def quantize_trellis_many(entries: list, return_weight_q: bool = False, verbose: bool = False, *,
                          max_batch: int = TRELLIS_MANY_MAX_BATCH, max_batch_bytes: int | None = None) -> list:
    """The shared EXL3 body (``quantize_exl3``) of several matrices, bit-identical to calling it on each in order.

    entries: ``[(weight, H_data, quant_args)]`` (weights consumed; the list's items are cleared as they are
    taken). Matrices that share a ``K``, shape, ``buf_size_k`` and device and are seeded run their block
    LDLQ in lockstep through :func:`ldlq_many` (one batched tile encode per 16-row step for the whole batch),
    in batches of at most ``max_batch`` matrices and ``max_batch_bytes`` of prepared state
    (:func:`trellis_batch_entry_bytes`; default half the device's free memory). Each is prepared and finished
    exactly as the single-matrix body does it. A batch reads its finite status once, after its last step:
    the matrices are then finished in entry order, and the first one whose reconstruction is not finite
    raises the error :func:`ldlq` raises. Everything else (a Hessian that fell back, CPU offload, several
    devices, unseeded or verbose calls, and any call whose entries share a ``quant_args`` or ``H_data``
    mapping) runs as the single-matrix body runs it, one matrix at a time.
    Returns ``[(weight_q or None, proxy_err, packed tensors)]`` in entry order.
    """
    if not isinstance(entries, list):
        entries = list(entries)
    if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    arguments = [args for _, _, args in entries]
    out = [None] * len(entries)
    shared = (len({id(args) for _, _, args in entries}) != len(entries)
              or len({id(H_data) for _, H_data, _ in entries}) != len(entries))
    groups, alone = {}, []
    for index in range(len(entries)):
        key = None if (shared or verbose) else _trellis_batch_key(entries[index][0], entries[index][2])
        (alone.append(index) if key is None else groups.setdefault(key, []).append(index))
    for index in alone:
        weight, H_data, args = entries[index]
        entries[index] = None
        out[index] = _quantize_exl3_body(weight, H_data, args, return_weight_q, verbose=verbose)
        del weight, H_data, args
    for (_bits, k, n, _buf, device, _codebook, mode), members in groups.items():
        budget = max_batch_bytes
        if budget is None:
            budget = torch.cuda.mem_get_info(torch.device(device))[0] // 2
        size = max(1, min(max_batch, budget // trellis_batch_entry_bytes(k, n)))
        for start in range(0, len(members), size):
            chunk = members[start:start + size]
            states = {}
            if mode == "fast_batch" or any(arguments[i].get("batch_ldl") for i in chunk):
                states = dict(zip(chunk, _prepare_trellis_chunk([entries[i] for i in chunk])))
            for index in chunk:
                if index not in states:
                    states[index] = _exl3_prepare(*entries[index], None)
                entries[index] = None
            # A matrix whose Hessian fell back has no LDL factor: it finishes alone, as the body would.
            lockstep = [index for index in chunk if not states[index]["q_fallback"]]
            ok = {}
            if len(lockstep) > 1:
                Ls = [states[index].pop("L") for index in lockstep]
                quant, encoded, verdict = ldlq_many([states[index]["weight_r"] for index in lockstep], Ls,
                                                    arguments[lockstep[0]])
                del Ls
                # The batch's one host read of its LDLQ status.
                ok = dict(zip(lockstep, verdict.tolist()))
                for m, index in enumerate(lockstep):
                    states[index]["weight_q"], states[index]["encoded_q"] = quant[m], encoded[m]
                del quant, encoded, verdict
            for index in chunk:
                state = states.pop(index)
                if index not in ok:
                    _exl3_encode(state, arguments[index], None)
                elif not ok[index]:
                    raise RuntimeError(EXL3_LDLQ_NONFINITE)
                out[index] = _exl3_finish(state, arguments[index], return_weight_q)
                del state
    return out


def _quantize_exl3_body(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    return_weight_q: bool,
    progress_str: str | None = None,
    verbose: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str | None = None
):
    """Runs the shared EXL3 quantization body; see :func:`quantize_exl3`.

    This is the default :meth:`Codebook.quantize`: the codebook supplies the
    scale plan, the tile encoder and its packed tensors. The body is three
    phases, :func:`_exl3_prepare`, :func:`_exl3_encode` and
    :func:`_exl3_finish`; :func:`quantize_trellis_many` runs the same phases
    with the block LDLQ of several matrices in lockstep.
    """

    progress_text = None if not progress_str else progress_str.replace("<step>", "Preparing")
    with (ProgressBar(progress_text, 100) as pb):
        state = _exl3_prepare(weight, H_data, quant_args, pb, verbose=verbose,
                              swap_to_device=swap_to_device, save_reg=save_reg)
        del weight
        tiles_k = state["tiles_k"]

        progress_text = None if not progress_str else progress_str.replace("<step>", "Quantizing")
        pb.update(0)
        pb.new_task(progress_text, tiles_k)

        _exl3_encode(state, quant_args, pb)
        pb.update(tiles_k)

        return _exl3_finish(state, quant_args, return_weight_q, verbose)


def _exl3_prepare(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    pb: ProgressBar | None,
    *,
    verbose: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str | None = None,
) -> dict:
    """Phase 1 of the shared body: sign streams, regularization and the finalized
    Hessian and block-LDL factor of one matrix. Returns the prepared state."""

    return _prepare_trellis_chunk([(weight, H_data, quant_args)], pb, verbose, swap_to_device, save_reg)[0]


def _prepare_trellis_chunk(entries, pb=None, verbose=False, swap_to_device=None, save_reg=None):
    rotated = [_rotate_trellis(w, data, args, pb, verbose=verbose, swap_to_device=swap_to_device)
               for w, data, args in entries]
    captures = [data for _, data, _ in entries]
    arguments = [args for _, _, args in entries]
    searching = [i for i, r in enumerate(rotated) if r.pop("search")]
    if searching:
        results = _search_scales([rotated[i]["weight_r"] for i in searching], [arguments[i] for i in searching], pb)
        for i, (scale, mse) in zip(searching, results):
            r = rotated[i]
            r["weight_r"].mul_(scale)
            r["su"].div_(scale)
            r.update(g_scale=scale, scale_search_mse=mse)
    norms = [_normalize_su_for_hessian(r["su"], r.pop("su_signs")) for r in rotated]
    _prefactor_private(captures, [norm for norm, _ in norms], arguments)
    return [_finish_trellis_prepare(r, data, args, norm, rms, verbose, save_reg)
            for r, data, args, (norm, rms) in zip(rotated, captures, arguments, norms)]


def _rotate_trellis(weight, H_data, quant_args, pb, *, verbose, swap_to_device):
    codebook = codebook_for_quant_args(quant_args)
    if "rotation" in quant_args:
        raise ValueError(f"EXL3 codebook `{codebook.name}` stores no rotation record: its layout implies the "
                         "128 x 128 rotation, so it takes no rotation argument")

    assert weight.dtype == torch.float
    tiles_k = weight.shape[0] // 16

    devices = quant_args["devices"]
    if weight.device != torch.device(devices[0]):
        weight = weight.to(devices[0])

    device = weight.device if swap_to_device is None else swap_to_device
    k, n = weight.shape

    # Never mutate the process-global CUDA generators from free-threaded
    # projection workers. Concurrent ``torch.manual_seed`` calls reseed all
    # devices while kernels are active on peer workers, making the sign
    # transforms nondeterministic and, under sustained dual-GPU execution,
    # corrupting the scale-search result. A projection-local generator keeps
    # the established seed/sequence while isolating devices and threads.
    generator = None
    if "seed" in quant_args:
        seed = quant_args["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("EXL3 quantizer seed must be an integer")
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    # Phase 1: Normalize raw H and obtain input signs + raw activation-energy
    # diagonal BEFORE regularize(), so regularize() can determine D_u = |su|
    # and D_v = |sv| before we conjugate H_t and factor L.
    q_fallback, su_signs, H_diag_skew, _H_diag_reg = prepare_capture_H(
        H_data,
        quant_args,
        verbose,
        generator=generator,
    )
    if su_signs.is_cuda:
        su_signs = su_signs.to(device)
    if H_diag_skew.is_cuda:
        H_diag_skew = H_diag_skew.to(device)
    sv = (
        (torch.randn(n, device=device, generator=generator).sign() + 1e-5)
        .sign()
        .to(torch.float)
        .unsqueeze(0)
    )

    if swap_to_device is not None:
        weight = weight.to(swap_to_device)
    weight_copy = weight.cpu() if verbose else None
    weight_r = weight
    del weight

    if verbose:
        rms = block_rms_n(weight_r, dim = 0)
        print(f"     - input tensor rms: {rms:.6f}")

    # Phase 2: Regularize weights -> compute channel scales su, sv and search-space W_r
    scale_plan = codebook.scales(weight_r, quant_args["K"])
    defer_search = scale_plan.global_scale_search and quant_args.get("g_scale_mode") == "fast_batch" and not verbose
    apply_out_scales, weight_r, g_scale, scale_search_mse, su, sv = regularize(
        weight_r,
        su_signs,
        sv,
        quant_args,
        verbose,
        H_diag_skew,
        pb,
        skip_g_scale = defer_search or not scale_plan.global_scale_search,
        q_fallback = q_fallback,
        fixed_out_scales = scale_plan.out_scales
    )

    return dict(codebook=codebook, device=device, tiles_k=tiles_k, weight_r=weight_r, weight_copy=weight_copy,
                su=su, sv=sv, su_signs=su_signs, apply_out_scales=apply_out_scales, g_scale=g_scale,
                scale_search_mse=scale_search_mse, search=defer_search,
                fresh=not H_data["finalized"] or "H_mean" in H_data)


def _finish_trellis_prepare(state, H_data, quant_args, su_norm, su_rms, verbose, save_reg):
    device = state["device"]
    weight_r = state["weight_r"]
    had_unfinalized_or_hmean = state.pop("fresh")
    cached_scale_before = H_data.get("su_scale")
    cached_scale_matches = (
        cached_scale_before is not None
        and torch.equal(cached_scale_before, su_norm.detach().cpu())
    )
    q_fallback, H, L, _su_cached, _H_diag = finalize_capture_H(
        H_data,
        quant_args,
        verbose,
        su_scale=su_norm,
    )
    hessian_uses_su_scale = had_unfinalized_or_hmean or cached_scale_matches
    if H.is_cuda:
        H = H.to(device)
    if L is not None and L.is_cuda:
        L = L.to(device)

    # ``finalize_capture_H`` returns the very tensor it cached in ``H_data``, so the
    # working copy below aliases the caller's stored reference. Replacing the cached
    # entry (rather than only rebinding the local) is what lets ``del L`` further
    # down release the device buffer. A single-use dict never reads the cache again,
    # so drop the reference instead of duplicating ``L`` onto the host; reusable
    # dicts keep a host copy so they stay cheap to re-quantize.
    if H_data.get("L") is not None:
        if H_data.get("single_use"):
            H_data["L"] = None
        elif H_data["L"].is_cuda:
            H_data["L"] = H_data["L"].cpu()
    if L is not None:
        L = L.to(device)

    if save_reg:
        save_tensor_image(weight_r, save_reg)

    if verbose:
        rms = weight_r.square().mean().sqrt()
        print(f"     - regularized rms:  {rms:.6f}")

    # Select device for work buffers (CPU is slower for small tensors but saves a lot of VRAM on big ones)
    # TODO: Use pynvml or mem_get_info to predict whether CPU buffer is needed
    if exl3_uses_cpu_offload(*weight_r.shape):
        weight_r = weight_r.cpu()

    state.update(weight_r=weight_r, H=H, L=L, q_fallback=q_fallback, su_rms=su_rms,
                 hessian_uses_su_scale=hessian_uses_su_scale, count=H_data["count"])
    return state


def _exl3_encode(state: dict, quant_args: dict, pb: ProgressBar | None) -> None:
    """Phase 2 of the shared body for one prepared matrix: block LDLQ, or the
    unweighted fallback when the Hessian fell back. Stores ``weight_q`` and
    ``encoded_q`` in the state (the state is their only owner, so the finish
    phase can release the dense reconstruction before its diagnostics)."""

    weight_r = state["weight_r"]
    L = state.pop("L")
    if not state["q_fallback"]:
        weight_q, encoded_q = ldlq(weight_r, L, quant_args, pb)  #zxc
        if L.is_cuda:
            L.record_stream(torch.cuda.current_stream(L.device))
        del L
    else:
        weight_q, encoded_q = fallback_quant(weight_r, state["device"], quant_args, pb)  # zxc
    state["weight_q"], state["encoded_q"] = weight_q, encoded_q


def _exl3_finish(
    state: dict,
    quant_args: dict,
    return_weight_q: bool,
    verbose: bool = False,
):
    """Phase 3 of the shared body: error metrics and the packed tensors of one
    encoded matrix. Releases the state. Returns (weight_q or None, proxy_err, packed)."""

    codebook = state["codebook"]
    device = state["device"]
    weight_r = state["weight_r"]
    weight_copy = state["weight_copy"]
    su, sv, H = state["su"], state["sv"], state["H"]
    q_fallback = state["q_fallback"]
    apply_out_scales = state["apply_out_scales"]
    g_scale = state["g_scale"]
    scale_search_mse = state["scale_search_mse"]
    su_rms = state["su_rms"]
    hessian_uses_su_scale = state["hessian_uses_su_scale"]
    sample_count = state["count"]
    weight_q, encoded_q = state["weight_q"], state["encoded_q"]
    state.clear()

    # Optional post-LDLQ refit of the serialized channel scales (refit.py). It
    # needs the dequantized-weight-space Hessian, so it skips a fallback matrix
    # and a cached H_t conjugated with another projection's scales.
    refit_iterations = scale_refit_iterations(quant_args)
    keep_plain = plain_scales_requested(quant_args)
    plain_su, plain_sv = su, sv
    refit = None
    refit_status = None
    if refit_iterations:
        if q_fallback:
            refit_status = "skipped_fallback"
        elif not hessian_uses_su_scale:
            refit_status = "skipped_foreign_hessian_scale"
        else:
            try:
                refit = refit_exl3_scales(
                    weight_r, weight_q, su, sv, H,
                    reg_addend=float(quant_args.get("hessian_regularization_diagonal_addend", 0.0)),
                    iterations=refit_iterations, device=device, had_k=had_k, had_n=had_n,
                )
                refit_status = refit.status
            except torch.OutOfMemoryError:
                refit_status = "out_of_memory"

    # Metrics. Keep every component needed to compare K values; a lone
    # proxy number is insufficient because the fallback and Hessian paths
    # do not have the same meaning.
    E = weight_r - weight_q  # may run on CPU
    if not return_weight_q and not verbose:
        weight_q = None
    error_metrics = reconstruction_error_metrics(E, weight_r)
    hessian_num = None
    hessian_den = None
    hessian_ratio = None
    hessian_status = "not_applicable_fallback" if q_fallback else "ok"
    hessian_domain = (
        "dequantized_weight_space"
        if (not q_fallback and hessian_uses_su_scale)
        else "regularized_exl3_search_space"
    )
    if not q_fallback:
        W = weight_r
        Hd = None
        try:
            Hd = H.to(device)
            sv_device = sv.to(device=device, dtype=torch.float32)
            has_zero_out_scales = bool((sv_device == 0).any().item())
            need_output_transform = bool(apply_out_scales) or has_zero_out_scales
            reg_addend = float(quant_args.get("hessian_regularization_diagonal_addend", 0.0))

            # Evaluate Hessian-weighted error in pre-FP16-cast dequantized
            # weight space (using FP32 su/sv before casting to FP16 suh/svh):
            #   Delta_W = diag(su) @ Q_k @ E @ Q_n @ diag(sv)
            #   W       = diag(su) @ Q_k @ W_r @ Q_n @ diag(sv)
            # Note: at high bitrates (e.g. K=8, NMSE ~ 2e-6), FP16 rounding
            # of serialized suh/svh (~2.4e-4 relative step) adds a packed
            # replay scale-cast floor outside this pre-cast trellis proxy.
            # Since H_t = Q_k (diag(su_norm) H_mean diag(su_norm) + reg_addend I) Q_k
            # and Q_k is orthogonal, letting E_out = E @ Q_n @ diag(sv):
            #   tr(E_out^T H_t E_out) - reg_addend * ||E_out||_F^2
            #     = (1 / su_rms^2) * tr(Delta_W^T H_mean Delta_W)
            # Both E and weight_r are dropped right after this block, so
            # transforming E_device and W_device in-place avoids an extra
            # (k, n) GPU allocation, and chunked squared-norm accumulation
            # avoids a full (k, n) temporary. When apply_out_scales is False
            # and there are no zero output columns, Q_n @ diag(sv) is
            # orthogonal so the output transform is an exact identity and
            # skipped.
            need_unreg_norm = reg_addend > 0.0 and hessian_uses_su_scale
            E_device = E.to(device)
            if need_output_transform:
                blockwise_preapply_had_r_(E_device, had_n)
                E_device *= sv_device
            num_reg = block_trace(E_device, Hd)
            e_sq = _chunked_frobenius_sq(E_device) if need_unreg_norm else None
            E_device = None

            W_device = W.to(device)
            if need_output_transform:
                blockwise_preapply_had_r_(W_device, had_n)
                W_device *= sv_device
            den_reg = block_trace(W_device, Hd)
            w_sq = _chunked_frobenius_sq(W_device) if need_unreg_norm else None
            W_device = None

            (
                hessian_status,
                hessian_domain,
                hessian_num,
                hessian_den,
                hessian_ratio,
                proxy_err,
            ) = _resolve_hessian_proxy_metrics(
                num_reg_val=float(num_reg.item()),
                den_reg_val=float(den_reg.item()),
                reg_addend=reg_addend,
                hessian_uses_su_scale=hessian_uses_su_scale,
                su_rms=su_rms,
                e_sq_val=None if e_sq is None else float(e_sq.item()),
                w_sq_val=None if w_sq is None else float(w_sq.item()),
            )
        except torch.OutOfMemoryError:
            hessian_status = "out_of_memory"
            proxy_err = -1.0
        finally:
            Hd = None
            W = None
    else:
        proxy_err = error_metrics["mse"]

    # The refit's error is the undamped numerator at the serialized FP16
    # scales, in the H_t (unit-RMS su) scale; hessian_num carries rms(su)^2.
    proxy_precision = None if q_fallback else "fp32_pre_fp16_cast"
    refit_metrics = None
    if refit_iterations:
        # The fields an encode with the option off reports differently: the record of the package without the refit.
        refit_metrics = {"iterations": refit_iterations, "status": refit_status, "plain": {
            "hessian_weighted_error_numerator": hessian_num,
            "hessian_weighted_relative_error": hessian_ratio,
            "reported_metric_value": error_metrics["mse"] if q_fallback else hessian_ratio,
            "hessian_proxy_precision": proxy_precision,
        }}
        if refit is not None:
            su_rms_sq = su_rms * su_rms
            # An overflowing cast has no error: strict JSON (checkpoints, ledger, remote replies) takes None.
            before, after = (value * su_rms_sq if math.isfinite(value) else None
                             for value in (refit.error_before, refit.error_after))
            before, after = (None if value is None or not math.isfinite(value) else value for value in (before, after))
            refit_metrics.update(
                accepted_steps=refit.accepted,
                exponent_shift=refit.exponent_shift,
                hessian_weighted_error_fp16_before=before,
                hessian_weighted_error_fp16_after=after,
            )
            if refit.accepted and (after is None or after < 0.0):
                # refit.py never keeps such a step; should one arrive, the plain scales stay.
                refit_metrics["status"] = "rejected_invalid_error"
            elif refit.accepted:
                su, sv = refit.su, refit.sv
                if hessian_status == "ok" and hessian_den:
                    hessian_num = after
                    hessian_ratio = hessian_num / hessian_den
                    proxy_err = hessian_ratio
                    proxy_precision = "fp16_refit_scales"

    quant_args["error_metrics"] = {
        "schema": "gptqmodel.exl3-trellis-error",
        "schema_version": 1,
        "quantizer_path": "fallback" if q_fallback else "hessian_ldlq",
        "reported_metric_kind": (
            "unweighted_reconstruction_mse"
            if q_fallback
            else (
                "regularized_hessian_weighted_relative_error"
                if hessian_status == "regularized_fallback"
                else "hessian_weighted_relative_error"
            )
        ),
        "reported_metric_value": (
            error_metrics["mse"] if q_fallback else hessian_ratio
        ),
        "hessian_domain": hessian_domain,
        "hessian_proxy_precision": proxy_precision,
        "hessian_sample_count": int(sample_count),
        "hessian_regularization_sigma": float(quant_args.get("sigma_reg", 0.025)),
        "hessian_numerical_contract": quant_args.get(
            "hessian_numerical_contract"
        ),
        "hessian_transform_compute_dtype": quant_args.get(
            "hessian_transform_compute_dtype"
        ),
        "hessian_storage_dtype": quant_args.get("hessian_storage_dtype"),
        "hessian_regularization_placement": quant_args.get(
            "hessian_regularization_placement"
        ),
        "hessian_regularization_diagonal_addend": quant_args.get(
            "hessian_regularization_diagonal_addend"
        ),
        "hessian_symmetry_restoration": quant_args.get(
            "hessian_symmetry_restoration"
        ),
        "hessian_symmetry_correction_max_abs": quant_args.get(
            "hessian_symmetry_correction_max_abs"
        ),
        "hessian_weighted_error_numerator": hessian_num,
        "hessian_weighted_reference_denominator": hessian_den,
        "hessian_weighted_relative_error": hessian_ratio,
        "hessian_metric_status": hessian_status,
        "selected_global_scale": g_scale,
        "scale_search_mse": scale_search_mse,
        "apply_out_scales": bool(apply_out_scales),
        "reconstruction": error_metrics,
    }
    if refit_metrics is not None:
        quant_args["error_metrics"]["scale_refit"] = refit_metrics
    weight_r = None
    E = None

    # free_mem()

    if return_weight_q or verbose:
        weight_q = weight_q.to(device)
        weight_q = preapply_had_l(weight_q, had_k)
        weight_q *= su
        weight_q = preapply_had_r(weight_q, had_n)
        weight_q *= sv

        if verbose:
            weight = weight_copy.to(device)
            nmse = block_nmse(weight_q, weight)
            print(f"     - quant nmse: {nmse:.6f}")

    # Compile packed tensor
    suh = su.flatten().contiguous().to(dtype = torch.half, copy = True)
    svh = sv.flatten().contiguous().to(dtype = torch.half, copy = True)
    trellis = pack_trellis(encoded_q.to(device), quant_args)

    out_tensors = {
        # "scale": weight_scale.to(dtype = torch.float, copy = True),
        # "su": pack_signs(su, quant_args),
        "suh": suh,
        # "sv": pack_signs(sv, quant_args),
        "svh": svh,
        "trellis": trellis,
    }

    # The marker indicates which codebook to use during inference, per individual tensor.
    out_tensors.update(codebook.marker_tensors(quant_args["K"]))
    extra = {"bits": quant_args["K"], "apply_out_scales": apply_out_scales, "g_scale": g_scale,
             "q_fallback": q_fallback}
    out_tensors.update(codebook.extra_tensors(dict(extra, su=su, sv=sv)))
    if keep_plain:
        plain = {
            "suh": plain_su.flatten().contiguous().to(dtype=torch.half, copy=True),
            "svh": plain_sv.flatten().contiguous().to(dtype=torch.half, copy=True),
            **codebook.extra_tensors(dict(extra, su=plain_su, sv=plain_sv)),
        }
        out_tensors.update({PLAIN_PREFIX + key: value for key, value in plain.items()})

    quant_args.update({
        "apply_out_scales": apply_out_scales,
        "g_scale": g_scale,
        "q_fallback": q_fallback,
    })

    return weight_q, proxy_err, out_tensors
