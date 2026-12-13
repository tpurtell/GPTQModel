# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent Torch oracle, format contract, overflow-rescue, and GPU tests for
half-rate MUL1 EXL3 (1.5 / 2.5 / 3.5 bpw, MASK = 0xAAAA, L = 256).
"""

from __future__ import annotations

import math
import struct
import threading
from itertools import combinations

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import get_codebook
from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks.trellis import (
    EXL3_HALF_RATE_BITS,
    EXL3_HALF_RATE_MASK,
    bits_from_trellis_words,
    frac_k,
    pack_trellis_frac_torch,
    reconstruct_frac_torch,
    trellis_tile_words,
    unpack_trellis_frac_torch,
)
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from gptqmodel.quantization.config import EXL3Config
from gptqmodel.quantization.rco_formats import (
    EXL3_HALF_RATE_WIDTHS,
    EXL3_STAGED_WIDTHS,
    RCOFormatError,
    RCOPlan,
    adapter_for,
    adapter_from_settings,
    allocate,
)
from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")


def _independent_mul1_lut() -> torch.Tensor:
    """Independent FP64 -> FP16 -> FP32 MUL1 codebook oracle for all 65,536 states."""
    states = torch.arange(65536, dtype=torch.int64)
    raw = (states * 0x83DCD12D) & 0xFFFFFFFF
    byte_sum = sum((raw >> shift) & 0xFF for shift in (0, 8, 16, 24))
    acc = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16).double()
    scale = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
    bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
    return (acc * scale + bias).half().float()


def _bitrev5(value: int) -> int:
    return int(f"{value:05b}"[::-1], 2)


def _independent_frac_viterbi_oracle(
    source: torch.Tensor,
    ka: int,
    *,
    fp16_acc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Torch exact tail-biting Viterbi oracle for half-rate MUL1.

    Uses alternating step widths D(ri) = KA (even ri) and KB = KA + 1 (odd ri)
    over a 256-step ring (MASK = 0xAAAA), matching the two-pass roll=128 / roll=0
    anchoring and exact 1024-thread warp+block tie-break order.
    """
    assert ka in (1, 2, 3)
    kb = ka + 1
    e_a = 65536 >> ka
    e_b = 65536 >> kb
    q_a = 1 << ka
    q_b = 1 << kb

    weights = source.cpu().half().float()
    count = weights.shape[0]
    lut = _independent_mul1_lut()

    # Precompute transition tables for even (K_IN=KA, K_OUT=KB) and odd (K_IN=KB, K_OUT=KA).
    even_states = torch.arange(65536, dtype=torch.long).reshape(q_b, e_b)
    even_in = even_states >> ka  # [q_b, e_b] in [0, e_a)
    even_dec = lut[even_states]  # [q_b, e_b]

    odd_states = torch.arange(65536, dtype=torch.long).reshape(q_a, e_a)
    odd_in = odd_states >> kb  # [q_a, e_a] in [0, e_b)
    odd_dec = lut[odd_states]  # [q_a, e_a]

    hist_even = torch.empty((count, 128, e_b), dtype=torch.uint8)
    hist_odd = torch.empty((count, 128, e_a), dtype=torch.uint8)

    def forward(roll: int, fixed: torch.Tensor | None = None) -> torch.Tensor:
        cost_a: torch.Tensor | None = None
        cost_b: torch.Tensor | None = None
        for step in range(256):
            ri = (step + roll) & 255
            if (ri & 1) == 0:
                w = weights[:, ri, None, None].double()
                if fp16_acc:
                    delta = (even_dec[None].double() - w).half().double()
                    cand = delta * delta
                    if step > 0:
                        cand = (cand + cost_a[:, even_in].double()).half()
                    else:
                        cand = cand.half()
                        if fixed is not None:
                            cand.masked_fill_(even_in[None] != fixed[:, None, None], torch.inf)
                    best, sym = cand.float().min(dim=1)
                    cost_b = best.half()
                else:
                    delta = even_dec[None].double() - w
                    cand = delta * delta
                    if step > 0:
                        cand = cand + cost_a[:, even_in].double()
                    elif fixed is not None:
                        cand.masked_fill_(even_in[None] != fixed[:, None, None], torch.inf)
                    best, sym = cand.float().min(dim=1)
                    cost_b = best.half()
                hist_even[:, ri >> 1] = sym.to(torch.uint8)
            else:
                w = weights[:, ri, None, None].double()
                if fp16_acc:
                    delta = (odd_dec[None].double() - w).half().double()
                    cand = (delta * delta + cost_b[:, odd_in].double()).half()
                    best, sym = cand.float().min(dim=1)
                    cost_a = best.half()
                else:
                    delta = odd_dec[None].double() - w
                    cand = delta * delta + cost_b[:, odd_in].double()
                    best, sym = cand.float().min(dim=1)
                    cost_a = best.half()
                hist_odd[:, ri >> 1] = sym.to(torch.uint8)
        assert cost_a is not None
        return cost_a

    final_cost_a = forward(128)
    edge_order = torch.tensor(
        sorted(
            range(e_a),
            key=lambda e: (_bitrev5((e >> 5) & 31) << 11) | (_bitrev5(e & 31) << 6) | (e >> 10),
        ),
        dtype=torch.long,
    )
    edge = edge_order[final_cost_a[:, edge_order].float().argmin(dim=1)]
    for step in range(255, -1, -1):
        ri = (step + 128) & 255
        if ri & 1:
            k_val = hist_odd[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - ka)) | edge
            edge = encoded >> kb
        else:
            k_val = hist_even[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - kb)) | edge
            edge = encoded >> ka
            if ri == 0:
                break

    anchor = edge.clone()
    forward(0, anchor)
    edge = anchor.clone()
    indices = torch.empty((count, 256), dtype=torch.long)
    for ri in range(255, -1, -1):
        if ri & 1:
            k_val = hist_odd[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - ka)) | edge
            edge = encoded >> kb
        else:
            k_val = hist_even[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - kb)) | edge
            edge = encoded >> ka
        indices[:, ri] = encoded
    assert torch.equal(edge, anchor), "half-rate Viterbi oracle failed tail-biting closure"
    return lut[indices], indices.to(torch.uint16).view(torch.int16)


def _independent_frac_rescaled_oracle(
    source: torch.Tensor,
    ka: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Torch FP64 shifted-cost DP oracle matching quantize_tiles_frac_rescaled_kernel."""
    assert ka in (1, 2, 3)
    kb = ka + 1
    e_a = 65536 >> ka
    e_b = 65536 >> kb
    q_a = 1 << ka
    q_b = 1 << kb

    weights = source.cpu().float().double()
    count = weights.shape[0]
    lut = _independent_mul1_lut()
    lut_f64 = lut.double()

    even_states = torch.arange(65536, dtype=torch.long).reshape(q_b, e_b)
    even_in = even_states >> ka
    even_dec = lut_f64[even_states]

    odd_states = torch.arange(65536, dtype=torch.long).reshape(q_a, e_a)
    odd_in = odd_states >> kb
    odd_dec = lut_f64[odd_states]

    abs_w = weights.abs()
    m_vals = torch.where(abs_w <= 4.0, (abs_w + 4.0) ** 2, 16.0 * abs_w)
    m_total = m_vals.sum(dim=1)
    inv_scale = torch.where(m_total > 16384.0, 16384.0 / m_total, torch.ones_like(m_total))

    hist_even = torch.empty((count, 128, e_b), dtype=torch.uint8)
    hist_odd = torch.empty((count, 128, e_a), dtype=torch.uint8)

    def forward(roll: int, fixed: torch.Tensor | None = None) -> torch.Tensor:
        cost_a: torch.Tensor | None = None
        cost_b: torch.Tensor | None = None
        for step in range(256):
            ri = (step + roll) & 255
            w = weights[:, ri, None, None]
            wc = w.clamp(-4.0, 4.0)
            s = inv_scale[:, None, None]
            if (ri & 1) == 0:
                step_err = (even_dec[None] - wc) * (even_dec[None] + wc - 2.0 * w) * s
                if step > 0:
                    prev = cost_a[:, even_in].double()
                    cand = torch.where(torch.isinf(prev), torch.full_like(step_err, float("inf")), prev + step_err)
                else:
                    cand = step_err
                    if fixed is not None:
                        cand = cand.masked_fill(even_in[None] != fixed[:, None, None], float("inf"))
                best, sym = cand.min(dim=1)
                cost_b = best.float().half()
                hist_even[:, ri >> 1] = sym.to(torch.uint8)
            else:
                step_err = (odd_dec[None] - wc) * (odd_dec[None] + wc - 2.0 * w) * s
                prev = cost_b[:, odd_in].double()
                cand = torch.where(torch.isinf(prev), torch.full_like(step_err, float("inf")), prev + step_err)
                best, sym = cand.min(dim=1)
                cost_a = best.float().half()
                hist_odd[:, ri >> 1] = sym.to(torch.uint8)
        assert cost_a is not None
        return cost_a

    final_cost_a = forward(128)
    edge = final_cost_a.double().argmin(dim=1)
    for step in range(255, -1, -1):
        ri = (step + 128) & 255
        if ri & 1:
            k_val = hist_odd[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - ka)) | edge
            edge = encoded >> kb
        else:
            k_val = hist_even[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - kb)) | edge
            edge = encoded >> ka
            if ri == 0:
                break

    anchor = edge.clone()
    forward(0, anchor)
    edge = anchor.clone()
    indices = torch.empty((count, 256), dtype=torch.long)
    for ri in range(255, -1, -1):
        if ri & 1:
            k_val = hist_odd[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - ka)) | edge
            edge = encoded >> kb
        else:
            k_val = hist_even[:, ri >> 1].gather(1, edge[:, None]).squeeze(1).long()
            encoded = (k_val << (16 - kb)) | edge
            edge = encoded >> ka
        indices[:, ri] = encoded
    assert torch.equal(edge, anchor), "half-rate rescaled oracle failed tail-biting closure"
    return lut[indices], indices.to(torch.uint16).view(torch.int16)


def _independent_pack_scalar_bitstream(encoded: torch.Tensor, ka: int) -> torch.Tensor:
    """Bit-by-bit scalar reference packer for independent verification."""
    rows, cols, _ = encoded.shape
    bpb = 16 * ka + 8
    nw = bpb // 2
    out = torch.empty((rows, cols, bpb), dtype=torch.int16)
    enc_u16 = (encoded.cpu().to(torch.int64) & 0xFFFF).tolist()
    for r in range(rows):
        for c in range(cols):
            words = [0] * nw
            pos = 0
            row = enc_u16[r][c]
            for i in range(256):
                d = ka + ((EXL3_HALF_RATE_MASK >> (i & 15)) & 1)
                v = row[i] & ((1 << d) - 1)
                for bit in range(d - 1, -1, -1):
                    if (v >> bit) & 1:
                        words[pos >> 5] |= 1 << (31 - (pos & 31))
                    pos += 1
            for w in range(nw):
                lo = words[w] & 0xFFFF
                hi = (words[w] >> 16) & 0xFFFF
                out[r, c, 2 * w] = lo - 65536 if lo >= 32768 else lo
                out[r, c, 2 * w + 1] = hi - 65536 if hi >= 32768 else hi
    return out


def _assert_ring_closure(encoded: torch.Tensor, ka: int) -> None:
    """Verify every consecutive 16-bit window overlaps by 16 - D(ri) bits."""
    u16 = encoded.cpu().to(torch.int64) & 0xFFFF
    for ri in range(256):
        d = ka + ((EXL3_HALF_RATE_MASK >> (ri & 15)) & 1)
        prev = u16[..., (ri - 1) & 255]
        curr = u16[..., ri]
        overlap_mask = (1 << (16 - d)) - 1
        assert torch.equal(prev & overlap_mask, curr >> d), f"ring break at ri={ri}, KA={ka}"


def _boundary_tile_values() -> torch.Tensor:
    """Deterministic boundary inputs: FP16 midpoint, codebook tie, signed zero, endpoints."""
    lut = _independent_mul1_lut()
    midpoint = torch.tensor(1.0 + 2**-11)
    candidates = lut.reshape(4, -1)
    tie = None
    for left, right in combinations(range(4), 2):
        mid = (candidates[left] + candidates[right]) / 2
        dist = (candidates - mid).abs()
        tied = (
            (mid.half().float() == mid)
            & (candidates[left] != candidates[right])
            & (dist[left] == dist.min(dim=0).values)
        )
        if tied.any():
            tie = mid[tied][0].half()
            break
    assert tie is not None
    values = torch.stack(
        [
            torch.nextafter(midpoint, torch.tensor(-torch.inf)),
            midpoint,
            torch.nextafter(midpoint, torch.tensor(torch.inf)),
            torch.nextafter(tie, torch.tensor(-torch.inf, dtype=torch.float16)).float(),
            tie.float(),
            torch.nextafter(tie, torch.tensor(torch.inf, dtype=torch.float16)).float(),
            torch.tensor(-0.0),
            torch.tensor(0.0),
            lut.min(),
            lut.max(),
        ]
    )
    return values.repeat(26)[:256]


def _uses_native_fp16_cost_acc() -> bool:
    if torch.version.hip is not None:
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    return major >= 8


def _make_valid_half_rate_codes(rows: int, cols: int, ka: int, seed: int) -> torch.Tensor:
    """Generate random valid tail-biting half-rate trellis code tiles on CPU."""
    g = torch.Generator().manual_seed(seed)
    bpb = 16 * ka + 8
    raw = torch.randint(-32768, 32768, (rows, cols, bpb), dtype=torch.int16, generator=g)
    return unpack_trellis_frac_torch(raw, ka, EXL3_HALF_RATE_MASK)


# ------------------------------------------------------------------ CPU unit tests


@pytest.mark.parametrize("ka,bits,words", [(1, 1.5, 24), (2, 2.5, 40), (3, 3.5, 56)])
def test_codebook_and_tile_width_contracts(ka, bits, words):
    mul1 = get_codebook("mul1")
    mcg = get_codebook("mcg")
    inst3 = get_codebook("3inst")

    assert mul1.supports(bits)
    assert mul1.tile_width(bits) == words
    assert not mcg.supports(bits)
    assert not inst3.supports(bits)
    assert frac_k(bits) == (ka, EXL3_HALF_RATE_MASK)
    assert trellis_tile_words(bits) == words
    assert bits_from_trellis_words(words, allow_half_rate=True) == bits
    with pytest.raises(ValueError):
        bits_from_trellis_words(words, allow_half_rate=False)

    for bad in (0.5, 1.25, 2.25, 4.5, 7.5, True, "2.5"):
        assert not mul1.supports(bad)


@pytest.mark.parametrize("ka", [1, 2, 3])
def test_cpu_oracle_pack_unpack_reconstruct_and_torch_linear(ka):
    bits = ka + 0.5
    bpb = 16 * ka + 8
    g = torch.Generator().manual_seed(7230 + ka)
    tiles = torch.randn((2, 256), generator=g)
    tiles[1] = _boundary_tile_values()

    values, indices = _independent_frac_viterbi_oracle(tiles, ka, fp16_acc=False)
    _assert_ring_closure(indices, ka)
    assert torch.isfinite(values).all()

    idx_3d = indices.reshape(1, 2, 256)
    packed_vec = pack_trellis_frac_torch(idx_3d, ka)
    packed_scalar = _independent_pack_scalar_bitstream(idx_3d, ka)
    assert packed_vec.shape == (1, 2, bpb)
    assert torch.equal(packed_vec, packed_scalar)

    unpacked = unpack_trellis_frac_torch(packed_vec, ka)
    assert torch.equal(unpacked, idx_3d)

    recon = reconstruct_frac_torch(packed_vec, ka)
    assert recon.dtype == torch.float16 and recon.shape == (16, 32)
    expected_inner = (
        values.half()
        .reshape(1, 2, 8, 4, 2, 2, 2)
        .permute(0, 5, 3, 6, 1, 4, 2)
        .reshape(16, 32)
        .contiguous()
    )
    assert torch.equal(recon.view(torch.int16), expected_inner.view(torch.int16))

    # Full 128x128 module round-trip through ExllamaV3TorchLinear + core validator + persistent storage check.
    codes_128 = _make_valid_half_rate_codes(8, 8, ka, seed=900 + ka)
    trellis_128 = pack_trellis_frac_torch(codes_128, ka)
    suh = torch.ones(128, dtype=torch.float16)
    svh = torch.ones(128, dtype=torch.float16)
    mul1_marker = torch.tensor(0x83DCD12D, dtype=torch.uint32).view(torch.int32)
    tensors = {"trellis": trellis_128, "suh": suh, "svh": svh, "mul1": mul1_marker}

    evidence = validate_core_tensors(tensors, [128, 128], codebook="mul1")
    assert evidence["bits"] == bits

    ref_inner = reconstruct_frac_torch(trellis_128, ka)
    ref_weight = get_codebook("mul1").reconstruct(tensors, device="cpu", dtype=torch.float32)
    torch_linear = ExllamaV3TorchLinear.from_tensors(
        in_features=128, out_features=128, name="proj", tensors=tensors
    )
    assert torch_linear._bits_per_weight() == bits
    entry = torch_linear.tensor_storage_entry()
    assert entry["bits_per_weight"] == bits
    assert torch.equal(
        torch_linear.get_inner_weight_tensor(torch.float16).view(torch.int16),
        ref_inner.view(torch.int16),
    )
    # TrellisCodebook.reconstruct casts to FP16 between Hadamard passes (matching
    # native CUDA), whereas ExllamaV3TorchLinear runs both Hadamards in FP32.
    torch_weight = torch_linear.get_weight_tensor(torch.float32)
    assert torch.allclose(torch_weight, ref_weight, rtol=2e-3, atol=2e-3)

    x = torch.randn(4, 128, generator=g, dtype=torch.float32)
    y1 = torch_linear(x)
    y2 = torch_linear(x)
    assert torch.equal(y1, y2)
    assert torch.allclose(y1, x @ torch_weight, rtol=1e-4, atol=1e-4)
    # Comparing FP32-Hadamard forward against FP16-intermediate TrellisCodebook.reconstruct
    # scales FP16 weight rounding (~5e-4) by ||x|| ~ sqrt(128).
    rel_err = (y1 - x @ ref_weight).norm().item() / max((x @ ref_weight).norm().item(), 1e-6)
    assert rel_err < 1e-3, f"unexpected forward drift vs reconstruct(): {rel_err}"

    # Persistent quantized weight storage gate: no dense/expanded weight buffer retained after forwards.
    retained_buffers = dict(torch_linear.named_buffers())
    assert set(retained_buffers) == {"trellis", "suh", "svh", "mul1"}
    assert retained_buffers["trellis"].shape == (8, 8, bpb)
    assert not any(
        isinstance(val, torch.Tensor) and val.numel() == 128 * 128
        for val in vars(torch_linear).values()
    )

    # ExllamaV3Linear preserves metadata but refuses half-rate native GEMM cleanly.
    native_linear = ExllamaV3Linear.from_tensors(
        in_features=128, out_features=128, name="proj", tensors=tensors
    )
    assert native_linear.tensor_storage_entry()["bits_per_weight"] == bits
    with pytest.raises(NotImplementedError, match="half-rate MUL1"):
        native_linear._ensure_inner()

    # Non-mul1 codebooks must fail closed on half-rate tile widths.
    for bad_marker in ({"mcg": torch.tensor(0xCBAC1FED, dtype=torch.uint32).view(torch.int32)}, {}):
        bad_tensors = {"trellis": trellis_128, "suh": suh, "svh": svh, **bad_marker}
        bad_mod = ExllamaV3TorchLinear.from_tensors(
            in_features=128, out_features=128, name="proj", tensors=bad_tensors
        )
        with pytest.raises(ValueError):
            bad_mod._stored_features()
        cb_name = "mcg" if "mcg" in bad_marker else "3inst"
        with pytest.raises(ValueError):
            get_codebook(cb_name).reconstruct(bad_tensors, device="cpu")


def test_rco_half_rate_mul1_and_fail_closed_other_codebooks():
    # Default MUL1 RCO ladder stays integer (2, 3, 4) for backwards compatibility.
    default_mul1 = adapter_for(EXL3Config(bits=3, codebook="mul1"))
    assert default_mul1.labels() == tuple(f"k{b}" for b in EXL3_STAGED_WIDTHS)

    # Explicit half-rate MUL1 ladder supports 1.5 / 2.5 / 3.5 with exact packed-bit budgets.
    widths = (1.5, 2, 2.5, 3, 3.5, 4)
    adapter = adapter_for(EXL3Config(bits=2.5, codebook="mul1"), options=widths)
    assert adapter.labels() == ("k1.5", "k2", "k2.5", "k3", "k3.5", "k4")
    assert adapter.costs().tolist() == [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    for option, b in zip(adapter.options(), widths):
        expected_bits = int(round(b * 128 * 256)) + 16 * (128 + 256) + 32
        assert adapter.packed_bits(option, 128, 256) == expected_bits

    names = [f"model.layers.0.p{i}" for i in range(4)]
    weights = torch.full((4,), float(128 * 256), dtype=torch.float64)
    scores = torch.tensor([[-0.30, -0.20, -0.10, -0.05, -0.02, -0.01]] * 4, dtype=torch.float64)
    shapes = {name: (256, 128) for name in names}
    plan = allocate(adapter, scores, weights, 2.6, names=names, shapes=shapes)
    assert plan.achieved_bits <= 2.6 + 1e-12
    restored = RCOPlan.from_dict(plan.to_dict())
    assert restored.dynamic == plan.dynamic
    assert restored.labels == adapter.labels()

    # The allocated dynamic map feeds cleanly into EXL3Config(codebook="mul1").
    cfg = EXL3Config(bits=2.5, codebook="mul1", dynamic=restored.dynamic)
    for name in names:
        assert cfg.dynamic_get(name, "bits") in widths

    # Non-mul1 codebooks reject half-rate widths in RCO (fail-closed).
    for codebook in ("mcg", "3inst", "fitq"):
        for half in EXL3_HALF_RATE_WIDTHS:
            with pytest.raises(RCOFormatError):
                adapter_for(EXL3Config(bits=3, codebook=codebook), options=(2, half, 3))
            with pytest.raises(RCOFormatError):
                adapter_from_settings("exl3", {"codebook": codebook, "out_scales": "auto"}, (f"k{half:g}", "k3"))


# ------------------------------------------------------------------ GPU / CUDA tests


def _device_supports_frac_ka(ka: int) -> tuple[bool, int, int]:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    required = 704 + 3 * (65536 >> (ka + 1)) * 2
    return required <= limit, required, limit


@cuda
@pytest.mark.parametrize("ka", [1, 2, 3])
def test_cuda_quantize_tiles_frac_matches_independent_torch_oracle(ka):
    from gptqmodel.exllamav3.ext import exllamav3_ext
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q

    supported, required, limit = _device_supports_frac_ka(ka)
    fp16_acc = _uses_native_fp16_cost_acc()

    g = torch.Generator().manual_seed(72300 + ka)
    source = torch.randn((4, 256), generator=g, dtype=torch.float32)
    source[1] = _boundary_tile_values()
    source_gpu = source.cuda()

    output = torch.full_like(source_gpu, 123.0)
    indices = torch.full_like(source_gpu, -123, dtype=torch.int16)
    temp_costs, temp_edges = Q._allocate_temp_buffers_frac(source_gpu.device, ka, 2)

    if not supported:
        with pytest.raises(RuntimeError, match=f"needs {required} B.*KA={ka}.*{limit} B"):
            exllamav3_ext.quantize_tiles_frac(
                source_gpu, output, indices, temp_costs, temp_edges, ka, EXL3_HALF_RATE_MASK
            )
        torch.cuda.synchronize()
        assert torch.all(output == 123.0)
        assert torch.all(indices == -123)
        return

    exllamav3_ext.quantize_tiles_frac(
        source_gpu, output, indices, temp_costs, temp_edges, ka, EXL3_HALF_RATE_MASK
    )
    torch.cuda.synchronize()

    exp_out, exp_idx = _independent_frac_viterbi_oracle(source, ka, fp16_acc=fp16_acc)
    torch.testing.assert_close(output.cpu(), exp_out, rtol=0, atol=0)
    torch.testing.assert_close(indices.cpu(), exp_idx, rtol=0, atol=0)
    _assert_ring_closure(indices, ka)

    # Also verify FP32-cost oracle NMSE parity when running SM80+ half2 DP.
    if fp16_acc:
        ref_fp32_out, _ = _independent_frac_viterbi_oracle(source, ka, fp16_acc=False)
        src_d = source.double()
        ref_nmse = (ref_fp32_out.double() - src_d).square().sum().item() / src_d.square().sum().item()
        act_nmse = (output.cpu().double() - src_d).square().sum().item() / src_d.square().sum().item()
        assert act_nmse <= ref_nmse * 1.02 + 1e-6, (ka, act_nmse, ref_nmse)

    # Verify native pack -> unpack -> reconstruct round-trip matches Torch oracles bit-for-bit.
    idx_blk = indices.reshape(2, 2, 256).contiguous()
    bpb = 16 * ka + 8
    packed = torch.empty((2, 2, bpb), dtype=torch.int16, device="cuda")
    unpacked = torch.empty_like(idx_blk)
    recon = torch.empty((32, 32), dtype=torch.float16, device="cuda")

    exllamav3_ext.pack_trellis_frac(packed, idx_blk, ka, EXL3_HALF_RATE_MASK)
    exllamav3_ext.unpack_trellis_frac(unpacked, packed, ka, EXL3_HALF_RATE_MASK)
    exllamav3_ext.reconstruct_frac(recon, packed, ka, EXL3_HALF_RATE_MASK, False, True)
    torch.cuda.synchronize()

    assert torch.equal(packed.cpu(), pack_trellis_frac_torch(idx_blk.cpu(), ka))
    assert torch.equal(unpacked.cpu(), idx_blk.cpu())
    assert torch.equal(recon.cpu().view(torch.int16), reconstruct_frac_torch(packed.cpu(), ka).view(torch.int16))


@cuda
@pytest.mark.parametrize("ka", [1, 2, 3])
def test_cuda_pack_unpack_reconstruct_non_square_and_large_tile_count(ka):
    from gptqmodel.exllamav3.ext import exllamav3_ext

    bpb = 16 * ka + 8
    for rows, cols in ((1, 1), (3, 5), (7, 13)):
        codes = _make_valid_half_rate_codes(rows, cols, ka, seed=3000 + rows * 31 + cols).cuda()
        packed = torch.empty((rows, cols, bpb), dtype=torch.int16, device="cuda")
        unpacked = torch.empty_like(codes)
        recon = torch.empty((rows * 16, cols * 16), dtype=torch.float16, device="cuda")
        exllamav3_ext.pack_trellis_frac(packed, codes, ka, EXL3_HALF_RATE_MASK)
        exllamav3_ext.unpack_trellis_frac(unpacked, packed, ka, EXL3_HALF_RATE_MASK)
        exllamav3_ext.reconstruct_frac(recon, packed, ka, EXL3_HALF_RATE_MASK, False, True)
        torch.cuda.synchronize()
        assert torch.equal(packed.cpu(), pack_trellis_frac_torch(codes.cpu(), ka))
        assert torch.equal(unpacked.cpu(), codes.cpu())
        assert torch.equal(recon.cpu().view(torch.int16), reconstruct_frac_torch(packed.cpu(), ka).view(torch.int16))

    # Exercise > 65,535 tiles (exceeds 16-bit gridDim.y) on 1D grid-stride kernels.
    if ka == 2:
        base_codes = _make_valid_half_rate_codes(1, 16, ka, seed=72367)
        for rows, cols in ((1, 66000), (66000, 1)):
            total = rows * cols
            codes_big = base_codes.reshape(16, 256).repeat(math.ceil(total / 16), 1)[:total].reshape(rows, cols, 256).contiguous().cuda()
            packed_big = torch.empty((rows, cols, bpb), dtype=torch.int16, device="cuda")
            unpacked_big = torch.empty_like(codes_big)
            recon_big = torch.empty((rows * 16, cols * 16), dtype=torch.float16, device="cuda")
            exllamav3_ext.pack_trellis_frac(packed_big, codes_big, ka, EXL3_HALF_RATE_MASK)
            exllamav3_ext.unpack_trellis_frac(unpacked_big, packed_big, ka, EXL3_HALF_RATE_MASK)
            exllamav3_ext.reconstruct_frac(recon_big, packed_big, ka, EXL3_HALF_RATE_MASK, False, True)
            torch.cuda.synchronize()
            assert torch.equal(unpacked_big, codes_big)
            # Spot-check tail tiles past index 65,535 against Torch reconstruct oracle.
            tail_packed = packed_big[:, -4:].cpu() if cols > 1 else packed_big[-4:, :].cpu()
            tail_recon = recon_big[:, -64:].cpu() if cols > 1 else recon_big[-64:, :].cpu()
            assert torch.equal(
                tail_recon.view(torch.int16),
                reconstruct_frac_torch(tail_packed, ka).view(torch.int16),
            )
            del codes_big, packed_big, unpacked_big, recon_big


@cuda
@pytest.mark.parametrize("ka", [1, 2, 3])
def test_cuda_overflow_rescue_prevents_silent_edge_zero(ka):
    from gptqmodel.exllamav3.ext import exllamav3_ext
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q

    supported, _, _ = _device_supports_frac_ka(ka)
    if not supported:
        pytest.skip(f"KA={ka} exceeds device opt-in shared memory")

    g = torch.Generator().manual_seed(8800 + ka)
    tiles = torch.randn((8, 256), generator=g, dtype=torch.float32)
    # Tile 0: normal
    # Tile 1: FP16 DP cumulative-cost overflow (|w| = 500 -> (d-w)^2 ~ 250k > 65504)
    tiles[1] = torch.full((256,), 500.0)
    # Tile 2: exceeds FP16 max (1e5 -> __float2half_rn = +inf, rescued from original FP32!)
    tiles[2] = torch.linspace(-1e5, 1e5, 256)
    # Tile 3: extreme negative outlier
    tiles[3] = torch.full((256,), -1e12)
    # Tiles 4..6: single-spike seam cases at ri = 0, 128, 255
    for idx_t, seam_ri in ((4, 0), (5, 128), (6, 255)):
        tiles[idx_t] = torch.randn((256,), generator=g, dtype=torch.float32) * 0.5
        tiles[idx_t, seam_ri] = 1e5
    # Tile 7: non-finite (NaN) — must stay poisoned without suppressing rescue of tiles 1..6!
    tiles[7, 17] = float("nan")

    tiles_gpu = tiles.cuda()
    out_gpu = torch.empty_like(tiles_gpu)
    idx_gpu = torch.empty_like(tiles_gpu, dtype=torch.int16)
    temp_costs, temp_edges = Q._allocate_temp_buffers_frac(tiles_gpu.device, ka, 4)

    exllamav3_ext.quantize_tiles_frac(
        tiles_gpu, out_gpu, idx_gpu, temp_costs, temp_edges, ka, EXL3_HALF_RATE_MASK
    )
    torch.cuda.synchronize()

    out_cpu = out_gpu.cpu()
    idx_cpu = idx_gpu.cpu()
    lut = _independent_mul1_lut()

    # Tiles 0..6 must be finite, closed, and non-trivial (never silent edge=0 zeros).
    for t in range(7):
        assert torch.isfinite(out_cpu[t]).all(), f"tile {t} not finite for KA={ka}"
        _assert_ring_closure(idx_cpu[t : t + 1], ka)
        u16 = idx_cpu[t].to(torch.int64) & 0xFFFF
        assert torch.equal(out_cpu[t], lut[u16])

    # Rescued tiles 1..6 must match the independent FP64 shifted-cost DP oracle bit-for-bit.
    exp_rescue_out, exp_rescue_idx = _independent_frac_rescaled_oracle(tiles[1:7], ka)
    torch.testing.assert_close(out_cpu[1:7], exp_rescue_out, rtol=0, atol=0)
    torch.testing.assert_close(idx_cpu[1:7], exp_rescue_idx, rtol=0, atol=0)

    # Tile 7 (non-finite) must remain NaN-poisoned.
    assert torch.isnan(out_cpu[7, 0]).item()

    # Follow-up normal launch on the same stream must observe cleared *d_flag and match oracle.
    normal = torch.randn((2, 256), generator=g, dtype=torch.float32)
    out2 = torch.empty_like(normal, device="cuda")
    idx2 = torch.empty_like(normal, dtype=torch.int16, device="cuda")
    exllamav3_ext.quantize_tiles_frac(
        normal.cuda(), out2, idx2, temp_costs, temp_edges, ka, EXL3_HALF_RATE_MASK
    )
    torch.cuda.synchronize()
    exp_out, exp_idx = _independent_frac_viterbi_oracle(normal, ka, fp16_acc=_uses_native_fp16_cost_acc())
    torch.testing.assert_close(out2.cpu(), exp_out, rtol=0, atol=0)
    torch.testing.assert_close(idx2.cpu(), exp_idx, rtol=0, atol=0)


@cuda
def test_cuda_frac_extension_bounds_and_fail_closed():
    from gptqmodel.exllamav3.ext import exllamav3_ext
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q

    tiles = torch.randn((2, 256), device="cuda")
    out = torch.empty_like(tiles)
    idx = torch.empty_like(tiles, dtype=torch.int16)
    costs, edges = Q._allocate_temp_buffers_frac(tiles.device, 2, 2)

    for bad_ka in (0, 4):
        with pytest.raises(RuntimeError):
            exllamav3_ext.quantize_tiles_frac(tiles, out, idx, costs, edges, bad_ka, EXL3_HALF_RATE_MASK)
    with pytest.raises(RuntimeError):
        exllamav3_ext.quantize_tiles_frac(tiles, out, idx, costs, edges, 2, 0x5555)

    packed = torch.zeros((1, 1, 40), dtype=torch.int16, device="cuda")
    recon = torch.empty((16, 16), dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError):
        exllamav3_ext.reconstruct_frac(recon, packed, 2, EXL3_HALF_RATE_MASK, True, False)
    with pytest.raises(RuntimeError):
        exllamav3_ext.reconstruct_frac(recon, packed, 2, EXL3_HALF_RATE_MASK, False, False)
    with pytest.raises(RuntimeError):
        exllamav3_ext.reconstruct_frac(recon, packed, 2, 0x5555, False, True)


@cuda
@pytest.mark.parametrize("bits", EXL3_HALF_RATE_BITS)
def test_cuda_end_to_end_quantize_ldlq_many_and_torch_linear(bits):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
    from gptqmodel.utils import glm5_core

    ka = int(bits)
    supported, _, _ = _device_supports_frac_ka(ka)
    if not supported:
        pytest.skip(f"K={bits} exceeds device opt-in shared memory")

    def make_entries(seed_base: int):
        entries = []
        for idx in range(3):
            g = torch.Generator().manual_seed(seed_base + idx)
            w = (torch.randn((256, 256), generator=g) / 8).cuda()
            x = torch.randn((1024, 256), generator=g)
            h = (x.T @ x).float().cuda()
            raw = {"H": h, "count": 1024, "finalized": False, "single_use": True}
            args = {
                "K": bits,
                "seed": 787,
                "sigma_reg": 0.025,
                "devices": [torch.device("cuda:0")],
                "codebook": "mul1",
                "apply_out_scales": None,
            }
            entries.append((w, raw, args))
        return entries

    alone = [Q.quantize_exl3(w, raw, args, True) for w, raw, args in make_entries(4200 + ka)]
    many_entries = make_entries(4200 + ka)
    many = Q.quantize_exl3_many(many_entries, return_weight_q=True)

    for (wq_a, err_a, packed_a), (wq_b, err_b, packed_b) in zip(alone, many):
        assert err_a == err_b
        assert packed_a["trellis"].shape == (16, 16, trellis_tile_words(bits))
        assert torch.equal(wq_a.view(torch.int32), wq_b.view(torch.int32))
        for key in packed_a:
            assert torch.equal(packed_a[key], packed_b[key]), key

    # Reconstruct via CUDA reconstruct_exl3_tensors and verify ExllamaV3TorchLinear matches.
    packed_cpu = {k: v.detach().cpu() for k, v in alone[0][2].items()}
    recon_cuda = Q.reconstruct_exl3_tensors(packed_cpu, device="cuda:0", dtype=torch.float32).cpu()
    recon_cpu = Q.reconstruct_exl3_tensors(packed_cpu, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(recon_cuda, recon_cpu, rtol=1e-4, atol=1e-4)

    mod = ExllamaV3TorchLinear.from_tensors(in_features=256, out_features=256, name="p", tensors=packed_cpu)
    assert mod._bits_per_weight() == bits
    assert torch.equal(
        mod.get_inner_weight_tensor(torch.float16).view(torch.int16),
        reconstruct_frac_torch(packed_cpu["trellis"], ka).view(torch.int16),
    )
    x_in = torch.randn(4, 256, generator=torch.Generator().manual_seed(99))
    y_mod = mod(x_in)
    y_torch_w = x_in @ mod.get_weight_tensor(torch.float32)
    y_recon = x_in @ recon_cpu
    assert torch.allclose(y_mod, y_torch_w, rtol=1e-4, atol=1e-4)
    assert (y_mod - y_recon).norm().item() / y_recon.norm().item() < 1e-3

    # Verify glm5_core projection API accepts half-rate MUL1 end-to-end.
    g = torch.Generator().manual_seed(5100 + ka)
    w_proj = (torch.randn((256, 256), generator=g) / 8).bfloat16().cuda()
    x_cal = torch.randn((1024, 256), generator=g)
    raw_h = {"H": (x_cal.T @ x_cal).float().cuda(), "count": 1024, "finalized": False}
    packed_p, metrics_p, evidence_p = glm5_core.quantize_projection(
        w_proj, raw_h, bits=bits, device="cuda:0", codebook="mul1"
    )
    assert evidence_p["bits"] == bits
    assert packed_p["trellis"].shape == (16, 16, trellis_tile_words(bits))
    assert math.isfinite(metrics_p["reported_metric_value"])


@cuda
def test_cuda_frac_concurrent_multithread_streams_bit_exact():
    """Concurrent multi-thread / multi-stream half-rate quantization matches sequential bit-for-bit."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q

    avail_bits = [b for b in EXL3_HALF_RATE_BITS if _device_supports_frac_ka(int(b))[0]]
    assert avail_bits

    def run_one(worker: int):
        bits = avail_bits[worker % len(avail_bits)]
        g = torch.Generator().manual_seed(9200 + worker * 17)
        w = (torch.randn((128, 256), generator=g) / 8).cuda()
        x = torch.randn((512, 128), generator=g)
        raw = {"H": (x.T @ x).float().cuda(), "count": 512, "finalized": False, "single_use": True}
        args = {
            "K": bits,
            "seed": 787,
            "sigma_reg": 0.025,
            "devices": [torch.device("cuda:0")],
            "codebook": "mul1",
            "apply_out_scales": None,
        }
        _, err, packed = Q.quantize_exl3(w, raw, args, False)
        return err, {k: v.detach().cpu() for k, v in packed.items()}

    expected = [run_one(w) for w in range(4)]
    results: list = [None] * 4
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def target(worker: int):
        try:
            torch.cuda.set_device(0)
            barrier.wait(timeout=30)
            results[worker] = run_one(worker)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=target, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    for worker in range(4):
        err_exp, pack_exp = expected[worker]
        err_got, pack_got = results[worker]
        assert err_exp == err_got
        for key in pack_exp:
            assert torch.equal(pack_exp[key], pack_got[key]), (worker, key)
