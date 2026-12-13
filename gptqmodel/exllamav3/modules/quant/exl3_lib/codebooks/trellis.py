# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

"""The 16-bit-state tail-biting trellis codes (3INST, MCG, MUL1).

All three share the ``quantize.cu`` tile encoder and the ``reconstruct.cu``
decoder; they differ only in the state -> value function, which the kernels
select with their ``mcg`` / ``mul1`` flags.
"""

from __future__ import annotations

import struct

import torch

from .base import Codebook, TileWorkspace


EXL3_HALF_RATE_MASK = 0xAAAA
EXL3_HALF_RATE_BITS: tuple[float, ...] = (1.5, 2.5, 3.5)
EXL3_HALF_RATE_TILE_WORDS: dict[float, int] = {1.5: 24, 2.5: 40, 3.5: 56}
_EXL3_HALF_RATE_BITS_BY_WORDS: dict[int, float] = {w: b for b, w in EXL3_HALF_RATE_TILE_WORDS.items()}


def is_half_rate_bits(bits: int | float) -> bool:
    """Return True iff *bits* is a supported half-rate EXL3 width (1.5, 2.5, or 3.5)."""
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        return False
    return not float(bits).is_integer() and float(bits) in EXL3_HALF_RATE_BITS


def canonical_trellis_bits(bits: int | float) -> int | float:
    """Normalize valid trellis width to ``int`` for 1..8 or ``float`` for 1.5/2.5/3.5."""
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        raise ValueError(f"Unsupported EXL3 trellis width: {bits!r}")
    fval = float(bits)
    if fval.is_integer() and 1 <= int(fval) <= 8:
        return int(fval)
    if fval in EXL3_HALF_RATE_BITS:
        return fval
    raise ValueError(f"Unsupported EXL3 trellis width: {bits!r}")


def frac_k(bits: int | float) -> tuple[int, int] | None:
    """Return ``(KA, 0xAAAA)`` for half-rate widths ``1.5 / 2.5 / 3.5``, ``None`` for integer ``1..8``."""
    canonical = canonical_trellis_bits(bits)
    if isinstance(canonical, int):
        return None
    return int(canonical), EXL3_HALF_RATE_MASK


def trellis_tile_words(bits: int | float) -> int:
    """Number of int16 words per 16x16 trellis tile (16 * K; 24/40/56 for 1.5/2.5/3.5)."""
    canonical = canonical_trellis_bits(bits)
    if isinstance(canonical, int):
        return 16 * canonical
    return EXL3_HALF_RATE_TILE_WORDS[canonical]


def bits_from_trellis_words(words: int, *, allow_half_rate: bool = False) -> int | float:
    """Infer EXL3 trellis width from the trailing tile dimension."""
    if isinstance(words, bool) or not isinstance(words, int) or words <= 0:
        raise ValueError(f"EXL3 reconstruction received invalid trellis tile width {words!r}")
    if words % 16 == 0:
        k = words // 16
        if 1 <= k <= 8:
            return k
    if allow_half_rate and words in _EXL3_HALF_RATE_BITS_BY_WORDS:
        return _EXL3_HALF_RATE_BITS_BY_WORDS[words]
    raise ValueError(f"EXL3 reconstruction received invalid trellis tile width {words}")


def _half_rate_positions(ka: int, mask: int, device: torch.device):
    if ka not in (1, 2, 3) or mask != EXL3_HALF_RATE_MASK:
        raise ValueError(f"Unsupported half-rate trellis parameters: KA={ka!r}, MASK={mask!r}")
    bpb = 16 * ka + 8
    nw = bpb // 2
    ring_bits = nw * 32
    pair_bits = 2 * ka + 1
    idx = torch.arange(256, device=device, dtype=torch.int64)
    widths = torch.where((idx & 1) == 0, ka, ka + 1)
    s_end = (idx >> 1) * pair_bits + torch.where((idx & 1) == 0, ka, pair_bits)
    return bpb, nw, ring_bits, widths, s_end


def pack_trellis_frac_torch(
    encoded: torch.Tensor,
    ka: int,
    mask: int = EXL3_HALF_RATE_MASK,
) -> torch.Tensor:
    """Pure-Torch half-rate trellis packer matching ``pack_trellis_frac`` bit-for-bit."""
    if encoded.ndim != 3 or encoded.shape[2] != 256 or encoded.dtype != torch.int16:
        raise ValueError("pack_trellis_frac_torch requires int16 [rows, cols, 256] tensor")
    device = encoded.device
    bpb, nw, _ring_bits, widths, s_end = _half_rate_positions(ka, mask, device)
    rows, cols, _ = encoded.shape
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols, bpb), dtype=torch.int16, device=device)

    starts = s_end - widths
    wi = starts >> 5
    o = starts & 31
    sym_mask = (1 << widths) - 1
    vals = (encoded.to(torch.int64) & 0xFFFF) & sym_mask  # [rows, cols, 256]

    flat_vals = vals.reshape(-1, 256)
    num_tiles = flat_vals.shape[0]
    u32 = torch.zeros((num_tiles, nw), dtype=torch.int64, device=device)

    fits = (o + widths) <= 32
    spill = (o + widths - 32).clamp_min(0)
    shift_fits = (32 - o - widths).clamp_min(0)

    hi_contrib = torch.where(fits, flat_vals << shift_fits, flat_vals >> spill)
    u32.scatter_add_(1, wi.unsqueeze(0).expand(num_tiles, -1), hi_contrib)

    cross_mask = ~fits
    if bool(cross_mask.any()):
        wi_next = wi[cross_mask] + 1
        sp = spill[cross_mask]
        lo_contrib = (flat_vals[:, cross_mask] & ((1 << sp) - 1)) << (32 - sp)
        u32.scatter_add_(1, wi_next.unsqueeze(0).expand(num_tiles, -1), lo_contrib)

    lo16 = (u32 & 0xFFFF).to(torch.uint16).view(torch.int16)
    hi16 = ((u32 >> 16) & 0xFFFF).to(torch.uint16).view(torch.int16)
    return torch.stack((lo16, hi16), dim=-1).reshape(rows, cols, bpb).contiguous()


def unpack_trellis_frac_torch(
    packed: torch.Tensor,
    ka: int,
    mask: int = EXL3_HALF_RATE_MASK,
) -> torch.Tensor:
    """Pure-Torch half-rate trellis unpacker matching ``unpack_trellis_frac`` bit-for-bit."""
    if packed.ndim != 3 or packed.dtype != torch.int16:
        raise ValueError("unpack_trellis_frac_torch requires int16 [rows, cols, 16*KA+8] tensor")
    device = packed.device
    bpb, nw, ring_bits, _widths, s_end = _half_rate_positions(ka, mask, device)
    if packed.shape[2] != bpb:
        raise ValueError(f"Expected packed width {bpb} for KA={ka}, got {packed.shape[2]}")
    rows, cols, _ = packed.shape
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols, 256), dtype=torch.int16, device=device)

    words16 = packed.to(torch.int64) & 0xFFFF
    pairs = words16.reshape(rows, cols, nw, 2)
    u32 = (pairs[..., 1] << 16) | pairs[..., 0]

    starts = (s_end - 16) % ring_bits
    wi = starts >> 5
    wn = (wi + 1) % nw
    o = starts & 31

    a = u32[..., wi]
    b = u32[..., wn]
    in_one = (a >> (16 - o).clamp_min(0)) & 0xFFFF
    split_shift = (o - 16).clamp_min(0)
    hi_bits = (a & ((1 << (32 - o).clamp(1, 31)) - 1)) << split_shift
    lo_bits = b >> (48 - o).clamp_max(31)
    codes = torch.where(o <= 16, in_one, (hi_bits | lo_bits) & 0xFFFF)
    return codes.to(torch.uint16).view(torch.int16).contiguous()


def decode_mul1_lut(device: torch.device) -> torch.Tensor:
    """Exact IEEE-754 float16 LUT for all 65,536 MUL1 codebook states."""
    states = torch.arange(65536, dtype=torch.int64, device=device)
    raw = (states * 0x83DCD12D) & 0xFFFFFFFF
    byte_sum = (raw & 0xFF) + ((raw >> 8) & 0xFF) + ((raw >> 16) & 0xFF) + ((raw >> 24) & 0xFF)
    acc = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16).to(torch.float64)
    scale = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
    bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
    return (acc * scale + bias).to(torch.float16).contiguous()


def reconstruct_frac_torch(
    packed: torch.Tensor,
    ka: int,
    mask: int = EXL3_HALF_RATE_MASK,
) -> torch.Tensor:
    """Pure-Torch half-rate MUL1 weight reconstruction matching ``reconstruct_frac`` bit-for-bit."""
    codes = unpack_trellis_frac_torch(packed, ka, mask).to(torch.int64) & 0xFFFF
    lut = decode_mul1_lut(packed.device)
    decoded = lut[codes]  # [rows, cols, 256], float16
    rows, cols, _ = decoded.shape
    if rows == 0 or cols == 0:
        return torch.empty((rows * 16, cols * 16), dtype=torch.float16, device=packed.device)
    # Invert tensor-core tile permutation to [rows*16, cols*16].
    return (
        decoded.reshape(rows, cols, 8, 4, 2, 2, 2)
        .permute(0, 5, 3, 6, 1, 4, 2)
        .reshape(rows * 16, cols * 16)
        .contiguous()
    )


class TrellisCodebook(Codebook):
    def __init__(
        self,
        name: str,
        *,
        multiplier: int | None,
        kernel_mcg: bool,
        kernel_mul1: bool,
        supported_half_rates: tuple[float, ...] = (),
    ):
        self.name = name
        self.marker_suffix = None if multiplier is None else name
        self.multiplier = multiplier
        self.kernel_mcg = kernel_mcg
        self.kernel_mul1 = kernel_mul1
        self.supported_half_rates = tuple(float(b) for b in supported_half_rates)

    def supports(self, bits: int | float) -> bool:
        if isinstance(bits, bool) or not isinstance(bits, (int, float)):
            return False
        if bits in range(1, 9):
            return True
        return float(bits) in self.supported_half_rates

    def tile_width(self, bits: int | float) -> int:
        if not self.supports(bits):
            raise ValueError(f"EXL3 codebook `{self.name}` does not support K={bits!r}")
        return trellis_tile_words(bits)

    def marker(self, bits: int | float) -> tuple[str, int] | None:
        # The multipliers are locked, so the value is never read at inference;
        # the tensor's presence selects the codebook per individual tensor.
        return None if self.multiplier is None else (self.marker_suffix, self.multiplier)

    def encode_tiles(
        self,
        tiles: torch.Tensor,
        bits: int | float,
        workspace: TileWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .. import quantize as shared

        shared._quantize_tiles_with_workspace(
            tiles, workspace.values, workspace.indices, bits, self.kernel_mcg, self.kernel_mul1
        )
        return workspace.values, workspace.indices

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each:
        the shared body with the block LDLQ of compatible matrices in lockstep."""
        from .. import quantize as shared

        return shared.quantize_trellis_many(entries, return_weight_q, verbose = verbose)

    def reconstruct(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        from .. import quantize as shared

        trellis = tensors["trellis"]
        suh = tensors["suh"]
        svh = tensors["svh"]
        if (
            trellis.ndim != 3
            or suh.ndim != 1
            or svh.ndim != 1
            or suh.numel() != trellis.shape[0] * 16
            or svh.numel() != trellis.shape[1] * 16
        ):
            raise ValueError("EXL3 reconstruction received inconsistent tensor geometry")
        bits = bits_from_trellis_words(
            int(trellis.shape[-1]),
            allow_half_rate=bool(self.supported_half_rates),
        )
        if not self.supports(bits):
            raise ValueError(f"EXL3 codebook `{self.name}` does not support K={bits!r}")

        target = torch.device(device)
        packed = trellis.to(device=target, non_blocking=True).contiguous()
        fk = frac_k(bits)
        if fk is not None:
            if target.type == "cuda":
                reconstructed = torch.empty(
                    (suh.numel(), svh.numel()),
                    dtype=torch.float16,
                    device=target,
                )
                shared.ext.reconstruct_frac(
                    reconstructed, packed, fk[0], fk[1], self.kernel_mcg, self.kernel_mul1
                )
            else:
                reconstructed = reconstruct_frac_torch(packed, fk[0], fk[1])
        else:
            reconstructed = torch.empty(
                (suh.numel(), svh.numel()),
                dtype=torch.float16,
                device=target,
            )
            shared.ext.reconstruct(reconstructed, packed, int(bits), self.kernel_mcg, self.kernel_mul1)
        reconstructed = shared.preapply_had_l(reconstructed, shared.had_k)
        reconstructed *= suh.to(device=target, dtype=torch.float16).unsqueeze(1)
        reconstructed = shared.preapply_had_r(reconstructed, shared.had_n)
        reconstructed *= svh.to(device=target, dtype=torch.float16).unsqueeze(0)
        return reconstructed.to(dtype=dtype)
