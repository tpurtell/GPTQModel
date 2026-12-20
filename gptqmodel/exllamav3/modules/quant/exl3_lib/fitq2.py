# SPDX-License-Identifier: Apache-2.0
#
# FITQ 2.0 native encoder interface, decoder, dead-output policy, and safetensors container writer.
# Conforms to FORMAT_2_DEV.md (input-major 16x16 tiles, row-major in-tile placement p = 16*n + k,
# planar coarse/fine streams for all 15 trellis codes fq0p5..fq6, raw row-major uint8 [N, K] for plain8,
# 128-wide Sylvester Hadamard input/output rotations with LSB-first packed 1-bit sign streams,
# canonical fitq_manifest.json with float-free weights_sha256 and signature, 256B tensor alignment,
# and 16 KiB shard alignment).

from __future__ import annotations

from copy import deepcopy
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from . import fitq

SNAPSHOT = "2.0-dev"
TILE_ORDER = "input_major"
MANIFEST = "fitq_manifest.json"
INDEX = "model.safetensors.index.json"
ALIGN = 256
SHARD_ALIGN = 16384
ROTATION = 128
A8_BLOCK_DEFAULT = 128
DEAD_OUTPUT_ABSMAX = 1e-30

QUANTIZATION_CONFIG: dict[str, str] = {
    "quant_method": "fitq",
    "version": SNAPSHOT,
    "tile_order": TILE_ORDER,
    "manifest": MANIFEST,
}
SHARD_METADATA: dict[str, str] = {
    "format": "fitq",
    "version": SNAPSHOT,
    "tile_order": TILE_ORDER,
    "manifest": MANIFEST,
}

V1_FORBIDDEN_CODES: frozenset[str] = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

# Canonical 16-code FITQ 2.0 ladder supported by GPT-QModel's fast CUDA/Torch encoders (the codes below 2 bits
# have 16 steps of 16 values, 32 steps of 8 or, fq1p75, 64 steps of 4 per tile).
V2_CODES: dict[str, dict[str, Any]] = {
    "fq0p5":  {"internal": fitq.FQ0P5,  "bits": 0.5,  "words": 4,  "centre": 1.5,   "unit_bits": 0x3F40BFF2},
    "fq0p75": {"internal": fitq.FQ0P75, "bits": 0.75, "words": 6,  "centre": 1.0,   "unit_bits": 0x3FA43882},
    "fq1":    {"internal": fitq.FQ1,    "bits": 1,    "words": 8,  "centre": 7.5,   "unit_bits": 0x3E56958A},
    "fq1p25": {"internal": fitq.FQ1P25, "bits": 1.25, "words": 10, "centre": 15.0,  "unit_bits": 0x3E18AD25},
    "fq1p5":  {"internal": fitq.FQ1P5,  "bits": 1.5,  "words": 12, "centre": 15.0,  "unit_bits": 0x3E19EED5},
    "fq1p75": {"internal": fitq.FQ1P75, "bits": 1.75, "words": 14, "centre": 15.0,  "unit_bits": 0x3E24ED9B},
    "fq2":    {"internal": fitq.FQ2,    "bits": 2,   "words": 16, "centre": 22.5,  "unit_bits": 0x3E004030},
    "fq2p5":  {"internal": fitq.Q3K2P5, "bits": 2.5, "words": 20, "centre": 22.5,  "unit_bits": 0x3E05617A},
    "fq3":    {"internal": fitq.FQ3,    "bits": 3,   "words": 24, "centre": 19.0,  "unit_bits": 0x3E18A01C},
    "fq3p5":  {"internal": fitq.Q2K3P5, "bits": 3.5, "words": 28, "centre": 21.0,  "unit_bits": 0x3E14F4B8},
    "fq4":    {"internal": fitq.T4,     "bits": 4,   "words": 32, "centre": 28.5,  "unit_bits": 0x3DF62ACF},
    "fq4p5":  {"internal": fitq.Q3K4P5, "bits": 4.5, "words": 36, "centre": 28.5,  "unit_bits": 0x3DFCE181},
    "fq5":    {"internal": fitq.Q3K5,   "bits": 5,   "words": 40, "centre": 114.5, "unit_bits": 0x3D073D59},
    "fq5p5":  {"internal": fitq.Q3K5P5, "bits": 5.5, "words": 44, "centre": 97.5,  "unit_bits": 0x3D1DDC2B},
    "fq6":    {"internal": fitq.Q4K6,   "bits": 6,   "words": 48, "centre": 120.0, "unit_bits": 0x3D116618},
    "plain8": {"internal": fitq.PLAIN8, "bits": 8,   "words": 0,  "centre": 128.0, "unit_bits": None},
}
PACKED_V2_CODES: tuple[str, ...] = tuple(k for k in V2_CODES if k != "plain8")
ALL_V2_CODES: tuple[str, ...] = tuple(V2_CODES)
INTERNAL_TO_V2_CODE: dict[str, str] = {spec["internal"].name: name for name, spec in V2_CODES.items()}
WIDTH_TO_V2_CODE: dict[int | float, str] = {spec["bits"]: name for name, spec in V2_CODES.items()}

SAFETENSORS_ITEM_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.uint16: "U16",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int32: "I32",
    torch.uint32: "U32",
    torch.float32: "F32",
    torch.int64: "I64",
    torch.uint64: "U64",
    torch.float64: "F64",
}
if hasattr(torch, "float8_e4m3fn"):
    _TORCH_TO_ST_DTYPE[torch.float8_e4m3fn] = "F8_E4M3"
if hasattr(torch, "float8_e5m2"):
    _TORCH_TO_ST_DTYPE[torch.float8_e5m2] = "F8_E5M2"

_NP_TO_ST_DTYPE: dict[np.dtype, str] = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("<u2"): "U16",
    np.dtype("<i2"): "I16",
    np.dtype("<f2"): "F16",
    np.dtype("<u4"): "U32",
    np.dtype("<i4"): "I32",
    np.dtype("<f4"): "F32",
    np.dtype("<u8"): "U64",
    np.dtype("<i8"): "I64",
    np.dtype("<f8"): "F64",
}
_ALIGNED_PART_FIELDS: frozenset[str] = frozenset({"streams", "u8", "s_row", "scale"})


# --------------------------------------------------------------------------------------------- code lookup
def v2_code_name(code_or_bits: Any) -> str:
    """Resolve a FITQ 2.0 code name (`fq0p5`..`fq6`, `plain8`), internal name (`fitq_t4`..), code object,
    or width (`0.5`, `0.75`, .., `8`) to its canonical FITQ 2.0 name. Refuses illegal v1 names (`t2`..`t6`)."""
    if isinstance(code_or_bits, str):
        if code_or_bits in V1_FORBIDDEN_CODES:
            raise ValueError(f"FITQ 1.0 code {code_or_bits!r} is illegal in FITQ 2.0 (use {ALL_V2_CODES})")
        if code_or_bits in V2_CODES:
            return code_or_bits
        if code_or_bits in INTERNAL_TO_V2_CODE:
            return INTERNAL_TO_V2_CODE[code_or_bits]
        raise ValueError(f"unknown FITQ 2.0 code {code_or_bits!r}; expected one of {ALL_V2_CODES}")
    if isinstance(code_or_bits, (int, float)) and not isinstance(code_or_bits, bool):
        key = fitq.width_key(code_or_bits)
        if key not in WIDTH_TO_V2_CODE:
            raise ValueError(f"unsupported FITQ 2.0 bit width {code_or_bits!r}; expected {sorted(WIDTH_TO_V2_CODE)}")
        return WIDTH_TO_V2_CODE[key]
    name = getattr(code_or_bits, "name", None)
    if isinstance(name, str) and name in INTERNAL_TO_V2_CODE:
        return INTERNAL_TO_V2_CODE[name]
    raise ValueError(f"unsupported FITQ 2.0 code descriptor {code_or_bits!r}")


def internal_code(code_or_bits: Any):
    """Map a FITQ 2.0 code name/width/object to the internal `fitq.py` code instance."""
    return V2_CODES[v2_code_name(code_or_bits)]["internal"]


def unit_value(code_or_bits: Any) -> float | None:
    """Exact normative FP32 unit value (as Python float) for a packed FITQ 2.0 code, or None for plain8."""
    name = v2_code_name(code_or_bits)
    ub = V2_CODES[name]["unit_bits"]
    if ub is None:
        return None
    return float(struct.unpack(">f", struct.pack(">I", ub))[0])


def unit_hex(code_or_bits: Any) -> str | None:
    """8-hex-digit big-endian IEEE 754 binary32 unit string for a packed FITQ 2.0 code, or None for plain8."""
    name = v2_code_name(code_or_bits)
    ub = V2_CODES[name]["unit_bits"]
    return None if ub is None else f"{ub:08x}"


# --------------------------------------------------------------------------------------------- sign packing & sharing
def pack_signs(signs: torch.Tensor | np.ndarray) -> np.ndarray:
    """Pack a 1D `+-1` sign vector of length `n` into FITQ 2.0 LSB-first `uint32[(n + 31) // 32]`.
    Bit 1 means multiply by -1; bit 0 means multiply by +1; unused high bits in the final word are 0."""
    arr = signs.detach().cpu().numpy() if isinstance(signs, torch.Tensor) else np.asarray(signs)
    flat = arr.reshape(-1)
    n = int(flat.size)
    if n <= 0:
        raise ValueError("pack_signs expects a non-empty sign vector")
    if not np.all((flat == 1) | (flat == -1)):
        raise ValueError("FITQ 2.0 signs must be strictly +-1 (zero signs cannot be encoded in 1-bit sign streams)")
    neg = (flat == -1)
    nw = (n + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint32)
    padded[:n] = neg.astype(np.uint32)
    bit_pos = np.arange(32, dtype=np.uint32)
    words = (padded.reshape(nw, 32) << bit_pos[None, :]).sum(axis=1, dtype=np.uint32)
    return np.ascontiguousarray(words, dtype="<u4")


def unpack_signs(words: torch.Tensor | np.ndarray, n: int) -> np.ndarray:
    """Unpack FITQ 2.0 LSB-first `uint32` sign words into `float64[n]` of `+-1.0`.
    Refuses non-zero unused high bits when `n % 32 != 0`."""
    if n <= 0:
        raise ValueError(f"sign vector length must be positive, got {n}")
    arr = words.detach().cpu().numpy() if isinstance(words, torch.Tensor) else np.asarray(words)
    if arr.dtype == np.int32:
        arr = arr.view(np.uint32)
    elif arr.dtype != np.uint32:
        raise ValueError(f"packed signs must be uint32 (or int32 view), got {arr.dtype}")
    w = np.ascontiguousarray(arr, dtype="<u4").reshape(-1)
    nw = (n + 31) // 32
    if w.size != nw:
        raise ValueError(f"expected {nw} uint32 sign words for n={n}, got {w.size}")
    if n % 32 and (int(w[-1]) >> (n % 32)) != 0:
        raise ValueError("unused high bits in packed FITQ 2.0 sign words must be zero")
    idx = np.arange(n, dtype=np.int64)
    bits = (w[idx // 32] >> np.uint32(idx % 32)) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float64)


def sign_in_record_name(layer: int, stack: str, k: int) -> str:
    """Canonical C8-compatible shared input sign record name (`L<l>.in.<stack>.k<K>`)."""
    if not isinstance(stack, str) or not stack:
        raise ValueError("stack must be a non-empty string")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return f"L{int(layer)}.in.{stack}.k{k}"


def derive_sign_in(key: str, k: int, *, seed: int = 787) -> torch.Tensor:
    """Deterministic `+-1` float32 `[k]` input signs derived purely from `(key, k, seed)` via SHA-256.
    Device-independent (identical on CPU, SM120, SM121, and across distinct Hessians)."""
    if not isinstance(key, str) or not key:
        raise ValueError("sign_in key must be a non-empty string")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    nbytes = (k + 7) // 8
    raw = bytearray()
    counter = 0
    prefix = f"fitq2.sign_in|{int(seed)}|{k}|{key}|".encode("utf-8")
    while len(raw) < nbytes:
        raw.extend(hashlib.sha256(prefix + struct.pack("<I", counter)).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(raw[:nbytes], dtype=np.uint8), bitorder="little")[:k]
    vals = np.where(bits != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(vals)


# --------------------------------------------------------------------------------------------- data records
@dataclass(frozen=True)
class LinearRecord:
    """One FITQ 2.0 encoded matrix in native 2.0 order, matching MCQ C8's ``LinearRecord`` contract.

    - ``code``: canonical FITQ 2.0 code name (`fq0p5`..`fq6`, `plain8`).
    - ``shape``: ``(N, K)`` output-by-input dimensions.
    - ``s_row``: ``float32 [N]``, finite normal positive values.
    - ``sign_in``: ``uint32 [(K + 31) // 32]`` LSB-first input signs (or None only when ``rot_in == 1``).
    - ``out_signs``: ``uint32 [(N + 31) // 32]`` LSB-first output signs (or None only when ``rot_out == 1``).
    - ``streams``: ``uint32 [K // 16, N // 16, W]`` for packed codes (None for ``plain8``).
    - ``q``: ``uint8 [N, K]`` raw row-major bytes for ``plain8`` (None for packed codes).
    - ``unit``: exact FP32 unit value for packed codes (None for ``plain8``).
    - ``effort``: encoder effort string (default ``"default"``).
    - ``dead_outputs``: sorted distinct output row indices whose source absmax <= 1e-30.
    """
    code: str
    shape: tuple[int, int]
    s_row: Any
    sign_in: Any
    out_signs: Any
    streams: Any = None
    q: Any = None
    unit: float | None = None
    effort: str = "default"
    dead_outputs: tuple[int, ...] = ()


# --------------------------------------------------------------------------------------------- decode & unrotation
def _fwht_f64(x: np.ndarray, block: int) -> np.ndarray:
    """Exact FP64 Sylvester Hadamard transform along the last axis (`FORMAT_2_DEV.md` §1.3 / §7.1)."""
    if block == 1:
        return x
    if block < 1 or (block & (block - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2 >= 1, got {block}")
    m, n = x.shape
    if n % block != 0:
        raise ValueError(f"axis length {n} is not divisible by Hadamard block size {block}")
    y = x.reshape(m, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(m, n // block, block // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(block)


def _check_s_row_normal_f32(s_row: np.ndarray, n: int, *, label: str = "s_row") -> np.ndarray:
    sr = np.ascontiguousarray(s_row, dtype="<f4").reshape(-1)
    if sr.size != n:
        raise ValueError(f"{label}: expected {n} float32 row scales, got {sr.size}")
    u = sr.view("<u4")
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    sign = (u >> np.uint32(31)) & np.uint32(1)
    if np.any(exp == 0xFF):
        raise ValueError(f"{label}: non-finite (NaN/Inf) float32 row scale")
    if np.any(exp == 0):
        raise ValueError(f"{label}: zero or subnormal float32 row scale")
    if np.any(sign != 0):
        raise ValueError(f"{label}: negative float32 row scale")
    return sr


def reconstruct_rotated(
    streams_or_q: torch.Tensor | np.ndarray,
    s_row: torch.Tensor | np.ndarray,
    code: Any,
    *,
    unit: float | None = None,
) -> torch.Tensor | np.ndarray:
    """Decode FITQ 2.0 ``streams`` (`uint32`/`int32` `[K/16, N/16, W]` or `int16 [K/16, N/16, 2*W]`) or
    ``plain8`` ``q`` (`uint8 [N, K]`) plus FP32 ``s_row [N]`` into the rotated FP32 matrix ``W~ [N, K]``.

    Compatible directly with C8's ``fitq2_verify.verify(..., fork_decode=fitq2.reconstruct_rotated)``.
    Returns a ``numpy.ndarray`` if ``streams_or_q`` is a NumPy array, or a ``torch.Tensor`` if it is a Torch tensor.
    """
    is_numpy = not isinstance(streams_or_q, torch.Tensor)
    v2_name = v2_code_name(code)
    icode = V2_CODES[v2_name]["internal"]

    if is_numpy:
        arr = np.asarray(streams_or_q)
        if not arr.flags.writeable:
            arr = arr.copy()
        if v2_name == "plain8":
            t_in = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8))
        elif arr.dtype == np.uint32:
            t_in = torch.from_numpy(np.ascontiguousarray(arr, dtype="<u4").view(np.int32))
        elif arr.dtype in (np.int32, np.int16):
            t_in = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            raise ValueError(f"{v2_name}: unsupported streams dtype {arr.dtype}")
    else:
        t_in = streams_or_q

    if not isinstance(s_row, torch.Tensor):
        sr_np = np.ascontiguousarray(s_row, dtype="<f4")
        if not sr_np.flags.writeable:
            sr_np = sr_np.copy()
        t_sr = torch.from_numpy(sr_np)
    else:
        t_sr = s_row
    t_sr = t_sr.to(device=t_in.device, dtype=torch.float32).reshape(-1)

    if v2_name == "plain8":
        if t_in.dtype != torch.uint8 or t_in.ndim != 2:
            raise ValueError(f"plain8 expects uint8 [N, K], got {t_in.dtype} {tuple(t_in.shape)}")
        if t_sr.numel() != t_in.shape[0]:
            raise ValueError(f"plain8 s_row length {t_sr.numel()} != N={t_in.shape[0]}")
        out = (t_in.to(torch.float32) - 128.0) * t_sr[:, None]
    else:
        if t_in.ndim != 3:
            raise ValueError(f"{v2_name} expects 3D streams [K/16, N/16, W], got {tuple(t_in.shape)}")
        expected_w = V2_CODES[v2_name]["words"]
        if t_in.dtype in (torch.uint32, torch.int32):
            if int(t_in.shape[2]) != expected_w:
                raise ValueError(f"{v2_name} expects {expected_w} u32 words/tile, got {int(t_in.shape[2])}")
        elif t_in.dtype == torch.int16:
            if int(t_in.shape[2]) != 2 * expected_w:
                raise ValueError(f"{v2_name} expects {2 * expected_w} int16/tile, got {int(t_in.shape[2])}")
        else:
            raise ValueError(f"{v2_name}: unsupported streams dtype {t_in.dtype}")
        if t_sr.numel() != int(t_in.shape[1]) * 16:
            raise ValueError(f"{v2_name} s_row length {t_sr.numel()} != N={int(t_in.shape[1]) * 16}")

        if unit is not None and float(np.float32(unit)) != float(np.float32(icode.unit)):
            # Non-default unit (e.g. custom upstream test vectors): exact FP32 value arithmetic.
            u_f32 = float(np.float32(unit))
            codes = fitq._untile(fitq.decode_tiles(t_in, icode)).to(torch.float32)
            out_kn = ((codes - icode.centre) * torch.tensor(u_f32, dtype=torch.float32, device=t_in.device)) * t_sr[None, :]
        else:
            out_kn = fitq.reconstruct_rotated(t_in, t_sr, icode)
        out = out_kn.T.contiguous()

    return out.detach().cpu().numpy() if is_numpy else out


def reconstruct_unrotated(
    streams_or_q: torch.Tensor | np.ndarray,
    s_row: torch.Tensor | np.ndarray,
    code: Any,
    *,
    sign_in: torch.Tensor | np.ndarray | None = None,
    out_signs: torch.Tensor | np.ndarray | None = None,
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
    unit: float | None = None,
) -> np.ndarray:
    """Full FITQ 2.0 unrotation (`FORMAT_2_DEV.md` §1.3 / §7.2): decode rotated FP32 `W~ [N, K]`,
    then apply `W = diag(s_out) H_{rot_out} W~ H_{rot_in} diag(s_in)` in FP64 and round ONCE to FP32."""
    rot = reconstruct_rotated(streams_or_q, s_row, code, unit=unit)
    rot_np = rot.detach().cpu().numpy() if isinstance(rot, torch.Tensor) else np.asarray(rot, dtype=np.float32)
    n, k = rot_np.shape
    if (rot_in == 1) != (sign_in is None):
        raise ValueError(f"sign_in must be omitted iff rot_in == 1 (got rot_in={rot_in}, sign_in is {'None' if sign_in is None else 'set'})")
    if (rot_out == 1) != (out_signs is None):
        raise ValueError(f"out_signs must be omitted iff rot_out == 1 (got rot_out={rot_out}, out_signs is {'None' if out_signs is None else 'set'})")

    x = rot_np.astype(np.float64)
    if rot_in > 1:
        s_in = unpack_signs(sign_in, k)
        x = _fwht_f64(x, rot_in)
        x *= s_in[None, :]
    if rot_out > 1:
        s_out = unpack_signs(out_signs, n)
        x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), rot_out).T)
        x *= s_out[:, None]
    return np.ascontiguousarray(x.astype(np.float32))


def verify_dead_outputs(
    record: LinearRecord,
    *,
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
) -> None:
    """Verify via independent FP64 unrotation that every row in ``record.dead_outputs`` reconstructs to
    exact ``0.0`` in the original basis (C8 ``_require_zero_rows`` invariant). Raises ``ValueError`` if not."""
    if not record.dead_outputs:
        return
    n, k = record.shape
    dead = sorted(set(int(r) for r in record.dead_outputs))
    if any(r < 0 or r >= n for r in dead):
        raise ValueError(f"dead_outputs indices out of range for N={n}: {dead[:8]}")
    # Only unrotate the affected rot_out-sized row blocks for O(affected_blocks) verification speed!
    blocks = sorted({r // rot_out for r in dead})
    s_row_np = record.s_row.detach().cpu().numpy() if isinstance(record.s_row, torch.Tensor) else np.asarray(record.s_row, dtype=np.float32)
    sign_in_vec = unpack_signs(record.sign_in, k) if rot_in > 1 else None
    out_signs_vec = unpack_signs(record.out_signs, n) if rot_out > 1 else None

    if record.code == "plain8":
        q_np = record.q.detach().cpu().numpy() if isinstance(record.q, torch.Tensor) else np.asarray(record.q, dtype=np.uint8)
        for blk in blocks:
            lo, hi = blk * rot_out, (blk + 1) * rot_out
            rot_blk = (q_np[lo:hi].astype(np.float32) - 128.0) * s_row_np[lo:hi, None]
            x = rot_blk.astype(np.float64)
            if rot_in > 1:
                x = _fwht_f64(x, rot_in) * sign_in_vec[None, :]
            if rot_out > 1:
                x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), rot_out).T) * out_signs_vec[lo:hi, None]
            orig_blk = x.astype(np.float32)
            bad = [r for r in dead if lo <= r < hi and not np.all(orig_blk[r - lo] == 0.0)]
            if bad:
                max_abs = float(np.max(np.abs(orig_blk[[r - lo for r in bad]])))
                raise ValueError(
                    f"dead output rows {bad[:8]} in plain8 projection fail exact-zero reconstruction "
                    f"(max abs {max_abs:.3e}); FITQ 2.0 1-bit out_signs cannot mask non-zero leakage inside a live {rot_out}-block"
                )
    else:
        st_np = record.streams.detach().cpu().numpy() if isinstance(record.streams, torch.Tensor) else np.asarray(record.streams)
        for blk in blocks:
            lo, hi = blk * rot_out, (blk + 1) * rot_out
            t_lo, t_hi = lo // 16, hi // 16
            rot_blk = reconstruct_rotated(st_np[:, t_lo:t_hi, :], s_row_np[lo:hi], record.code, unit=record.unit)
            x = rot_blk.astype(np.float64)
            if rot_in > 1:
                x = _fwht_f64(x, rot_in) * sign_in_vec[None, :]
            if rot_out > 1:
                x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), rot_out).T) * out_signs_vec[lo:hi, None]
            orig_blk = x.astype(np.float32)
            bad = [r for r in dead if lo <= r < hi and not np.all(orig_blk[r - lo] == 0.0)]
            if bad:
                max_abs = float(np.max(np.abs(orig_blk[[r - lo for r in bad]])))
                raise ValueError(
                    f"dead output rows {bad[:8]} in {record.code} projection fail exact-zero reconstruction "
                    f"(max abs {max_abs:.3e}); trellis code {record.code} cannot represent exact zero"
                )


def _check_dead_outputs_policy(
    dead_outputs: tuple[int, ...],
    code_name: str,
    n: int,
    rot_out: int,
    *,
    allow_inexact_dead_outputs: bool,
) -> list[tuple[int, int]]:
    """Validate dead outputs before packing; return list of full dead ``[lo, hi)`` ``rot_out``-blocks for ``plain8``.

    Exhaustive reachability proves no 64-step tail-biting tile of the trellis codes `fq2`..`fq6` (including `fq6`)
    can decode to all zero; the codes below 2 bits are refused the same way (FITQ 2.0 1-bit out_signs cannot encode a
    zero sign), and on `plain8` an isolated dead row inside a live `rot_out`-block
    receives Hadamard-mixed quantization error. Only full dead `rot_out`-blocks on `plain8` reconstruct to exact 0.0.
    """
    if not dead_outputs:
        return []
    dead_set = set(dead_outputs)
    full_dead_blocks: list[tuple[int, int]] = []
    partial_dead_rows: list[int] = []
    for lo in range(0, n, rot_out):
        hi = lo + rot_out
        in_blk = [r for r in range(lo, hi) if r in dead_set]
        if not in_blk:
            continue
        if len(in_blk) == rot_out:
            full_dead_blocks.append((lo, hi))
        else:
            partial_dead_rows.extend(in_blk)

    if code_name != "plain8":
        if not allow_inexact_dead_outputs:
            raise ValueError(
                f"refusing to pack {code_name} projection with {len(dead_outputs)} dead output row(s) "
                f"(first: {list(dead_outputs[:8])}): trellis code tiles do not decode dead rows to exact 0.0 "
                f"and FITQ 2.0 1-bit out_signs cannot encode zero signs"
            )
        return []

    if partial_dead_rows:
        if not allow_inexact_dead_outputs:
            raise ValueError(
                f"refusing to pack plain8 projection with {len(partial_dead_rows)} dead output row(s) inside "
                f"live {rot_out}-row rotation block(s) (first: {partial_dead_rows[:8]}): rot_out={rot_out} mixes "
                f"live-row quantization error into the dead row"
            )
        return full_dead_blocks

    return full_dead_blocks


# --------------------------------------------------------------------------------------------- encoder entry points
def _packed_to_linear_record(
    packed: Mapping[str, torch.Tensor],
    quant_args: Mapping[str, Any],
    code_name: str,
    shape: tuple[int, int],
    *,
    effort: str,
    rot_in: int,
    rot_out: int,
    full_dead_blocks: Sequence[tuple[int, int]],
    allow_inexact_dead_outputs: bool,
) -> LinearRecord:
    n, k = shape
    dead_outputs = tuple(int(r) for r in quant_args.get("dead_outputs", ()))
    su_1d = packed["suh"].detach().cpu().to(torch.float32).reshape(k)
    sv_signs_raw = quant_args.get("_fitq_sv_signs")
    if sv_signs_raw is not None:
        sv_1d = sv_signs_raw.detach().cpu().to(torch.float32).reshape(n).clone()
    else:
        sv_1d = packed["svh"].detach().cpu().to(torch.float32).reshape(n).clone()

    # Canonicalize full dead rot_out-blocks on plain8: q=128, s_row=SCALE_FLOOR, out_signs=+1.
    s_row = np.ascontiguousarray(packed["fitq_srow"].detach().cpu().numpy(), dtype="<f4").reshape(n)
    if code_name == "plain8":
        q_arr = np.ascontiguousarray(packed["trellis"].detach().cpu().numpy(), dtype=np.uint8)
        if q_arr.shape != (n, k):
            raise ValueError(f"plain8 packed shape {q_arr.shape} != expected {(n, k)}")
        for lo, hi in full_dead_blocks:
            q_arr[lo:hi, :] = 128
            s_row[lo:hi] = np.float32(fitq.SCALE_FLOOR)
            sv_1d[lo:hi] = 1.0
        streams_arr = None
    else:
        tr = packed["trellis"].detach().cpu().contiguous()
        w_per_tile = V2_CODES[code_name]["words"]
        streams_arr = np.ascontiguousarray(tr.view(torch.int32).numpy().view("<u4")).reshape(k // 16, n // 16, w_per_tile)
        q_arr = None

    _check_s_row_normal_f32(s_row, n)
    sign_in_w = pack_signs(su_1d) if rot_in > 1 else None
    out_signs_w = pack_signs(sv_1d) if rot_out > 1 else None

    rec = LinearRecord(
        code=code_name,
        shape=(n, k),
        s_row=s_row,
        sign_in=sign_in_w,
        out_signs=out_signs_w,
        streams=streams_arr,
        q=q_arr,
        unit=unit_value(code_name),
        effort=str(effort),
        dead_outputs=dead_outputs,
    )
    if dead_outputs and not allow_inexact_dead_outputs:
        verify_dead_outputs(rec, rot_in=rot_in, rot_out=rot_out)
    return rec


def _prepare_encode_entry(
    weight: torch.Tensor,
    H_data: dict,
    code: Any,
    *,
    seed: int,
    sigma_reg: float,
    device: torch.device | str | None,
    keep: int | None,
    effort: str,
    rot_in: int,
    rot_out: int,
    sign_in: torch.Tensor | np.ndarray | None,
    sign_in_key: str | None,
    allow_inexact_dead_outputs: bool,
    su_cache: dict[tuple[str, int, int], torch.Tensor] | None = None,
    default_shared_raw_key: Any = None,
):
    code_name = v2_code_name(code)
    icode = V2_CODES[code_name]["internal"]
    if weight.ndim != 2:
        raise ValueError(f"expected 2D [N, K] weight, got {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n <= 0 or k <= 0 or n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"FITQ 2.0 matrices must be 128-aligned [N, K], got {(n, k)}")
    if rot_in != ROTATION or rot_out != ROTATION:
        raise ValueError(f"FITQ 2.0 requires rot_in=rot_out={ROTATION} (TJ Ask #327), got ({rot_in}, {rot_out})")

    target_dev = torch.device(device) if device is not None else weight.device
    w_kn = weight.to(device=target_dev, dtype=torch.float32).T.contiguous()
    dead_mask = (w_kn.abs().amax(dim=0) <= DEAD_OUTPUT_ABSMAX)
    dead_outputs = tuple(int(i) for i in dead_mask.nonzero(as_tuple=False).flatten().tolist())
    full_dead_blocks = _check_dead_outputs_policy(
        dead_outputs, code_name, n, rot_out, allow_inexact_dead_outputs=allow_inexact_dead_outputs
    )
    # Zero any sub-threshold (<1e-30) entries in full dead plain8 blocks before rotation so exact-zero holds.
    for lo, hi in full_dead_blocks:
        w_kn[:, lo:hi].zero_()

    su_override = None
    if sign_in is not None:
        if isinstance(sign_in, torch.Tensor) and sign_in.dtype in (torch.uint32, torch.int32) and sign_in.numel() == (k + 31) // 32:
            su_override = torch.from_numpy(unpack_signs(sign_in, k).astype(np.float32))
        elif isinstance(sign_in, np.ndarray) and sign_in.dtype in (np.uint32, np.int32) and sign_in.size == (k + 31) // 32:
            su_override = torch.from_numpy(unpack_signs(sign_in, k).astype(np.float32))
        else:
            su_t = sign_in if isinstance(sign_in, torch.Tensor) else torch.as_tensor(sign_in)
            su_override = su_t.to(dtype=torch.float32).reshape(k)
    elif sign_in_key is not None:
        cache_k = (sign_in_key, k, int(seed))
        if su_cache is not None and cache_k in su_cache:
            su_override = su_cache[cache_k]
        else:
            su_override = derive_sign_in(sign_in_key, k, seed=seed)
            if su_cache is not None:
                su_cache[cache_k] = su_override

    H_work = {
        "H": H_data["H"].to(device=target_dev, dtype=torch.float32, copy=True),
        "count": int(H_data["count"]),
        "finalized": bool(H_data.get("finalized", False)),
        "single_use": bool(H_data.get("single_use", True)),
    }
    if "_shared_raw_key" in H_data:
        H_work["_shared_raw_key"] = H_data["_shared_raw_key"]
    elif default_shared_raw_key is not None and not H_work["finalized"] and H_work["single_use"]:
        H_work["_shared_raw_key"] = default_shared_raw_key
    if "H_mean" in H_data:
        H_work["H_mean"] = H_data["H_mean"]
    if "su_scale" in H_data:
        H_work["su_scale"] = H_data["su_scale"]

    qargs: dict[str, Any] = {
        "K": V2_CODES[code_name]["bits"],
        "seed": int(seed),
        "sigma_reg": float(sigma_reg),
        "devices": [target_dev],
        "codebook": "fitq",
        "fitq_keep": int(icode.default_keep if keep is None else keep),
        "rotation": (rot_in, rot_out),
        "preserve_fitq_sv_signs": True,
    }
    if su_override is not None:
        qargs["fitq_su"] = su_override
    return w_kn, H_work, qargs, code_name, (n, k), effort, full_dead_blocks


@torch.no_grad()
def encode_projection(
    weight: torch.Tensor,
    H_data: dict,
    code: Any,
    *,
    seed: int = 787,
    sigma_reg: float = 0.025,
    device: torch.device | str | None = None,
    keep: int | None = None,
    effort: str = "default",
    rot_in: int = ROTATION,
    rot_out: int = ROTATION,
    sign_in: torch.Tensor | np.ndarray | None = None,
    sign_in_key: str | None = None,
    allow_inexact_dead_outputs: bool = False,  # diagnostics-only; Fitq2ContainerWriter always refuses inexact dead outputs
) -> tuple[LinearRecord, dict[str, Any]]:
    """Encode one native ``[N, K]`` weight matrix to a FITQ 2.0 :class:`LinearRecord` and error metrics.

    ``allow_inexact_dead_outputs=True`` is **diagnostics-only** (for measuring error on projections that contain
    dead output rows on trellis codes or isolated dead rows on ``plain8``). :class:`Fitq2ContainerWriter`
    unconditionally refuses any record whose ``dead_outputs`` fail exact-zero FP64 reconstruction.
    """
    w_kn, H_work, qargs, code_name, shape, eff, full_dead = _prepare_encode_entry(
        weight, H_data, code, seed=seed, sigma_reg=sigma_reg, device=device, keep=keep,
        effort=effort, rot_in=rot_in, rot_out=rot_out, sign_in=sign_in, sign_in_key=sign_in_key,
        allow_inexact_dead_outputs=allow_inexact_dead_outputs,
    )
    _, _, packed = fitq.quantize_fitq(w_kn, H_work, qargs, return_weight_q=False)
    rec = _packed_to_linear_record(
        packed, qargs, code_name, shape, effort=eff, rot_in=rot_in, rot_out=rot_out,
        full_dead_blocks=full_dead, allow_inexact_dead_outputs=allow_inexact_dead_outputs,
    )
    return rec, qargs["error_metrics"]


@torch.no_grad()
def encode_projections(
    specs: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | str | None = None,
    max_batch: int = fitq.MANY_MAX_BATCH,
    max_batch_bytes: int | None = None,
    allow_inexact_dead_outputs: bool = False,  # diagnostics-only; Fitq2ContainerWriter always refuses inexact dead outputs
) -> list[tuple[LinearRecord, dict[str, Any]]]:
    """Encode multiple ``[N, K]`` projections in lockstep via ``fitq.quantize_fitq_many`` (bit-identical to
    calling :func:`encode_projection` on each).

    Each spec mapping contains ``weight`` (`[N, K]`), ``H_data``, ``code``, and optional ``seed`` (787),
    ``sigma_reg`` (0.025), ``keep``, ``effort`` (``"default"``), ``rot_in`` (128), ``rot_out`` (128),
    ``sign_in``, ``sign_in_key``.

    Reuses a canonical ``custom_su`` tensor per ``(sign_in_key, K, seed)`` and tags shared raw Hessians so
    projections sharing an input Hessian and sign stream (e.g. ``q``/``k``/``v`` or ``gate``/``up``) factor
    ``H`` only once.

    ``allow_inexact_dead_outputs=True`` is **diagnostics-only** (for measuring error on dead-output projections).
    :class:`Fitq2ContainerWriter` unconditionally refuses inexact dead outputs.
    """
    if not specs:
        return []
    entries = []
    meta_list = []
    su_cache: dict[tuple[str, int, int], torch.Tensor] = {}
    for sp in specs:
        rot_in = int(sp.get("rot_in", ROTATION))
        rot_out = int(sp.get("rot_out", ROTATION))
        h_data = sp["H_data"]
        shared_raw_key = ("fitq2_H", id(h_data["H"])) if not h_data.get("finalized", False) else None
        w_kn, H_work, qargs, code_name, shape, eff, full_dead = _prepare_encode_entry(
            sp["weight"],
            h_data,
            sp["code"],
            seed=int(sp.get("seed", 787)),
            sigma_reg=float(sp.get("sigma_reg", 0.025)),
            device=sp.get("device", device),
            keep=sp.get("keep"),
            effort=str(sp.get("effort", "default")),
            rot_in=rot_in,
            rot_out=rot_out,
            sign_in=sp.get("sign_in"),
            sign_in_key=sp.get("sign_in_key"),
            allow_inexact_dead_outputs=allow_inexact_dead_outputs,
            su_cache=su_cache,
            default_shared_raw_key=shared_raw_key,
        )
        entries.append((w_kn, H_work, qargs))
        meta_list.append((qargs, code_name, shape, eff, rot_in, rot_out, full_dead))

    raw_results = fitq.quantize_fitq_many(
        entries, return_weight_q=False, max_batch=max_batch, max_batch_bytes=max_batch_bytes
    )
    out: list[tuple[LinearRecord, dict[str, Any]]] = []
    for (_, _, packed), (qargs, code_name, shape, eff, rot_in, rot_out, full_dead) in zip(raw_results, meta_list):
        rec = _packed_to_linear_record(
            packed, qargs, code_name, shape, effort=eff, rot_in=rot_in, rot_out=rot_out,
            full_dead_blocks=full_dead, allow_inexact_dead_outputs=allow_inexact_dead_outputs,
        )
        out.append((rec, qargs["error_metrics"]))
    return out


# --------------------------------------------------------------------------------------------- canonical JSON & hashes
def weights_sha256(tensor_sha256: Mapping[str, str], tensors: Mapping[str, Mapping[str, Any]]) -> str:
    """Normative FITQ 2.0 float-free, layout-invariant ``weights_sha256`` (`FORMAT_2_DEV.md` §1.2)."""
    logical: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite unit for {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    payload = json.dumps(
        {"tensor_sha256": dict(tensor_sha256), "tensors": logical},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def manifest_bytes(meta: Mapping[str, Any], tensors: Mapping[str, Mapping[str, Any]]) -> bytes:
    """Canonical ASCII ``fitq_manifest.json`` bytes with signed ``meta.signature``."""
    root = {
        "format": "FITQ",
        "version": 2,
        "tile_order": TILE_ORDER,
        "meta": {**dict(meta), "signature": "0" * 64},
        "tensors": dict(tensors),
    }
    text = json.dumps(root, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    placeholder = b'"signature":"' + b"0" * 64 + b'"'
    if text.count(placeholder) != 1:
        raise ValueError("manifest signature placeholder is not unique")
    sig = hashlib.sha256(text).hexdigest().encode("ascii")
    return text.replace(placeholder, b'"signature":"' + sig + b'"')


def config_document(source_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a copy of ``config.json`` with ``quantization_config`` set to the four FITQ 2.0 keys."""
    cfg = deepcopy(dict(source_config)) if source_config is not None else {}
    cfg["quantization_config"] = dict(QUANTIZATION_CONFIG)
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and "quantization_config" in text_cfg:
        text_cfg["quantization_config"] = dict(QUANTIZATION_CONFIG)
    return cfg


# --------------------------------------------------------------------------------------------- container writer
def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _exact_to_bytes_dtype_shape(data: torch.Tensor | np.ndarray) -> tuple[bytes, str, list[int]]:
    if isinstance(data, torch.Tensor):
        t = data.detach().cpu().contiguous()
        st_dt = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"unsupported exact tensor dtype {t.dtype}")
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        elif hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn:
            raw = t.view(torch.uint8).numpy().tobytes()
        elif hasattr(torch, "float8_e5m2") and t.dtype == torch.float8_e5m2:
            raw = t.view(torch.uint8).numpy().tobytes()
        elif t.dtype == torch.bool:
            raw = t.to(torch.uint8).numpy().tobytes()
        else:
            np_a = t.numpy()
            if np_a.dtype.byteorder == ">":
                np_a = np_a.astype(np_a.dtype.newbyteorder("<"))
            raw = np_a.tobytes()
        return raw, st_dt, [int(d) for d in t.shape]

    arr = np.ascontiguousarray(data)
    dt = arr.dtype
    if dt.byteorder == ">":
        arr = arr.astype(dt.newbyteorder("<"))
        dt = arr.dtype
    st_dt = _NP_TO_ST_DTYPE.get(dt)
    if st_dt is None:
        raise ValueError(f"unsupported exact ndarray dtype {arr.dtype}")
    if st_dt == "BOOL":
        raw = arr.astype(np.uint8).tobytes()
    else:
        raw = arr.tobytes()
    return raw, st_dt, [int(d) for d in arr.shape]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_dir(path: Path) -> None:
    """Flush directory entry metadata to disk (no-op only if the filesystem rejects fsync on directories)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
    finally:
        os.close(fd)


def _try_rename_exchange(src: Path, dst: Path) -> bool:
    """Atomically exchange two existing directories on Linux via renameat2(RENAME_EXCHANGE).
    Returns True if swapped, or False if unavailable on this OS/filesystem."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            return False
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
    except OSError:
        return False
    AT_FDCWD = -100
    RENAME_EXCHANGE = 2
    rc = renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_EXCHANGE)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(src), None, str(dst))


@dataclass
class _PendingPart:
    st_name: str
    field: str
    dtype: str
    shape: list[int]
    data: bytes

    @property
    def needs_align(self) -> bool:
        return len(self.data) >= ALIGN or self.field in _ALIGNED_PART_FIELDS


@dataclass
class _PendingRecord:
    name: str
    record: dict[str, Any]
    parts: list[_PendingPart]
    group: str
    layer: int


class Fitq2ContainerWriter:
    """Standalone FITQ 2.0 safetensors container writer (`fitq_manifest.json` + aligned shards + index + `config.json`).

    Validates every FITQ 2.0 invariant before writing:
    - Exact dead-output reconstruction (`verify_dead_outputs`);
    - Normal finite positive FP32 `s_row`;
    - Bit-exact deduplication of shared `signs` records (refuses mismatch);
    - Refusal of illegal FITQ 1.0 codes (`t2`..`t6`);
    - 256-byte safetensors header & large/aligned tensor alignment (`__fitq_pad_<i>`);
    - Small tensors placed at each shard's end, followed by 16 KiB shard alignment (`__fitq_shard_pad`);
    - Float-free `weights_sha256` invariant across single-shard and multi-shard layouts;
    - Crash-safe atomic writes and refusal to overwrite an existing finished checkpoint unless `overwrite=True`.
    """

    def __init__(self) -> None:
        self._records: dict[str, _PendingRecord] = {}
        self._signs_data: dict[str, tuple[int, int, bytes, str, int]] = {}

    def _register_signs(self, sign_name: str, n: int, block: int, raw: bytes, group: str, layer: int) -> None:
        existing = self._signs_data.get(sign_name)
        if existing is not None:
            ex_n, ex_b, ex_raw, _, _ = existing
            if ex_n != n or ex_b != block or ex_raw != raw:
                raise ValueError(
                    f"shared sign_in record {sign_name!r} mismatch: existing (n={ex_n}, block={ex_b}) "
                    f"differs from new (n={n}, block={block}) or has different sign bits"
                )
            return
        if sign_name in self._records:
            raise ValueError(f"sign record name {sign_name!r} collides with an existing tensor record")
        self._signs_data[sign_name] = (n, block, raw, group, layer)
        nw = (n + 31) // 32
        st_name = f"{sign_name}.signs"
        rec = {
            "kind": "signs",
            "layer": int(layer),
            "role": "signs",
            "shape": [int(n)],
            "n": int(n),
            "block": int(block),
            "parts": {"bits": st_name},
        }
        self._records[sign_name] = _PendingRecord(
            name=sign_name,
            record=rec,
            parts=[_PendingPart(st_name, "bits", "U32", [nw], raw)],
            group=group,
            layer=int(layer),
        )

    def add_linear(
        self,
        name: str,
        record: LinearRecord,
        *,
        layer: int,
        role: str = "core",
        sign_in_name: str | None = None,
        rot_in: int = ROTATION,
        rot_out: int = ROTATION,
        group: str | None = None,
    ) -> None:
        """Add one FITQ 2.0 encoded :class:`LinearRecord`."""
        if name in self._records:
            raise ValueError(f"duplicate record {name!r}")
        code_name = v2_code_name(record.code)
        n, k = int(record.shape[0]), int(record.shape[1])
        if n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
            raise ValueError(f"{name}: shape {(n, k)} must have positive 16-aligned dimensions")
        for side, dim in (("rot_in", rot_in), ("rot_out", rot_out)):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 or (dim & (dim - 1)) != 0:
                raise ValueError(f"{name}: {side}={dim!r} must be a power of 2 >= 1")
        if k % rot_in != 0 or n % rot_out != 0:
            raise ValueError(f"{name}: shape {(n, k)} not divisible by rot=({rot_in}, {rot_out})")

        # Unconditionally enforce exact dead-output reconstruction fail-closed, even for diagnostics-only
        # records produced with allow_inexact_dead_outputs=True.
        if record.dead_outputs:
            verify_dead_outputs(record, rot_in=rot_in, rot_out=rot_out)

        grp = group if group is not None else ("experts" if role == "expert" else "core")
        s_row_np = record.s_row.detach().cpu().numpy() if isinstance(record.s_row, torch.Tensor) else np.asarray(record.s_row)
        s_row_np = _check_s_row_normal_f32(s_row_np, n, label=f"{name}.s_row")
        s_row_bytes = s_row_np.tobytes()

        parts_map: dict[str, str] = {"s_row": f"{name}.s_row"}
        pending_parts: list[_PendingPart] = [
            _PendingPart(f"{name}.s_row", "s_row", "F32", [n], s_row_bytes),
        ]

        if code_name == "plain8":
            if record.q is None or record.streams is not None:
                raise ValueError(f"{name}: plain8 record must provide `q` and leave `streams=None`")
            q_np = record.q.detach().cpu().numpy() if isinstance(record.q, torch.Tensor) else np.asarray(record.q)
            if q_np.dtype != np.uint8 or tuple(q_np.shape) != (n, k):
                raise ValueError(f"{name}: plain8 q must be uint8 {(n, k)}, got {q_np.dtype} {q_np.shape}")
            q_bytes = np.ascontiguousarray(q_np, dtype=np.uint8).tobytes()
            parts_map["u8"] = f"{name}.q"
            pending_parts.insert(0, _PendingPart(f"{name}.q", "u8", "U8", [n, k], q_bytes))
        else:
            if record.streams is None or record.q is not None:
                raise ValueError(f"{name}: packed {code_name} record must provide `streams` and leave `q=None`")
            w_tile = V2_CODES[code_name]["words"]
            st_np = record.streams.detach().cpu().numpy() if isinstance(record.streams, torch.Tensor) else np.asarray(record.streams)
            if st_np.dtype == np.int32:
                st_np = st_np.view(np.uint32)
            if st_np.dtype != np.uint32 or tuple(st_np.shape) != (k // 16, n // 16, w_tile):
                raise ValueError(
                    f"{name}: {code_name} streams must be uint32 {(k // 16, n // 16, w_tile)}, got {st_np.dtype} {st_np.shape}"
                )
            st_bytes = np.ascontiguousarray(st_np, dtype="<u4").tobytes()
            parts_map["streams"] = f"{name}.streams"
            pending_parts.insert(0, _PendingPart(f"{name}.streams", "streams", "U32", [k // 16, n // 16, w_tile], st_bytes))

        if rot_out > 1:
            if record.out_signs is None:
                raise ValueError(f"{name}: out_signs required when rot_out={rot_out} > 1")
            # Validate unused high bits are zero via unpack_signs.
            unpack_signs(record.out_signs, n)
            os_np = record.out_signs.detach().cpu().numpy() if isinstance(record.out_signs, torch.Tensor) else np.asarray(record.out_signs)
            if os_np.dtype == np.int32:
                os_np = os_np.view(np.uint32)
            nw_out = (n + 31) // 32
            os_bytes = np.ascontiguousarray(os_np, dtype="<u4").reshape(nw_out).tobytes()
            parts_map["out_signs"] = f"{name}.out_signs"
            pending_parts.append(_PendingPart(f"{name}.out_signs", "out_signs", "U32", [nw_out], os_bytes))
        elif record.out_signs is not None:
            raise ValueError(f"{name}: out_signs must be None when rot_out == 1")

        if rot_in > 1:
            if record.sign_in is None:
                raise ValueError(f"{name}: sign_in required when rot_in={rot_in} > 1")
            unpack_signs(record.sign_in, k)
            si_np = record.sign_in.detach().cpu().numpy() if isinstance(record.sign_in, torch.Tensor) else np.asarray(record.sign_in)
            if si_np.dtype == np.int32:
                si_np = si_np.view(np.uint32)
            nw_in = (k + 31) // 32
            si_bytes = np.ascontiguousarray(si_np, dtype="<u4").reshape(nw_in).tobytes()
            si_key = sign_in_name if sign_in_name is not None else sign_in_record_name(layer, grp, k)
            self._register_signs(si_key, k, rot_in, si_bytes, grp, layer)
        else:
            if record.sign_in is not None:
                raise ValueError(f"{name}: sign_in must be None when rot_in == 1")
            si_key = None

        if code_name == "plain8":
            rec_doc: dict[str, Any] = {
                "kind": "plain8",
                "layer": int(layer),
                "role": str(role),
                "shape": [n, k],
                "rot_in": int(rot_in),
                "rot_out": int(rot_out),
                "sign_in": si_key,
                "parts": parts_map,
            }
        else:
            unit_f = unit_value(code_name) if record.unit is None else float(record.unit)
            if not (math.isfinite(unit_f) and unit_f > 0.0 and float(np.float32(unit_f)) == unit_f):
                raise ValueError(f"{name}: unit {unit_f!r} is not a positive exact FP32 value")
            rec_doc = {
                "kind": "packed",
                "layer": int(layer),
                "role": str(role),
                "shape": [n, k],
                "code": code_name,
                "effort": str(record.effort),
                "unit": unit_f,
                "rot_in": int(rot_in),
                "rot_out": int(rot_out),
                "sign_in": si_key,
                "tile_order": TILE_ORDER,
                "parts": parts_map,
            }

        self._records[name] = _PendingRecord(
            name=name,
            record=rec_doc,
            parts=pending_parts,
            group=grp,
            layer=int(layer),
        )

    def add_exact(
        self,
        name: str,
        data: torch.Tensor | np.ndarray,
        *,
        layer: int = -1,
        role: str = "native",
        group: str = "native",
    ) -> None:
        """Add an exact (unquantized) tensor record."""
        if name in self._records:
            raise ValueError(f"duplicate record {name!r}")
        raw, st_dt, shape = _exact_to_bytes_dtype_shape(data)
        if not raw:
            raise ValueError(f"{name}: exact tensor cannot be empty")
        rec_doc = {
            "kind": "exact",
            "layer": int(layer),
            "role": str(role),
            "shape": shape,
            "dtype": st_dt,
            "parts": {"data": name},
        }
        self._records[name] = _PendingRecord(
            name=name,
            record=rec_doc,
            parts=[_PendingPart(name, "data", st_dt, shape, raw)],
            group=str(group),
            layer=int(layer),
        )

    def _plan_shards(self, max_shard_bytes: int | None) -> list[tuple[str, list[_PendingRecord]]]:
        if not self._records:
            raise ValueError("Fitq2ContainerWriter has no records to write")
        ordered = [self._records[k] for k in sorted(self._records)]
        if max_shard_bytes is None:
            groups = sorted({r.group for r in ordered})
            grp_label = groups[0] if len(groups) == 1 else "core"
            return [(grp_label, ordered)]
        if max_shard_bytes <= 0:
            raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
        # Group by (group, layer) buckets so a shard never splits a layer within a stack.
        by_group: dict[str, dict[int, list[_PendingRecord]]] = {}
        for r in ordered:
            by_group.setdefault(r.group, {}).setdefault(r.layer, []).append(r)
        shards: list[tuple[str, list[_PendingRecord]]] = []
        for grp in sorted(by_group):
            cur: list[_PendingRecord] = []
            cur_bytes = 0
            for lyr in sorted(by_group[grp]):
                unit_recs = by_group[grp][lyr]
                unit_bytes = sum(len(p.data) for r in unit_recs for p in r.parts)
                if cur and cur_bytes + unit_bytes > max_shard_bytes:
                    shards.append((grp, cur))
                    cur, cur_bytes = [], 0
                cur.extend(unit_recs)
                cur_bytes += unit_bytes
            if cur:
                shards.append((grp, cur))
        return shards

    @staticmethod
    def _write_shard(path: Path, recs: Sequence[_PendingRecord]) -> tuple[int, int, str]:
        """Write one 256B/16KiB-aligned safetensors shard atomically; return (total_bytes, data_offset, sha256)."""
        large_parts: list[_PendingPart] = []
        small_parts: list[_PendingPart] = []
        for r in recs:
            for p in r.parts:
                if p.needs_align:
                    large_parts.append(p)
                else:
                    small_parts.append(p)

        # Lay out large/aligned parts first (each 256B-aligned), then small parts at shard tail.
        header: dict[str, Any] = {"__metadata__": dict(SHARD_METADATA)}
        chunks: list[bytes] = []
        cursor = 0
        pad_idx = 0

        for part in large_parts + small_parts:
            if part.needs_align:
                rem = cursor % ALIGN
                if rem:
                    pad_n = ALIGN - rem
                    pad_name = f"__fitq_pad_{pad_idx}"
                    pad_idx += 1
                    header[pad_name] = {"dtype": "U8", "shape": [pad_n], "data_offsets": [cursor, cursor + pad_n]}
                    chunks.append(b"\x00" * pad_n)
                    cursor += pad_n
            start = cursor
            end = cursor + len(part.data)
            header[part.st_name] = {"dtype": part.dtype, "shape": list(part.shape), "data_offsets": [start, end]}
            chunks.append(part.data)
            cursor = end

        # Fixed-point calculation for 256B-aligned data_offset and 16 KiB total shard size.
        shard_pad = 0
        data_offset = 0
        header_bytes = b""
        for _ in range(4):
            hdr_try = dict(header)
            if shard_pad > 0:
                hdr_try["__fitq_shard_pad"] = {
                    "dtype": "U8",
                    "shape": [shard_pad],
                    "data_offsets": [cursor, cursor + shard_pad],
                }
            raw_hdr = json.dumps(hdr_try, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            hlen = _align_up(8 + len(raw_hdr), ALIGN) - 8
            new_data_offset = 8 + hlen
            total_no_pad = new_data_offset + cursor
            rem = total_no_pad % SHARD_ALIGN
            new_shard_pad = (SHARD_ALIGN - rem) if rem else 0
            if new_shard_pad == shard_pad and new_data_offset == data_offset:
                header_bytes = raw_hdr + b" " * (hlen - len(raw_hdr))
                break
            shard_pad = new_shard_pad
            data_offset = new_data_offset
        else:
            raise RuntimeError("failed to converge on 256B/16KiB FITQ 2.0 shard alignment")

        if shard_pad > 0:
            chunks.append(b"\x00" * shard_pad)
        total_bytes = data_offset + cursor + shard_pad
        assert data_offset % ALIGN == 0 and total_bytes % SHARD_ALIGN == 0

        h = hashlib.sha256()
        prefix = struct.pack("<Q", len(header_bytes))
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(prefix)
            h.update(prefix)
            f.write(header_bytes)
            h.update(header_bytes)
            for blk in chunks:
                f.write(blk)
                h.update(blk)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return total_bytes, data_offset, h.hexdigest()

    def write(
        self,
        output_dir: str | os.PathLike[str],
        *,
        names: Mapping[str, str] | None = None,
        config: Mapping[str, Any] | None = None,
        model_type: str | None = None,
        config_sha256: str | None = None,
        required_features: Sequence[str] | None = None,
        partial: dict[str, Any] | None = None,
        a8_block_size: int | None = A8_BLOCK_DEFAULT,
        max_shard_bytes: int | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Write a complete spec-valid FITQ 2.0 directory (`model*.safetensors`, `model.safetensors.index.json`,
        `fitq_manifest.json`, and `config.json`).

        Stages all shards, index, config, and manifest into a sibling temporary directory on the same filesystem,
        fsyncs them, and atomically publishes/replaces ``output_dir`` so ``overwrite=True`` is crash-safe and
        leaves zero stale extra shards from an earlier larger write.

        Returns a summary dict with ``output_dir``, ``weights_sha256``, ``shards``, and ``records``.
        """
        out_path = Path(output_dir)
        resolved_out = out_path.resolve()
        parent = resolved_out.parent
        manifest_path = out_path / MANIFEST
        if out_path.exists():
            if not out_path.is_dir():
                raise FileExistsError(f"output path {out_path} exists and is not a directory")
            if not overwrite:
                if manifest_path.exists():
                    raise FileExistsError(f"refusing to overwrite existing FITQ 2.0 checkpoint at {out_path}")
                if any(out_path.iterdir()):
                    raise FileExistsError(
                        f"refusing to overwrite non-empty directory at {out_path} without overwrite=True"
                    )

        default_names = {
            "embedding": "model.embed_tokens.weight",
            "experts": "model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            "head": "lm_head.weight",
            "layers": "model.layers.{layer}",
        }
        names_doc = dict(default_names if names is None else names)
        if set(names_doc) != {"embedding", "experts", "head", "layers"} or not all(
            isinstance(v, str) and v for v in names_doc.values()
        ):
            raise ValueError("meta.names must map embedding/experts/head/layers to non-empty strings")

        req_feats: list[str] = []
        if required_features is not None:
            req_feats = sorted(set(str(f) for f in required_features))
            if any(not f for f in req_feats):
                raise ValueError("meta.required_features must contain only non-empty strings")

        cfg_doc = config_document(config)
        cfg_bytes = (json.dumps(cfg_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        model_doc: dict[str, str] | None = None
        if model_type is not None or config_sha256 is not None:
            mt = model_type
            if mt is None and isinstance(config, Mapping) and isinstance(config.get("model_type"), str) and config["model_type"]:
                mt = config["model_type"]
            if not isinstance(mt, str) or not mt:
                raise ValueError("meta.model requires a non-empty string model_type when config_sha256 is set")
            csha = hashlib.sha256(cfg_bytes).hexdigest() if config_sha256 is None else str(config_sha256)
            if not re.fullmatch(r"[0-9a-f]{64}", csha):
                raise ValueError(f"meta.model.config_sha256 must be 64 lowercase hex digits, got {csha!r}")
            model_doc = {"model_type": mt, "config_sha256": csha}

        planned = self._plan_shards(max_shard_bytes)
        n_shards = len(planned)
        shard_files = (
            ["model.safetensors"]
            if n_shards == 1
            else [f"model-{i:05d}-of-{n_shards:05d}.safetensors" for i in range(1, n_shards + 1)]
        )

        parent.mkdir(parents=True, exist_ok=True)
        dir_mode = stat.S_IMODE(resolved_out.stat().st_mode) if resolved_out.exists() else 0o755
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{resolved_out.name}.fitq2-stage-", dir=parent))
        os.chmod(stage_dir, dir_mode)

        try:
            shards_meta: list[dict[str, Any]] = []
            tensors_doc: dict[str, dict[str, Any]] = {}
            tensor_sha256: dict[str, str] = {}
            weight_map: dict[str, str] = {}
            total_payload_bytes = 0

            for si, ((grp, recs), fname) in enumerate(zip(planned, shard_files)):
                nbytes, doff, shard_sha = self._write_shard(stage_dir / fname, recs)
                shards_meta.append({
                    "file": fname,
                    "bytes": nbytes,
                    "data_offset": doff,
                    "sha256": shard_sha,
                    "group": grp,
                })
                for r in recs:
                    rec_entry = deepcopy(r.record)
                    rec_entry["shard"] = si
                    tensors_doc[r.name] = rec_entry
                    # tensor_sha256 hashes part bytes in sorted(logical part name) order (FORMAT_2_DEV §1.2).
                    part_by_field = {p.field: p for p in r.parts}
                    th = hashlib.sha256()
                    for field in sorted(part_by_field):
                        part = part_by_field[field]
                        th.update(part.data)
                        weight_map[part.st_name] = fname
                        total_payload_bytes += len(part.data)
                    tensor_sha256[r.name] = th.hexdigest()

            w_sha = weights_sha256(tensor_sha256, tensors_doc)
            meta_doc: dict[str, Any] = {
                "snapshot": SNAPSHOT,
                "partial": partial,
                "names": names_doc,
                "shards": shards_meta,
                "tensor_sha256": tensor_sha256,
                "weights_sha256": w_sha,
                "a8_block_size": a8_block_size,
            }
            if req_feats:
                meta_doc["required_features"] = req_feats
            if model_doc is not None:
                meta_doc["model"] = model_doc

            index_doc = {
                "metadata": {"total_size": total_payload_bytes},
                "weight_map": weight_map,
            }
            _atomic_write_bytes(
                stage_dir / INDEX,
                (json.dumps(index_doc, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8"),
            )
            _atomic_write_bytes(stage_dir / "config.json", cfg_bytes)
            _atomic_write_bytes(stage_dir / MANIFEST, manifest_bytes(meta_doc, tensors_doc))
            _fsync_dir(stage_dir)

            if not resolved_out.exists():
                os.rename(stage_dir, resolved_out)
            elif not any(resolved_out.iterdir()):
                os.replace(stage_dir, resolved_out)
            else:
                if _try_rename_exchange(stage_dir, resolved_out):
                    _fsync_dir(parent)
                    shutil.rmtree(stage_dir)
                else:
                    backup_dir = Path(tempfile.mkdtemp(prefix=f".{resolved_out.name}.fitq2-old-", dir=parent))
                    os.rmdir(backup_dir)
                    os.rename(resolved_out, backup_dir)
                    try:
                        os.rename(stage_dir, resolved_out)
                    except BaseException:
                        os.rename(backup_dir, resolved_out)
                        raise
                    _fsync_dir(parent)
                    shutil.rmtree(backup_dir)
            _fsync_dir(parent)
        except BaseException:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return {
            "output_dir": str(out_path),
            "weights_sha256": w_sha,
            "shards": shards_meta,
            "records": len(tensors_doc),
        }


__all__ = [
    "A8_BLOCK_DEFAULT",
    "ALIGN",
    "ALL_V2_CODES",
    "DEAD_OUTPUT_ABSMAX",
    "INDEX",
    "INTERNAL_TO_V2_CODE",
    "LinearRecord",
    "MANIFEST",
    "PACKED_V2_CODES",
    "QUANTIZATION_CONFIG",
    "ROTATION",
    "SHARD_ALIGN",
    "SHARD_METADATA",
    "SNAPSHOT",
    "TILE_ORDER",
    "V1_FORBIDDEN_CODES",
    "V2_CODES",
    "WIDTH_TO_V2_CODE",
    "Fitq2ContainerWriter",
    "config_document",
    "derive_sign_in",
    "encode_projection",
    "encode_projections",
    "internal_code",
    "manifest_bytes",
    "pack_signs",
    "reconstruct_rotated",
    "reconstruct_unrotated",
    "sign_in_record_name",
    "unit_hex",
    "unit_value",
    "unpack_signs",
    "v2_code_name",
    "verify_dead_outputs",
    "weights_sha256",
]
