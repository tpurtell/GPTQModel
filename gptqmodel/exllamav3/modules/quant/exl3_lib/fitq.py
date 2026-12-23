# SPDX-License-Identifier: Apache-2.0
#
# FITQ 2.0 codes as an EXL3 codebook, packed in FITQ 2.0 native layout (input-major 16x16 tiles with row-major
# in-tile placement p = 16*n + k, planar coarse/fine word streams for all trellis codes, and raw row-major
# uint8 [N, K] for plain8): fq2, q3k2p5 (fq2p5), fq3, q2k3p5 (fq3p5), t4 (fq4), q3k4p5 (fq4p5), q3k5 (fq5),
# q3k5p5 (fq5p5), q4k6 (fq6), plain8, and the codes below 2 bits fq0p5, fq0p75, fq1, fq1p25, fq1p5 and fq1p75
# (16 or 32 steps of 16 or 8 values, or 64 steps of 4 for fq1p75). Every code decodes by its `fitq` marker, the
# code id.
#
# The code math (split-trellis value functions, value arithmetic, plain8 rounding and row-scale refit, tail-biting
# two-pass beam rules) is ported from FITQ, https://github.com/Morrowmake/fitq (Apache-2.0, Copyright 2026 Morrowmake):
# FORMAT.md sections 5.2, 6.1, 6.3, 6.6, 6.7, the FITQ 2.0-dev draft FORMAT_2_DEV.md and
# fitq/convert/{trellis,quantizers,rounding}.py, fitq/convert/enc/{pmvit.py,pmsplit.cu}. The CUDA encoders are the
# vendored gptqmodel_ext/exllamav3/quant/fitq_pmsplit.cu and fitq_beam.cu (t4, q4k6), fitq_split_beam.cu (fq2, fq3,
# q3k5), fitq_q2_l24.cu (q2k3p5), fitq_v4.cu (q3k2p5, q3k4p5, q3k5p5), fitq2_v16.cu (fq0p5, fq0p75), fitq2_v8.cu
# (fq1, fq1p25, fq1p5) and fitq2_v4.cu (fq1p75); the last three are the 2.0 reference's fused encoders
# (fitq/convert/enc/fitq2_v16_fused.cu, fitq2_v8_fused.cu, fitq2_v4_fused.cu), byte-identical to fitq2_viterbi.cu.
#
# The FITQ codes and their units are FITQ 2.0's (FORMAT_2_DEV.md section 2: fq0p5, fq0p75, fq1, fq1p25, fq1p5,
# fq1p75, fq2, fq2p5, fq3, fq3p5, fq4, fq4p5, fq5, fq5p5, fq6, plain8), from the same project and under the same
# license.
#
# FITQp (FITQP_CODES) is what the `fitq` codebook encodes. `suh` and `svh` hold pure +-1 Hadamard signs (`svh` also 0
# on a dead output): FITQ has no per-channel input scales.
#
# Each matrix states its rotation: the caller passes the input and output Hadamard block widths
# (`quant_args["rotation"]`, powers of two >= 128 dividing the width), and the sign records carry them as their row
# length, `suh` [in / R_in, R_in] and `svh` [out / R_out, R_out] (`fitq_rotation`). Nothing assumes 128.
#
# Layout contract: docs/exl3-fitq-layout.md.

from __future__ import annotations

import hashlib
import math
import threading

import torch

from . import fitq_q, fitq_stream
from .fitq_q import FITQ_K0, FITQ_K1, coarse_word, coarse_words_all
from .fitq_stream import StreamCode

M32 = 0xFFFFFFFF
_FV_CPU = torch.tensor(FITQ_K0 + FITQ_K1, dtype=torch.int64)
_CACHE_LOCK = threading.Lock()
_UNIT_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_EMPTY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_PLAIN8_TLS = threading.local()


def _plain8_aux_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    """Per-thread auxiliary CUDA streams for concurrent bit-exact FP64 Cholesky+TRSM across unique Hessians."""
    by_dev = getattr(_PLAIN8_TLS, "streams", None)
    if by_dev is None:
        by_dev = {}
        _PLAIN8_TLS.streams = by_dev
    pool = by_dev.get(device)
    if pool is None:
        pool = []
        by_dev[device] = pool
    while len(pool) < count:
        pool.append(torch.cuda.Stream(device=device))
    return pool[:count]
_BEAM_MAX_KEEP = 2048
SCALE_FLOOR = 2.0 ** -14  # the scale of an output whose scale vanishes (FITQ tables.SCALE_FLOOR)
FP32_NORMAL_MIN = 2.0 ** -126  # the least row scale the format admits: finite normal FP32 (FITQ 2.0 §1.2 rule 9)
_RMS_TEMP_BYTES = 16 << 20     # FP64 bytes per chunk of the row-scale RMS (FITQ trellis._row_rms_fp64)
DEFAULT_KEEP = 1024       # FITQ effort "1x"
_L, _KSC, _LG = 32, 8, 24
_MASKG = (1 << _LG) - 1


def _f32_from_bits(bits: int) -> float:
    return float(torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32).item())


class SplitCode:
    """One FITQ split-trellis code (L=32, 8 coarse bits per 4-value step, f uncoded bits per value): q = sc * c +
    delta * f with c the coarse value function `coarse` ("q3" or "q4", `fitq_q.coarse_word`)."""

    default_keep = DEFAULT_KEEP

    def __init__(self, name: str, bits: int, coarse: str, f_bits: int, sc: int, delta: int, centre: float,
                 unit_bits: int, code_id: int):
        self.name, self.bits, self.coarse, self.f_bits, self.sc, self.delta = name, bits, coarse, f_bits, sc, delta
        self.rate, self.code_id = bits, code_id
        self.qmode, self.cmax = {"q3": 3, "q4": 4}[coarse], fitq_q.CMAX[coarse]
        self.tile_width = 16 * bits
        self.centre = centre
        self.unit_bits = unit_bits
        self.unit = _f32_from_bits(unit_bits)
        self.words = 8 * bits            # u32 words per 16x16 tile
        self.fine_words = 4 * f_bits * 2  # 16 (t4), 32 (q4k6)


class Plain8Code:
    """FITQ plain8: one unsigned byte per value, u - 128 times the row scale (FORMAT.md 5.2)."""

    name, rate, code_id, tile_width, default_keep = "fitq_plain8", 8, 8, 128, DEFAULT_KEEP


T4 = SplitCode("fitq_t4", 4, "q3", 2, 1, 4, 28.5, 0x3DF62ACF, 4)
Q4K6 = SplitCode("fitq_q4k6", 6, "q4", 4, 3, 4, 120.0, 0x3D116618, 1046)
PLAIN8 = Plain8Code()
PLAIN8_BITS = 8
# The stream-order split codes (docs/exl3-fitq-layout.md section 3.6): marker 10v and the width's digits without the point.
Q2K3P5 = StreamCode("fitq_q2k3p5", 3.5, "q2", 24, 6, 2, 1, 4, 21.0, 0x3E14F4B8, 10235)
Q3K2P5 = StreamCode("fitq_q3k2p5", 2.5, "q3", 32, 10, 0, 1, 0, 22.5, 0x3E05617A, 10325)
Q3K4P5 = StreamCode("fitq_q3k4p5", 4.5, "q3", 32, 10, 2, 1, 4, 28.5, 0x3DFCE181, 10345)
Q3K5P5 = StreamCode("fitq_q3k5p5", 5.5, "q3", 24, 6, 4, 3, 4, 97.5, 0x3D1DDC2B, 10355)
Q3K5 = StreamCode("fitq_q3k5", 5, "q3", 32, 8, 3, 4, 7, 114.5, 0x3D073D59, 1035)
# FITQ 2.0's 2- and 3-bit codes (FORMAT_2_DEV.md section 2: fq2, fq3), stored in stream order like the codes above: marker
# 2000 + 10 K. fq2 is Q3 with no fine bits; fq3 is Q2 with one planar fine bit, q = c + 8 f.
FQ2 = StreamCode("fitq_fq2", 2, "q3", 32, 8, 0, 1, 0, 22.5, 0x3E004030, 2020)
FQ3 = StreamCode("fitq_fq3", 3, "q2", 32, 8, 1, 1, 8, 19.0, 0x3E18A01C, 2030)
# FITQ 2.0's codes below 2 bits (FORMAT_2_DEV.md section 2: fq0p5 .. fq1p75), stored in stream order, no fine bits: marker
# 20000 + 100 K. fq0p5 / fq0p75 take 16 values per step (V16_LIN / V16_TERN), fq1 / fq1p25 / fq1p5 take 8 (U4_V8 / Q2),
# fq1p75 is Q2 with 4 values and 7 coarse bits per step. Units and default beams are 2.0's (specs/fq*/spec.py, effort 1x).
FQ0P5 = StreamCode("fitq_fq0p5", 0.5, "lin", 32, 8, 0, 1, 0, 1.5, 0x3F40BFF2, 20050, default_keep=2048, V=16)
FQ0P75 = StreamCode("fitq_fq0p75", 0.75, "tern", 32, 12, 0, 1, 0, 1.0, 0x3FA43882, 20075, default_keep=512, V=16)
FQ1 = StreamCode("fitq_fq1", 1, "u4", 32, 8, 0, 1, 0, 7.5, 0x3E56958A, 20100, default_keep=1024, V=8)
FQ1P25 = StreamCode("fitq_fq1p25", 1.25, "q2", 32, 10, 0, 1, 0, 15.0, 0x3E18AD25, 20125, default_keep=1024, V=8)
FQ1P5 = StreamCode("fitq_fq1p5", 1.5, "q2", 32, 12, 0, 1, 0, 15.0, 0x3E19EED5, 20150, default_keep=512, V=8)
FQ1P75 = StreamCode("fitq_fq1p75", 1.75, "q2", 32, 7, 0, 1, 0, 15.0, 0x3E24ED9B, 20175, default_keep=2048)
LOWBIT_CODES = (FQ0P5, FQ0P75, FQ1, FQ1P25, FQ1P5, FQ1P75)

# Every stored code by its `fitq` marker (docs/exl3-fitq-layout.md section 2.1); a stored tensor names its code by the
# marker alone.
CODES_BY_ID = {code.code_id: code for code in (*LOWBIT_CODES, FQ2, Q3K2P5, FQ3, Q2K3P5, T4, Q3K4P5, Q3K5, Q3K5P5,
                                               Q4K6, PLAIN8)}
# The codes the `fitq` codebook encodes, by MC width key (bits per weight).
FITQP_CODES = {0.5: FQ0P5, 0.75: FQ0P75, 1: FQ1, 1.25: FQ1P25, 1.5: FQ1P5, 1.75: FQ1P75,
               2: FQ2, 2.5: Q3K2P5, 3: FQ3, 3.5: Q2K3P5, 4: T4, 4.5: Q3K4P5, 5: Q3K5, 5.5: Q3K5P5, 6: Q4K6,
               8: PLAIN8}
TILE_WIDTHS = frozenset(code.tile_width for code in CODES_BY_ID.values() if code is not PLAIN8)


def width_key(bits) -> int | float:
    """The canonical MC width key of `bits` (an integral float maps to its int). Never truncates: 2.5 is not 2."""
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        raise ValueError(f"FITQ width must be a number, not {bits!r}")
    return int(bits) if float(bits).is_integer() else float(bits)


def code_for_width(bits):
    """The code FITQp (`FITQP_CODES`) encodes at width `bits`."""
    key = width_key(bits)
    if key not in FITQP_CODES:
        raise ValueError(f"this FITQ codebook encodes K in {sorted(FITQP_CODES)}, not K={bits}")
    return FITQP_CODES[key]


def code_of_id(code_id: int):
    """The code a stored `fitq` marker names."""
    if code_id not in CODES_BY_ID:
        raise ValueError(f"unknown FITQ code id {code_id} (expected one of {sorted(CODES_BY_ID)})")
    return CODES_BY_ID[code_id]


# --------------------------------------------------------------------------------------------- value functions
def _empty_cached(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _EMPTY_CACHE.get(key)
    if t is None:
        with _CACHE_LOCK:
            t = _EMPTY_CACHE.get(key)
            if t is None:
                t = torch.empty(0, dtype=dtype, device=device)
                _EMPTY_CACHE[key] = t
    return t


def states_to_qbytes(states: torch.Tensor, code: SplitCode | StreamCode) -> torch.Tensor:
    """u8 values [..., n, 4] of encoder states: low 32 bits = coarse state, bits 32..47 = four fine nibbles."""
    if isinstance(code, StreamCode):
        return fitq_stream.states_to_qbytes(states, code).to(torch.uint8)
    st = states.to(torch.int64)
    c = coarse_words_all(st & M32, code.coarse)
    fp = (st >> 32) & 0xFFFF
    f = (fp & 0xF) | ((fp & 0xF0) << 4) | ((fp & 0xF00) << 8) | ((fp & 0xF000) << 12)
    r = (code.sc * c + code.delta * f) & M32
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1).to(torch.uint8)


def qbytes_to_values(q: torch.Tensor, code: SplitCode | StreamCode) -> torch.Tensor:
    """FORMAT.md 6.7 without the row scale: fl32(fl32(fl32(q) - centre) * unit)."""
    key = (q.device, code.unit_bits)
    u = _UNIT_CACHE.get(key)
    if u is None:
        with _CACHE_LOCK:
            u = _UNIT_CACHE.get(key)
            if u is None:
                u = torch.tensor(code.unit, dtype=torch.float32, device=q.device)
                _UNIT_CACHE[key] = u
    return (q.to(torch.float32) - code.centre) * u


# --------------------------------------------------------------------------------------------- tile words
def states_to_fitq_words(states: torch.Tensor, code: SplitCode) -> torch.Tensor:
    """Tail-biting states [..., 64] -> FITQ stream words [..., W] (int64 holding u32): 16 coarse then fine."""
    st = states.to(torch.int64)
    assert st.shape[-1] == 64
    x = st & M32
    coarse = x[..., 3::4]  # x_{4j+3} is coarse word j (window == word when the ring is tail-biting)
    fp = (st >> 32) & 0xFFFF
    f = (fp & 0xF) | ((fp & 0xF0) << 4) | ((fp & 0xF00) << 8) | ((fp & 0xF000) << 12)
    if code.f_bits == 2:
        f4 = f.reshape(*f.shape[:-1], 16, 4)
        fine = f4[..., 0] | (f4[..., 1] << 2) | (f4[..., 2] << 4) | (f4[..., 3] << 6)
    else:
        f2 = f.reshape(*f.shape[:-1], 32, 2)
        fine = f2[..., 0] | (f2[..., 1] << 4)
    return torch.cat([coarse, fine], dim=-1)


def decode_fitq_words(words: torch.Tensor, code: SplitCode) -> torch.Tensor:
    """FITQ 2.0 reference decode (FORMAT.md 6.6 / FORMAT_2_DEV.md) of planar stream words [..., W] -> q u8 [..., 256]."""
    w = words.to(torch.int64) & M32
    c, wf = w[..., :16], w[..., 16:]
    prev = torch.roll(c, 1, dims=-1)
    pair = (prev << 32) | c  # bit pattern of the u64 (P:C); arithmetic shift below is masked to 32 bits
    xs = [((pair >> (8 * (3 - i))) & M32) for i in range(4)]
    x = torch.stack(xs, dim=-1).reshape(*w.shape[:-1], 64)
    cw = coarse_words_all(x, code.coarse)
    if code.f_bits == 2:
        f = torch.stack([(wf >> (2 * i)) & 0x03030303 for i in range(4)], dim=-1)
    else:
        f = torch.stack([(wf >> (4 * i)) & 0x0F0F0F0F for i in range(2)], dim=-1)
    f = f.reshape(*w.shape[:-1], 64)
    r = (code.sc * cw + code.delta * f) & M32
    q = torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)
    return q.reshape(*w.shape[:-1], 256).to(torch.uint8)


def _trellis_to_words(trellis: torch.Tensor) -> torch.Tensor:
    """int16 [..., 16K] or int32/uint32 [..., 8K] -> little-endian u32 words [..., 8K] as int64."""
    if trellis.dtype in (torch.int32, torch.uint32):
        return trellis.contiguous().to(torch.int64) & M32
    t = trellis.contiguous()
    if (t.storage_offset() & 1) != 0 or (t.data_ptr() & 3) != 0:
        t = t.clone()
    return t.view(torch.int32).to(torch.int64) & M32


def _words_to_trellis(words: torch.Tensor) -> torch.Tensor:
    """u32 words (int64) [..., 8K] -> int16 [..., 16K]."""
    w = words & M32
    w = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32)
    return w.contiguous().view(torch.int16)


def decode_tiles(trellis: torch.Tensor, code) -> torch.Tensor:
    """Packed FITQ 2.0 tiles int16 [..., 2*W] (or u32/i32 [..., W]) of `code` -> 256 integer codes per tile
    (int16) in FITQ 2.0 row-major order (p = 16*n + k): q in 0 .. 2 * centre (0..45 for fq2, 0..240 for q4k6),
    or u - 128 in -128..127 (plain8 from raw row-major uint8 [N, K])."""
    if code is PLAIN8:
        if trellis.dtype != torch.uint8 or trellis.ndim != 2 or trellis.shape[0] % 16 or trellis.shape[1] % 16:
            raise ValueError(f"fitq_plain8 expects raw row-major uint8 [N, K] with 16-aligned dims, "
                             f"got {trellis.dtype} {tuple(trellis.shape)}")
        return _tile(trellis.T.to(torch.int16) - 128)
    expected = code.words if trellis.dtype in (torch.int32, torch.uint32) else code.tile_width
    if int(trellis.shape[-1]) != expected:
        raise ValueError(f"{code.name} tiles are {expected} wide for {trellis.dtype}, not {int(trellis.shape[-1])}")
    if isinstance(code, StreamCode):
        return fitq_stream.decode_words(_trellis_to_words(trellis), code).to(torch.int16)
    return decode_fitq_words(_trellis_to_words(trellis), code).to(torch.int16)


def _untile(tiles: torch.Tensor) -> torch.Tensor:
    """[tk, tn, 256] in FITQ 2.0 row-major order (p = 16*n + k) -> [tk*16, tn*16]."""
    tk, tn = tiles.shape[:2]
    return tiles.reshape(tk, tn, 16, 16).permute(0, 3, 1, 2).reshape(tk * 16, tn * 16)


def _tile(rows: torch.Tensor) -> torch.Tensor:
    """[tk*16, tn*16] -> [tk, tn, 256] in FITQ 2.0 row-major order (p = 16*n + k)."""
    k, n = rows.shape
    tk, tn = k // 16, n // 16
    return rows.reshape(tk, 16, tn, 16).permute(0, 2, 3, 1).reshape(tk, tn, 256)


def _cuda_decode_available(trellis: torch.Tensor) -> bool:
    if not trellis.is_cuda or trellis.ndim != 3 or trellis.dtype not in (torch.int16, torch.int32, torch.uint32):
        return False
    from ..... import extension
    from ....ext import exllamav3_runtime_available
    return not extension._host_is_rocm() and exllamav3_runtime_available()


def reconstruct_rotated(trellis: torch.Tensor, srow: torch.Tensor, code) -> torch.Tensor:
    """Reference decode of the rotated matrix Wr [in, out] (fp32) from FITQ 2.0 packed tiles (or plain8 uint8 [out, in])
    of `code` and fitq_srow."""
    if code is PLAIN8:
        if trellis.dtype != torch.uint8 or trellis.ndim != 2:
            raise ValueError(f"fitq_plain8 expects raw row-major uint8 [N, K], got {trellis.dtype} {tuple(trellis.shape)}")
        s = srow.to(device=trellis.device, dtype=torch.float32).reshape(1, -1)
        return (trellis.T.to(torch.float32) - 128.0) * s
    # The CUDA decode knows the value functions with 4 values per step and windows of whole steps or 24 bits
    # (fitq_decode.cu); the codes below 2 bits decode on fitq2_lowbit_decode_rotated.
    if code in LOWBIT_CODES and _cuda_decode_available(trellis):
        expected = code.words if trellis.dtype in (torch.int32, torch.uint32) else code.tile_width
        if int(trellis.shape[-1]) != expected:
            raise ValueError(f"{code.name} tiles are {expected} wide for {trellis.dtype}, not {int(trellis.shape[-1])}")
        sr = srow.to(device=trellis.device, dtype=torch.float16 if srow.dtype == torch.float16 else torch.float32).flatten()
        return _ext().fitq2_lowbit_decode_rotated(
            trellis, sr, code.mode, code.V, code.L, code.kS, code.sc, code.centre, code.unit
        )
    if code not in LOWBIT_CODES and _cuda_decode_available(trellis):
        expected = code.words if trellis.dtype in (torch.int32, torch.uint32) else code.tile_width
        if int(trellis.shape[-1]) != expected:
            raise ValueError(f"{code.name} tiles are {expected} wide for {trellis.dtype}, not {int(trellis.shape[-1])}")
        if isinstance(code, StreamCode):
            qmode = {"q2": 2, "q3": 3, "q4": 4}[code.coarse]
            L_bits, kS = code.L, code.kS
        else:
            qmode, L_bits, kS = code.qmode, 32, 8
        sr = srow.to(device=trellis.device, dtype=torch.float16 if srow.dtype == torch.float16 else torch.float32).flatten()
        return _ext().fitq_decode_rotated(
            trellis, sr, 1, qmode, L_bits, kS, code.f_bits, code.sc, code.delta, code.centre, code.unit
        )
    codes = _untile(decode_tiles(trellis, code)).to(torch.float32)
    s = srow.to(device=trellis.device, dtype=torch.float32).reshape(1, -1)
    unit = torch.tensor(code.unit, dtype=torch.float32, device=trellis.device)
    return ((codes - code.centre) * unit) * s


def _codebook_markers() -> list[str]:
    from .codebooks import codebook_names, get_codebook

    return list(dict.fromkeys(m for m in (get_codebook(n).marker_suffix for n in codebook_names()) if m is not None))


SROW_RULE = ("`fitq_srow` must be fp32 [out] of finite normal values > 0 (FITQ 2.0; every encode writes it), or fp16 "
             "[out] of finite values > 0 (packages encoded before FITQ 2.0)")
# The least stored row scale by dtype: FP32 scales are normal (FITQ 2.0); FP16 ones only positive (as written then).
SROW_LEAST = {torch.float32: FP32_NORMAL_MIN, torch.float16: 2.0 ** -24}
FORMAT_1_REFUSED = ("this is FITQ format 1 (flat sign records, no rotation record: FITQ 1.0 and every package without "
                    "`fitq_format`), which is not read here; only block-shaped sign records with a rotation record are "
                    "(format 2 with fp16 row scales, format 3 with fp32 ones)")


def validate_fitq_tensors(tensors, *, name: str = "tensor", allow_meta: bool = False, declared: str | None = None,
                          rotation: tuple[int, int] | None = None):
    """The one fail-closed check of a packed MC-FITQ tensor set (docs/exl3-fitq-layout.md); returns its code.

    `tensors` maps EXL3 suffixes to tensors (absent or None = not stored). Every loader and reconstruction
    path calls this before decoding. It needs nothing but the tensors, so it holds for any caller:
      - exactly one codebook marker is stored, and it is `fitq`;
      - `fitq` is one int32, a code id of `CODES_BY_ID`; it names the code;
      - `trellis` is int16 [in/16, out/16, the code's tile width] (trellis codes) or raw row-major uint8 [out, in]
        (`fitq_plain8`) with 128-aligned in / out;
      - `suh` is fp16 [in / R_in, R_in] of exactly +-1 (the input signs; FITQ has no input scales), and `svh` fp16
        [out / R_out, R_out] of exactly +-1 or 0: each sign record carries its rotation block width R as its row
        length, a power of two >= 128 (`fitq_rotation`); with `rotation` = (R_in, R_out) given (the matrix record's
        widths), they must agree;
      - `fitq_srow` is fp32 [out] of finite normal values > 0 (FITQ 2.0 §1.2 rule 9, what every encode writes), or
        fp16 [out] of finite values > 0 (the packages encoded before FITQ 2.0, which stay readable);
      - all of them are materialized on one device.

    Only storage metadata callers may pass allow_meta=True. With a meta marker the code is `declared` (the storage
    map's code name), else the one code of the packed width (every code has its own tile width). A materialized marker
    must agree with `declared`.
    All materialized parts still undergo value validation and must share one device; only unavailable values are
    deferred until materialization. Fully materialized sets always undergo the complete validation."""
    def fail(why):
        raise ValueError(f"invalid MC-FITQ tensors for `{name}`: {why}")

    stored = [m for m in _codebook_markers() if tensors.get(m) is not None]
    if stored != ["fitq"]:
        fail(f"expected exactly the `fitq` codebook marker, found {stored or 'none'}")
    parts = {}
    for key in ("trellis", "suh", "svh", "fitq", "fitq_srow"):
        t = tensors.get(key)
        if not isinstance(t, torch.Tensor):
            fail(f"`{key}` is missing")
        if not allow_meta and t.device.type == "meta":
            fail(f"`{key}` is not materialized")
        parts[key] = t
    trellis, suh, svh, marker, srow = (parts[k] for k in ("trellis", "suh", "svh", "fitq", "fitq_srow"))
    if len({t.device for t in parts.values() if t.device.type != "meta"}) > 1:
        fail("tensors are on different devices")
    if marker.dtype != torch.int32 or tuple(marker.shape) not in ((), (1,)):
        fail("`fitq` must be one int32")
    if marker.device.type != "meta":
        marker_value = int(marker.reshape(()).item())
        if marker_value not in CODES_BY_ID:
            fail(f"`fitq` marker {marker_value} is not a FITQ code id ({sorted(CODES_BY_ID)})")
        code = CODES_BY_ID[marker_value]
        if declared is not None and declared != code.name:
            fail(f"`fitq` marker {marker_value} ({code.name}) disagrees with the declared code {declared}")
        if code is PLAIN8:
            if trellis.dtype != torch.uint8 or trellis.ndim != 2:
                fail("`trellis` for fitq_plain8 must be raw row-major uint8 [out, in]")
            outputs, inputs = int(trellis.shape[0]), int(trellis.shape[1])
        else:
            if trellis.dtype != torch.int16 or trellis.ndim != 3:
                fail("`trellis` must be int16 [in/16, out/16, tile width]")
            width = int(trellis.shape[-1])
            if width != code.tile_width:
                fail(f"`fitq` marker {marker_value} ({code.name}) has {code.tile_width}-int16 tiles, not {width} "
                     f"(the trellis tile width)")
            inputs, outputs = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    else:
        if trellis.dtype == torch.uint8 and trellis.ndim == 2:
            if declared is not None and declared != PLAIN8.name:
                fail(f"uint8 [out, in] plain8 storage disagrees with the declared code {declared}")
            code = PLAIN8
            outputs, inputs = int(trellis.shape[0]), int(trellis.shape[1])
        else:
            if trellis.dtype != torch.int16 or trellis.ndim != 3:
                fail("`trellis` must be int16 [in/16, out/16, tile width] or uint8 [out, in] (fitq_plain8)")
            width = int(trellis.shape[-1])
            named = [c for c in CODES_BY_ID.values()
                     if c is not PLAIN8 and c.tile_width == width and (declared is None or c.name == declared)]
            if len(named) != 1:
                fail(f"a meta `fitq` marker cannot name the code of {width}-int16 tiles "
                     f"({', '.join(c.name for c in named) or 'no code'}; declared {declared})")
            code = named[0]
            inputs, outputs = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    if inputs <= 0 or outputs <= 0 or inputs % 128 or outputs % 128:
        fail("stored dimensions must be positive multiples of 128")
    if suh.ndim == 1 and svh.ndim == 1:
        fail(FORMAT_1_REFUSED)
    stated = []
    for key, sign, width in (("suh", suh, inputs), ("svh", svh, outputs)):
        if sign.dtype != torch.float16 or sign.ndim != 2 or sign.shape[0] * sign.shape[1] != width:
            fail(f"`{key}` must be fp16 [{'in' if key == 'suh' else 'out'} / R, R]: the sign record carries its "
                 f"rotation block width R")
        block = int(sign.shape[1])
        if block < 128 or block & (block - 1):
            fail(f"`{key}` rotation block width {block} is not a power of two >= 128")
        stated.append(block)
    if rotation is not None and tuple(rotation) != tuple(stated):
        fail(f"the sign records' rotation {tuple(stated)} disagrees with the matrix record's {tuple(rotation)}")
    if srow.dtype not in SROW_LEAST or tuple(srow.shape) != (outputs,):
        fail(SROW_RULE)
    if suh.device.type != "meta" and not bool((suh.abs() == 1).all()):
        fail("`suh` must be fp16 [in / R, R] of +-1: FITQ stores input signs alone, no input-channel scales")
    if svh.device.type != "meta" and not bool(((svh.abs() == 1) | (svh == 0)).all()):
        fail("`svh` must be fp16 [out / R, R] of +-1 or 0")
    if srow.device.type != "meta" and not bool((torch.isfinite(srow) & (srow >= SROW_LEAST[srow.dtype])).all()):
        fail(SROW_RULE)
    return code


def fitq_rotation(tensors) -> tuple[int, int]:
    """(R_in, R_out): the rotation block widths a valid FITQ tensor set's sign records carry."""
    return int(tensors["suh"].shape[1]), int(tensors["svh"].shape[1])


def rotation_record(rotation) -> dict:
    """The matrix record's rotation field, ``{"input": R_in, "output": R_out}``, of a FITQ tensor-storage entry."""
    rotation_in, rotation_out = rotation
    return {"input": int(rotation_in), "output": int(rotation_out)}


def storage_rotation(entry: dict | None) -> tuple[int, int] | None:
    """(R_in, R_out) as a FITQ tensor-storage entry states them (``rotation_record``). None only for no entry at all
    (a tensor set built in memory, whose sign records alone carry the widths); an entry without the field, or with a
    malformed one, is refused: no width is implied."""
    if not entry:
        return None
    if "rotation" not in entry:
        raise ValueError(FORMAT_1_REFUSED)
    rotation = entry["rotation"]
    if (not isinstance(rotation, dict) or set(rotation) != {"input", "output"}
            or any(type(value) is not int for value in rotation.values())):
        raise ValueError(f"a FITQ tensor-storage entry states its rotation as {{'input': R_in, 'output': R_out}}, "
                         f"got {rotation!r}")
    return rotation["input"], rotation["output"]


def reconstruct_fitq_tensors(tensors: dict, *, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Reference reconstruction [in, out] of a packed MC-FITQ tensor set (trellis, suh, svh, fitq, fitq_srow)."""
    from .quantize import preapply_had_l, preapply_had_r

    code = validate_fitq_tensors(tensors)
    rotation_in, rotation_out = fitq_rotation(tensors)
    trellis, suh, svh, srow = (tensors[k] for k in ("trellis", "suh", "svh", "fitq_srow"))
    target = torch.device(device)
    w = reconstruct_rotated(trellis.to(target), srow.to(target), code)
    w = preapply_had_l(w, rotation_in)
    w *= suh.to(device=target, dtype=torch.float32).reshape(-1, 1)
    w = preapply_had_r(w, rotation_out)
    w *= svh.to(device=target, dtype=torch.float32).reshape(1, -1)
    return w.to(dtype=dtype)


# --------------------------------------------------------------------------------------------- encoder
def _bits_of(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32).to(torch.int64) & M32


def _float_of(bits: torch.Tensor) -> torch.Tensor:
    b = torch.where(bits >= (1 << 31), bits - (1 << 32), bits).to(torch.int32)
    return b.contiguous().view(torch.float32)


def _err_tables(X: torch.Tensor, code: SplitCode, fma: bool):
    """Per (sequence, step, value, coarse byte): min over the fine value of the squared error, and its argmin
    (lowest fine value on ties), with the fp32 arithmetic of pmsplit.cu lane_err_q."""
    dev = X.device
    nf = 1 << code.f_bits
    qv = code.sc * torch.arange(code.cmax + 1, device=dev)[:, None] + code.delta * torch.arange(nf, device=dev)[None]
    lev = qv.to(torch.float32) - code.centre
    if fma:  # d = fma(-(q - c), unit, x)
        d = fitq_q.fma_f32(-lev, torch.tensor(code.unit, dtype=torch.float32, device=dev), X[..., None, None])
    else:
        d = X[..., None, None] - lev * torch.tensor(code.unit, dtype=torch.float32, device=dev)
    e = d * d
    tab = e.amin(dim=-1)
    ar = torch.arange(nf, device=dev)
    fine = torch.where(e == tab[..., None], ar, nf).amin(dim=-1)
    return tab, fine


def _step_err(c: torch.Tensor, tab_t: torch.Tensor) -> torch.Tensor:
    """((tab0[c0] + tab1[c1]) + tab2[c2]) + tab3[c3] for value words c [B, ...]; tab_t [B, 4, cmax + 1]."""
    B = c.shape[0]
    flat = c.reshape(B, -1)
    e = tab_t[:, 0].gather(1, flat & 0xFF)
    e = e + tab_t[:, 1].gather(1, (flat >> 8) & 0xFF)
    e = e + tab_t[:, 2].gather(1, (flat >> 16) & 0xFF)
    e = e + tab_t[:, 3].gather(1, (flat >> 24) & 0xFF)
    return e.reshape(c.shape)


def _beam_pass_torch(X, start, end, code: SplitCode, keep: int, fma: bool) -> torch.Tensor:
    """One beam pass with the rule of pmsplit.cu (reference kernel): keep the `keep` successor groups with the
    smallest (cost, group); a group's cost is the minimum over its predecessors (lowest beam index on ties);
    with an end group the last four steps are closed exhaustively. Returns states [B, n] int64."""
    B, n, _ = X.shape
    dev = X.device
    K = int(keep)
    if n < 4:
        raise ValueError("FITQ beam pass needs at least 4 steps")
    tab, fine = _err_tables(X, code, fma)
    inf = float("inf")
    bG = torch.zeros(B, K, dtype=torch.int64, device=dev)
    bM = torch.full((B, K), inf, dtype=torch.float32, device=dev)
    bG[:, 0] = start.to(torch.int64) & _MASKG
    bM[:, 0] = 0.0
    syms = torch.arange(256, dtype=torch.int64, device=dev)
    fused = end is not None
    n_loop = n - 4 if fused else n
    h_sym, h_par = [], []
    for t in range(n_loop):
        bk = bG & 0xFFFF
        order = torch.argsort(bk, dim=1, stable=True)
        bk_s, g_s, m_s = bk.gather(1, order), bG.gather(1, order), bM.gather(1, order)
        new = torch.ones(B, K, dtype=torch.bool, device=dev)
        new[:, 1:] = bk_s[:, 1:] != bk_s[:, :-1]
        slot = new.cumsum(1) - 1
        x = ((g_s[:, :, None] << 8) | syms) & M32
        cst = m_s[:, :, None] + _step_err(coarse_word(x, t, code.coarse), tab[:, t])
        slot_e = slot[:, :, None].expand(B, K, 256)
        best = torch.full((B, K, 256), inf, dtype=torch.float32, device=dev)
        best = best.scatter_reduce(1, slot_e, cst, "amin", include_self=True)
        jm = torch.where(cst == best.gather(1, slot_e), order[:, :, None].expand(B, K, 256), K)
        par = torch.full((B, K, 256), K, dtype=torch.int64, device=dev).scatter_reduce(1, slot_e, jm, "amin")
        sbk = torch.zeros(B, K, dtype=torch.int64, device=dev).scatter(1, slot, bk_s)
        key = ((_bits_of(best) << 24) | (sbk[:, :, None] << 8) | syms).reshape(B, K * 256)
        top, idx = torch.topk(key, K, dim=1, largest=False, sorted=True)
        bM = _float_of(top >> 24)
        bG = top & _MASKG
        h_sym.append((bG & 0xFF).to(torch.uint8))
        h_par.append(par.reshape(B, K * 256).gather(1, idx).clamp_(max=K - 1).to(torch.int16))
    sym_out = torch.zeros(B, n, dtype=torch.int64, device=dev)
    ar = torch.arange(B, device=dev)
    if fused:
        t0 = n - 4
        g_end = end.to(torch.int64) & _MASKG
        fix = [(g_end >> 16) & 0xFF, (g_end >> 8) & 0xFF, g_end & 0xFF]
        s = ((bG[:, :, None] << 8) | syms) & M32
        tot = bM[:, :, None] + _step_err(coarse_word(s, t0, code.coarse), tab[:, t0])
        for i in range(3):
            s = ((s << 8) | fix[i][:, None, None]) & M32
            tot = tot + _step_err(coarse_word(s, t0 + 1 + i, code.coarse), tab[:, t0 + 1 + i])
        pair = (torch.arange(K, dtype=torch.int64, device=dev)[:, None] << 8) | syms
        win = ((_bits_of(tot) << 32) | pair).reshape(B, -1).amin(dim=1)
        if bool(((win >> 32) >= 0x7F800000).any()):
            raise RuntimeError("FITQ encoder: no finite closing path (non-finite targets)")
        j = (win >> 8) & 0xFFFFF
        sym_out[:, t0] = win & 0xFF
        for i in range(3):
            sym_out[:, t0 + 1 + i] = fix[i]
    else:
        if not bool(torch.isfinite(bM[:, 0]).all()):
            raise RuntimeError("FITQ encoder: no finite path (non-finite targets)")
        j = torch.zeros(B, dtype=torch.int64, device=dev)
    for t in range(n_loop - 1, -1, -1):
        sym_out[:, t] = h_sym[t][ar, j].to(torch.int64)
        j = h_par[t][ar, j].to(torch.int64)
    g = start.to(torch.int64) & _MASKG
    xs = torch.empty(B, n, dtype=torch.int64, device=dev)
    for t in range(n):
        xs[:, t] = ((g << 8) | sym_out[:, t]) & M32
        g = xs[:, t] & _MASKG
    c = coarse_words_all(xs, code.coarse)
    fp = torch.zeros(B, n, dtype=torch.int64, device=dev)
    for v in range(4):
        cv = (c >> (8 * v)) & 0xFF
        fp |= fine[:, :, v].gather(2, cv[..., None]).squeeze(-1) << (4 * v)
    return xs | (fp << 32)


def _ext():
    from ....ext import exllamav3_ext
    return exllamav3_ext


def _beam_pass(X, start, end, code: SplitCode, keep: int, reference: bool, fma: bool):
    if X.is_cuda:
        e = end if end is not None else _empty_cached(X.device, torch.int32)
        states, status = _ext().fitq_encode_pass(X, start, e, _L, _KSC, code.f_bits, code.qmode, code.sc, code.delta,
                                                 keep, 0, _FV_CPU, code.centre, code.unit, reference)
        return states, status
    return _beam_pass_torch(X, start, end, code, keep, fma), None


def _encode_two_pass(
    Xc: torch.Tensor,
    code: SplitCode,
    keep: int,
    reference: bool,
    fma: bool,
    first_seq: int = 0,
    seq_indices: torch.Tensor | None = None,
):
    """The two beam passes of the tail-biting rule, one kernel launch (or torch pass) each."""
    h = Xc.shape[1] // 2
    z = torch.zeros(Xc.shape[0], dtype=torch.int32, device=Xc.device)
    st1, s1 = _beam_pass(torch.roll(Xc, h, dims=1).contiguous(), z, None, code, keep, reference, fma)
    o = (((st1[:, h] & M32) >> _KSC) & _MASKG).to(torch.int32).contiguous()
    st, s2 = _beam_pass(Xc, o, o, code, keep, reference, fma)
    if s1 is not None:
        bad = (s1 != 0) | (s2 != 0)
        if bool(bad.any()):
            first = int(bad.nonzero()[0, 0])
            seq_id = first_seq + (int(seq_indices[first].item()) if seq_indices is not None else first)
            raise RuntimeError(f"FITQ encoder: kernel status {int(s1[first])}/{int(s2[first])} for sequence "
                               f"{seq_id} (non-finite targets or a truncated candidate buffer)")
    return st


def _encode_fused(Xc: torch.Tensor, code: SplitCode, keep: int, fma: bool, first_seq: int = 0) -> torch.Tensor:
    """Both passes in one persistent-CTA launch of fitq_beam.cu; rare unsettled tiles go to fitq_pmsplit.cu."""
    st, retry_idx = _ext().fitq_encode_tiles(
        Xc, code.qmode, code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
    )
    if retry_idx.numel():
        if retry_idx.numel() > 1:
            retry_idx = torch.sort(retry_idx).values
        st[retry_idx] = _encode_two_pass(
            Xc[retry_idx].contiguous(), code, keep, False, fma, first_seq, seq_indices=retry_idx,
        )
    return st


def encode_tiles(X: torch.Tensor, code: SplitCode, keep: int = DEFAULT_KEEP, *, reference: bool = False,
                 fma: bool = True, chunk: int | None = None) -> torch.Tensor:
    """Tail-biting encode of targets X [B, 64, 4] (fp32, in units of the row scale) -> states [B, 64] int64.

    QTIP two-pass rule as in FITQ pmvit.PMCode._encode: pass 1 on the sequence rolled by n/2 from group 0 with a
    free end; the overlap group is the one entering rolled step n/2; pass 2 starts and ends in it. CUDA tensors
    use the fused class-list beam kernel up to keep 2048 and the vendored pmsplit kernel otherwise (`reference`
    selects its unpruned reference pass); CPU tensors use the torch implementation of the same rule. The stream-order
    codes use `fitq_stream.encode_tiles`."""
    if isinstance(code, StreamCode):
        return fitq_stream.encode_tiles(X, code, keep, reference=reference)
    if not isinstance(code, SplitCode):
        raise TypeError(f"FITQ encoder expects a SplitCode, got {type(code).__name__}")
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[1:] != (64, 4):
        raise ValueError("FITQ encoder expects fp32 targets [B, 64, 4]")
    if keep < 1:
        raise ValueError(f"FITQ encoder expects keep >= 1, got {keep}")
    B, n = X.shape[0], X.shape[1]
    if B == 0:
        return torch.empty(0, n, dtype=torch.int64, device=X.device)
    if chunk is None:
        chunk = B if X.is_cuda else max(1, (1 << 16) // max(keep, 1))
    fused = X.is_cuda and not reference and 1 <= keep <= _BEAM_MAX_KEEP
    out = []
    for i in range(0, B, chunk):
        Xc = X[i:i + chunk].contiguous()
        out.append(_encode_fused(Xc, code, keep, fma, i) if fused else _encode_two_pass(Xc, code, keep, reference, fma, i))
    return torch.cat(out) if len(out) > 1 else out[0]


def encode_tiles_batch(X: torch.Tensor, code: SplitCode, keep: int = DEFAULT_KEEP, *,
                       segments: list[int] | tuple[int, ...] | None = None) -> torch.Tensor:
    """Encode one LDLQ step of several projections at once: X [B, 64, 4] is the concatenation of each projection's
    tiles (segments = tile count per projection, summing to B). Returns states [B, 64] int64, bit-identical to
    concatenating `encode_tiles` of every segment.

    Tiles are independent sequences, so on CUDA all B tiles execute in one persistent-CTA kernel launch with a
    bounded resident backtrack workspace (no per-segment launch/sync overhead and no O(B) scratch blowup)."""
    if not isinstance(code, SplitCode):
        raise TypeError(f"FITQ encoder expects a SplitCode, got {type(code).__name__}")
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[1:] != (64, 4):
        raise ValueError("FITQ encoder expects fp32 targets [B, 64, 4]")
    if keep < 1:
        raise ValueError(f"FITQ encoder expects keep >= 1, got {keep}")
    segs = [X.shape[0]] if segments is None else [int(s) for s in segments]
    if any(s < 0 for s in segs) or sum(segs) != X.shape[0]:
        raise ValueError("segments must be non-negative tile counts summing to X.shape[0]")
    if X.shape[0] == 0:
        return torch.empty(0, X.shape[1], dtype=torch.int64, device=X.device)
    if X.is_cuda and 1 <= keep <= _BEAM_MAX_KEEP:
        Xc = X if X.is_contiguous() else X.contiguous()
        return _encode_fused(Xc, code, keep, True, 0)
    return encode_tiles(X, code, keep)


def check_tailbiting(states: torch.Tensor) -> bool:
    """Whether every state shifts out of its predecessor (cyclically): x_t >> 8 == x_{t-1} mod 2^24."""
    s = states & M32
    return bool(((s >> _KSC) == (torch.roll(s, 1, dims=1) & _MASKG)).all())


# --------------------------------------------------------------------------------------------- rounding
def _floor_row_scale(s: torch.Tensor) -> torch.Tensor:
    """An FP32 row scale with FITQ's floor: a scale below the smallest normal FP32 (an all-zero or vanishing output)
    becomes SCALE_FLOOR, so every stored scale is a finite normal FP32."""
    if not bool(torch.isfinite(s).all()):
        raise ValueError("FITQ row scale is not finite (overflow or non-finite weights)")
    return torch.where(s < FP32_NORMAL_MIN, torch.full_like(s, SCALE_FLOOR), s)


def rms_row_scale(weight: torch.Tensor) -> torch.Tensor:
    """The row scale of a trellis code, FP32 [n]: the RMS over the input features of each output column of the rotated
    weight [k, n], reduced in FP64 and rounded once to FP32 (FITQ 2.0 `trellis._row_rms_fp64`, op for op: rows of
    the [n, k] orientation in chunks of at most 16 MiB of FP64), then floored (`_floor_row_scale`)."""
    k, n = weight.shape
    chunk = max(1, min(n, _RMS_TEMP_BYTES // max(1, k * 8)))
    rms = [weight[:, c:c + chunk].T.contiguous().double().pow_(2).mean(1).sqrt().float() for c in range(0, n, chunk)]
    return _floor_row_scale(torch.cat(rms))


@torch.no_grad()
def _ldlq_split_impl(weight: torch.Tensor, L: torch.Tensor | None, code: SplitCode, keep: int, pb=None,
                     *, reference: bool = False, fma: bool = True, direct_trellis: bool = False,
                     use_beam: bool = True):
    device = weight.device
    k, n = weight.shape
    tn = n // 16
    srow = rms_row_scale(weight)
    buf_k = 128 if k % 128 == 0 else 16
    prod_cache = torch.zeros((k, n), dtype=torch.float32, device=device)
    weight_q = torch.empty((k, n), dtype=torch.float32, device=device)
    done = 0

    if use_beam and device.type == "cuda" and not reference and 1 <= keep <= _BEAM_MAX_KEEP:
        ext = _ext()
        status_acc = torch.zeros(1, dtype=torch.int32, device=device)
        diff_buf = torch.empty((buf_k, n), dtype=torch.float32, device=device) if L is not None else None
        empty_f32 = _empty_cached(device, torch.float32)
        empty_i64 = _empty_cached(device, torch.int64)
        empty_i32 = _empty_cached(device, torch.int32)
        if direct_trellis:
            trellis = torch.empty((k // 16, tn, code.tile_width), dtype=torch.int16, device=device)
            trellis_u32 = trellis.view(torch.int32)
            words = None
        else:
            words = torch.empty((k // 16, tn, code.words), dtype=torch.int64, device=device)
            trellis = None
            trellis_u32 = None
        for j in range(k, 0, -buf_k):
            i = j - buf_k
            b_w, b_q, b_pc = weight[i:j], weight_q[i:j], prod_cache[i:j]
            b_L = None if L is None else L[i:j]
            for bj in range(buf_k, 0, -16):
                bi = bj - 16
                comp = b_pc[bi:bj]
                if b_L is not None and bj < buf_k:
                    comp.addmm_(b_L[bj:, i + bi:i + bj].T, diff_buf[bj:], alpha=1.0, beta=1.0)
                blk_idx = (i + bi) // 16
                ext.fitq_encode_ldlq_block(
                    b_w[bi:bj], comp, srow, b_q[bi:bj],
                    diff_buf[bi:bj] if b_L is not None else empty_f32,
                    words[blk_idx] if words is not None else empty_i64,
                    trellis_u32[blk_idx] if trellis_u32 is not None else empty_i32,
                    status_acc,
                    code.qmode, code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
                )
                done += 1
                if pb:
                    pb.update(done)
            if b_L is not None and i > 0:
                prod_cache[:i].addmm_(b_L[:, :i].T, diff_buf, alpha=1.0, beta=1.0)
        st_err = int(status_acc.item())
        if st_err & 2:
            # Rare unsettled tile (e.g. |x| > 1e15 or extreme tie overflow): transparently rerun on pmsplit.
            # Checked before bit 1 because a skipped retry tile leaves b_q/diff_buf unwritten for later blocks;
            # genuine non-finite inputs will still raise in the pmsplit fallback.
            return _ldlq_split_impl(weight, L, code, keep, pb=None, reference=reference, fma=fma,
                                    direct_trellis=direct_trellis, use_beam=False)
        if st_err & 1:
            raise RuntimeError("FITQ encoder: non-finite targets in ldlq_split")
        if st_err & 4:
            raise RuntimeError("FITQ ldlq produced non-finite weights")
        return weight_q, (trellis if direct_trellis else words), srow

    words = torch.empty((k // 16, tn, code.words), dtype=torch.int64, device=device)
    for j in range(k, 0, -buf_k):
        i = j - buf_k
        b_w, b_q, b_pc = weight[i:j], weight_q[i:j], prod_cache[i:j]
        b_L = None if L is None else L[i:j]
        for bj in range(buf_k, 0, -16):
            bi = bj - 16
            comp = b_pc[bi:bj]
            if b_L is not None and bj < buf_k:
                comp.addmm_(b_L[bj:, i + bi:i + bj].T, b_w[bj:] - b_q[bj:], alpha=1.0, beta=1.0)
            rows = (b_w[bi:bj] + comp) / srow
            X = _tile(rows).reshape(tn, 64, 4).contiguous()
            st = _encode_two_pass(X, code, keep, reference, fma) if (not use_beam and device.type == "cuda") else encode_tiles(X, code, keep, reference=reference, fma=fma)
            q = qbytes_to_values(states_to_qbytes(st, code), code).reshape(1, tn, 256)
            b_q[bi:bj] = _untile(q) * srow
            words[(i + bi) // 16] = states_to_fitq_words(st, code)
            done += 1
            if pb:
                pb.update(done)
        if b_L is not None and i > 0:
            prod_cache[:i].addmm_(b_L[:, :i].T, b_w - b_q, alpha=1.0, beta=1.0)
    if not bool(torch.isfinite(weight_q).all()):
        raise RuntimeError("FITQ ldlq produced non-finite weights")
    return weight_q, (_words_to_trellis(words) if direct_trellis else words), srow


@torch.no_grad()
def _ldlq_split_batch(weights: list, Ls: list, code: SplitCode, keep: int):
    """Block LDLQ of several matrices in lockstep, bit-identical to `_ldlq_split_impl(..., direct_trellis=True)` on
    each: every matrix keeps its own buffers and its own feedback GEMMs, and each 16-row block step encodes the
    tiles of all matrices in one fused-kernel launch (tiles are independent 16-column sequences, so the matrices
    sit side by side as one wide block). Needs CUDA, a beam-sized keep, one shared [k, n] geometry and every L.
    Returns [(weight_q, trellis, srow)], or None when a tile needs the pmsplit retry, which the caller runs per
    matrix through `_ldlq_split_impl`."""
    count = len(weights)
    k, n = weights[0].shape
    device = weights[0].device
    if (count == 0 or any(tuple(w.shape) != (k, n) or w.device != device for w in weights)
            or any(L is None for L in Ls) or len(Ls) != count or device.type != "cuda"
            or not 1 <= keep <= _BEAM_MAX_KEEP or k % 128):
        raise ValueError("batched FITQ LDLQ needs CUDA matrices of one geometry, each with its L")
    tn, buf_k = n // 16, 128
    ext = _ext()
    # Keep exact [count, k, n] layout for prod/diffs so baddbmm/addmm_ match solo strides bit-for-bit.
    srows = [rms_row_scale(w) for w in weights]
    srow_cat = torch.cat(srows)
    prod = torch.zeros((count, k, n), dtype=torch.float32, device=device)
    quant = torch.empty((count, k, n), dtype=torch.float32, device=device)
    diffs = torch.zeros((count, buf_k, n), dtype=torch.float32, device=device)
    trellises = torch.empty((count, k // 16, tn, code.tile_width), dtype=torch.int16, device=device)
    status_acc = torch.zeros(1, dtype=torch.int32, device=device)
    empty_i64 = _empty_cached(device, torch.int64)
    if count > 1:
        w_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        comp_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        q_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        diff_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        trellis_cat = torch.empty((count * tn, code.tile_width), dtype=torch.int16, device=device)
        trellis_cat_u32 = trellis_cat.view(torch.int32)
    for j in range(k, 0, -buf_k):
        i = j - buf_k
        span = torch.stack([w[i:j] for w in weights]) if count > 1 else None
        diagonal = torch.stack([L[i:j, i:j] for L in Ls])
        for bj in range(buf_k, 0, -16):
            bi = bj - 16
            blk_idx = (i + bi) // 16
            comp = prod[:, i + bi:i + bj]
            if bj < buf_k:
                torch.baddbmm(comp, diagonal[:, bj:, bi:bj].transpose(1, 2), diffs[:, bj:], out=comp)
            if count == 1:
                ext.fitq_encode_ldlq_block(
                    weights[0][i + bi:i + bj], comp[0], srow_cat, quant[0, i + bi:i + bj],
                    diffs[0, bi:bj], empty_i64, trellises[0, blk_idx].view(torch.int32), status_acc,
                    code.qmode, code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
                )
            else:
                # The fused encoder expects matrices side by side along the column axis.
                w_cat.view(16, count, n).copy_(span[:, bi:bj].transpose(0, 1))
                comp_cat.view(16, count, n).copy_(comp.transpose(0, 1))
                ext.fitq_encode_ldlq_block(
                    w_cat, comp_cat, srow_cat, q_cat, diff_cat, empty_i64, trellis_cat_u32, status_acc,
                    code.qmode, code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
                )
                quant[:, i + bi:i + bj].copy_(q_cat.view(16, count, n).transpose(0, 1))
                diffs[:, bi:bj].copy_(diff_cat.view(16, count, n).transpose(0, 1))
                trellises[:, blk_idx].copy_(trellis_cat.view(count, tn, code.tile_width))
        if i > 0:
            for m in range(count):
                prod[m][:i].addmm_(Ls[m][i:j][:, :i].T, diffs[m], alpha=1.0, beta=1.0)
    st_err = int(status_acc.item())
    if st_err & 2:
        return None
    if st_err & 1:
        raise RuntimeError("FITQ encoder: non-finite targets in ldlq_split")
    if st_err & 4:
        raise RuntimeError("FITQ ldlq produced non-finite weights")
    # Packed projections outlive the batch and may be serialized independently.
    return [(quant[m].clone() if count > 1 else quant[m], trellises[m].clone() if count > 1 else trellises[m], srows[m])
            for m in range(count)]


@torch.no_grad()
def ldlq_split(weight: torch.Tensor, L: torch.Tensor | None, code: SplitCode, keep: int, pb=None,
               *, reference: bool = False, fma: bool = True):
    """Block LDLQ (16 input features per block, last block first; same feedback as quantize.ldlq) with the FITQ
    split-trellis tile encoder and FITQ's per-output row scale.

    weight [k, n] rotated; L block-LDL factor of the conjugated Hessian with a zero diagonal, or None (no
    feedback). Returns (weight_q [k, n], tile words [k/16, n/16, 8K] int64 in FITQ 2.0 planar order, srow fp32 [n])."""
    return _ldlq_split_impl(weight, L, code, keep, pb, reference=reference, fma=fma, direct_trellis=False)


def _plain8_fused(W: torch.Tensor, lazy: int) -> bool:
    """Whether ``fitq_plain8_block`` takes this matrix: FP32 on an NVIDIA device (HIP also reports ``is_cuda``),
    a lazy block the kernel holds, and the extension loaded. Anything else runs the per-column loop, which
    returns the same bits."""
    if not W.is_cuda or W.dtype != torch.float32 or lazy > 128:
        return False
    from ..... import extension
    from ....ext import exllamav3_runtime_available
    return not extension._host_is_rocm() and exllamav3_runtime_available()


def _plain8_refit_exact_2d(qH_2d: torch.Tensor, W_2d: torch.Tensor, u8_2d: torch.Tensor, s_2d: torch.Tensor) -> torch.Tensor:
    """Exact reference plain8 FP64 row-scale refit for one [n_out, n_in] matrix (matches ldlq_plain8 op for op)."""
    q = u8_2d.to(torch.float32) - 128.0
    num = (qH_2d.double() * W_2d.double()).sum(dim=1, keepdim=True)
    den = (qH_2d.double() * q.double()).sum(dim=1, keepdim=True)
    valid = (den > 0) & (num > 0)
    raw = torch.where(valid, (num / den.clamp_min(1e-30)).float(), s_2d)
    s_cand = torch.where(s_2d > 0, s_2d * (raw / s_2d.clamp_min(1e-30)).clamp(*REFIT_FACTOR), s_2d)
    ok = valid & torch.isfinite(s_cand) & (s_cand >= FP32_NORMAL_MIN)
    delta = (s_cand.double() - s_2d.double()) * ((s_cand.double() + s_2d.double()) * den - 2.0 * num)
    return torch.where(ok & (delta <= 0.0), s_cand, s_2d)


def _plain8_refit_certified(qH: torch.Tensor, W_ref: torch.Tensor, u8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Certified FP64->FP32 plain8 row-scale refit reduction, bit-identical to PyTorch FP64 sum."""
    s_out, ambig_cnt, ambig_idx = _ext().fitq_plain8_refit_reduce(qH, W_ref, u8, s)
    n_ambig = int(ambig_cnt.item())
    if n_ambig > 0:
        # Recompute over each full [n_out, n_in] matrix (never just the ambiguous row subset) so
        # PyTorch's CUDA reduction tree matches single-matrix reference ldlq_plain8 bit for bit.
        if qH.ndim == 2:
            idx = ambig_idx[:n_ambig].to(torch.int64)
            s_exact = _plain8_refit_exact_2d(qH, W_ref, u8, s)
            s_out[idx] = s_exact[idx]
        else:
            n_out = qH.shape[1]
            by_mat: dict[int, list[int]] = {}
            for row_id in ambig_idx[:n_ambig].tolist():
                m_i, r_i = divmod(int(row_id), n_out)
                by_mat.setdefault(m_i, []).append(r_i)
            for m_i, rows in by_mat.items():
                s_exact = _plain8_refit_exact_2d(qH[m_i], W_ref[m_i], u8[m_i], s[m_i])
                rows_t = torch.tensor(rows, dtype=torch.int64, device=qH.device)
                s_out[m_i, rows_t] = s_exact[rows_t]
    return s_out


@torch.no_grad()
def ldlq_plain8(weight: torch.Tensor, H: torch.Tensor | None, lazy: int = 128, H_refit: torch.Tensor | None = None,
                *, reference: bool = False):
    """FITQ 2.0 plain8, op for op (quantizers.Plain8Quantizer with fp32_scales, driven by rounding._ldlq_steps with
    1-feature blocks): symmetric FP32 absmax / 127 row scale, u = clamp(round(w / s) + 128, 1, 255), GPTQ feedback
    through the upper Cholesky factor of H^-1 (fp64 reverse Cholesky), then the closed-form Hessian-weighted FP32
    row-scale refit on the fixed codes (its factor limited to REFIT_FACTOR).

    weight [k, n] rotated (our [in, out] orientation); H [k, k] the already damped Hessian, or None (plain
    rounding, no refit); H_refit the Hessian of the refit (default H). Returns (weight_q [k, n],
    u uint8 [k, n], srow fp32 [n]).

    Where ``_plain8_fused`` allows, each lazy block's column loop is one ``fitq_plain8_block`` launch,
    bit-identical to the per-column loop that ``reference=True`` and every other matrix runs."""
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("FITQ plain8: non-finite weights")
    W = weight.T.contiguous().clone()          # FITQ orientation [out, in]
    n_out, n_in = W.shape
    W_ref = W.clone()
    s = _floor_row_scale(W.abs().amax(1, keepdim=True) / 127.0)
    z = 128.0
    U = None
    if H is not None:
        Hd = H.to(device=W.device, dtype=torch.float64)
        Lrev = torch.linalg.cholesky(Hd.flip(-2, -1))
        eye = torch.eye(n_in, dtype=torch.float64, device=W.device)
        U = torch.linalg.solve_triangular(Lrev, eye, upper=False).flip(-2, -1).float()
        del Hd, Lrev, eye
        if not bool(torch.isfinite(U).all()):
            raise RuntimeError("FITQ plain8: non-finite Hessian inverse factor")
    u8 = torch.empty((n_out, n_in), dtype=torch.uint8, device=W.device)
    fused = not reference and _plain8_fused(W, lazy)
    Qm = None if (fused and H is not None) else torch.empty_like(W)
    E1 = torch.empty((n_out, lazy), dtype=W.dtype, device=W.device) if (fused and U is not None) else None
    upd_buf = torch.empty(n_out * max(0, n_in - lazy), dtype=W.dtype, device=W.device) if (fused and U is not None and n_in > lazy) else None
    for i1 in range(0, n_in, lazy):
        i2 = min(i1 + lazy, n_in)
        if fused:
            E_cur = None if E1 is None else E1[:, :i2 - i1].contiguous()
            _ext().fitq_plain8_block(W, s, U, u8, Qm, E_cur, i1, i2)
            if U is not None and i2 < n_in:
                rem = n_in - i2
                upd = upd_buf[:n_out * rem].view(n_out, rem)
                torch.matmul(E_cur, U[i1:i2, i2:], out=upd)
                W[:, i2:].sub_(upd)
            continue
        W1 = W[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = None if U is None else U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            wb = W1[:, j:j + 1]
            u = torch.clamp(torch.round(wb / s) + z, 1, 255)
            qb = s * (u - z)
            u8[:, i1 + j:i1 + j + 1] = u.to(torch.uint8)
            Qm[:, i1 + j:i1 + j + 1] = qb
            if U1 is not None:
                e = (wb - qb) / U1[j, j]
                W1[:, j + 1:] -= e @ U1[j:j + 1, j + 1:]
                E1[:, j:j + 1] = e
        if U is not None:
            W[:, i2:] -= E1 @ U[i1:i2, i2:]
    if H is not None:
        Hr = H if H_refit is None else H_refit
        Hf = Hr.to(device=W.device, dtype=torch.float32)
        Hf = 0.5 * (Hf + Hf.T)
        q = u8.to(torch.float32) - z
        qH = q @ Hf
        if fused:
            s = _plain8_refit_certified(qH, W_ref, u8, s)
        else:
            num = (qH.double() * W_ref.double()).sum(dim=1, keepdim=True)
            den = (qH.double() * q.double()).sum(dim=1, keepdim=True)
            valid = (den > 0) & (num > 0)
            # FITQ 2.0 `Plain8Quantizer.ldlq` (fp32_scales): the FP64 optimum rounded to FP32, its ratio to the old scale
            # (FP32) limited to the refit range, times the old scale (FP32).
            raw = torch.where(valid, (num / den.clamp_min(1e-30)).float(), s)
            s_cand = torch.where(s > 0, s * (raw / s.clamp_min(1e-30)).clamp(*REFIT_FACTOR), s)
            ok = valid & torch.isfinite(s_cand) & (s_cand >= FP32_NORMAL_MIN)
            delta = (s_cand.double() - s.double()) * ((s_cand.double() + s.double()) * den - 2.0 * num)
            s = torch.where(ok & (delta <= 0.0), s_cand, s)
        Qm = s * q
    return Qm.T.contiguous(), u8.T.contiguous(), s.flatten()


@torch.no_grad()
def _ldlq_plain8_many(weights: list[torch.Tensor], Hs: list[torch.Tensor], lazy: int = 128):
    """Batched FITQ 2.0 plain8 over M >= 1 matrices of identical [k, n] geometry on CUDA, bit-identical to
    calling `_fitq_ldlq` (`ldlq_plain8` + flip + row-major transpose to `uint8 [n, k]`) on each matrix individually.

    Deduplicates the FP64 reverse-Cholesky inverse factor U and symmetric refit Hessian Hf across
    matrices sharing the exact same Hessian tensor (e.g. gate_proj + up_proj), and eliminates the
    double Hessian flip and redundant transpose/tile copies.
    """
    count = len(weights)
    k, n = weights[0].shape
    device = weights[0].device
    if count == 1:
        W = weights[0].flip(0).T.contiguous().unsqueeze(0)
    else:
        W = torch.stack([w.flip(0).T for w in weights], dim=0).contiguous()  # [M, n_out, n_in]
    if not bool(torch.isfinite(W).all()):
        raise ValueError("FITQ plain8: non-finite weights")
    n_out, n_in = n, k
    W_ref = W.clone()
    s = _floor_row_scale(W.abs().amax(dim=2, keepdim=True) / 127.0)  # [M, n_out, 1]
    z = 128.0

    # Deduplicate Hessians by object identity (shared-Hessian prepare passes the identical tensor).
    unique_map: dict[int, int] = {}
    unique_Hs: list[torch.Tensor] = []
    u_idx_list: list[int] = []
    for H in Hs:
        hid = id(H)
        ui = unique_map.get(hid)
        if ui is None:
            ui = len(unique_Hs)
            unique_map[hid] = ui
            unique_Hs.append(H)
        u_idx_list.append(ui)

    eye = torch.eye(n_in, dtype=torch.float64, device=device)
    # Always factor each distinct Hessian individually (single-matrix cholesky + solve_triangular,
    # never batched potrf/trsm) so every FP64 and FP32 U entry is bitwise-identical to ldlq_plain8.
    if len(unique_Hs) > 1:
        from .quantize import _ensure_cuda_linalg_initialized
        _ensure_cuda_linalg_initialized(device)
        cur_s = torch.cuda.current_stream(device)
        n_st = min(4 if n_in <= 512 else (3 if n_in <= 2048 else 2), len(unique_Hs))
        aux_streams = _plain8_aux_streams(device, n_st)
        for st in aux_streams:
            st.wait_stream(cur_s)
        U_list = [None] * len(unique_Hs)
        Hf_list = [None] * len(unique_Hs)
        for ui, H in enumerate(unique_Hs):
            st = aux_streams[ui % n_st]
            with torch.cuda.stream(st):
                Hd = H.to(device=device, dtype=torch.float64, memory_format=torch.contiguous_format)
                H.record_stream(st)
                Lrev = torch.linalg.cholesky(Hd)
                eye.record_stream(st)
                U_u = torch.linalg.solve_triangular(Lrev, eye, upper=False).flip(-2, -1).float()
                del Hd, Lrev
                Hf = H.flip(0, 1).to(device=device, dtype=torch.float32)
                Hf = (0.5 * (Hf + Hf.T)).contiguous()
                U_u.record_stream(cur_s)
                Hf.record_stream(cur_s)
            U_list[ui] = U_u
            Hf_list[ui] = Hf
        for st in aux_streams:
            cur_s.wait_stream(st)
    else:
        H = unique_Hs[0]
        Hd = H.to(device=device, dtype=torch.float64, memory_format=torch.contiguous_format)
        Lrev = torch.linalg.cholesky(Hd)
        U_u = torch.linalg.solve_triangular(Lrev, eye, upper=False).flip(-2, -1).float()
        del Hd, Lrev
        U_list = [U_u]
        Hf = H.flip(0, 1).to(device=device, dtype=torch.float32)
        Hf_list = [(0.5 * (Hf + Hf.T)).contiguous()]
    del eye
    # Preserve native stride layout of solve_triangular().flip().float() so cuBLAS selects the exact same SGEMM kernel.
    if len(unique_Hs) == 1:
        U_unique = U_list[0].unsqueeze(0)
    elif U_list[0].stride(0) == 1 and U_list[0].stride(1) == n_in:
        U_unique = torch.stack([u.T for u in U_list], dim=0).contiguous().transpose(1, 2)
    else:
        U_unique = torch.stack(U_list, dim=0).contiguous()  # [U_cnt, n_in, n_in]
    if not bool(torch.isfinite(U_unique).all()):
        raise RuntimeError("FITQ plain8: non-finite Hessian inverse factor")
    u_idx = torch.tensor(u_idx_list, dtype=torch.int32, device=device)

    ext = _ext()
    u8 = torch.empty((count, n_out, n_in), dtype=torch.uint8, device=device)
    E1 = torch.empty((count, n_out, lazy), dtype=torch.float32, device=device)
    upd_buf = torch.empty(n_out * max(0, n_in - lazy), dtype=torch.float32, device=device) if n_in > lazy else None
    for i1 in range(0, n_in, lazy):
        i2 = min(i1 + lazy, n_in)
        width = i2 - i1
        E_cur = E1 if width == lazy else E1[:, :, :width].contiguous()
        ext.fitq_plain8_block_batch(W, s, U_unique, u_idx, u8, None, E_cur, i1, i2)
        if i2 < n_in:
            rem = n_in - i2
            upd = upd_buf[:n_out * rem].view(n_out, rem)
            for m in range(count):
                torch.matmul(E_cur[m], U_unique[u_idx_list[m], i1:i2, i2:], out=upd)
                W[m, :, i2:].sub_(upd)
    del W, E1, upd_buf, U_unique, U_list

    # Vectorized closed-form row-scale refit across all M matrices reusing deduplicated Hf,
    # using certified fused FP64 register reduction (zero intermediate FP64 global tensors).
    q = u8.to(torch.float32) - z
    qH = torch.empty_like(q)
    for m in range(count):
        torch.matmul(q[m], Hf_list[u_idx_list[m]], out=qH[m])
    del Hf_list, q
    s = _plain8_refit_certified(qH, W_ref, u8, s).contiguous()
    del qH, W_ref

    weight_q_all = torch.empty((count, k, n), dtype=torch.float32, device=device)
    q_all = torch.empty((count, n, k), dtype=torch.uint8, device=device)
    ext.fitq_plain8_finalize_tile(u8, s, weight_q_all, q_all)
    return [(weight_q_all[m], q_all[m], s[m].flatten()) for m in range(count)]


_REFIT_CHUNK_ELEMENTS = 1 << 24      # elements per column chunk of the refit's FP64 work matrices
REFIT_FACTOR = (0.8, 1.25)           # the refit moves no row scale by a factor outside this range
_OZAKI_REFIT_SLICES = 7              # Base-254 slices (7*127^2*16384 < 2^31; trunc ~ 2.9e-17 << gamma_k)
_OZAKI_BASE = 254.0


def _ozaki_refit_available(weight: torch.Tensor, H: torch.Tensor) -> bool:
    if (
        not weight.is_cuda
        or not H.is_cuda
        or weight.device != H.device
        or weight.dtype != torch.float32
        or H.dtype != torch.float32
        or weight.ndim != 2
        or H.ndim != 2
    ):
        return False
    k, n = weight.shape
    if k < 16 or k > 16384 or (k & 7) != 0 or n < 8 or (n & 7) != 0 or H.shape != (k, k):
        return False
    from ..... import extension
    from ....ext import exllamav3_runtime_available
    return not extension._host_is_rocm() and exllamav3_runtime_available()


@torch.no_grad()
def _ozaki_refit_batch(
    items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    H: torch.Tensor,
    reg_addend: float,
    decode,
    *,
    rotation_out: int,
    G_cached: torch.Tensor | None = None,
    num_slices: int = _OZAKI_REFIT_SLICES,
) -> list[tuple[torch.Tensor, torch.Tensor | None, int]]:
    """Certified Base-254 Ozaki INT8 Tensor-Core row-scale refit for M matrices sharing (H, reg_addend).

    Each item is ``(weight [k, n], base [k, n], trellis, srow [n], sv)``. Every column whose FP32
    rounded minimizer and improvement sign are unconditionally certified within the rigorous
    Ozaki + Higham ``gamma_k`` DGEMM error interval is accepted/rejected directly; any uncertified
    column is recomputed over its exact full-width reference chunk slice so every output is 100%
    bitwise-identical to :func:`refit_row_scales`.
    """
    from .quantize import blockwise_preapply_had_r_, rotation_width

    M_total = len(items)
    k, n = items[0][0].shape
    rotation_width(n, rotation_out)
    device = items[0][0].device
    f64 = torch.float64
    ext = _ext()
    S = int(num_slices)
    P = S - 1
    # Exact reference chunk width used by refit_row_scales (for bitwise-identical fallback & dropped check).
    ref_step = max(1, _REFIT_CHUNK_ELEMENTS // (max(k, 1) * rotation_out)) * rotation_out
    G_lazy = G_cached

    def _get_G():
        nonlocal G_lazy
        if G_lazy is None:
            G_tmp = H.to(device=device, dtype=f64, copy=True)
            G_tmp.diagonal().sub_(float(reg_addend))
            G_lazy = (G_tmp + G_tmp.T).mul_(0.5)
        return G_lazy

    results: list[tuple[torch.Tensor, torch.Tensor | None, int]] = []
    G_slices = G_scale = G_norm = gs_rel32 = None
    try:
        # Slice shared undamped Hessian G = 0.5*(H + H^T) - reg*I ONCE in CUDA (zero [k, k] FP64 allocation!).
        G_slices, G_scale = ext.fitq_ozaki_slice_sym_g_i8(H, float(reg_addend), S)

        # Normalized FP32 |G[r, c]| / G_scale[r] in [0, 0.5] for rigorous Higham gamma_k DGEMM bound
        # (immune to overflow/underflow on normal scales; extreme scales inject +inf and fail closed to FP64).
        g_max = G_scale.amax()
        scale_lo = math.ldexp(1.0, -110)
        scale_hi = math.ldexp(1.0, 120)
        gs_lo = torch.maximum(g_max * math.ldexp(1.0, -120), torch.tensor(scale_lo, dtype=f64, device=device))
        gs_zero = G_scale == 0.0
        gs_ok = torch.isfinite(G_scale) & (gs_zero | ((G_scale >= gs_lo) & (G_scale <= scale_hi)))
        gs_pos = gs_ok & (~gs_zero)
        safe_gs = torch.where(gs_pos, G_scale, torch.ones_like(G_scale))
        half_inv_gs32 = torch.where(gs_pos, (0.5 / safe_gs).to(torch.float32),
                                    torch.zeros(k, dtype=torch.float32, device=device))
        G_norm = H * half_inv_gs32[:, None]
        G_norm.add_(H.T * half_inv_gs32[:, None])
        G_norm.diagonal().copy_(
            (H.diagonal().to(f64).sub(float(reg_addend)).abs() / safe_gs).to(torch.float32)
        )
        G_norm.abs_()
        gs_rel32 = torch.where(
            gs_ok,
            torch.where(g_max > 0, (G_scale / g_max.clamp_min(scale_lo)).to(torch.float32),
                        torch.zeros(k, dtype=torch.float32, device=device)),
            torch.full((k,), float("inf"), dtype=torch.float32, device=device),
        )
        del gs_lo, gs_zero, gs_ok, gs_pos, safe_gs, half_inv_gs32

        # Rigorous per-entry error bounds covering:
        # 1) Base-254 truncation + sub-leading slicing roundoff (c_trunc * G_scale * M_scale),
        # 2) Reference FP64 DGEMM rounding (Higham gamma_k) + Ozaki s=0 slicing & diagonal-sum FP64
        #    roundoff on |G| @ |M| (c_abs_dgemm),
        # 3) Outer FP64 dot-product accumulation order differences (eps_dot).
        u64 = math.ldexp(1.0, -53)
        gamma_k = (k * u64) / (1.0 - k * u64)
        trunc_per_term = 0.25 * (_OZAKI_BASE ** (-S))
        for a_i in range(S):
            mb = min(S, P - a_i + 1)
            trunc_per_term += 0.25 * (_OZAKI_BASE ** (-a_i - mb))
        c_trunc = 1.02 * k * (trunc_per_term + 0.5 * u64 / (_OZAKI_BASE - 1.0))
        c_abs_dgemm = gamma_k + (30 * P + 50) * u64
        eps_dot = 4.0 * gamma_k
        floor_gm = k * math.ldexp(1.0, -123)
        floor_outer = (k * k) * math.ldexp(1.0, -124) * g_max

        # Each Ozaki refit element uses (P+1)*2*4 = 56 B in diag_i32 + S*2 = 14 B in M_slices_T at S=7.
        # Sub-batch M when k*n <= _REFIT_CHUNK_ELEMENTS, and chunk columns of a huge single matrix when
        # k*n > _REFIT_CHUNK_ELEMENTS, bounding Ozaki scratch to <= ~1.1 GiB (<= 896 MiB diag_i32) while
        # reusing G_slices and G_norm across all sub-batches and column chunks.
        max_m = max(1, _REFIT_CHUNK_ELEMENTS // max(k * n, 1))
        col_step = n if k * n <= _REFIT_CHUNK_ELEMENTS else max(8, (_REFIT_CHUNK_ELEMENTS // max(k, 1)) // 8 * 8)

        def _certify_chunk(W_c: torch.Tensor, B_c: torch.Tensor, s_c: torch.Tensor):
            M_c, _, cn = W_c.shape
            cn_tot = M_c * cn
            M_slices_T, M_scale, x_gs, w_gs = ext.fitq_ozaki_slice_refit_m_i8(W_c, B_c, G_scale, S)
            diag_i32 = ext.fitq_ozaki_int8_gemm_diags(G_slices, M_slices_T, P, 1)
            del M_slices_T
            e, g, a, e_abs, g_abs, a_abs = ext.fitq_ozaki_refit_reduce(W_c, B_c, diag_i32, G_scale, M_scale)
            del diag_i32

            mx = M_scale[:cn_tot]
            mw = M_scale[cn_tot:]
            ms_zero = M_scale == 0.0
            ms_ok = torch.isfinite(M_scale) & (ms_zero | ((M_scale >= scale_lo) & (M_scale <= scale_hi)))
            ms_pos = ms_ok & (~ms_zero)
            inv_m = torch.where(
                ms_pos,
                (1.0 / torch.where(ms_pos, M_scale, torch.ones_like(M_scale))).to(torch.float32),
                torch.where(ms_zero, torch.zeros(2 * cn_tot, dtype=torch.float32, device=device),
                            torch.full((2 * cn_tot,), float("inf"), dtype=torch.float32, device=device)),
            )
            M_norm = torch.empty((k, 2 * cn_tot), dtype=torch.float32, device=device)
            for m_i in range(M_c):
                sl_x = slice(m_i * cn, (m_i + 1) * cn)
                sl_w = slice(cn_tot + m_i * cn, cn_tot + (m_i + 1) * cn)
                torch.sub(W_c[m_i], B_c[m_i], out=M_norm[:, sl_x]).abs_().mul_(inv_m[sl_x])
                torch.abs(B_c[m_i], out=M_norm[:, sl_w]).mul_(inv_m[sl_w])
            GM_norm = G_norm @ M_norm
            Xn_gs = M_norm[:, :cn_tot] * gs_rel32[:, None]
            Wn_gs = M_norm[:, cn_tot:] * gs_rel32[:, None]
            ee_abs = (Xn_gs * GM_norm[:, :cn_tot]).sum(dim=0, dtype=f64) * (g_max * mx * mx * 1.06) + floor_gm * x_gs * mx + floor_outer * mx * mx
            gg_abs = (Wn_gs * GM_norm[:, :cn_tot]).sum(dim=0, dtype=f64) * (g_max * mw * mx * 1.06) + floor_gm * w_gs * mx + floor_outer * mw * mx
            aa_abs = (Wn_gs * GM_norm[:, cn_tot:]).sum(dim=0, dtype=f64) * (g_max * mw * mw * 1.06) + floor_gm * w_gs * mw + floor_outer * mw * mw
            del M_norm, GM_norm, Xn_gs, Wn_gs, inv_m, ms_zero, ms_ok, ms_pos

            de = (x_gs * mx * c_trunc + c_abs_dgemm * ee_abs + eps_dot * e_abs) * 1.05
            dg = (w_gs * mx * c_trunc + c_abs_dgemm * gg_abs + eps_dot * g_abs) * 1.05
            da = (w_gs * mw * c_trunc + c_abs_dgemm * aa_abs + eps_dot * a_abs) * 1.05

            a_lo = a - da
            a_hi = a + da
            g_lo = g - dg
            g_hi = g + dg
            fin_ag = (
                torch.isfinite(a_lo) & torch.isfinite(a_hi)
                & torch.isfinite(g_lo) & torch.isfinite(g_hi)
                & torch.isfinite(e) & torch.isfinite(de)
            )
            cert_live = fin_ag & (a_lo > 0.0)
            cert_dead = fin_ag & (a_hi <= 0.0)
            safe_a_lo = torch.where(cert_live, a_lo, torch.ones_like(a_lo))
            safe_a_hi = torch.where(cert_live, a_hi, torch.ones_like(a_hi))
            r_lo = torch.where(g_lo >= 0.0, g_lo / safe_a_hi, g_lo / safe_a_lo)
            r_hi = torch.where(g_hi >= 0.0, g_hi / safe_a_lo, g_hi / safe_a_hi)
            t_lo = s_c * (1.0 + r_lo).clamp(*REFIT_FACTOR) * (1.0 - 1e-14)
            t_hi = s_c * (1.0 + r_hi).clamp(*REFIT_FACTOR) * (1.0 + 1e-14)
            s_cand_lo = t_lo.to(torch.float32).to(f64)
            s_cand_hi = t_hi.to(torch.float32).to(f64)
            cert_scand = cert_live & (s_cand_lo == s_cand_hi)

            s_cand_c = s_cand_lo
            ok = cert_scand & torch.isfinite(s_cand_c) & (s_cand_c >= FP32_NORMAL_MIN)
            delta = s_cand_c / s_c - 1.0
            chg_hat = delta * (delta * a - 2.0 * g)
            d_abs = delta.abs()
            d_chg = d_abs * (d_abs * da + 2.0 * dg) * 1.05 + 1e-14 * d_abs * (d_abs * a.abs() + 2.0 * g.abs())
            cert_chg_sign = (chg_hat + d_chg < 0.0) | (chg_hat - d_chg >= 0.0)
            echg_hat = e + chg_hat
            d_echg = (de + d_chg) * 1.05 + 1e-14 * (e.abs() + chg_hat.abs())
            cert_echg_sign = (echg_hat - d_echg >= 0.0) | (echg_hat + d_echg < 0.0)
            need_echg = ok & (chg_hat + d_chg < 0.0)
            cert_accept = cert_dead | (cert_scand & (~ok | (cert_chg_sign & (~need_echg | cert_echg_sign))))
            accept_c = ok & (chg_hat < 0.0) & (echg_hat >= 0.0)
            return s_cand_c, accept_c, ~cert_accept

        for m0 in range(0, M_total, max_m):
            sub = items[m0:m0 + max_m]
            M = len(sub)
            MN = M * n
            stored_list = [it[3].to(device=device, dtype=torch.float32).flatten() for it in sub]
            s_all = torch.cat(stored_list).to(f64) if M > 1 else stored_list[0].to(f64)
            if col_step == n:
                W_batch = sub[0][0].unsqueeze(0) if M == 1 else torch.stack([it[0] for it in sub], dim=0)
                B_batch = sub[0][1].unsqueeze(0) if M == 1 else torch.stack([it[1] for it in sub], dim=0)
                s_cand, accept, ambig_mask = _certify_chunk(W_batch, B_batch, s_all)
                del W_batch, B_batch
            else:
                # Huge single matrix (k*n > _REFIT_CHUNK_ELEMENTS => M == 1): column-chunk Ozaki scratch.
                s_cand = torch.empty(n, dtype=f64, device=device)
                accept = torch.empty(n, dtype=torch.bool, device=device)
                ambig_mask = torch.empty(n, dtype=torch.bool, device=device)
                weight_0, base_0 = sub[0][0], sub[0][1]
                for c0 in range(0, n, col_step):
                    c1 = min(c0 + col_step, n)
                    W_c = weight_0[:, c0:c1].contiguous().unsqueeze(0)
                    B_c = base_0[:, c0:c1].contiguous().unsqueeze(0)
                    sc_c, acc_c, amb_c = _certify_chunk(W_c, B_c, s_all[c0:c1])
                    s_cand[c0:c1] = sc_c
                    accept[c0:c1] = acc_c
                    ambig_mask[c0:c1] = amb_c
                    del W_c, B_c

            # Coalesce ambig count, per-matrix accepted counts, and dropped flags into ONE host sync!
            dropped_list = [(it[4] == 0).to(device=device).reshape(1, n) for it in sub]
            sync_vec = torch.cat([
                ambig_mask.sum().reshape(1).to(torch.int64),
                accept.view(M, n).sum(dim=1).to(torch.int64),
                torch.stack([d.any().to(torch.int64) for d in dropped_list]),
            ]).tolist()
            n_ambig = int(sync_vec[0])
            acc_counts = [int(v) for v in sync_vec[1:1 + M]]
            has_dropped = [bool(v) for v in sync_vec[1 + M:1 + 2 * M]]

            accept_2d = accept.view(M, n)
            scand_2d = s_cand.view(M, n)
            s_2d = s_all.view(M, n)
            if n_ambig > 0:
                G = _get_G()
                by_mat_chunk: dict[tuple[int, int], list[int]] = {}
                for idx_flat in ambig_mask.nonzero(as_tuple=False).flatten().tolist():
                    m_i, col = divmod(int(idx_flat), n)
                    by_mat_chunk.setdefault((m_i, col // ref_step), []).append(col)
                for (m_i, ci), cols in by_mat_chunk.items():
                    start = ci * ref_step
                    c = slice(start, min(start + ref_step, n))
                    weight_m, base_m = sub[m_i][0], sub[m_i][1]
                    # Recompute over the exact reference full-width chunk slice so cuBLAS DGEMM and
                    # torch reductions match refit_row_scales bit for bit, then extract ambiguous cols.
                    Wc = base_m[:, c].to(f64)
                    X = weight_m[:, c].to(f64) - Wc
                    GX = G @ X
                    e_c = (X * GX).sum(dim=0)
                    g_c = (Wc * GX).sum(dim=0)
                    a_c = (Wc * (G @ Wc)).sum(dim=0)
                    del Wc, X, GX
                    loc = torch.tensor([col - start for col in cols], dtype=torch.int64, device=device)
                    cols_t = torch.tensor(cols, dtype=torch.int64, device=device)
                    e_a, g_a, a_a = e_c[loc], g_c[loc], a_c[loc]
                    live_a = (a_a > 0) & torch.isfinite(a_a) & torch.isfinite(g_a)
                    s_a = s_2d[m_i, cols_t]
                    t_a = s_a * (1.0 + g_a / torch.where(live_a, a_a, torch.ones_like(a_a))).clamp(*REFIT_FACTOR)
                    sc_a = t_a.to(torch.float32).to(f64)
                    ok_a = live_a & torch.isfinite(sc_a) & (sc_a >= FP32_NORMAL_MIN)
                    del_a = sc_a / s_a - 1.0
                    chg_a = del_a * (del_a * a_a - 2.0 * g_a)
                    acc_a = ok_a & (chg_a < 0.0) & (e_a + chg_a >= 0.0)
                    scand_2d[m_i, cols_t] = sc_a
                    accept_2d[m_i, cols_t] = acc_a
                acc_counts = [int(v) for v in accept_2d.sum(dim=1).tolist()]

            for m_i, (weight_m, base_m, trellis_m, srow_m, _sv_m) in enumerate(sub):
                accepted = acc_counts[m_i]
                if not accepted:
                    results.append((srow_m, None, 0))
                    continue
                new_srow = torch.where(accept_2d[m_i], scand_2d[m_i], s_2d[m_i]).to(torch.float32)
                new_q = decode(trellis_m, new_srow)
                if has_dropped[m_i]:
                    G = _get_G()
                    dropped = dropped_list[m_i]
                    moved = torch.zeros((), dtype=f64, device=device)
                    for start in range(0, n, ref_step):
                        c = slice(start, min(start + ref_step, n))
                        b64, n64 = base_m[:, c].to(f64), new_q[:, c].to(f64)
                        diff, total = b64 - n64, 2.0 * weight_m[:, c].to(f64) - b64 - n64
                        del b64, n64
                        for part in (diff, total):
                            blockwise_preapply_had_r_(part, rotation_out)
                            part.masked_fill_(dropped[:, c], 0.0)
                        moved += (diff * (G @ total)).sum()
                    if not float(moved) < 0.0:
                        results.append((srow_m, None, 0))
                        continue
                results.append((new_srow, new_q, accepted))
        return results
    except torch.OutOfMemoryError:
        del G_slices, G_scale, G_norm, gs_rel32
        torch.cuda.empty_cache()
        for weight_m, base_m, trellis_m, srow_m, sv_m in items[len(results):]:
            results.append(_refit_row_scales_fp64(
                weight_m, trellis_m, srow_m, H, reg_addend, sv_m, decode,
                rotation_out=rotation_out, base_q=base_m, G_cached=G_lazy,
            ))
        return results


@torch.no_grad()
def _refit_row_scales_fp64(weight: torch.Tensor, trellis: torch.Tensor, srow: torch.Tensor, H: torch.Tensor,
                           reg_addend: float, sv: torch.Tensor, decode, *, rotation_out: int,
                           base_q: torch.Tensor | None = None, G_cached: torch.Tensor | None = None):
    """Exact chunked FP64 reference implementation of :func:`refit_row_scales`."""
    from .quantize import blockwise_preapply_had_r_, rotation_width

    k, n = weight.shape
    rotation_width(n, rotation_out)
    device = weight.device
    f64 = torch.float64
    stored = srow.to(device=device, dtype=torch.float32).flatten()      # what is serialized, and the baseline
    base = base_q if base_q is not None else decode(trellis, stored)
    if G_cached is not None:
        G = G_cached
    else:
        G = H.to(device=device, dtype=f64, copy=True)
        G.diagonal().sub_(float(reg_addend))
        G = (G + G.T).mul_(0.5)
    a, g, e = (torch.empty(n, dtype=f64, device=device) for _ in range(3))
    # Whole output rotation blocks per chunk, so that the delivered check below can rotate a chunk on its own.
    step = max(1, _REFIT_CHUNK_ELEMENTS // (max(k, 1) * rotation_out)) * rotation_out
    chunks = [slice(start, min(start + step, n)) for start in range(0, n, step)]
    for c in chunks:
        Wc = base[:, c].to(f64)
        X = weight[:, c].to(f64) - Wc
        GX = G @ X
        e[c] = (X * GX).sum(dim=0)
        g[c] = (Wc * GX).sum(dim=0)
        a[c] = (Wc * (G @ Wc)).sum(dim=0)
    s = stored.to(f64)
    live = (a > 0) & torch.isfinite(a) & torch.isfinite(g)
    target = s * (1.0 + g / torch.where(live, a, torch.ones_like(a))).clamp(*REFIT_FACTOR)
    s_cand = target.to(torch.float32).to(f64)
    ok = live & torch.isfinite(s_cand) & (s_cand >= FP32_NORMAL_MIN)
    delta = s_cand / s - 1.0
    # error(s_cand) - error(s) for the column, as a function of the step alone (no cancellation)
    change = delta * (delta * a - 2.0 * g)
    accept = ok & (change < 0.0) & (e + change >= 0.0)
    accepted = int(accept.sum().item())
    if not accepted:
        return srow, None, 0
    new_srow = torch.where(accept, s_cand, s).to(torch.float32)
    new = decode(trellis, new_srow)
    dropped = (sv == 0).to(device=device).reshape(1, n)
    if bool(dropped.any()):
        # error(new) - error(base) over the delivered outputs: tr((Xn - Xb)^T G (Xn + Xb))
        moved = torch.zeros((), dtype=f64, device=device)
        for c in chunks:
            b64, n64 = base[:, c].to(f64), new[:, c].to(f64)
            diff, total = b64 - n64, 2.0 * weight[:, c].to(f64) - b64 - n64
            del b64, n64
            for part in (diff, total):
                blockwise_preapply_had_r_(part, rotation_out)
                part.masked_fill_(dropped[:, c], 0.0)
            moved += (diff * (G @ total)).sum()
        if not float(moved) < 0.0:
            return srow, None, 0
    return new_srow, new, accepted


@torch.no_grad()
def refit_row_scales(weight: torch.Tensor, trellis: torch.Tensor, srow: torch.Tensor, H: torch.Tensor,
                     reg_addend: float, sv: torch.Tensor, decode, *, rotation_out: int,
                     base_q: torch.Tensor | None = None, G_cached: torch.Tensor | None = None):
    """Closed-form FP32 refit of the row scales of a FITQ trellis code on fixed codes (FITQ 2.0
    `TrellisQuantizer.refit_row_scales`).

    weight [k, n] the rotated matrix, trellis its packed tiles, srow [n] the row scales the LDLQ used, H [k, k]
    the finished conjugated Hessian and reg_addend its diagonal regularizer; ``decode(trellis, srow)`` is the
    code's reference decoder. Output column j decodes to srow_j * c_j, so with the undamped Hessian
    G = H - reg_addend I its error under scale s is the quadratic (w_j - s c_j)^T G (w_j - s c_j). Each column takes
    the FP32 rounding of its minimizer only when that rounded scale is a finite normal FP32 and strictly lowers the
    column's error to a value not below zero (G can be slightly indefinite after its FP32 storage), evaluated in
    FP64 as a difference from the current scale. The sign records suh and svh are left untouched.

    The factor minimizer / s is limited to REFIT_FACTOR before the rounding, a cheap guard: on Qwen4-35B-A3B it acted
    on 4 of 1.18 million columns (#836). The error is a convex quadratic in the scale, so a limited step still lowers
    it.

    The columns are independent only while every output is delivered. A padded or dead output (a zero in sv) drops
    its error after the output rotation, which couples the columns, so there the new scales are kept only when
    they also strictly lower the delivered error, judged after the matrix's output rotation (blocks of
    ``rotation_out``). Returns (srow, weight_q decoded at srow, accepted columns); weight_q is None when nothing was
    kept."""
    from .quantize import rotation_width

    _, n = weight.shape
    rotation_width(n, rotation_out)
    device = weight.device
    stored = srow.to(device=device, dtype=torch.float32).flatten()      # what is serialized, and the baseline
    base = base_q if base_q is not None else decode(trellis, stored)
    if _ozaki_refit_available(weight, H):
        return _ozaki_refit_batch(
            [(weight, base, trellis, srow, sv)], H, reg_addend, decode,
            rotation_out=rotation_out, G_cached=G_cached,
        )[0]
    return _refit_row_scales_fp64(
        weight, trellis, srow, H, reg_addend, sv, decode,
        rotation_out=rotation_out, base_q=base, G_cached=G_cached,
    )


_REFIT_ROW_SCALES_ORIG = refit_row_scales


def hessian_error(E, weight, H, reg: float):
    """(status, numerator, denominator, ratio) of the undamped Hessian-weighted error of ``E`` against ``weight``."""
    from . import quantize as Q

    if H is None:
        return "not_applicable_fallback", None, None, None
    tr_e = tr_w = None
    if E.is_cuda and E.shape == weight.shape:
        try:
            n = E.shape[1]
            EW = torch.cat([E, weight], dim=1)
            HEW = H @ EW
            tr_e = (HEW[:, :n] * E).sum(dtype=torch.float64)
            tr_w = (HEW[:, n:] * weight).sum(dtype=torch.float64)
            del EW, HEW
        except torch.OutOfMemoryError:
            tr_e = tr_w = None
    if tr_e is None:
        tr_e = Q.block_trace(E, H)
        tr_w = Q.block_trace(weight, H)
    sq_e = Q._chunked_frobenius_sq(E)
    sq_w = Q._chunked_frobenius_sq(weight)
    tr_e_v, sq_e_v, tr_w_v, sq_w_v = torch.stack([tr_e, sq_e, tr_w, sq_w]).tolist()
    num = float(tr_e_v) - reg * float(sq_e_v)
    den = float(tr_w_v) - reg * float(sq_w_v)
    if den > 0 and num >= 0 and math.isfinite(num) and math.isfinite(den):
        return "ok", num, den, num / den
    return "undamped_cancellation", num, den, None


def _refit_finished(weight, weight_q, trellis, srow, H, sv, *, reg: float, decode, rotation_out: int, plain8=False,
                    G_cached: torch.Tensor | None = None, refit_result=None):
    """The row-scale refit of one encoded matrix, the last step of every FITQ code: (srow, weight_q, metrics)."""
    if plain8:
        return srow, weight_q, {"status": "plain8_refits_in_ldlq"}
    if H is None:
        return srow, weight_q, {"status": "skipped_fallback"}
    if refit_result is not None:
        srow, refit_q, accepted = refit_result
    elif refit_row_scales is _REFIT_ROW_SCALES_ORIG:
        srow, refit_q, accepted = refit_row_scales(
            weight, trellis, srow, H, reg, sv, decode, rotation_out=rotation_out, base_q=weight_q, G_cached=G_cached)
    else:
        srow, refit_q, accepted = refit_row_scales(
            weight, trellis, srow, H, reg, sv, decode, rotation_out=rotation_out)
    return srow, weight_q if refit_q is None else refit_q, {"status": "ok" if accepted else "no_improvement",
                                                           "accepted_columns": accepted}


# --------------------------------------------------------------------------------------------- quantizer entry
@torch.no_grad()
def _fitq_prepare(weight: torch.Tensor, H_data: dict, quant_args: dict, code, verbose: bool = False, *,
                  defer_factor: bool = False,
                  swap_to_device: torch.device | None = None, save_reg: str | None = None) -> dict:
    """Phase 1 of quantize_fitq: sign streams, rotation and the finalized Hessian of one matrix.

    `suh` is the input sign stream alone: FITQ stores no input-channel scales. `quant_args["rotation"]` (required) is
    the (input, output) Hadamard block width pair; the Hessian congruence takes the input one.
    ``swap_to_device`` and ``save_reg`` mean what they mean for the shared EXL3 body: the device the
    matrix is quantized on when it differs from ``quant_args["devices"][0]``, and a path for an image of
    the rotated (regularized) weight."""
    from . import quantize as Q

    assert weight.dtype == torch.float32
    device = torch.device(quant_args["devices"][0] if swap_to_device is None else swap_to_device)
    weight = weight.to(device)
    k, n = weight.shape
    if k % 128 or n % 128:
        raise ValueError("FITQ codebook needs 128-aligned stored dimensions")
    if "rotation" not in quant_args:
        raise ValueError("FITQ states each matrix's rotation: quant_args['rotation'] = (input, output) block widths")
    rotation = Q.rotation_of(quant_args, k, n)
    # A Hessian finalized before this call and holding no H_mean is fixed to the suh it was finalized with; only an
    # unfinalized one, or one that keeps H_mean, can take this matrix's own suh (see `_finish_fitq_prepare`).
    fresh = not H_data["finalized"] or "H_mean" in H_data
    if quant_args.get("refit_scales") or quant_args.get("plain_scales"):
        raise ValueError("refit_scales and plain_scales are for the other codebooks: FITQ always refits its row scales")
    generator = None
    if "seed" in quant_args:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(quant_args["seed"]))

    # Same sign streams, in the same order, as the MCG / MUL1 path (optional caller-supplied fitq_su / fitq_sv
    # allow deterministic shared input signs across distinct Hessians/devices).
    q_fallback, su, _diag_skew, _diag_reg = Q.prepare_capture_H(H_data, quant_args, verbose, generator=generator)
    if quant_args.get("fitq_su") is not None:
        su = quant_args["fitq_su"].to(device=device, dtype=torch.float32).reshape(k, 1).contiguous()
        if not bool((su.abs() == 1.0).all()):
            raise ValueError("quant_args['fitq_su'] must hold +-1 signs")
    else:
        su = su.to(device).contiguous()
    if quant_args.get("fitq_sv") is not None:
        sv_signs = quant_args["fitq_sv"].to(device=device, dtype=torch.float32).reshape(1, n).contiguous()
        if not bool((sv_signs.abs() == 1.0).all()):
            raise ValueError("quant_args['fitq_sv'] must hold +-1 signs")
    else:
        sv_signs = (torch.randn(n, device=device, generator=generator).sign() + 1e-5).sign().to(torch.float).unsqueeze(0)

    zero_out = (weight.abs().amax(dim=0, keepdim=True) <= 1e-30)
    dead_outputs = tuple(int(i) for i in zero_out.flatten().nonzero(as_tuple=False).flatten().tolist())
    weight *= sv_signs                             # signs, then Hadamard (FITQ 7.1)
    Q.blockwise_preapply_had_r_(weight, rotation[1])
    weight /= su                                   # input signs, then Hadamard
    Q.blockwise_preapply_had_l_(weight, rotation[0])
    sv = sv_signs.clone()
    sv[zero_out] = 0.0
    quant_args["zeros"] = bool(zero_out.all())
    quant_args["dead_outputs"] = dead_outputs
    if quant_args.get("preserve_fitq_sv_signs"):
        quant_args["_fitq_sv_signs"] = sv_signs.detach().cpu()
    if save_reg:
        Q.save_tensor_image(weight, save_reg)

    state = dict(weight=weight, su=su, sv=sv, code=code, k=k, n=n, fresh=fresh, rotation=rotation,
                 keep=int(quant_args.get("fitq_keep", code.default_keep)), count=int(H_data["count"]))
    if defer_factor:
        return state
    Q._prefactor_private([H_data], [su], [quant_args])
    return _finish_fitq_prepare(state, H_data, quant_args, verbose)


def _finish_fitq_prepare(state, H_data, quant_args, verbose):
    from . import quantize as Q

    device = state["weight"].device
    # The Hessian must be conjugated with exactly this matrix's suh: built here (fresh), or finalized for it (the
    # batched private factors). A finalized H_t without H_mean conjugated with another matrix's sign stream would
    # encode and score this matrix against the wrong Hessian: refused, as the trellis path refuses to refit against
    # one.
    cached = H_data.get("su_scale")
    if not state.pop("fresh") and not (cached is not None and torch.equal(cached, state["su"].detach().cpu())):
        raise ValueError("FITQ needs a Hessian it can conjugate with this matrix's suh: pass the raw capture, or one "
                         "that keeps H_mean; this one was finalized with another suh and holds no H_mean")
    q_fallback, H, L, _su, _diag = Q.finalize_capture_H(
        H_data, quant_args, verbose, su_scale=state["su"],
        keep_H_on_device=bool(H_data.get("single_use")),
        skip_ldl=(state["code"] is PLAIN8),
    )
    if H_data.get("L") is not None and H_data.get("single_use"):
        H_data["L"] = None
    state.update(H=None if q_fallback else H.to(device), L=None if q_fallback or L is None else L.to(device),
                 q_fallback=q_fallback)
    return state


def _fitq_ldlq(state: dict, pb=None):
    """Phase 2 of quantize_fitq for one prepared matrix: (weight_q, trellis, srow)."""
    weight, H, L, code, keep = (state[key] for key in ("weight", "H", "L", "code", "keep"))
    state["L"] = None
    if code is PLAIN8:
        del L
        if H is not None and _plain8_fused(weight, 128) and weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0:
            return _ldlq_plain8_many([weight], [H])[0]
        # FITQ's rule with the feedback running from the last input feature to the first, the direction of
        # our block LDLQ (ldlq_split, quantize.ldlq), so K8 sees the Hessian the way K4 / K6 do.
        weight_q, u8, srow = ldlq_plain8(weight.flip(0), None if H is None else H.flip(0, 1))
        weight_q, u8 = weight_q.flip(0), u8.flip(0)
        return weight_q, u8.T.contiguous(), srow
    if isinstance(code, StreamCode):
        return fitq_stream.ldlq_many([weight], [L], code, keep, pb)[0]
    return _ldlq_split_impl(weight, L, code, keep, pb, direct_trellis=True)


@torch.no_grad()
def _fitq_finish(state: dict, weight_q: torch.Tensor, trellis: torch.Tensor, srow: torch.Tensor, quant_args: dict,
                 return_weight_q: bool, *, G_cached: torch.Tensor | None = None, refit_result=None):
    """Phase 3 of quantize_fitq: error metrics and the packed tensors of one matrix."""
    from . import quantize as Q

    weight, su, sv, H, q_fallback, code, keep, k, n, count, rotation = (state[key] for key in (
        "weight", "su", "sv", "H", "q_fallback", "code", "keep", "k", "n", "count", "rotation"))
    state.clear()

    if code is PLAIN8:
        trellis = trellis.reshape(n, k)
    else:
        trellis = trellis.reshape(k // 16, n // 16, code.tile_width)
    reg = float(quant_args.get("hessian_regularization_diagonal_addend", 0.0))
    # One refit for every FITQ code, decoded by the code itself; it changes only fitq_srow, never
    # suh. plain8 refits its scales inside ldlq_plain8.
    srow, weight_q, refit_metrics = _refit_finished(
        weight, weight_q, trellis, srow, H, sv, reg=reg, plain8=code is PLAIN8, rotation_out=rotation[1],
        decode=lambda tiles, scale: reconstruct_rotated(tiles, scale, code), G_cached=G_cached,
        refit_result=refit_result)

    E = weight - weight_q
    error_metrics = Q.reconstruction_error_metrics(E, weight)
    status, num, den, ratio = hessian_error(E, weight, H, reg)
    proxy_err = error_metrics["mse"] if H is None else ratio if status == "ok" else -1.0
    quant_args["error_metrics"] = {
        "schema": "gptqmodel.exl3-trellis-error",
        "schema_version": 1,
        "codebook": code.name,
        "quantizer_path": "fallback" if q_fallback else "hessian_ldlq",
        "reported_metric_kind": ("unweighted_reconstruction_mse" if q_fallback
                                 else "hessian_weighted_relative_error"),
        "reported_metric_value": error_metrics["mse"] if q_fallback else ratio,
        "hessian_domain": "dequantized_weight_space",
        "hessian_proxy_precision": None if q_fallback else "fp32_row_scales",
        "hessian_sample_count": count,
        "hessian_regularization_sigma": float(quant_args.get("sigma_reg", 0.025)),
        "hessian_numerical_contract": quant_args.get("hessian_numerical_contract"),
        "hessian_transform_compute_dtype": quant_args.get("hessian_transform_compute_dtype"),
        "hessian_storage_dtype": quant_args.get("hessian_storage_dtype"),
        "hessian_regularization_placement": quant_args.get("hessian_regularization_placement"),
        "hessian_regularization_diagonal_addend": quant_args.get("hessian_regularization_diagonal_addend"),
        "hessian_symmetry_restoration": quant_args.get("hessian_symmetry_restoration"),
        "hessian_symmetry_correction_max_abs": quant_args.get("hessian_symmetry_correction_max_abs"),
        "hessian_weighted_error_numerator": num,
        "hessian_weighted_reference_denominator": den,
        "hessian_weighted_relative_error": ratio,
        "hessian_metric_status": status,
        "selected_global_scale": 1.0,
        "scale_search_mse": None,
        "apply_out_scales": False,
        "fitq_keep": None if code is PLAIN8 else keep,
        "rotation": list(rotation),
        "scale_refit": refit_metrics,
        "reconstruction": error_metrics,
    }
    del E, H, weight

    # Each sign record carries its rotation block width as its row length.
    out = {
        "suh": su.reshape(k // rotation[0], rotation[0]).contiguous().to(dtype=torch.half, copy=True),
        "svh": sv.reshape(n // rotation[1], rotation[1]).contiguous().to(dtype=torch.half, copy=True),
        "trellis": trellis.contiguous(),
        "fitq": torch.tensor(code.code_id, dtype=torch.int32),
        "fitq_srow": srow.flatten().contiguous().to(dtype=torch.float32, copy=True),
    }
    if return_weight_q:
        weight_q = Q.preapply_had_l(weight_q, rotation[0])
        weight_q *= su
        weight_q = Q.preapply_had_r(weight_q, rotation[1])
        weight_q *= sv
    else:
        weight_q = None
    quant_args.update({"apply_out_scales": False, "g_scale": 1.0, "q_fallback": q_fallback})
    return weight_q, proxy_err, out


@torch.no_grad()
def quantize_fitq(weight: torch.Tensor, H_data: dict, quant_args: dict, return_weight_q: bool = False,
                  verbose: bool = False, pb=None, *,
                  swap_to_device: torch.device | None = None, save_reg: str | None = None):
    """Quantize one matrix with a FITQ codebook, in the EXL3 calling convention of quantize_exl3.

    weight: fp32 [in, out] (out a multiple of 128; padded output channels all zero), consumed.
    H_data: the usual raw Hessian mapping (H / count / finalized).
    quant_args: K (the width key of FITQP_CODES), seed, sigma_reg, devices, rotation ((input, output) Hadamard block
                widths: powers of two >= 128 dividing in and out); optional fitq_keep (default: the code's default
                beam). suh holds signs alone.
    swap_to_device / save_reg: as for the shared EXL3 body (see `_fitq_prepare`).
    Returns (weight_q or None, proxy_err, packed tensors: trellis, suh, svh, fitq, fitq_srow)."""
    code = code_for_width(quant_args["K"])
    state = _fitq_prepare(weight, H_data, quant_args, code, verbose, swap_to_device=swap_to_device,
                          save_reg=save_reg)
    del weight
    weight_q, trellis, srow = _fitq_ldlq(state, pb)
    return _fitq_finish(state, weight_q, trellis, srow, quant_args, return_weight_q)


MANY_MAX_BATCH = 32                  # matrices per lockstep LDLQ batch


def batch_entry_bytes(k: int, n: int) -> int:
    """Device bytes one prepared matrix holds through a batched LDLQ: the rotated weight, its reconstruction and
    product cache ([k, n] FP32 each), and the finalized Hessian and its LDL factor ([k, k] FP32 each)."""
    return 3 * 4 * k * n + 2 * 4 * k * k


def _batch_key(weight: torch.Tensor, quant_args: dict):
    """The lockstep batch a matrix can join, from its arguments alone (before any mutation); None = alone."""
    code = code_for_width(quant_args["K"])
    device = torch.device(quant_args["devices"][0])
    k, n = weight.shape
    if device.type != "cuda" or k % 128 or n % 128 or "rotation" not in quant_args:
        return None              # alone: quantize_fitq refuses a matrix without its rotation
    if code is PLAIN8:
        if not _plain8_fused(weight, 128):
            return None
        return code.code_id, 0, k, n, tuple(quant_args["rotation"]), str(device)
    keep = int(quant_args.get("fitq_keep", code.default_keep))
    if not 1 <= keep <= _BEAM_MAX_KEEP:
        return None
    return code.code_id, keep, k, n, tuple(quant_args["rotation"]), str(device)


def _ldlq_many(code, weights: list, Ls: list, keep: int):
    """One lockstep LDLQ of several prepared matrices: [(weight_q, trellis, srow)], or None for a retry alone."""
    if isinstance(code, StreamCode):
        return fitq_stream.ldlq_many(weights, Ls, code, keep)
    return _ldlq_split_batch(weights, Ls, code, keep)


def _su_dedup_key(custom_su: torch.Tensor, target_su: torch.Tensor) -> tuple[str, str, tuple[int, ...], bytes]:
    """Content key for custom input-sign H-factorization deduplication (device, dtype, shape, SHA-256 bytes)."""
    cpu_su = custom_su.detach().cpu().to(torch.float32).reshape(-1).contiguous()
    digest = hashlib.sha256(memoryview(cpu_su.numpy())).digest()
    return (str(target_su.device), str(target_su.dtype), tuple(target_su.shape), digest)


@torch.no_grad()
def quantize_fitq_many(entries: list, return_weight_q: bool = False, verbose: bool = False, *,
                       max_batch: int = MANY_MAX_BATCH,
                       max_batch_bytes: int | None = None) -> list:
    """`quantize_fitq` of several matrices, bit-identical to calling it on each in order.

    entries: [(weight, H_data, quant_args)] as quantize_fitq takes them (weights consumed; a list's items are
    cleared as they are taken, so the caller holds no matrix past its turn); each quant_args gets
    its own error_metrics. Matrices of one code that share a geometry, keep and device run their block LDLQ in
    lockstep (one encoder launch per 16-row block for the batch), in batches of at most
    `max_batch` matrices and `max_batch_bytes` of prepared state (`batch_entry_bytes`; default half the device's
    free memory). Everything else (plain8), and any call whose entries share a quant_args or H_data mapping (the
    prepare writes per-matrix metadata into both), runs as quantize_fitq runs it, one matrix at a time. Each matrix's
    state is released once it finishes. Returns [(weight_q or None, proxy_err, packed tensors)] in entry order."""
    if not isinstance(entries, list):
        entries = list(entries)
    arguments = [args for _, _, args in entries]
    out = [None] * len(entries)
    shared = (len({id(args) for _, _, args in entries}) != len(entries)
              or len({id(H_data) for _, H_data, _ in entries}) != len(entries))
    groups, alone = {}, []
    for index in range(len(entries)):
        key = None if shared else _batch_key(entries[index][0], entries[index][2])
        (alone.append(index) if key is None else groups.setdefault(key, []).append(index))
    for index in alone:
        weight, H_data, args = entries[index]
        entries[index] = None
        out[index] = quantize_fitq(weight, H_data, args, return_weight_q, verbose)
        del weight, H_data, args
    for (code_id, keep, k, n, _rotation, device), members in groups.items():
        code = CODES_BY_ID[code_id]
        budget = max_batch_bytes
        if budget is None:
            budget = torch.cuda.mem_get_info(torch.device(device))[0] // 2
        size = max(1, min(int(max_batch), budget // batch_entry_bytes(k, n)))
        for start in range(0, len(members), size):
            chunk = members[start:start + size]
            from . import quantize as Q

            states = {i: _fitq_prepare(*entries[i], code, verbose, defer_factor=True) for i in chunk}
            # Deduplicate identical shared raw Hessians (e.g. gate_proj + up_proj) within the chunk.
            dedup_leaders: dict[tuple, int] = {}
            dup_of: dict[int, int] = {}
            unique_idx: list[int] = []
            for i in chunk:
                H_data = entries[i][1]
                raw_key = H_data.get("_shared_raw_key")
                can_dedup = (
                    raw_key is not None
                    and H_data.get("single_use")
                    and not H_data.get("finalized")
                    and ("seed" in arguments[i] or arguments[i].get("fitq_su") is not None)
                )
                if can_dedup:
                    custom_su = arguments[i].get("fitq_su")
                    su_key = _su_dedup_key(custom_su, states[i]["su"]) if custom_su is not None else None
                    dkey = (
                        raw_key,
                        int(arguments[i]["seed"]) if custom_su is None else None,
                        su_key,
                        float(arguments[i].get("sigma_reg", 0.025)),
                        states[i]["rotation"][0],
                        int(H_data["count"]),
                    )
                    leader = dedup_leaders.get(dkey)
                    if leader is not None and torch.equal(states[i]["su"], states[leader]["su"]):
                        dup_of[i] = leader
                        continue
                    dedup_leaders[dkey] = i
                unique_idx.append(i)

            if any(arguments[i].get("batch_ldl") for i in unique_idx) and code is not PLAIN8:
                Q._prefactor_private([entries[i][1] for i in unique_idx], [states[i]["su"] for i in unique_idx],
                                     [arguments[i] for i in unique_idx])
            for i in unique_idx:
                _finish_fitq_prepare(states[i], entries[i][1], arguments[i], verbose)
                entries[i] = None
            for i, leader in dup_of.items():
                l_state = states[leader]
                states[i].pop("fresh", None)
                states[i].update(H=l_state["H"], L=l_state["L"], q_fallback=l_state["q_fallback"])
                l_args = arguments[leader]
                for meta_k in Q._HESSIAN_META_KEYS:
                    if meta_k in l_args:
                        arguments[i][meta_k] = l_args[meta_k]
                entries[i] = None

            if code is PLAIN8:
                lockstep = [index for index in chunk if not states[index]["q_fallback"] and states[index]["H"] is not None]
                results = None
                if len(lockstep) > 1:
                    results = _ldlq_plain8_many([states[i]["weight"] for i in lockstep],
                                                [states[i]["H"] for i in lockstep])
                fitted = dict(zip(lockstep, results)) if results is not None else {}
                del results
            else:
                # A matrix whose Hessian fell back has no LDL factor: it finishes alone, as quantize_fitq would.
                lockstep = [index for index in chunk if states[index]["L"] is not None]
                results = None
                if len(lockstep) > 1:
                    results = _ldlq_many(code, [states[i]["weight"] for i in lockstep],
                                         [states[i]["L"] for i in lockstep], keep)
                fitted = dict(zip(lockstep, results)) if results is not None else {}
                del results

            # Ensure every chunk entry is fitted before grouped refit.
            for index in chunk:
                if index not in fitted:
                    fitted[index] = _fitq_ldlq(states[index])
                else:
                    states[index]["L"] = None

            # Group entries sharing (H, reg_val) for batched certified Ozaki INT8 row-scale refit
            # (slices G ONCE and runs one wider INT8 Tensor-Core GEMM across e.g. gate_proj + up_proj!).
            refit_results: dict[int, tuple] = {}
            g_cache: dict[tuple[int, float], torch.Tensor] = {}
            if code is not PLAIN8 and refit_row_scales is _REFIT_ROW_SCALES_ORIG:
                oz_groups: dict[tuple[int, float], list[int]] = {}
                h_use_counts: dict[int, int] = {}
                for idx_c in chunk:
                    Hc = states[idx_c]["H"]
                    if Hc is not None:
                        h_use_counts[id(Hc)] = h_use_counts.get(id(Hc), 0) + 1
                        if _ozaki_refit_available(states[idx_c]["weight"], Hc):
                            reg_v = float(arguments[idx_c].get("hessian_regularization_diagonal_addend", 0.0))
                            oz_groups.setdefault((id(Hc), reg_v), []).append(idx_c)
                if oz_groups:
                    decode_fn = lambda tiles, scale: reconstruct_rotated(tiles, scale, code)
                    for (_hid, reg_v), grp in oz_groups.items():
                        Hc = states[grp[0]]["H"]
                        rot_out = states[grp[0]]["rotation"][1]
                        batch_items = [
                            (
                                states[idx_c]["weight"],
                                fitted[idx_c][0],
                                fitted[idx_c][1].reshape(k // 16, n // 16, code.tile_width),
                                fitted[idx_c][2],
                                states[idx_c]["sv"],
                            )
                            for idx_c in grp
                        ]
                        grp_res = _ozaki_refit_batch(
                            batch_items, Hc, reg_v, decode_fn, rotation_out=rot_out,
                        )
                        for idx_c, res_c in zip(grp, grp_res):
                            refit_results[idx_c] = res_c
            else:
                h_use_counts = {}

            for index in chunk:
                state = states.pop(index)
                weight_q, trellis, srow = fitted.pop(index)
                pre_refit = refit_results.pop(index, None)
                G_cached = None
                Hc = state["H"]
                if pre_refit is None and code is not PLAIN8 and Hc is not None and h_use_counts.get(id(Hc), 0) > 1:
                    reg_val = float(arguments[index].get("hessian_regularization_diagonal_addend", 0.0))
                    gkey = (id(Hc), reg_val)
                    G_cached = g_cache.get(gkey)
                    if G_cached is None:
                        G_tmp = Hc.to(device=state["weight"].device, dtype=torch.float64, copy=True)
                        G_tmp.diagonal().sub_(reg_val)
                        G_cached = (G_tmp + G_tmp.T).mul_(0.5)
                        g_cache[gkey] = G_cached
                out[index] = _fitq_finish(state, weight_q, trellis, srow, arguments[index], return_weight_q,
                                          G_cached=G_cached, refit_result=pre_refit)
                del state, weight_q, trellis, srow
            g_cache.clear()
    return out


@torch.no_grad()
def quantize_fitq_layer(weights: dict, hessians: dict, bits: dict | int, *, rotation: dict | tuple,
                        seed: int = 787, sigma: float = 0.025, device="cuda:0", keep: int | None = None):
    """Per-layer entry point: quantize a layer's projections to packed MC-FITQp tensors.

    weights:  {name: native weight [out, in]} (bf16 / fp16 / fp32); in must be a multiple of 128.
    hessians: {name: raw Hessian mapping {"H": fp32 XTX [in, in], "count": rows}} (not mutated); several names
              may share one mapping object.
    bits:     K per name or one K for all (`FITQP_CODES`: 2 -> fitq_fq2, 2.5 -> fitq_q3k2p5, 3 -> fitq_fq3,
              3.5 -> fitq_q2k3p5, 4 -> fitq_t4, 4.5 -> fitq_q3k4p5, 5 -> fitq_q3k5, 5.5 -> fitq_q3k5p5, 6 -> fitq_q4k6,
              8 -> fitq_plain8).
    rotation: (input, output) Hadamard block widths per name or one pair for all.
    keep:     the beam width; None = each code's default.
    suh holds signs alone. Returns ({f"{name}.{suffix}": tensor (cpu)}, {name: error metrics});
    suffixes are trellis, suh, svh, fitq, fitq_srow: an MCG / MUL1 tensor set plus the row scale, with sign records
    [width / R, R] that carry their rotation block width."""
    target = torch.device(device)
    packed, metrics = {}, {}
    for name, weight in weights.items():
        K = bits[name] if isinstance(bits, dict) else bits
        if weight.ndim != 2 or weight.shape[1] % 128:
            raise ValueError(f"{name}: expected a native [out, in] matrix with 128-aligned inputs")
        outputs, inputs = weight.shape
        stored = math.ceil(outputs / 128) * 128
        working = torch.zeros((inputs, stored), device=target, dtype=torch.float32)
        working[:, :outputs].copy_(weight.T)
        raw = hessians[name]
        H_data = {"H": raw["H"].to(device=target, dtype=torch.float32, copy=True), "count": int(raw["count"]),
                  "finalized": False, "single_use": True}
        code = code_for_width(K)
        args = {"K": width_key(K), "seed": int(seed), "sigma_reg": float(sigma), "devices": [target],
                "codebook": "fitq", "fitq_keep": int(code.default_keep if keep is None else keep),
                "rotation": tuple(rotation[name] if isinstance(rotation, dict) else rotation)}
        _, _, out = quantize_fitq(working, H_data, args)
        for suffix, tensor in out.items():
            packed[f"{name}.{suffix}"] = tensor.detach().cpu()
        metrics[name] = args["error_metrics"]
    return packed, metrics
