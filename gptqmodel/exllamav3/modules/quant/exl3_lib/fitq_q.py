# SPDX-License-Identifier: Apache-2.0
"""The FITQ split-trellis value functions Q2, Q3 and Q4 (FORMAT.md 6.1) and the exact fp32 error arithmetic that the
split-code searches share: the coarse value words, the per-step error tables, and the fp32 FMA of the CUDA encoders.
The codes are in `fitq.py` and `fitq_stream.py`, the layout in docs/exl3-fitq-layout.md.
"""

from __future__ import annotations

import math
import threading

import torch

M32 = 0xFFFFFFFF
# FITQ FORMAT.md 6.1: the value-function multipliers. Q2 uses K0; Q3 and Q4 add K1.
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
STD_FV = FITQ_K0 + FITQ_K1
_STD_FV_CPU = torch.tensor(STD_FV, dtype=torch.int64)
CMAX = {"q2": 30, "q3": 45, "q4": 60}

_CACHE_LOCK = threading.Lock()
_FV_STEP_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _fv_step_tensors(device: torch.device, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    fv = STD_FV
    key = (device, n)
    pair = _FV_STEP_CACHE.get(key)
    if pair is None:
        with _CACHE_LOCK:
            pair = _FV_STEP_CACHE.get(key)
            if pair is None:
                k0 = torch.tensor([fv[t & 3] for t in range(n)], dtype=torch.int64, device=device)
                k1 = torch.tensor([fv[4 + (t & 3)] for t in range(n)], dtype=torch.int64, device=device)
                pair = (k0, k1)
                _FV_STEP_CACHE[key] = pair
    return pair


# --------------------------------------------------------------------------------------------- value functions
def _nib(a: torch.Tensor) -> torch.Tensor:
    return (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)


def _coarse(x: torch.Tensor, k0, k1, value: str) -> torch.Tensor:
    """The coarse value word (each byte 0..CMAX[value]): Q2 sums both nibbles per byte of x K0, Q3 adds the low
    nibbles of x K1, Q4 adds both."""
    c = _nib((x * k0) & M32)
    if value == "q2":
        return c
    b = (x * k1) & M32
    if value == "q3":
        return c + (b & 0x0F0F0F0F)
    if value == "q4":
        return c + _nib(b)
    raise ValueError(f"unsupported value function {value!r}")


def coarse_word(x: torch.Tensor, phase: int, value: str) -> torch.Tensor:
    """Coarse value word for 32-bit states x (int64) at phase t mod 4."""
    return _coarse(x, STD_FV[phase & 3], STD_FV[4 + (phase & 3)], value)


def coarse_words_all(x: torch.Tensor, value: str) -> torch.Tensor:
    """Coarse value words for states x [..., n] where step t has phase t mod 4."""
    return _coarse(x, *_fv_step_tensors(x.device, x.shape[-1]), value)


# The value functions of the FITQ 2.0 codes with 8 or 16 values per step (FORMAT_2_DEV.md section 2.1): one 32-bit word
# per 4 values, value v = 4 q + e in byte e of word q. A = x K0, B = x K1 (wrapping u32).
#   u4 (U4_V8, V 8):    word 0 = A & 0x0F0F0F0F, word 1 = (A >> 4) & 0x0F0F0F0F        (0..15)
#   q2 (Q2, V 8):       word 0 = nibble sums of A, word 1 = nibble sums of B             (0..30)
#   lin (V16_LIN):      word q = (A >> 2 q) & 0x03030303                                 (0..3)
#   tern (V16_TERN):    S = A - ((A >> 1) & 0x55555555), word q = (S >> 2 q) & 0x03030303 (0..2)
LANE_CMAX = {"u4": 15, "lin": 3, "tern": 2}


def lane_words(x: torch.Tensor, k0, k1, value: str, V: int) -> list[torch.Tensor]:
    """The V / 4 value words of 32-bit states x (int64); k0 / k1 the phase's multipliers (ints or tensors broadcasting
    with x)."""
    if V == 4:
        return [_coarse(x, k0, k1, value)]
    a = (x * k0) & M32
    if V == 8 and value == "q2":
        return [_nib(a), _nib((x * k1) & M32)]
    if V == 8 and value == "u4":
        return [a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F]
    if V == 16 and value in ("lin", "tern"):
        if value == "tern":
            a = (a - ((a >> 1) & 0x55555555)) & M32
        return [(a >> (2 * q)) & 0x03030303 for q in range(4)]
    raise ValueError(f"unsupported value function {value!r} with {V} values per step")


def lane_words_at(x: torch.Tensor, phase: int, value: str, V: int) -> list[torch.Tensor]:
    """`lane_words` for states x of one step phase (t mod 4)."""
    return lane_words(x, STD_FV[phase & 3], STD_FV[4 + (phase & 3)], value, V)


def lane_values_all(x: torch.Tensor, value: str, V: int) -> torch.Tensor:
    """Integer values [..., n, V] (int64) of states x [..., n] where step t has phase t mod 4."""
    words = lane_words(x, *_fv_step_tensors(x.device, x.shape[-1]), value, V)
    return torch.stack([(w >> (8 * e)) & 0xFF for w in words for e in range(4)], dim=-1)


# --------------------------------------------------------------------------------------------- errors
def _bits_of(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32).to(torch.int64) & M32


def _float_of(bits: torch.Tensor) -> torch.Tensor:
    b = torch.where(bits >= (1 << 31), bits - (1 << 32), bits).to(torch.int32)
    return b.contiguous().view(torch.float32)


def fma_f32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """a * b + c for fp32 values, rounded once to fp32 as CUDA's fmaf does. The product is exact in fp64, but the fp64 sum
    can round, and rounding that again to fp32 is not one rounding (a tiny c next to a product halfway between two fp32
    values loses its tie-break). So the fp64 sum is rounded to odd first, with its exact remainder, which leaves fp32
    rounding exact."""
    p = a.double() * b.double()
    c = c.double()
    s = p + c
    t = s - p
    rest = (p - (s - t)) + (c - t)                                  # s + rest == p + c exactly
    even = (s.contiguous().view(torch.int64) & 1) == 0
    towards = torch.where(rest > 0, torch.full_like(s, math.inf), torch.full_like(s, -math.inf))
    s = torch.where((rest != 0) & torch.isfinite(rest) & even, torch.nextafter(s, towards), s)
    return s.to(torch.float32)


def _err_tables_ref(X: torch.Tensor, code) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, n, 4, cmax + 1]: exact fp32 FMA squared error and argmin fine value (lowest fine on ties)."""
    dev = X.device
    nf = 1 << code.f_bits
    c = torch.arange(code.cmax + 1, device=dev)
    q = code.sc * c[:, None] + code.delta * torch.arange(nf, device=dev)[None]
    # ((float)q - centre) is exact in fp32 for half-integers; d is CUDA's fmaf(-((float)q - centre), unit, xv)
    lev = q.to(torch.float32) - code.centre
    d = fma_f32(-lev, torch.tensor(code.unit, dtype=torch.float32, device=dev), X[..., None, None])
    e = d * d
    tab = e.amin(dim=-1)
    ar = torch.arange(nf, device=dev)
    fine = torch.where(e == tab[..., None], ar, nf).amin(dim=-1)
    return tab, fine


def _step_err_ref(c: torch.Tensor, tab_t: torch.Tensor) -> torch.Tensor:
    """((tab0[c0] + tab1[c1]) + tab2[c2]) + tab3[c3] for value words c [B, ...]; tab_t [B, 4, cmax + 1]."""
    B = c.shape[0]
    flat = c.reshape(B, -1)
    e = tab_t[:, 0].gather(1, flat & 0xFF)
    e = e + tab_t[:, 1].gather(1, (flat >> 8) & 0xFF)
    e = e + tab_t[:, 2].gather(1, (flat >> 16) & 0xFF)
    e = e + tab_t[:, 3].gather(1, (flat >> 24) & 0xFF)
    return e.reshape(c.shape)


def _step_err_lanes(words: list[torch.Tensor], tab_t: torch.Tensor) -> torch.Tensor:
    """Left-to-right fp32 sum over the V values of a step, value 0 first, for value words [B, ...] (`lane_words`);
    tab_t [B, V, cmax + 1]."""
    B = words[0].shape[0]
    e = None
    for q, w in enumerate(words):
        flat = w.reshape(B, -1)
        for b in range(4):
            v = tab_t[:, 4 * q + b].gather(1, (flat >> (8 * b)) & 0xFF)
            e = v if e is None else e + v
    return e.reshape(words[0].shape)


def _ext():
    from ....ext import exllamav3_ext
    return exllamav3_ext
