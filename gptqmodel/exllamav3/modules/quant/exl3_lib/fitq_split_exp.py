# SPDX-License-Identifier: Apache-2.0
"""Experimental FITQ Q2 / Q3 split-trellis encoder at 2 bits (f_bits=0) and 3 bits (f_bits=1).

Research-only additive module: does NOT register a shipped codebook and does NOT alter any
shipped FITQ code (t2, t2p5, t3, t4, t6, plain8).

Design:
  - Search produces canonical unpacked tail-biting states int64 [..., n]:
      bits 0..31:  32-bit coarse state x_t
      bits 32+4v:  fine value f_v of lane v in {0..3} (zero when f_bits == 0)
  - Tile bit-packing / unpacking is kept cleanly separated from search (`pack_states_to_words`,
    `pack_states_to_trellis`, `unpack_words_to_qbytes`, `decode_trellis`, `reconstruct_rotated`).
  - All code parameters (`value` in {"q2", "q3"}, `f_bits`, `unit`, `delta`, `centre`, `sc`, `keep`)
    are runtime arguments with no hardcoded calibration constants in CUDA kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import threading
from typing import Callable

import torch

from . import fitq as _fitq

M32 = 0xFFFFFFFF
FITQ_K0 = _fitq.FITQ_K0
FITQ_K1 = _fitq.FITQ_K1
STD_FV = FITQ_K0 + FITQ_K1
_STD_FV_CPU = torch.tensor(STD_FV, dtype=torch.int64)
_MASKG = (1 << 24) - 1
_BEAM_MAX_KEEP = 2048
CMAX = {"q2": 30, "q3": 45}
QMODE = {"q2": 2, "q3": 3}

_CACHE_LOCK = threading.Lock()
_UNIT_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_EMPTY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_FV_STEP_CACHE: dict[tuple[torch.device, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]] = {}


def _as_f32_scalar(val: float) -> float:
    return float(torch.tensor(float(val), dtype=torch.float32).item())


def _f32_bits(val: float) -> int:
    return int(torch.tensor(float(val), dtype=torch.float32).view(torch.int32).item()) & M32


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


def _unit_tensor(device: torch.device, unit: float) -> torch.Tensor:
    ub = _f32_bits(unit)
    key = (device, ub)
    t = _UNIT_CACHE.get(key)
    if t is None:
        with _CACHE_LOCK:
            t = _UNIT_CACHE.get(key)
            if t is None:
                t = torch.tensor(_as_f32_scalar(unit), dtype=torch.float32, device=device)
                _UNIT_CACHE[key] = t
    return t


def _fv_step_tensors(device: torch.device, n: int, fv: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, n, fv)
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


def _fv_cpu_tensor(fv: tuple[int, ...]) -> torch.Tensor:
    if fv == STD_FV:
        return _STD_FV_CPU
    return torch.tensor(fv, dtype=torch.int64)


@dataclass(frozen=True)
class SplitExpCode:
    """Runtime-parameterized experimental FITQ Q2/Q3 split-trellis code (L=32, kS_c=8)."""

    value: str                              # "q2" or "q3"
    f_bits: int                             # 0 (2-bit), 1 (3-bit); also allows 2..4 for testing
    unit: float                             # fp32 step size
    delta: int = 0                          # fine step in integer code units: q = sc * c + delta * f
    centre: float | None = None             # default: midpoint of integer range
    sc: int = 1                             # coarse scale factor in integer code units
    fv: tuple[int, ...] = STD_FV            # 8 u32 constants (K0[0..3], K1[0..3])
    code_id: int | None = None              # optional experimental marker id (e.g. 1022, 1023, 1032, 1033)
    name: str | None = None                 # optional human name

    def __post_init__(self):
        v = str(self.value).lower()
        if v not in QMODE:
            raise ValueError(f"SplitExpCode.value must be 'q2' or 'q3', got {self.value!r}")
        object.__setattr__(self, "value", v)
        if not isinstance(self.f_bits, int) or isinstance(self.f_bits, bool) or not (0 <= self.f_bits <= 4):
            raise ValueError(f"SplitExpCode.f_bits must be an int in 0..4, got {self.f_bits!r}")
        if not isinstance(self.sc, int) or isinstance(self.sc, bool) or self.sc < 1:
            raise ValueError(f"SplitExpCode.sc must be an int >= 1, got {self.sc!r}")
        if not isinstance(self.delta, int) or isinstance(self.delta, bool) or self.delta < 0:
            raise ValueError(f"SplitExpCode.delta must be an int >= 0, got {self.delta!r}")
        if not math.isfinite(float(self.unit)) or float(self.unit) <= 0.0:
            raise ValueError(f"SplitExpCode.unit must be finite and > 0, got {self.unit!r}")
        unit_f32 = _as_f32_scalar(self.unit)
        object.__setattr__(self, "unit", unit_f32)
        if self.centre is None:
            c_def = (self.sc * CMAX[v] + self.delta * ((1 << self.f_bits) - 1)) / 2.0
            object.__setattr__(self, "centre", _as_f32_scalar(c_def))
        else:
            if not math.isfinite(float(self.centre)):
                raise ValueError(f"SplitExpCode.centre must be finite, got {self.centre!r}")
            object.__setattr__(self, "centre", _as_f32_scalar(self.centre))
        fv_tuple = tuple(int(x) & M32 for x in self.fv)
        if len(fv_tuple) != 8:
            raise ValueError(f"SplitExpCode.fv must have 8 u32 constants, got {len(fv_tuple)}")
        object.__setattr__(self, "fv", fv_tuple)
        if self.name is None:
            object.__setattr__(self, "name", f"fitq_{v}_k{2 + self.f_bits}")

    @property
    def qmode(self) -> int:
        return QMODE[self.value]

    @property
    def cmax(self) -> int:
        return CMAX[self.value]

    @property
    def bits(self) -> int:
        return 2 + self.f_bits

    @property
    def words(self) -> int:
        return 8 * self.bits

    @property
    def tile_width(self) -> int:
        return 16 * self.bits

    @property
    def unit_bits(self) -> int:
        return _f32_bits(self.unit)

    @classmethod
    def from_dict(cls, d: dict) -> SplitExpCode:
        """Construct from a codes.json entry (`name`, `code_id`, `value`, `K`, `delta`, `centre`, `unit`)."""
        f_bits = int(d["f_bits"]) if "f_bits" in d else int(d["K"]) - 2
        return cls(
            value=d["value"],
            f_bits=f_bits,
            unit=float(d["unit"]),
            delta=int(d.get("delta", 0)),
            centre=d.get("centre"),
            sc=int(d.get("sc", 1)),
            code_id=d.get("code_id"),
            name=d.get("name"),
        )


# --------------------------------------------------------------------------------------------- value functions
def _nib(a: torch.Tensor) -> torch.Tensor:
    return (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)


def coarse_word(x: torch.Tensor, phase: int, value: str, fv: tuple[int, ...] = STD_FV) -> torch.Tensor:
    """Coarse value word for 32-bit states x (int64) at phase t mod 4."""
    ph = phase & 3
    c = _nib((x * fv[ph]) & M32)
    if value == "q2":
        return c
    if value == "q3":
        return c + (((x * fv[4 + ph]) & M32) & 0x0F0F0F0F)
    raise ValueError(f"unsupported value function {value!r}")


def coarse_words_all(x: torch.Tensor, value: str, fv: tuple[int, ...] = STD_FV) -> torch.Tensor:
    """Coarse value words for states x [..., n] where step t has phase t mod 4."""
    k0, k1 = _fv_step_tensors(x.device, x.shape[-1], fv)
    c = _nib((x * k0) & M32)
    if value == "q2":
        return c
    if value == "q3":
        return c + (((x * k1) & M32) & 0x0F0F0F0F)
    raise ValueError(f"unsupported value function {value!r}")


def states_to_qbytes(states: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Integer codes [..., n, 4] (int64) from unpacked states int64 [..., n]."""
    st = states.to(torch.int64)
    c = coarse_words_all(st & M32, code.value, code.fv)
    if code.f_bits == 0:
        return torch.stack([code.sc * ((c >> (8 * v)) & 0xFF) for v in range(4)], dim=-1)
    return torch.stack(
        [code.sc * ((c >> (8 * v)) & 0xFF) + code.delta * ((st >> (32 + 4 * v)) & 0xF) for v in range(4)],
        dim=-1,
    )


def qbytes_to_values(q: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Value arithmetic without row scale: fl32(fl32(fl32(q) - centre) * unit)."""
    return (q.to(torch.float32) - code.centre) * _unit_tensor(q.device, code.unit)


def check_tailbiting(states: torch.Tensor) -> bool:
    """True iff every state shifts cyclically out of its predecessor: (x_t >> 8) == (x_{t-1} & 0xFFFFFF)."""
    x = states.to(torch.int64) & M32
    return bool(((x >> 8) == (torch.roll(x, 1, dims=-1) & _MASKG)).all())


# --------------------------------------------------------------------------------------------- reference beam
def _bits_of(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32).to(torch.int64) & M32


def _float_of(bits: torch.Tensor) -> torch.Tensor:
    b = torch.where(bits >= (1 << 31), bits - (1 << 32), bits).to(torch.int32)
    return b.contiguous().view(torch.float32)


def _err_tables_ref(X: torch.Tensor, code: SplitExpCode) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, n, 4, cmax + 1]: exact fp32 FMA squared error and argmin fine value (lowest fine on ties)."""
    dev = X.device
    nf = 1 << code.f_bits
    c = torch.arange(code.cmax + 1, device=dev)
    q = code.sc * c[:, None] + code.delta * torch.arange(nf, device=dev)[None]
    # ((float)q - centre) is exact in fp32 for half-integers; matching CUDA fmaf(-((float)q - centre), unit, xv)
    lev = (q.to(torch.float32) - code.centre).double() * float(code.unit)
    d = (X.double()[..., None, None] - lev).to(torch.float32)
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


@torch.no_grad()
def beam_pass_ref(
    X: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor | None,
    code: SplitExpCode,
    keep: int,
) -> torch.Tensor:
    """Exact Torch reference beam pass (CPU or CUDA), bit-identical to the split-trellis rule."""
    B, n, _ = X.shape
    dev = X.device
    K = int(keep)
    if n < 4:
        raise ValueError("FITQ split beam pass needs at least 4 steps")
    if not bool(torch.isfinite(X).all()):
        raise RuntimeError("FITQ split encoder: non-finite targets")
    tab, fine = _err_tables_ref(X, code)
    inf = float("inf")
    bG = torch.zeros(B, K, dtype=torch.int64, device=dev)
    bM = torch.full((B, K), inf, dtype=torch.float32, device=dev)
    bG[:, 0] = start.to(device=dev, dtype=torch.int64) & _MASKG
    bM[:, 0] = 0.0
    syms = torch.arange(256, dtype=torch.int64, device=dev)
    ar = torch.arange(B, device=dev)
    fused = end is not None
    n_loop = n - 4 if fused else n
    h_sym, h_par = [], []
    for t in range(n_loop):
        bk, order = torch.sort(bG & 0xFFFF, dim=1, stable=True)
        g_s, m_s = bG.gather(1, order), bM.gather(1, order)
        new = torch.ones_like(bk, dtype=torch.bool)
        new[:, 1:] = bk[:, 1:] != bk[:, :-1]
        slot = (new.cumsum(1) - 1)[:, :, None].expand(B, K, 256)
        x = ((g_s[:, :, None] << 8) | syms) & M32
        cst = m_s[:, :, None] + _step_err_ref(coarse_word(x, t, code.value, code.fv), tab[:, t])
        best = torch.full((B, K, 256), inf, dtype=torch.float32, device=dev).scatter_reduce(1, slot, cst, "amin")
        who = torch.where(cst == best.gather(1, slot), order[:, :, None].expand(B, K, 256), K)
        par = torch.full((B, K, 256), K, dtype=torch.int64, device=dev).scatter_reduce(1, slot, who, "amin")
        sbk = torch.zeros(B, K, dtype=torch.int64, device=dev).scatter(1, slot[:, :, 0], bk)
        key = ((_bits_of(best) << 24) | (sbk[:, :, None] << 8) | syms).reshape(B, K * 256)
        top, idx = torch.topk(key, K, dim=1, largest=False, sorted=True)
        bM = _float_of(top >> 24)
        bG = top & _MASKG
        h_sym.append((bG & 0xFF).to(torch.uint8))
        h_par.append(par.reshape(B, K * 256).gather(1, idx).clamp_(max=K - 1).to(torch.int16))
    sym_out = torch.zeros(B, n, dtype=torch.int64, device=dev)
    if fused:
        t0 = n - 4
        g_end = end.to(device=dev, dtype=torch.int64) & _MASKG
        fix = [(g_end >> 16) & 0xFF, (g_end >> 8) & 0xFF, g_end & 0xFF]
        s = ((bG[:, :, None] << 8) | syms) & M32
        tot = bM[:, :, None] + _step_err_ref(coarse_word(s, t0, code.value, code.fv), tab[:, t0])
        for i in range(3):
            s = ((s << 8) | fix[i][:, None, None]) & M32
            tot = tot + _step_err_ref(coarse_word(s, t0 + 1 + i, code.value, code.fv), tab[:, t0 + 1 + i])
            sym_out[:, t0 + 1 + i] = fix[i]
        pair = (torch.arange(K, dtype=torch.int64, device=dev)[:, None] << 8) | syms
        win = ((_bits_of(tot) << 32) | pair).reshape(B, -1).amin(dim=1)
        if bool(((win >> 32) >= 0x7F800000).any()):
            raise RuntimeError("FITQ split encoder: no finite closing path (non-finite or overflowing targets)")
        j = (win >> 8) & 0xFFFFFF
        sym_out[:, t0] = win & 0xFF
    else:
        if not bool(torch.isfinite(bM[:, 0]).all()):
            raise RuntimeError("FITQ split encoder: no finite path (non-finite or overflowing targets)")
        j = torch.zeros(B, dtype=torch.int64, device=dev)
    for t in range(n_loop - 1, -1, -1):
        sym_out[:, t] = h_sym[t][ar, j].to(torch.int64)
        j = h_par[t][ar, j].to(torch.int64)
    g = start.to(device=dev, dtype=torch.int64) & _MASKG
    xs = torch.empty(B, n, dtype=torch.int64, device=dev)
    for t in range(n):
        xs[:, t] = ((g << 8) | sym_out[:, t]) & M32
        g = xs[:, t] & _MASKG
    if code.f_bits == 0:
        return xs
    c = coarse_words_all(xs, code.value, code.fv)
    fp = torch.zeros(B, n, dtype=torch.int64, device=dev)
    for v in range(4):
        cv = (c >> (8 * v)) & 0xFF
        fp |= fine[:, :, v].gather(2, cv[..., None]).squeeze(-1) << (4 * v)
    return xs | (fp << 32)


@torch.no_grad()
def encode_tiles_ref(X: torch.Tensor, code: SplitExpCode, keep: int, *, chunk: int | None = None) -> torch.Tensor:
    """Exact Torch reference two-pass tail-biting encoder (CPU or CUDA)."""
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[2] != 4 or X.shape[1] < 8 or (X.shape[1] % 4) != 0:
        raise ValueError("FITQ split encoder expects fp32 targets [B, n, 4] with n >= 8 and n % 4 == 0")
    if keep < 1:
        raise ValueError(f"FITQ split encoder expects keep >= 1, got {keep}")
    B, n = X.shape[0], X.shape[1]
    if B == 0:
        return torch.empty(0, n, dtype=torch.int64, device=X.device)
    if chunk is None:
        chunk = max(1, (1 << 16) // max(int(keep), 1))
    h = n // 2
    out = []
    for x in X.split(chunk):
        xc = x.contiguous()
        z = torch.zeros(len(xc), dtype=torch.int64, device=xc.device)
        st1 = beam_pass_ref(torch.roll(xc, h, dims=1).contiguous(), z, None, code, keep)
        o = ((st1[:, h] & M32) >> 8) & _MASKG
        out.append(beam_pass_ref(xc, o, o, code, keep))
    return torch.cat(out, dim=0) if len(out) > 1 else out[0]


# --------------------------------------------------------------------------------------------- CUDA fast path
def _ext():
    from ....ext import exllamav3_ext
    return exllamav3_ext


def _can_use_cuda_kernel(X: torch.Tensor, code: SplitExpCode, keep: int, reference: bool) -> bool:
    if reference or not X.is_cuda or not (1 <= keep <= _BEAM_MAX_KEEP):
        return False
    if X.shape[1] < 8 or X.shape[1] > 64 or (X.shape[1] % 4) != 0:
        return False
    if code.fv[:4] != FITQ_K0:
        return False
    if code.value != "q2" and code.fv[4:] != FITQ_K1:
        return False
    return True


@torch.no_grad()
def encode_tiles(
    X: torch.Tensor,
    code: SplitExpCode,
    keep: int = 2048,
    *,
    reference: bool = False,
    chunk: int | None = None,
) -> torch.Tensor:
    """Tail-biting encode of targets X [B, n, 4] (fp32, in units of row scale) -> states [B, n] int64.

    CUDA tensors with keep <= 2048 use the fused class-list beam kernel (`fitq_split_beam.cu`);
    rare unsettled tiles (e.g. |x| > 1e15 or extreme tie overflow), CPU tensors, custom `fv`,
    or `reference=True` run the exact Torch reference beam.
    """
    if not isinstance(code, SplitExpCode):
        raise TypeError(f"FITQ split encoder expects SplitExpCode, got {type(code).__name__}")
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[2] != 4 or X.shape[1] < 8 or (X.shape[1] % 4) != 0:
        raise ValueError("FITQ split encoder expects fp32 targets [B, n, 4] with n >= 8 and n % 4 == 0")
    if keep < 1:
        raise ValueError(f"FITQ split encoder expects keep >= 1, got {keep}")
    B, n = X.shape[0], X.shape[1]
    if B == 0:
        return torch.empty(0, n, dtype=torch.int64, device=X.device)
    if not _can_use_cuda_kernel(X, code, keep, reference):
        return encode_tiles_ref(X, code, keep, chunk=chunk)

    fv_cpu = _fv_cpu_tensor(code.fv)
    step_chunk = B if chunk is None else int(chunk)
    out = []
    for i in range(0, B, step_chunk):
        Xc = X[i:i + step_chunk].contiguous()
        st, retry_idx = _ext().fitq_split_encode_tiles(
            Xc, code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit,
        )
        if retry_idx.numel():
            if retry_idx.numel() > 1:
                retry_idx = torch.sort(retry_idx).values
            st[retry_idx] = encode_tiles_ref(Xc[retry_idx].contiguous(), code, keep)
        out.append(st)
    return torch.cat(out, dim=0) if len(out) > 1 else out[0]


@torch.no_grad()
def encode_tiles_batch(
    X: torch.Tensor,
    code: SplitExpCode,
    keep: int = 2048,
    *,
    segments: list[int] | tuple[int, ...] | None = None,
    reference: bool = False,
) -> torch.Tensor:
    """Encode concatenated tiles of several projections in one persistent-CTA kernel launch."""
    if not isinstance(code, SplitExpCode):
        raise TypeError(f"FITQ split encoder expects SplitExpCode, got {type(code).__name__}")
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[2] != 4:
        raise ValueError("FITQ split encoder expects fp32 targets [B, n, 4]")
    if keep < 1:
        raise ValueError(f"FITQ split encoder expects keep >= 1, got {keep}")
    segs = [X.shape[0]] if segments is None else [int(s) for s in segments]
    if any(s < 0 for s in segs) or sum(segs) != X.shape[0]:
        raise ValueError("segments must be non-negative tile counts summing to X.shape[0]")
    if X.shape[0] == 0:
        return torch.empty(0, X.shape[1], dtype=torch.int64, device=X.device)
    return encode_tiles(X, code, keep, reference=reference)


# --------------------------------------------------------------------------------------------- packing / decoding
def pack_states_to_words(states: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Pack tail-biting states [..., 64] int64 -> tile u32 words [..., 16] (f_bits=0) or [..., 24] (f_bits=1).

    Separated cleanly from search. Word order:
      - f_bits == 0 (K=2): T[j] = C[j], j = 0..15.
      - f_bits == 1 (K=3): T[3g] = C[2g], T[3g+1] = F[g], T[3g+2] = C[2g+1], g = 0..7,
        where bit (8*v + i) of F[g] is the fine bit of lane v at step 8*g + i.
    """
    st = states.to(torch.int64)
    if st.shape[-1] != 64:
        raise ValueError(f"pack_states_to_words expects last dim 64, got {st.shape[-1]}")
    lead = st.shape[:-1]
    C = (st & M32)[..., 3::4]  # [..., 16]
    if code.f_bits == 0:
        return C
    if code.f_bits != 1:
        raise ValueError(f"pack_states_to_words supports f_bits in (0, 1), got {code.f_bits}")
    st_flat = st.reshape(-1, 64)
    fine = torch.zeros((st_flat.shape[0], 8), dtype=torch.int64, device=st.device)
    for i in range(8):
        step_slice = st_flat[:, i::8]
        for v in range(4):
            fine |= ((step_slice >> (32 + 4 * v)) & 1) << (8 * v + i)
    fine = fine.reshape(*lead, 8)
    return torch.stack([C[..., 0::2], fine, C[..., 1::2]], dim=-1).reshape(*lead, 24)


def unpack_words_to_qbytes(words: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Decode tile u32 words [..., 16|24] int64 -> integer codes [..., 64, 4] (int64)."""
    w = words.to(torch.int64) & M32
    lead = w.shape[:-1]
    if code.f_bits == 0:
        if w.shape[-1] != 16:
            raise ValueError(f"2-bit split tile expects 16 words, got {w.shape[-1]}")
        C, fine = w, None
    elif code.f_bits == 1:
        if w.shape[-1] != 24:
            raise ValueError(f"3-bit split tile expects 24 words, got {w.shape[-1]}")
        g = w.reshape(*lead, 8, 3)
        C = torch.stack([g[..., 0], g[..., 2]], dim=-1).reshape(*lead, 16)
        fine = g[..., 1]
    else:
        raise ValueError(f"unpack_words_to_qbytes supports f_bits in (0, 1), got {code.f_bits}")
    pair = (torch.roll(C, 1, dims=-1) << 32) | C
    x = torch.stack([(pair >> (8 * (3 - i))) & M32 for i in range(4)], dim=-1).reshape(*lead, 64)
    c = coarse_words_all(x, code.value, code.fv)
    r = code.sc * c
    if fine is not None:
        f_steps = torch.stack([(fine >> i) & 0x01010101 for i in range(8)], dim=-1).reshape(*lead, 64)
        r = r + code.delta * f_steps
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)


def words_to_trellis(words: torch.Tensor) -> torch.Tensor:
    """u32 words (int64) [..., 8K] -> int16 [..., 16K]."""
    return _fitq._words_to_trellis(words)


def trellis_to_words(trellis: torch.Tensor) -> torch.Tensor:
    """int16 [..., 16K] -> little-endian u32 words (int64) [..., 8K]."""
    return _fitq._trellis_to_words(trellis)


def pack_states_to_trellis(states: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Pack unpacked states [..., 64] int64 -> trellis int16 [..., 16K]."""
    return words_to_trellis(pack_states_to_words(states, code))


def decode_trellis(trellis: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Decode packed trellis int16 [..., 16K] -> uint8 [..., 256] in tensor-core order."""
    words = trellis_to_words(trellis)
    return unpack_words_to_qbytes(words, code).reshape(*trellis.shape[:-1], 256).to(torch.uint8)


def reconstruct_rotated(trellis: torch.Tensor, srow: torch.Tensor, code: SplitExpCode) -> torch.Tensor:
    """Reconstruct rotated matrix Wr [in, out] (fp32) from packed trellis and fp16/fp32 srow."""
    q = _fitq._untile(decode_trellis(trellis, code)).to(torch.float32)
    s = srow.to(device=trellis.device, dtype=torch.float32).reshape(1, -1)
    return ((q - code.centre) * _unit_tensor(trellis.device, code.unit)) * s


# --------------------------------------------------------------------------------------------- LDLQ helpers
@torch.no_grad()
def ldlq_split_exp(
    weight: torch.Tensor,
    L: torch.Tensor | None,
    code: SplitExpCode,
    keep: int = 2048,
    *,
    reference: bool = False,
    use_beam: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block LDLQ (16 input rows/block, last block first) with the experimental Q2/Q3 split encoder.

    Returns (weight_q [k, n] fp32, states [k//16, n//16, 64] int64, srow [n] fp32).
    Bit-packing stays cleanly separate from LDLQ; pack `states` with `pack_states_to_trellis`.
    """
    device = weight.device
    k, n = weight.shape
    if k % 16 or n % 16:
        raise ValueError(f"ldlq_split_exp expects 16-aligned dimensions, got {(k, n)}")
    tn = n // 16
    srow = _fitq._row_scale(weight.square().mean(dim=0).sqrt())
    buf_k = 128 if k % 128 == 0 else 16
    prod_cache = torch.zeros((k, n), dtype=torch.float32, device=device)
    weight_q = torch.empty((k, n), dtype=torch.float32, device=device)
    states = torch.empty((k // 16, tn, 64), dtype=torch.int64, device=device)

    cuda_fast = (
        use_beam
        and not reference
        and device.type == "cuda"
        and 1 <= keep <= _BEAM_MAX_KEEP
        and code.fv[:4] == FITQ_K0
        and (code.value == "q2" or code.fv[4:] == FITQ_K1)
    )
    if cuda_fast:
        ext = _ext()
        fv_cpu = _fv_cpu_tensor(code.fv)
        status_acc = torch.zeros(1, dtype=torch.int32, device=device)
        diff_buf = torch.empty((buf_k, n), dtype=torch.float32, device=device) if L is not None else None
        empty_f32 = _empty_cached(device, torch.float32)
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
                ext.fitq_split_encode_ldlq_block(
                    b_w[bi:bj], comp, srow, b_q[bi:bj],
                    diff_buf[bi:bj] if b_L is not None else empty_f32,
                    states[blk_idx], status_acc,
                    code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit,
                )
            if b_L is not None and i > 0:
                prod_cache[:i].addmm_(b_L[:, :i].T, diff_buf, alpha=1.0, beta=1.0)
        st_err = int(status_acc.item())
        if st_err & 2:
            return ldlq_split_exp(weight, L, code, keep, reference=reference, use_beam=False)
        if st_err & 1:
            raise RuntimeError("FITQ split encoder: non-finite targets in ldlq_split_exp")
        if st_err & 4:
            raise RuntimeError("FITQ split ldlq produced non-finite weights")
        return weight_q, states, srow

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
            X = _fitq._tile(rows).reshape(tn, 64, 4).contiguous()
            st = encode_tiles_ref(X, code, keep) if (reference or not use_beam) else encode_tiles(X, code, keep)
            q = qbytes_to_values(states_to_qbytes(st, code), code).reshape(1, tn, 256)
            b_q[bi:bj] = _fitq._untile(q) * srow
            states[(i + bi) // 16] = st
        if b_L is not None and i > 0:
            prod_cache[:i].addmm_(b_L[:, :i].T, b_w - b_q, alpha=1.0, beta=1.0)
    if not bool(torch.isfinite(weight_q).all()):
        raise RuntimeError("FITQ split ldlq produced non-finite weights")
    return weight_q, states, srow


@torch.no_grad()
def ldlq_split_exp_batch(
    weights: list[torch.Tensor],
    Ls: list[torch.Tensor | None],
    code: SplitExpCode,
    keep: int = 2048,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    """Lockstep batched LDLQ over several matrices of identical [k, n] geometry on CUDA.

    Bit-identical to calling `ldlq_split_exp` on each matrix individually.
    Returns `[(weight_q, states, srow), ...]`, or `None` if any tile triggers the retry flag
    (caller reruns each matrix individually via `ldlq_split_exp`).
    """
    count = len(weights)
    if count == 0 or len(Ls) != count:
        raise ValueError("ldlq_split_exp_batch needs matching non-empty weights and Ls")
    k, n = weights[0].shape
    device = weights[0].device
    if (
        any(tuple(w.shape) != (k, n) or w.device != device for w in weights)
        or device.type != "cuda"
        or not (1 <= keep <= _BEAM_MAX_KEEP)
        or k % 128
        or n % 16
        or code.fv[:4] != FITQ_K0
        or (code.value != "q2" and code.fv[4:] != FITQ_K1)
    ):
        raise ValueError("ldlq_split_exp_batch needs CUDA 128-row-aligned matrices of one geometry and keep <= 2048")

    tn, buf_k = n // 16, 128
    ext = _ext()
    fv_cpu = _fv_cpu_tensor(code.fv)
    srows = [_fitq._row_scale(w.square().mean(dim=0).sqrt()) for w in weights]
    has_L = any(L is not None for L in Ls)
    prod = torch.zeros((count, k, n), dtype=torch.float32, device=device)
    quant = torch.empty_like(prod)
    diffs = torch.empty((count, buf_k, n), dtype=torch.float32, device=device) if has_L else None
    states_all = torch.empty((count, k // 16, tn, 64), dtype=torch.int64, device=device)
    status_acc = torch.zeros(1, dtype=torch.int32, device=device)
    empty_f32 = _empty_cached(device, torch.float32)

    srow_cat = torch.cat(srows)
    w_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    comp_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    q_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    diff_cat = torch.empty((16, count * n), dtype=torch.float32, device=device) if has_L else empty_f32
    states_cat = torch.empty((count * tn, 64), dtype=torch.int64, device=device)

    for j in range(k, 0, -buf_k):
        i = j - buf_k
        span = torch.stack([w[i:j] for w in weights])
        if has_L:
            diagonal = torch.stack([
                L[i:j, i:j] if L is not None else torch.zeros((buf_k, buf_k), device=device, dtype=torch.float32)
                for L in Ls
            ])
        for bj in range(buf_k, 0, -16):
            bi = bj - 16
            blk_idx = (i + bi) // 16
            comp = prod[:, i + bi:i + bj]
            if has_L and bj < buf_k:
                torch.baddbmm(comp, diagonal[:, bj:, bi:bj].transpose(1, 2), diffs[:, bj:], out=comp)
            w_cat.view(16, count, n).copy_(span[:, bi:bj].transpose(0, 1))
            comp_cat.view(16, count, n).copy_(comp.transpose(0, 1))
            ext.fitq_split_encode_ldlq_block(
                w_cat, comp_cat, srow_cat, q_cat, diff_cat, states_cat, status_acc,
                code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit,
            )
            quant[:, i + bi:i + bj].copy_(q_cat.view(16, count, n).transpose(0, 1))
            if has_L:
                diffs[:, bi:bj].copy_(diff_cat.view(16, count, n).transpose(0, 1))
            states_all[:, blk_idx].copy_(states_cat.view(count, tn, 64))
        if has_L and i > 0:
            for m in range(count):
                if Ls[m] is not None:
                    prod[m][:i].addmm_(Ls[m][i:j][:, :i].T, diffs[m], alpha=1.0, beta=1.0)
    st_err = int(status_acc.item())
    if st_err & 2:
        return None
    if st_err & 1:
        raise RuntimeError("FITQ split encoder: non-finite targets in ldlq_split_exp_batch")
    if st_err & 4:
        raise RuntimeError("FITQ split ldlq produced non-finite weights")
    return [(q, st.clone(), sr) for q, st, sr in zip(quant, states_all, srows)]


@torch.no_grad()
def quantize_matrix(
    weight: torch.Tensor,
    H_data: dict,
    code: SplitExpCode,
    *,
    keep: int = 2048,
    seed: int = 787,
    sigma_reg: float = 0.025,
    device: torch.device | str = "cuda:0",
    return_weight_q: bool = False,
    return_states: bool = False,
    packer: Callable[[torch.Tensor, SplitExpCode], torch.Tensor] | None = None,
) -> tuple[torch.Tensor | None, dict, dict]:
    """Quantize one [in, out] fp32 weight matrix with the experimental Q2/Q3 split encoder.

    Follows the same rotation, sign stream, and block LDLQ setup as `fitq.quantize_fitq`, while
    keeping tile packing pluggable (`packer`, default `pack_states_to_trellis`).
    Returns (weight_q or None, error_metrics, packed_tensors).
    """
    from . import quantize as Q

    target = torch.device(device)
    w = weight.to(device=target, dtype=torch.float32)
    k, n = w.shape
    if k % 128 or n % 128:
        raise ValueError("FITQ split quantizer needs 128-aligned stored dimensions")
    gen = torch.Generator(device=target)
    gen.manual_seed(int(seed))
    quant_args = {"K": code.bits, "seed": int(seed), "sigma_reg": float(sigma_reg), "devices": [target]}
    q_fallback, su, _diag_skew, _diag_reg = Q.prepare_capture_H(H_data, quant_args, False, generator=gen)
    su = su.to(target)
    sv = (torch.randn(n, device=target, generator=gen).sign() + 1e-5).sign().to(torch.float32).unsqueeze(0)
    zero_out = w.abs().amax(dim=0, keepdim=True) <= 1e-30
    w = w * sv
    Q.blockwise_preapply_had_r_(w, Q.had_n)
    w *= su
    Q.blockwise_preapply_had_l_(w, Q.had_k)
    sv = sv.clone()
    sv[zero_out] = 0.0
    Q._prefactor_private([H_data], [su], [quant_args])
    q_fallback, H, L, _su, _diag = Q.finalize_capture_H(H_data, quant_args, False, su_scale=su)
    H_dev = None if q_fallback else H.to(target)
    L_dev = None if q_fallback or L is None else L.to(target)

    weight_q, states, srow = ldlq_split_exp(w, L_dev, code, keep)
    pack_fn = pack_states_to_trellis if packer is None else packer
    trellis = pack_fn(states, code)

    E = w - weight_q
    rec = Q.reconstruction_error_metrics(E, w)
    ratio = None
    if H_dev is not None:
        reg = float(quant_args.get("hessian_regularization_diagonal_addend", 0.0))
        num = float(Q.block_trace(E, H_dev).item()) - reg * float(Q._chunked_frobenius_sq(E).item())
        den = float(Q.block_trace(w, H_dev).item()) - reg * float(Q._chunked_frobenius_sq(w).item())
        if den > 0 and num >= 0 and math.isfinite(num) and math.isfinite(den):
            ratio = num / den
    metrics = {
        "codebook": code.name,
        "value": code.value,
        "f_bits": code.f_bits,
        "keep": int(keep),
        "hessian_weighted_relative_error": ratio,
        "reconstruction": rec,
    }
    out = {
        "suh": su.flatten().contiguous().to(dtype=torch.half, copy=True),
        "svh": sv.flatten().contiguous().to(dtype=torch.half, copy=True),
        "trellis": trellis.contiguous(),
        "fitq_srow": srow.flatten().contiguous().to(dtype=torch.half, copy=True),
    }
    if code.code_id is not None:
        out["fitq"] = torch.tensor(int(code.code_id), dtype=torch.int32)
    if return_states:
        out["states"] = states
    if return_weight_q:
        wq_out = Q.preapply_had_l(weight_q, Q.had_k)
        wq_out *= su
        wq_out = Q.preapply_had_r(wq_out, Q.had_n)
        wq_out *= sv
    else:
        wq_out = None
    return wq_out, metrics, out


# ---------------------------------------------------------------------------- registered fitqq2 / fitqq3 codebooks
DEFAULT_KEEP = 2048

# Frozen Q2/Q3 split-code table (2-bit & 3-bit); `unit` remains runtime-overridable via
# `configure_codes` / `load_codes_json` or per-call `quant_args["fitq_unit"]` / `quant_args["fitq_code"]`.
_DEFAULT_CODE_SPECS: tuple[dict, ...] = (
    {"name": "fitq_q2k2", "code_id": 1022, "value": "q2", "K": 2, "delta": 0, "centre": 15.0, "unit": 0.16897252202033997},
    {"name": "fitq_q2k3", "code_id": 1023, "value": "q2", "K": 3, "delta": 6, "centre": 18.0, "unit": 0.15669238567352295},
    {"name": "fitq_q3k2", "code_id": 1032, "value": "q3", "K": 2, "delta": 0, "centre": 22.5, "unit": 0.1328258514404297},
    {"name": "fitq_q3k3", "code_id": 1033, "value": "q3", "K": 3, "delta": 8, "centre": 26.5, "unit": 0.11967027932405472},
)

CODE_IDS_BY_FAMILY: dict[str, dict[int, int]] = {
    "q2": {2: 1022, 3: 1023},
    "q3": {2: 1032, 3: 1033},
}
CODE_NAMES_BY_FAMILY: dict[str, dict[int, str]] = {
    "q2": {2: "fitq_q2k2", 3: "fitq_q2k3"},
    "q3": {2: "fitq_q3k2", 3: "fitq_q3k3"},
}
CODEBOOK_NAME_TO_VALUE: dict[str, str] = {"fitqq2": "q2", "fitqq3": "q3"}

_CODES_LOCK = threading.RLock()
_ACTIVE_CODES_BY_ID: dict[int, SplitExpCode] = {
    int(spec["code_id"]): SplitExpCode.from_dict(spec) for spec in _DEFAULT_CODE_SPECS
}


def load_codes_json(path) -> dict[int, SplitExpCode]:
    """Read a `codes.json` file (`{"codes": [...]}`) into `{code_id: SplitExpCode}`."""
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text())
    entries = raw["codes"] if isinstance(raw, dict) and "codes" in raw else raw
    parsed: dict[int, SplitExpCode] = {}
    for entry in entries:
        code = SplitExpCode.from_dict(entry)
        if code.code_id is None:
            raise ValueError(f"code entry {entry!r} is missing `code_id`")
        parsed[int(code.code_id)] = code
    return parsed


def configure_codes(codes_or_path) -> dict[int, SplitExpCode]:
    """Update the active runtime `SplitExpCode` parameters (e.g., refreshed `unit`) from a
    `codes.json` path, dict `{code_id: SplitExpCode}`, or iterable of `SplitExpCode` / dicts."""
    if isinstance(codes_or_path, (str, os.PathLike)):
        updates = load_codes_json(codes_or_path)
    elif isinstance(codes_or_path, dict):
        updates = {
            int(k): (v if isinstance(v, SplitExpCode) else SplitExpCode.from_dict(v))
            for k, v in codes_or_path.items()
        }
    else:
        updates = {}
        for item in codes_or_path:
            c = item if isinstance(item, SplitExpCode) else SplitExpCode.from_dict(item)
            if c.code_id is None:
                raise ValueError(f"SplitExpCode {c!r} needs a code_id")
            updates[int(c.code_id)] = c
    with _CODES_LOCK:
        for cid, code in updates.items():
            if cid not in _ACTIVE_CODES_BY_ID:
                raise ValueError(f"unknown experimental split-FITQ code_id {cid}")
            expected = _ACTIVE_CODES_BY_ID[cid]
            if (code.value, code.f_bits, code.delta, code.centre, code.sc) != (
                expected.value, expected.f_bits, expected.delta, expected.centre, expected.sc
            ):
                raise ValueError(
                    f"code_id {cid} frozen geometry mismatch: expected "
                    f"(value={expected.value}, f_bits={expected.f_bits}, delta={expected.delta}, "
                    f"centre={expected.centre}, sc={expected.sc})"
                )
            _ACTIVE_CODES_BY_ID[cid] = code
        return dict(_ACTIVE_CODES_BY_ID)


def get_registered_code(value: str, bits: int, *, unit: float | None = None) -> SplitExpCode:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 3):
        raise ValueError(f"experimental FITQ {value} supports bits in (2, 3), got {bits!r}")
    if value not in CODE_IDS_BY_FAMILY:
        raise ValueError(f"unknown experimental FITQ value function {value!r}")
    cid = CODE_IDS_BY_FAMILY[value][bits]
    with _CODES_LOCK:
        base = _ACTIVE_CODES_BY_ID[cid]
    if unit is None:
        return base
    return SplitExpCode(
        value=base.value,
        f_bits=base.f_bits,
        unit=float(unit),
        delta=base.delta,
        centre=base.centre,
        sc=base.sc,
        fv=base.fv,
        code_id=base.code_id,
        name=base.name,
    )


def code_for_id(code_id: int) -> SplitExpCode:
    with _CODES_LOCK:
        code = _ACTIVE_CODES_BY_ID.get(int(code_id))
    if code is None:
        raise ValueError(f"unknown experimental FITQ code id {code_id}")
    return code


def _resolve_quant_code(quant_args: dict, expected_value: str) -> SplitExpCode:
    override = quant_args.get("fitq_code")
    if override is not None:
        code = override if isinstance(override, SplitExpCode) else SplitExpCode.from_dict(override)
        if code.value != expected_value or code.bits != int(quant_args["K"]):
            raise ValueError(f"fitq_code {code!r} does not match codebook value={expected_value} K={quant_args['K']}")
        return code
    if "fitq_codes_json" in quant_args and quant_args["fitq_codes_json"] is not None:
        parsed = load_codes_json(quant_args["fitq_codes_json"])
        cid = CODE_IDS_BY_FAMILY[expected_value][int(quant_args["K"])]
        if cid not in parsed:
            raise ValueError(f"code_id {cid} not found in {quant_args['fitq_codes_json']!r}")
        return parsed[cid]
    unit_override = quant_args.get("fitq_unit")
    return get_registered_code(
        expected_value,
        int(quant_args["K"]),
        unit=None if unit_override is None else float(unit_override),
    )


def validate_split_exp_tensors(
    tensors: dict,
    *,
    expected_value: str | None = None,
    name: str = "tensor",
    allow_meta: bool = False,
) -> SplitExpCode:
    """Fail-closed validation of a packed experimental Q2/Q3 FITQ tensor set; returns its SplitExpCode."""
    def fail(why: str):
        raise ValueError(f"invalid experimental FITQ tensors for `{name}`: {why}")

    stored = [m for m in _fitq._codebook_markers() if tensors.get(m) is not None]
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
    if trellis.dtype != torch.int16 or trellis.ndim != 3 or int(trellis.shape[-1]) not in (32, 48):
        fail("`trellis` must be int16 [in/16, out/16, 16*K] with K in (2, 3)")
    bits = int(trellis.shape[-1]) // 16
    inputs, outputs = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    if inputs <= 0 or outputs <= 0 or inputs % 128 or outputs % 128:
        fail("stored dimensions must be positive multiples of 128")
    if marker.dtype != torch.int32 or tuple(marker.shape) not in ((), (1,)):
        fail("`fitq` must be one int32")
    if suh.dtype != torch.float16 or tuple(suh.shape) != (inputs,):
        fail("`suh` must be fp16 [in] of +-1")
    if svh.dtype != torch.float16 or tuple(svh.shape) != (outputs,):
        fail("`svh` must be fp16 [out] of +-1 or 0")
    if srow.dtype != torch.float16 or tuple(srow.shape) != (outputs,):
        fail("`fitq_srow` must be fp16 [out], finite and positive")

    if marker.device.type != "meta":
        cid = int(marker.reshape(()).item())
        try:
            code = code_for_id(cid)
        except ValueError as err:
            fail(str(err))
        if code.bits != bits:
            fail(f"`fitq` marker {cid} (K={code.bits}) does not match packed width K={bits}")
        if expected_value is not None and code.value != expected_value:
            fail(f"`fitq` marker {cid} ({code.value}) does not match expected family `{expected_value}`")
    else:
        if expected_value is None:
            fail("cannot infer Q2/Q3 family from meta marker without expected_value")
        code = get_registered_code(expected_value, bits)

    if suh.device.type != "meta" and not bool((suh.abs() == 1).all()):
        fail("`suh` must be fp16 [in] of +-1")
    if svh.device.type != "meta" and not bool(((svh.abs() == 1) | (svh == 0)).all()):
        fail("`svh` must be fp16 [out] of +-1 or 0")
    if srow.device.type != "meta" and not bool((torch.isfinite(srow) & (srow > 0)).all()):
        fail("`fitq_srow` must be fp16 [out], finite and positive")
    return code


@torch.no_grad()
def reconstruct_split_exp_tensors(
    tensors: dict,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    expected_value: str | None = None,
) -> torch.Tensor:
    """Reference reconstruction [in, out] of a packed experimental Q2/Q3 FITQ tensor set."""
    from .quantize import had_k, had_n, preapply_had_l, preapply_had_r

    code = validate_split_exp_tensors(tensors, expected_value=expected_value)
    trellis, suh, svh, srow = (tensors[k] for k in ("trellis", "suh", "svh", "fitq_srow"))
    target = torch.device(device)
    w = reconstruct_rotated(trellis.to(target), srow.to(target), code)
    w = preapply_had_l(w, had_k)
    w *= suh.to(device=target, dtype=torch.float32).unsqueeze(1)
    w = preapply_had_r(w, had_n)
    w *= svh.to(device=target, dtype=torch.float32).unsqueeze(0)
    return w.to(dtype=dtype)


@torch.no_grad()
def _split_exp_prepare(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    code: SplitExpCode,
    verbose: bool = False,
    *,
    defer_factor: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str | None = None,
) -> dict:
    from . import quantize as Q

    assert weight.dtype == torch.float32
    device = torch.device(quant_args["devices"][0] if swap_to_device is None else swap_to_device)
    weight = weight.to(device)
    k, n = weight.shape
    if k % 128 or n % 128:
        raise ValueError("experimental FITQ codebook needs 128-aligned stored dimensions")
    generator = None
    if "seed" in quant_args:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(quant_args["seed"]))

    q_fallback, su, _diag_skew, _diag_reg = Q.prepare_capture_H(H_data, quant_args, verbose, generator=generator)
    su = su.to(device)
    sv = (torch.randn(n, device=device, generator=generator).sign() + 1e-5).sign().to(torch.float).unsqueeze(0)

    zero_out = weight.abs().amax(dim=0, keepdim=True) <= 1e-30
    weight *= sv
    Q.blockwise_preapply_had_r_(weight, Q.had_n)
    weight *= su
    Q.blockwise_preapply_had_l_(weight, Q.had_k)
    sv = sv.clone()
    sv[zero_out] = 0.0
    quant_args["zeros"] = bool(zero_out.all())
    if save_reg:
        Q.save_tensor_image(weight, save_reg)

    state = dict(
        weight=weight,
        su=su,
        sv=sv,
        code=code,
        bits=code.bits,
        name=code.name or CODE_NAMES_BY_FAMILY[code.value][code.bits],
        k=k,
        n=n,
        keep=int(quant_args.get("fitq_keep", DEFAULT_KEEP)),
        count=int(H_data["count"]),
    )
    if defer_factor:
        return state
    Q._prefactor_private([H_data], [su], [quant_args])
    return _fitq._finish_fitq_prepare(state, H_data, quant_args, verbose)


@torch.no_grad()
def _split_exp_finish(
    state: dict,
    weight_q: torch.Tensor,
    states: torch.Tensor,
    srow: torch.Tensor,
    quant_args: dict,
    return_weight_q: bool,
):
    from . import quantize as Q

    weight, su, sv, H, q_fallback, code, bits, name, keep, k, n, count = (
        state[key] for key in (
            "weight", "su", "sv", "H", "q_fallback", "code", "bits", "name", "keep", "k", "n", "count"
        )
    )
    state.clear()

    trellis = pack_states_to_trellis(states, code).reshape(k // 16, n // 16, 16 * bits).contiguous()
    srow, weight_q, refit_metrics = _fitq._refit_finished(
        quant_args, weight, weight_q, trellis, srow, H, sv,
        decode=lambda tiles, scale: reconstruct_rotated(tiles, scale, code))
    E = weight - weight_q
    error_metrics = Q.reconstruction_error_metrics(E, weight)
    status, num, den, ratio = "not_applicable_fallback", None, None, None
    proxy_err = error_metrics["mse"]
    if H is not None:
        reg = float(quant_args.get("hessian_regularization_diagonal_addend", 0.0))
        num = float(Q.block_trace(E, H).item()) - reg * float(Q._chunked_frobenius_sq(E).item())
        den = float(Q.block_trace(weight, H).item()) - reg * float(Q._chunked_frobenius_sq(weight).item())
        if den > 0 and num >= 0 and math.isfinite(num) and math.isfinite(den):
            status, ratio = "ok", num / den
            proxy_err = ratio
        else:
            status = "undamped_cancellation"
            proxy_err = -1.0
    quant_args["error_metrics"] = {
        "schema": "gptqmodel.exl3-trellis-error",
        "schema_version": 1,
        "codebook": name,
        "quantizer_path": "fallback" if q_fallback else "hessian_ldlq",
        "reported_metric_kind": (
            "unweighted_reconstruction_mse" if q_fallback else "hessian_weighted_relative_error"
        ),
        "reported_metric_value": error_metrics["mse"] if q_fallback else ratio,
        "hessian_domain": "dequantized_weight_space",
        "hessian_proxy_precision": None if q_fallback else "fp32_fp16_row_scales",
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
        "fitq_keep": keep,
        "fitq_unit": code.unit,
        "fitq_delta": code.delta,
        "fitq_centre": code.centre,
        "reconstruction": error_metrics,
    }
    if refit_metrics is not None:
        quant_args["error_metrics"]["scale_refit"] = refit_metrics
    del E, H, weight

    out = {
        "suh": su.flatten().contiguous().to(dtype=torch.half, copy=True),
        "svh": sv.flatten().contiguous().to(dtype=torch.half, copy=True),
        "trellis": trellis,
        "fitq": torch.tensor(int(code.code_id), dtype=torch.int32),
        "fitq_srow": srow.flatten().contiguous().to(dtype=torch.half, copy=True),
    }
    if return_weight_q:
        weight_q = Q.preapply_had_l(weight_q, Q.had_k)
        weight_q *= su
        weight_q = Q.preapply_had_r(weight_q, Q.had_n)
        weight_q *= sv
    else:
        weight_q = None
    quant_args.update({"apply_out_scales": False, "g_scale": 1.0, "q_fallback": q_fallback})
    return weight_q, proxy_err, out


@torch.no_grad()
def quantize_fitq_split_exp(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    return_weight_q: bool = False,
    verbose: bool = False,
    pb=None,
    *,
    expected_value: str,
    swap_to_device: torch.device | None = None,
    save_reg: str | None = None,
):
    """Quantize one matrix in the EXL3 calling convention of `quantize_exl3` for `fitqq2` / `fitqq3`."""
    code = _resolve_quant_code(quant_args, expected_value)
    state = _split_exp_prepare(
        weight, H_data, quant_args, code, verbose, swap_to_device=swap_to_device, save_reg=save_reg
    )
    del weight
    L = state["L"]
    state["L"] = None
    weight_q, states, srow = ldlq_split_exp(state["weight"], L, code, state["keep"])
    if pb is not None:
        pb.update(state["k"] // 16)
    return _split_exp_finish(state, weight_q, states, srow, quant_args, return_weight_q)


@torch.no_grad()
def quantize_fitq_split_exp_many(
    entries: list,
    return_weight_q: bool = False,
    verbose: bool = False,
    *,
    expected_value: str,
    max_batch: int = _fitq.MANY_MAX_BATCH,
    max_batch_bytes: int | None = None,
) -> list:
    """Batched lockstep `quantize_fitq_split_exp` for `quantize_exl3_many`, bit-identical to single-matrix."""
    if not isinstance(entries, list):
        entries = list(entries)
    arguments = [args for _, _, args in entries]
    out = [None] * len(entries)
    shared = (
        len({id(args) for _, _, args in entries}) != len(entries)
        or len({id(H_data) for _, H_data, _ in entries}) != len(entries)
    )
    groups, alone = {}, []
    for index in range(len(entries)):
        weight, _, args = entries[index]
        code = _resolve_quant_code(args, expected_value)
        keep = int(args.get("fitq_keep", DEFAULT_KEEP))
        device = torch.device(args["devices"][0])
        k, n = weight.shape
        if (
            shared
            or device.type != "cuda"
            or not (1 <= keep <= _BEAM_MAX_KEEP)
            or k % 128
            or n % 128
        ):
            alone.append(index)
        else:
            key = (code, keep, k, n, str(device))
            groups.setdefault(key, []).append(index)

    for index in alone:
        weight, H_data, args = entries[index]
        entries[index] = None
        out[index] = quantize_fitq_split_exp(
            weight, H_data, args, return_weight_q, verbose, expected_value=expected_value
        )
        del weight, H_data, args

    for (code, keep, k, n, device), members in groups.items():
        budget = max_batch_bytes
        if budget is None:
            budget = torch.cuda.mem_get_info(torch.device(device))[0] // 2
        size = max(1, min(int(max_batch), budget // _fitq.batch_entry_bytes(k, n)))
        for start in range(0, len(members), size):
            chunk = members[start:start + size]
            from . import quantize as Q

            states = {}
            if any(arguments[i].get("batch_ldl") for i in chunk):
                states = {
                    i: _split_exp_prepare(*entries[i], code, verbose, defer_factor=True)
                    for i in chunk
                }
                Q._prefactor_private(
                    [entries[i][1] for i in chunk],
                    [states[i]["su"] for i in chunk],
                    [arguments[i] for i in chunk],
                )
            for i in chunk:
                if i in states:
                    _fitq._finish_fitq_prepare(states[i], entries[i][1], arguments[i], verbose)
                else:
                    states[i] = _split_exp_prepare(*entries[i], code, verbose)
                entries[i] = None

            lockstep = [index for index in chunk if states[index]["L"] is not None]
            results = None
            if len(lockstep) > 1:
                results = ldlq_split_exp_batch(
                    [states[i]["weight"] for i in lockstep],
                    [states[i]["L"] for i in lockstep],
                    code,
                    keep,
                )
            fitted = dict(zip(lockstep, results)) if results is not None else {}
            del results
            for index in chunk:
                state = states.pop(index)
                fit = fitted.pop(index, None)
                if fit is None:
                    L = state["L"]
                    state["L"] = None
                    fit = ldlq_split_exp(state["weight"], L, code, keep)
                else:
                    state["L"] = None
                weight_q, st_tiles, srow = fit
                del fit
                out[index] = _split_exp_finish(
                    state, weight_q, st_tiles, srow, arguments[index], return_weight_q
                )
                del state, weight_q, st_tiles, srow
    return out


__all__ = [
    "CMAX",
    "CODEBOOK_NAME_TO_VALUE",
    "CODE_IDS_BY_FAMILY",
    "CODE_NAMES_BY_FAMILY",
    "DEFAULT_KEEP",
    "FITQ_K0",
    "FITQ_K1",
    "QMODE",
    "STD_FV",
    "SplitExpCode",
    "beam_pass_ref",
    "check_tailbiting",
    "coarse_word",
    "coarse_words_all",
    "code_for_id",
    "configure_codes",
    "decode_trellis",
    "encode_tiles",
    "encode_tiles_batch",
    "encode_tiles_ref",
    "get_registered_code",
    "ldlq_split_exp",
    "ldlq_split_exp_batch",
    "load_codes_json",
    "pack_states_to_trellis",
    "pack_states_to_words",
    "qbytes_to_values",
    "quantize_fitq_split_exp",
    "quantize_fitq_split_exp_many",
    "quantize_matrix",
    "reconstruct_rotated",
    "reconstruct_split_exp_tensors",
    "states_to_qbytes",
    "trellis_to_words",
    "unpack_words_to_qbytes",
    "validate_split_exp_tensors",
    "words_to_trellis",
]
