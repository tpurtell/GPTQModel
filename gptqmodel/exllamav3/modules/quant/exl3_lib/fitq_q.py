# SPDX-License-Identifier: Apache-2.0
"""FITQ Q codes: the Q2 / Q3 value functions on the 8-bit split trellis at 2 bits (no fine bits) and 3 bits (one fine
bit per value). Search, tile packing and decode; the codes, quantizer pipeline and storage checks are in `fitq.py`,
the layout in docs/exl3-fitq-layout.md section 3.5.

  - Search produces canonical unpacked tail-biting states int64 [..., n]:
      bits 0..31:  32-bit coarse state x_t
      bits 32+4v:  fine value f_v of lane v in {0..3} (zero when f_bits == 0)
  - Tile packing (`pack_states_to_words`) is separate from search; `decode_trellis` is its inverse.
  - The CUDA encoders (`fitq_split_beam.cu`) take the code's value function, fine bits, delta, centre and unit as
    arguments; `QCode` is that parameter set. The shipped codes are fixed instances in `fitq.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import torch

M32 = 0xFFFFFFFF
# FITQ FORMAT.md 6.1: the value-function multipliers. Q2 uses K0; Q3 (also t4 / t6) and Q4 (q4k6) add K1.
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
STD_FV = FITQ_K0 + FITQ_K1
_STD_FV_CPU = torch.tensor(STD_FV, dtype=torch.int64)
_MASKG = (1 << 24) - 1
_BEAM_MAX_KEEP = 2048
DEFAULT_KEEP = 1024   # 2048 takes 1.7 times as long for 0.6-0.7% less error on real experts
CMAX = {"q2": 30, "q3": 45, "q4": 60}
QMODE = {"q2": 2, "q3": 3}

_CACHE_LOCK = threading.Lock()
_UNIT_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_EMPTY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_FV_STEP_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _fitq():
    # fitq.py imports this module for its codes; the tile helpers are looked up when used.
    from . import fitq
    return fitq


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


@dataclass(frozen=True)
class QCode:
    """A Q2 / Q3 split-trellis code (L = 32, 8 coarse bits per 4-value step, `f_bits` uncoded fine bits per value):
    q = sc * c + delta * f, value = (q - centre) * unit * row scale. The search kernels accept f_bits 0..4; tiles are
    defined (and packed) for f_bits 0 and 1, the shipped codes in `fitq.py`."""

    value: str                              # "q2" or "q3"
    f_bits: int                             # 0 (2-bit), 1 (3-bit); the search also takes 2..4
    unit: float                             # fp32 step size
    delta: int = 0                          # fine step in integer code units: q = sc * c + delta * f
    centre: float | None = None             # default: midpoint of the integer range
    sc: int = 1                             # coarse scale factor in integer code units
    code_id: int | None = None              # the `fitq` marker value of a stored code (10vK: 1022 ... 1033)
    name: str | None = None

    default_keep = DEFAULT_KEEP

    def __post_init__(self):
        v = str(self.value).lower()
        if v not in QMODE:
            raise ValueError(f"QCode.value must be 'q2' or 'q3', got {self.value!r}")
        object.__setattr__(self, "value", v)
        if not isinstance(self.f_bits, int) or isinstance(self.f_bits, bool) or not (0 <= self.f_bits <= 4):
            raise ValueError(f"QCode.f_bits must be an int in 0..4, got {self.f_bits!r}")
        if not isinstance(self.sc, int) or isinstance(self.sc, bool) or self.sc < 1:
            raise ValueError(f"QCode.sc must be an int >= 1, got {self.sc!r}")
        if not isinstance(self.delta, int) or isinstance(self.delta, bool) or self.delta < 0:
            raise ValueError(f"QCode.delta must be an int >= 0, got {self.delta!r}")
        if not math.isfinite(float(self.unit)) or float(self.unit) <= 0.0:
            raise ValueError(f"QCode.unit must be finite and > 0, got {self.unit!r}")
        object.__setattr__(self, "unit", _as_f32_scalar(self.unit))
        if self.centre is None:
            centre = (self.sc * CMAX[v] + self.delta * ((1 << self.f_bits) - 1)) / 2.0
        elif not math.isfinite(float(self.centre)):
            raise ValueError(f"QCode.centre must be finite, got {self.centre!r}")
        else:
            centre = self.centre
        object.__setattr__(self, "centre", _as_f32_scalar(centre))
        if self.name is None:
            object.__setattr__(self, "name", f"fitq_{v}k{2 + self.f_bits}")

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
    def rate(self) -> int:
        return self.bits

    @property
    def words(self) -> int:
        return 8 * self.bits

    @property
    def tile_width(self) -> int:
        return 16 * self.bits

    @property
    def unit_bits(self) -> int:
        return _f32_bits(self.unit)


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


def states_to_qbytes(states: torch.Tensor, code: QCode) -> torch.Tensor:
    """Integer codes [..., n, 4] (int64) from unpacked states int64 [..., n]."""
    st = states.to(torch.int64)
    c = coarse_words_all(st & M32, code.value)
    if code.f_bits == 0:
        return torch.stack([code.sc * ((c >> (8 * v)) & 0xFF) for v in range(4)], dim=-1)
    return torch.stack(
        [code.sc * ((c >> (8 * v)) & 0xFF) + code.delta * ((st >> (32 + 4 * v)) & 0xF) for v in range(4)],
        dim=-1,
    )


def qbytes_to_values(q: torch.Tensor, code: QCode) -> torch.Tensor:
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


def _err_tables_ref(X: torch.Tensor, code: QCode) -> tuple[torch.Tensor, torch.Tensor]:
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


@torch.no_grad()
def beam_pass_ref(
    X: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor | None,
    code: QCode,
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
        cst = m_s[:, :, None] + _step_err_ref(coarse_word(x, t, code.value), tab[:, t])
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
        tot = bM[:, :, None] + _step_err_ref(coarse_word(s, t0, code.value), tab[:, t0])
        for i in range(3):
            s = ((s << 8) | fix[i][:, None, None]) & M32
            tot = tot + _step_err_ref(coarse_word(s, t0 + 1 + i, code.value), tab[:, t0 + 1 + i])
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
    c = coarse_words_all(xs, code.value)
    fp = torch.zeros(B, n, dtype=torch.int64, device=dev)
    for v in range(4):
        cv = (c >> (8 * v)) & 0xFF
        fp |= fine[:, :, v].gather(2, cv[..., None]).squeeze(-1) << (4 * v)
    return xs | (fp << 32)


@torch.no_grad()
def encode_tiles_ref(X: torch.Tensor, code: QCode, keep: int, *, chunk: int | None = None) -> torch.Tensor:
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


def _can_use_cuda_kernel(X: torch.Tensor, code: QCode, keep: int, reference: bool) -> bool:
    if reference or not X.is_cuda or not (1 <= keep <= _BEAM_MAX_KEEP):
        return False
    if X.shape[1] < 8 or X.shape[1] > 64 or (X.shape[1] % 4) != 0:
        return False
    return True


@torch.no_grad()
def encode_tiles(
    X: torch.Tensor,
    code: QCode,
    keep: int = DEFAULT_KEEP,
    *,
    reference: bool = False,
    chunk: int | None = None,
) -> torch.Tensor:
    """Tail-biting encode of targets X [B, n, 4] (fp32, in units of row scale) -> states [B, n] int64.

    CUDA tensors with keep <= 2048 use the fused class-list beam kernel (`fitq_split_beam.cu`);
    rare unsettled tiles (e.g. |x| > 1e15 or extreme tie overflow), CPU tensors
    or `reference=True` run the exact Torch reference beam.
    """
    if not isinstance(code, QCode):
        raise TypeError(f"FITQ split encoder expects QCode, got {type(code).__name__}")
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[2] != 4 or X.shape[1] < 8 or (X.shape[1] % 4) != 0:
        raise ValueError("FITQ split encoder expects fp32 targets [B, n, 4] with n >= 8 and n % 4 == 0")
    if keep < 1:
        raise ValueError(f"FITQ split encoder expects keep >= 1, got {keep}")
    B, n = X.shape[0], X.shape[1]
    if B == 0:
        return torch.empty(0, n, dtype=torch.int64, device=X.device)
    if not _can_use_cuda_kernel(X, code, keep, reference):
        return encode_tiles_ref(X, code, keep, chunk=chunk)

    fv_cpu = _STD_FV_CPU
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
    code: QCode,
    keep: int = DEFAULT_KEEP,
    *,
    segments: list[int] | tuple[int, ...] | None = None,
    reference: bool = False,
) -> torch.Tensor:
    """Encode concatenated tiles of several projections in one persistent-CTA kernel launch."""
    if not isinstance(code, QCode):
        raise TypeError(f"FITQ split encoder expects QCode, got {type(code).__name__}")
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
def pack_states_to_words(states: torch.Tensor, code: QCode) -> torch.Tensor:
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


def unpack_words_to_qbytes(words: torch.Tensor, code: QCode) -> torch.Tensor:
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
    c = coarse_words_all(x, code.value)
    r = code.sc * c
    if fine is not None:
        f_steps = torch.stack([(fine >> i) & 0x01010101 for i in range(8)], dim=-1).reshape(*lead, 64)
        r = r + code.delta * f_steps
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)


def words_to_trellis(words: torch.Tensor) -> torch.Tensor:
    """u32 words (int64) [..., 8K] -> int16 [..., 16K]."""
    return _fitq()._words_to_trellis(words)


def trellis_to_words(trellis: torch.Tensor) -> torch.Tensor:
    """int16 [..., 16K] -> little-endian u32 words (int64) [..., 8K]."""
    return _fitq()._trellis_to_words(trellis)


def pack_states_to_trellis(states: torch.Tensor, code: QCode) -> torch.Tensor:
    """Pack unpacked states [..., 64] int64 -> trellis int16 [..., 16K]."""
    return words_to_trellis(pack_states_to_words(states, code))


def decode_trellis(trellis: torch.Tensor, code: QCode) -> torch.Tensor:
    """Decode packed trellis int16 [..., 16K] -> uint8 [..., 256] in tensor-core order."""
    words = trellis_to_words(trellis)
    return unpack_words_to_qbytes(words, code).reshape(*trellis.shape[:-1], 256).to(torch.uint8)


# --------------------------------------------------------------------------------------------- LDLQ helpers
@torch.no_grad()
def ldlq_q(
    weight: torch.Tensor,
    L: torch.Tensor | None,
    code: QCode,
    keep: int = DEFAULT_KEEP,
    *,
    reference: bool = False,
    use_beam: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block LDLQ (16 input rows/block, last block first) with the Q2 / Q3 split encoder.

    Returns (weight_q [k, n] fp32, states [k//16, n//16, 64] int64, srow [n] fp32).
    Bit-packing stays cleanly separate from LDLQ; pack `states` with `pack_states_to_trellis`.
    """
    device = weight.device
    k, n = weight.shape
    if k % 16 or n % 16:
        raise ValueError(f"ldlq_q expects 16-aligned dimensions, got {(k, n)}")
    tn = n // 16
    srow = _fitq()._row_scale(weight.square().mean(dim=0).sqrt())
    buf_k = 128 if k % 128 == 0 else 16
    prod_cache = torch.zeros((k, n), dtype=torch.float32, device=device)
    weight_q = torch.empty((k, n), dtype=torch.float32, device=device)
    states = torch.empty((k // 16, tn, 64), dtype=torch.int64, device=device)

    cuda_fast = (
        use_beam
        and not reference
        and device.type == "cuda"
        and 1 <= keep <= _BEAM_MAX_KEEP
    )
    if cuda_fast:
        ext = _ext()
        fv_cpu = _STD_FV_CPU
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
            return ldlq_q(weight, L, code, keep, reference=reference, use_beam=False)
        if st_err & 1:
            raise RuntimeError("FITQ split encoder: non-finite targets in ldlq_q")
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
            X = _fitq()._tile(rows).reshape(tn, 64, 4).contiguous()
            st = encode_tiles_ref(X, code, keep) if (reference or not use_beam) else encode_tiles(X, code, keep)
            q = qbytes_to_values(states_to_qbytes(st, code), code).reshape(1, tn, 256)
            b_q[bi:bj] = _fitq()._untile(q) * srow
            states[(i + bi) // 16] = st
        if b_L is not None and i > 0:
            prod_cache[:i].addmm_(b_L[:, :i].T, b_w - b_q, alpha=1.0, beta=1.0)
    if not bool(torch.isfinite(weight_q).all()):
        raise RuntimeError("FITQ split ldlq produced non-finite weights")
    return weight_q, states, srow


@torch.no_grad()
def ldlq_q_batch(
    weights: list[torch.Tensor],
    Ls: list[torch.Tensor | None],
    code: QCode,
    keep: int = DEFAULT_KEEP,
    *,
    direct_trellis: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    """Lockstep batched LDLQ over several matrices of identical [k, n] geometry on CUDA.

    Bit-identical to calling `ldlq_q` on each matrix individually.
    Returns `[(weight_q, states, srow), ...]` (or `[(weight_q, trellis, srow), ...]` when
    `direct_trellis=True`), or `None` if any tile triggers the retry flag (caller reruns each
    matrix individually via `ldlq_q`).
    """
    count = len(weights)
    if count == 0 or len(Ls) != count:
        raise ValueError("ldlq_q_batch needs matching non-empty weights and Ls")
    k, n = weights[0].shape
    device = weights[0].device
    if (
        any(tuple(w.shape) != (k, n) or w.device != device for w in weights)
        or device.type != "cuda"
        or not (1 <= keep <= _BEAM_MAX_KEEP)
        or k % 128
        or n % 16
    ):
        raise ValueError("ldlq_q_batch needs CUDA 128-row-aligned matrices of one geometry and keep <= 2048")

    tn, buf_k = n // 16, 128
    ext = _ext()
    fv_cpu = _STD_FV_CPU
    # Keep exact [count, k, n] layout for prod/diffs so baddbmm/addmm_ match solo strides bit-for-bit.
    srows = [_fitq()._row_scale(w.square().mean(dim=0).sqrt()) for w in weights]
    srow_cat = torch.cat(srows)
    has_L = any(L is not None for L in Ls)
    prod = torch.zeros((count, k, n), dtype=torch.float32, device=device)
    quant = torch.empty((count, k, n), dtype=torch.float32, device=device)
    diffs = torch.zeros((count, buf_k, n), dtype=torch.float32, device=device) if has_L else None
    pack_direct = direct_trellis and code.f_bits == 0 and keep <= 1024
    if pack_direct:
        trellises_u32 = torch.empty((count, k // 16, tn, 16), dtype=torch.int32, device=device)
        states_all = None
    else:
        trellises_u32 = None
        states_all = torch.empty((count, k // 16, tn, 64), dtype=torch.int64, device=device)
    status_acc = torch.zeros(1, dtype=torch.int32, device=device)
    empty_f32 = _empty_cached(device, torch.float32)

    if count > 1:
        w_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        comp_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        q_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
        diff_cat = torch.empty((16, count * n), dtype=torch.float32, device=device) if has_L else empty_f32
        tr_cat = torch.empty((count * tn, 16), dtype=torch.int32, device=device) if pack_direct else None
        st_cat = None if pack_direct else torch.empty((count * tn, 64), dtype=torch.int64, device=device)

    for j in range(k, 0, -buf_k):
        i = j - buf_k
        span = torch.stack([w[i:j] for w in weights]) if count > 1 else None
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
            if count == 1:
                w_cur = weights[0][i + bi:i + bj]
                comp_cur = comp[0]
                q_cur = quant[0, i + bi:i + bj]
                diff_cur = diffs[0, bi:bj] if has_L else empty_f32
                if pack_direct:
                    ext.fitq_split_encode_ldlq_block_packed(
                        w_cur, comp_cur, srow_cat, q_cur, diff_cur, trellises_u32[0, blk_idx], status_acc,
                        code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit, 1,
                    )
                else:
                    ext.fitq_split_encode_ldlq_block(
                        w_cur, comp_cur, srow_cat, q_cur, diff_cur, states_all[0, blk_idx], status_acc,
                        code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit,
                    )
            else:
                w_cat.view(16, count, n).copy_(span[:, bi:bj].transpose(0, 1))
                comp_cat.view(16, count, n).copy_(comp.transpose(0, 1))
                if pack_direct:
                    ext.fitq_split_encode_ldlq_block_packed(
                        w_cat, comp_cat, srow_cat, q_cat, diff_cat, tr_cat, status_acc,
                        code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit, 1,
                    )
                    trellises_u32[:, blk_idx].copy_(tr_cat.view(count, tn, 16))
                else:
                    ext.fitq_split_encode_ldlq_block(
                        w_cat, comp_cat, srow_cat, q_cat, diff_cat, st_cat, status_acc,
                        code.qmode, code.f_bits, code.sc, code.delta, int(keep), fv_cpu, code.centre, code.unit,
                    )
                    states_all[:, blk_idx].copy_(st_cat.view(count, tn, 64))
                quant[:, i + bi:i + bj].copy_(q_cat.view(16, count, n).transpose(0, 1))
                if has_L:
                    diffs[:, bi:bj].copy_(diff_cat.view(16, count, n).transpose(0, 1))
        if has_L and i > 0:
            for m in range(count):
                if Ls[m] is not None:
                    prod[m][:i].addmm_(Ls[m][i:j][:, :i].T, diffs[m], alpha=1.0, beta=1.0)
    st_err = int(status_acc.item())
    if st_err & 2:
        return None
    if st_err & 1:
        raise RuntimeError("FITQ split encoder: non-finite targets in ldlq_q_batch")
    if st_err & 4:
        raise RuntimeError("FITQ split ldlq produced non-finite weights")
    if pack_direct:
        return [(quant[m].clone() if count > 1 else quant[m],
                 (trellises_u32[m].clone() if count > 1 else trellises_u32[m]).view(torch.int16), srows[m])
                for m in range(count)]
    if direct_trellis:
        return [(quant[m].clone() if count > 1 else quant[m],
                 pack_states_to_trellis(states_all[m], code), srows[m])
                for m in range(count)]
    return [(quant[m].clone() if count > 1 else quant[m],
             states_all[m].clone() if count > 1 else states_all[m], srows[m])
            for m in range(count)]
