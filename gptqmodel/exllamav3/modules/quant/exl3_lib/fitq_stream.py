# SPDX-License-Identifier: Apache-2.0
#
# The code math here (coarse value functions, fine words, value arithmetic, the two-pass tail-biting beam rule) is from
# the FITQ project by Morrowmake (Apache-2.0, Copyright 2026 Morrowmake).
"""FITQ split-trellis codes stored in stream order: `fitq_fq0p5` (0.5 bits), `fitq_fq0p75` (0.75), `fitq_fq1` (1),
`fitq_fq1p25` (1.25), `fitq_fq1p5` (1.5), `fitq_fq1p75` (1.75), `fitq_fq2` (2), `fitq_q3k2p5` (2.5), `fitq_fq3` (3),
`fitq_q2k3p5` (3.5), `fitq_q3k4p5` (4.5), `fitq_q3k5` (5) and `fitq_q3k5p5` (5.5). Reference decode, pack, search and block
LDLQ; the codes are fixed instances in `fitq.py`, the layout is docs/exl3-fitq-layout.md section 3.6.

  - A step is V values (4; 8 for fq1 .. fq1p5, 16 for fq0p5 and fq0p75), so a tile has 256 / V steps. The coarse stream
    gives each step `kS` new bits; its state is the last `L` stream bits. Each value adds `f_bits` uncoded fine bits (V 4
    only): q = sc * c + delta * f.
  - Search produces unpacked tail-biting states int64 [..., 256 / V]: bits 0..31 hold the coarse state x_t (L bits), bits
    32 + 4v .. 35 + 4v the fine value of lane v.
  - A tile is the coarse words, then the fine words, as the stream has them.
"""

from __future__ import annotations

import torch

from . import fitq_q
from .fitq_q import (CMAX, LANE_CMAX, M32, _bits_of, _err_tables_ref, _float_of, _step_err_lanes, _step_err_ref, coarse_word,
                     coarse_words_all, lane_values_all, lane_words_at)

_BEAM_MAX_KEEP = 2048
_CAP = 4096                                       # transitions a step of the capped rule looks at
DEFAULT_KEEP = 1024
CMAX_QMODE = {"q2": 2, "q3": 3}                   # the kernels' number of a value function
_FINE_WORDS = {0: 0, 1: 8, 2: 16, 3: 24, 4: 32}   # u32 words of 64 steps, by fine bits per value
# FITQ 2.0 value-function mode ids (FORMAT_2_DEV.md section 2.1, the 2.0 encoders' CoarseMode) by (coarse, V).
FITQ2_MODE = {("q2", 4): 1, ("q3", 4): 2, ("q4", 4): 3, ("q2", 8): 1, ("u4", 8): 16, ("tern", 16): 17, ("lin", 16): 19}


def _f32_from_bits(bits: int) -> float:
    return float(torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32).item())


class StreamCode:
    """One split-trellis code of a given coarse window `L` and `kS` coarse bits per V-value step."""

    def __init__(self, name: str, rate: float, coarse: str, L: int, kS: int, f_bits: int, sc: int, delta: int,
                 centre: float, unit_bits: int, code_id: int, default_keep: int = DEFAULT_KEEP, V: int = 4):
        if (coarse, V) not in FITQ2_MODE or (f_bits and V != 4):
            raise ValueError(f"{name}: no value function {coarse!r} with {V} values per step and {f_bits} fine bits")
        if kS + V * f_bits != V * rate:
            raise ValueError(f"{name}: {kS} coarse and {f_bits} fine bits per {V} values are not {rate} bits per value")
        cmax = LANE_CMAX[coarse] if coarse in LANE_CMAX else CMAX[coarse]
        if centre != (sc * cmax + delta * ((1 << f_bits) - 1)) / 2:
            raise ValueError(f"{name}: the centre is the middle of the integer range")
        self.name, self.rate, self.coarse, self.L, self.kS, self.V = name, rate, coarse, L, kS, V
        self.f_bits, self.sc, self.delta, self.centre = f_bits, sc, delta, centre
        self.bits = int(rate) if float(rate).is_integer() else rate       # the width key
        self.cmax = cmax
        self.mode = FITQ2_MODE[(coarse, V)]
        self.unit_bits, self.unit = unit_bits, _f32_from_bits(unit_bits)
        self.code_id, self.default_keep = code_id, default_keep
        self.LG = L - kS                                                  # state bits that survive into the next step
        self.maskL, self.maskG = (1 << L) - 1, (1 << self.LG) - 1
        self.steps = 256 // V
        if (self.steps * kS) % 32:
            raise ValueError(f"{name}: {self.steps} steps of {kS} bits are not whole words")
        self.coarse_words = self.steps * kS // 32
        # The FITQ 2.0 codes below 2 bits (fq0p5 .. fq1p75) take the 2.0 encoders' capped rule like the fitq_v4.cu codes.
        self.capped = _kernel(self) in ("v4", "fitq2")                    # its search rule: `beam_pass_capped_ref`
        self.words = self.coarse_words + _FINE_WORDS[f_bits]
        self.tile_width = 2 * self.words


# --------------------------------------------------------------------------------------------- tiles
def states_to_words(states: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """Tail-biting states [..., 256 / V] -> tile words [..., W] (int64 holding u32). Step t's kS new bits, the low bits of
    its state, are coarse stream bits t kS .. (t + 1) kS - 1, most significant first."""
    st = states.to(torch.int64)
    if st.shape[-1] != code.steps:
        raise ValueError(f"{code.name} tiles have {code.steps} steps, not {st.shape[-1]}")
    shifts = torch.arange(code.kS - 1, -1, -1, dtype=torch.int64, device=st.device)
    bits = ((st[..., None] >> shifts) & 1).reshape(*st.shape[:-1], code.coarse_words, 32)
    weight = torch.tensor([1 << (31 - i) for i in range(32)], dtype=torch.int64, device=st.device)
    coarse = (bits * weight).sum(-1)
    if code.f_bits == 0:
        return coarse
    f = sum(((st >> (32 + 4 * v)) & 0xF) << (8 * v) for v in range(4))    # one byte per value
    return torch.cat([coarse, _pack_fine(f, code.f_bits)], dim=-1)


def _pack_fine(f: torch.Tensor, f_bits: int) -> torch.Tensor:
    """Fine values of 64 steps, one byte per value, as planar words (byte v of a word belongs to value v of its steps)."""
    lead = f.shape[:-1]
    if f_bits == 3:                    # 8 steps in 3 words: steps 0..5 in bits 0..5, steps 6 and 7 in bits 6 and 7
        s = f.reshape(*lead, 8, 8)
        u = [s[..., 2 * i] | (s[..., 2 * i + 1] << 3) for i in range(3)]
        u[0] = u[0] | ((s[..., 6] & 0x03030303) << 6)
        u[1] = u[1] | ((s[..., 6] & 0x04040404) << 4) | ((s[..., 7] & 0x01010101) << 7)
        u[2] = u[2] | ((s[..., 7] & 0x06060606) << 5)
        return torch.stack(u, dim=-1).reshape(*lead, 24)
    per = 8 // f_bits
    s = f.reshape(*lead, 64 // per, per)
    return sum(s[..., i] << (f_bits * i) for i in range(per))


def _unpack_fine(words: torch.Tensor, f_bits: int) -> torch.Tensor:
    """The inverse of `_pack_fine`: [..., 64] fine words with one byte per value."""
    lead = words.shape[:-1]
    if f_bits == 3:
        u0, u1, u2 = words.reshape(*lead, 8, 3).unbind(-1)
        steps = [w >> shift & 0x07070707 for w in (u0, u1, u2) for shift in (0, 3)]
        steps.append(((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404))
        steps.append(((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606))
        return torch.stack(steps, dim=-1).reshape(*lead, 64)
    mask = ((1 << f_bits) - 1) * 0x01010101
    return torch.stack([(words >> (f_bits * i)) & mask for i in range(8 // f_bits)], dim=-1).reshape(*lead, 64)


def coarse_states(words: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """The coarse states [..., 256 / V] of tile words [..., W]: the L stream bits that end before bit (t + 1) kS of the
    ring."""
    c = words[..., :code.coarse_words].to(torch.int64) & M32
    end = (torch.arange(code.steps, device=c.device) + 1) * code.kS       # one past the window's last bit
    word = (end - 1) >> 5
    pair = (torch.roll(c, 1, dims=-1) << 32) | c                          # the word and the one before it
    return (pair[..., word] >> (32 * (word + 1) - end)) & code.maskL


def decode_words(words: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """Reference decode of tile words [..., W] (int64 holding u32) -> q u8 [..., 256]."""
    if words.shape[-1] != code.words:
        raise ValueError(f"{code.name} tiles have {code.words} words, not {words.shape[-1]}")
    if code.V != 4:
        q = code.sc * lane_values_all(coarse_states(words, code), code.coarse, code.V)
        return q.reshape(*words.shape[:-1], 256).to(torch.uint8)
    r = code.sc * coarse_words_all(coarse_states(words, code), code.coarse)
    if code.f_bits:
        r = r + code.delta * _unpack_fine(words[..., code.coarse_words:].to(torch.int64) & M32, code.f_bits)
    q = torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)
    return q.reshape(*words.shape[:-1], 256).to(torch.uint8)


def states_to_qbytes(states: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """Integer codes [..., n, V] (int64) of unpacked states [..., n]."""
    st = states.to(torch.int64)
    if code.V != 4:
        return code.sc * lane_values_all(st & M32, code.coarse, code.V)
    c = coarse_words_all(st & M32, code.coarse)
    return torch.stack([code.sc * ((c >> (8 * v)) & 0xFF) + code.delta * ((st >> (32 + 4 * v)) & 0xF)
                        for v in range(4)], dim=-1)


def qbytes_to_values(q: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """Value arithmetic without the row scale: fl32(fl32(fl32(q) - centre) * unit)."""
    return (q.to(torch.float32) - code.centre) * torch.tensor(code.unit, dtype=torch.float32, device=q.device)


def check_tailbiting(states: torch.Tensor, code: StreamCode) -> bool:
    """Whether every state shifts out of its predecessor around the ring."""
    x = states.to(torch.int64) & M32
    return bool(((x >> code.kS) == (torch.roll(x, 1, dims=-1) & code.maskG)).all()) and bool((x <= code.maskL).all())


# --------------------------------------------------------------------------------------------- reference search
@torch.no_grad()
def beam_pass_ref(X: torch.Tensor, start: torch.Tensor, end: torch.Tensor | None, code: StreamCode,
                  keep: int) -> torch.Tensor:
    """One exact beam pass (CPU or CUDA) over targets X [B, n, 4] from the group `start`: every step keeps the `keep`
    successor groups with the smallest (cost, group), a group's cost being the minimum over the kept groups that reach it
    (lowest beam index on ties). With an end group the last LG / kS + 1 steps are closed exhaustively: one free symbol,
    then the end group's. Returns states [B, n]."""
    if code.capped:
        return beam_pass_capped_ref(X, start, end, code, keep)
    B, n, _ = X.shape
    dev, K, kS, LG = X.device, int(keep), code.kS, code.LG
    close = LG // kS + 1
    if n < close:
        raise ValueError(f"a beam pass of {code.name} needs at least {close} steps")
    if not bool(torch.isfinite(X).all()):
        raise RuntimeError("FITQ stream encoder: non-finite targets")
    R, bucket = 1 << kS, (1 << (LG - kS)) - 1
    tab, fine = _err_tables_ref(X, code)
    inf = float("inf")
    bG = torch.zeros(B, K, dtype=torch.int64, device=dev)
    bM = torch.full((B, K), inf, dtype=torch.float32, device=dev)
    bG[:, 0] = start.to(device=dev, dtype=torch.int64) & code.maskG
    bM[:, 0] = 0.0
    syms = torch.arange(R, dtype=torch.int64, device=dev)
    ar = torch.arange(B, device=dev)
    n_loop = n if end is None else n - close
    h_sym, h_par = [], []
    for t in range(n_loop):
        bk, order = torch.sort(bG & bucket, dim=1, stable=True)
        g_s, m_s = bG.gather(1, order), bM.gather(1, order)
        new = torch.ones_like(bk, dtype=torch.bool)
        new[:, 1:] = bk[:, 1:] != bk[:, :-1]
        slot = (new.cumsum(1) - 1)[:, :, None].expand(B, K, R)
        x = ((g_s[:, :, None] << kS) | syms) & code.maskL
        cst = m_s[:, :, None] + _step_err_ref(coarse_word(x, t, code.coarse), tab[:, t])
        best = torch.full((B, K, R), inf, dtype=torch.float32, device=dev).scatter_reduce(1, slot, cst, "amin")
        who = torch.where(cst == best.gather(1, slot), order[:, :, None].expand(B, K, R), K)
        par = torch.full((B, K, R), K, dtype=torch.int64, device=dev).scatter_reduce(1, slot, who, "amin")
        sbk = torch.zeros(B, K, dtype=torch.int64, device=dev).scatter(1, slot[:, :, 0], bk)
        key = ((_bits_of(best) << LG) | (sbk[:, :, None] << kS) | syms).reshape(B, K * R)
        top, idx = torch.topk(key, K, dim=1, largest=False, sorted=True)
        bM = _float_of(top >> LG)
        bG = top & code.maskG
        h_sym.append((bG & (R - 1)).to(torch.int16))
        h_par.append(par.reshape(B, K * R).gather(1, idx).clamp_(max=K - 1).to(torch.int16))
    sym_out = torch.zeros(B, n, dtype=torch.int64, device=dev)
    if end is not None:
        g_end = end.to(device=dev, dtype=torch.int64) & code.maskG
        fixed = [(g_end >> (kS * i)) & (R - 1) for i in range(close - 2, -1, -1)]
        s = ((bG[:, :, None] << kS) | syms) & code.maskL
        tot = bM[:, :, None] + _step_err_ref(coarse_word(s, n_loop, code.coarse), tab[:, n_loop])
        for t, sym in enumerate(fixed, n_loop + 1):
            s = ((s << kS) | sym[:, None, None]) & code.maskL
            tot = tot + _step_err_ref(coarse_word(s, t, code.coarse), tab[:, t])
            sym_out[:, t] = sym
        pair = (torch.arange(K, dtype=torch.int64, device=dev)[:, None] << kS) | syms
        win = ((_bits_of(tot) << 32) | pair).reshape(B, -1).amin(dim=1)
        if bool(((win >> 32) >= 0x7F800000).any()):
            raise RuntimeError("FITQ stream encoder: no finite closing path (non-finite or overflowing targets)")
        j = (win & M32) >> kS
        sym_out[:, n_loop] = win & (R - 1)
    else:
        if not bool(torch.isfinite(bM[:, 0]).all()):
            raise RuntimeError("FITQ stream encoder: no finite path (non-finite or overflowing targets)")
        j = torch.zeros(B, dtype=torch.int64, device=dev)
    for t in range(n_loop - 1, -1, -1):
        sym_out[:, t] = h_sym[t][ar, j].to(torch.int64)
        j = h_par[t][ar, j].to(torch.int64)
    return _with_fine(sym_out, start, fine, code)


def _with_fine(sym: torch.Tensor, start: torch.Tensor, fine: torch.Tensor, code: StreamCode) -> torch.Tensor:
    """The states [B, n] that the symbols visit from the group `start`, with the best fine value of every lane."""
    B, n = sym.shape
    g = start.to(device=sym.device, dtype=torch.int64) & code.maskG
    xs = torch.empty_like(sym)
    for t in range(n):
        xs[:, t] = ((g << code.kS) | sym[:, t]) & code.maskL
        g = xs[:, t] & code.maskG
    if code.f_bits == 0:
        return xs
    c = coarse_words_all(xs, code.coarse)
    f = torch.zeros(B, n, dtype=torch.int64, device=sym.device)
    for v in range(4):
        f |= fine[:, :, v].gather(2, ((c >> (8 * v)) & 0xFF)[..., None]).squeeze(-1) << (4 * v)
    return xs | (f << 32)


@torch.no_grad()
def beam_pass_capped_ref(X: torch.Tensor, start: torch.Tensor, end: torch.Tensor | None, code: StreamCode,
                         keep: int) -> torch.Tensor:
    """One beam pass with the rule of the codes whose window is not whole steps, or whose encoder is fitq_v4.cu: a step takes at
    most the `_CAP` transitions with the smallest (cost, state), keeps the best one per successor group (the smaller state
    on ties) and of those the `keep` with the smallest (cost, group). With an end group a step takes only the symbols that
    still lead into it: their low bits are the end group's as soon as the remaining steps cannot set them."""
    B, n, _ = X.shape
    dev, K, kS, LG = X.device, int(keep), code.kS, code.LG
    if not bool(torch.isfinite(X).all()):
        raise RuntimeError("FITQ stream encoder: non-finite targets")
    tab, fine = _err_tables_ref(X, code)
    none = (0x7F800000 << 32) | M32                                 # sorts after every finite cost
    group = start.to(device=dev, dtype=torch.int64)[:, None] & code.maskG
    cost = torch.zeros(B, 1, dtype=torch.float32, device=dev)
    g_end = None if end is None else end.to(device=dev, dtype=torch.int64) & code.maskG
    h_sym, h_par = [], []
    for t in range(n):
        rest = (n - 1 - t) * kS
        forced = 0 if g_end is None else min(max(LG - rest, 0), kS)
        syms = (torch.arange(1 << (kS - forced), dtype=torch.int64, device=dev) << forced)[None].expand(B, -1)
        if forced:
            syms = syms | ((g_end >> rest) & ((1 << forced) - 1))[:, None]
        x = ((group[:, :, None] << kS) | syms[:, None]) & code.maskL
        if code.V == 4:
            step = _step_err_ref(coarse_word(x, t, code.coarse), tab[:, t])
        else:
            step = _step_err_lanes(lane_words_at(x, t, code.coarse, code.V), tab[:, t])
        total = cost[:, :, None] + step
        count = total.shape[1] * total.shape[2]
        key = ((_bits_of(total) << 32) | x).reshape(B, count)
        key, where = torch.topk(key, min(count, _CAP), dim=1, largest=False, sorted=True)
        u, x = key >> 32, key & M32
        parent = where // syms.shape[1]
        # Per group the first of the sorted transitions: smallest cost, then smallest state.
        order = torch.sort(x & code.maskG, dim=1, stable=True)
        first = torch.ones_like(order.values, dtype=torch.bool)
        first[:, 1:] = order.values[:, 1:] != order.values[:, :-1]
        u, x, parent = (v.gather(1, order.indices) for v in (u, x, parent))
        rank = torch.where(first & (u < 0x7F800000), (u << 32) | (x & code.maskG), none)
        rank, best = torch.topk(rank, min(rank.shape[1], K), dim=1, largest=False, sorted=True)
        cost, group = _float_of(rank >> 32), rank & code.maskG
        h_sym.append(x.gather(1, best) & ((1 << kS) - 1))
        h_par.append(parent.gather(1, best))
    if not bool(torch.isfinite(cost[:, 0]).all()):
        raise RuntimeError("FITQ stream encoder: no finite path (non-finite or overflowing targets)")
    j = torch.zeros(B, 1, dtype=torch.int64, device=dev)
    sym = torch.empty(B, n, dtype=torch.int64, device=dev)
    for t in range(n - 1, -1, -1):
        sym[:, t:t + 1] = h_sym[t].gather(1, j)
        j = h_par[t].gather(1, j)
    return _with_fine(sym, start, fine, code)


def _check_targets(X: torch.Tensor, keep: int, code: StreamCode):
    if X.dtype != torch.float32 or X.ndim != 3 or X.shape[1:] != (code.steps, code.V):
        raise ValueError(f"FITQ stream encoder expects fp32 targets [B, {code.steps}, {code.V}] for {code.name}")
    if keep < 1:
        raise ValueError(f"FITQ stream encoder expects keep >= 1, got {keep}")


@torch.no_grad()
def encode_tiles_ref(X: torch.Tensor, code: StreamCode, keep: int = DEFAULT_KEEP, *,
                     chunk: int | None = None) -> torch.Tensor:
    """Tail-biting reference encode of targets X [B, n, V] (fp32, in units of the row scale; n = 256 / V) -> states [B, n].
    Pass 1 runs over the tile rolled by n / 2 steps from group 0 with a free end; pass 2 starts and ends in the group that
    pass 1 has when it enters rolled step n / 2."""
    _check_targets(X, keep, code)
    n, half = code.steps, code.steps // 2
    if X.shape[0] == 0:
        return torch.empty(0, n, dtype=torch.int64, device=X.device)
    if chunk is None:
        # About 2^24 candidate value words per step: a step holds keep * 2^kS candidates of V / 4 words each.
        chunk = max(1, (1 << 24 >> code.kS) // (keep * max(1, code.V // 4)))
    out = []
    for x in X.split(chunk):
        zero = torch.zeros(len(x), dtype=torch.int64, device=x.device)
        first = beam_pass_ref(torch.roll(x, half, dims=1).contiguous(), zero, None, code, keep)
        overlap = (first[:, half] & M32) >> code.kS
        out.append(beam_pass_ref(x.contiguous(), overlap, overlap, code, keep))
    return torch.cat(out)


# --------------------------------------------------------------------------------------------- CUDA encoder
def _kernel(code: StreamCode) -> str | None:
    """The fused CUDA encoder of a code: `q2_l24` (fitq_q2_l24.cu, with its own exact retry), `split` (fitq_split_beam.cu, which
    hands unsettled tiles back), `v4` (fitq_v4.cu, tiles only, with its own exact kernel), `fitq2` (the codes below 2 bits:
    fitq2_v16.cu, fitq2_v8.cu and fitq2_v4.cu, each with its own exact kernel) or None."""
    if code.V != 4 or (code.coarse, code.L, code.kS) == ("q2", 32, 7):
        return "fitq2"
    return {("q2", 24, 6): "q2_l24", ("q2", 32, 8): "split", ("q3", 32, 8): "split", ("q3", 32, 10): "v4",
            ("q3", 24, 6): "v4"}.get(
        (code.coarse, code.L, code.kS))


def _split_args(code: StreamCode, keep: int) -> tuple:
    return (CMAX_QMODE[code.coarse], code.f_bits, code.sc, code.delta, int(keep), fitq_q._STD_FV_CPU, code.centre, code.unit)


def _raise_for(status: int, where: str):
    if status & 1:
        raise RuntimeError(f"FITQ stream encoder: non-finite targets in {where}")
    if status & 2:
        raise RuntimeError(f"FITQ stream encoder: no finite path in {where} (overflowing targets)")
    if status & 4:
        raise RuntimeError(f"FITQ stream encoder: {where} produced non-finite weights")


def _launch(kernel: str, X: torch.Tensor, code: StreamCode, keep: int, exact: bool):
    ext = fitq_q._ext()
    if kernel == "fitq2":
        return ext.fitq2_lowbit_encode_tiles(X, code.mode, code.V, code.L, code.kS, code.cmax, int(keep), code.centre,
                                             code.unit, exact)
    if kernel == "v4":
        # Like the reference, this kernel drops every group whose cost is not finite: a tile whose every path overflows has
        # no path, and its status says so.
        return ext.fitq_v4_encode_tiles(X, code.L, code.kS, code.f_bits, code.sc, code.delta, int(keep), code.centre,
                                        code.unit, exact)
    return ext.fitq_q2_l24_encode_tiles(X, code.f_bits, code.sc, code.delta, int(keep), code.centre, code.unit, exact)


@torch.no_grad()
def encode_tiles(X: torch.Tensor, code: StreamCode, keep: int = DEFAULT_KEEP, *, reference: bool = False,
                 exact: bool = False) -> torch.Tensor:
    """Tail-biting encode of targets X [B, n, V] -> states [B, n] (n = 256 / V): the fused CUDA kernel for CUDA tensors and
    beams up to 2048, bit-identical to the reference search, which runs everything else. `exact` runs the unpruned search on
    every tile (the kernel's own retry path where it has one)."""
    _check_targets(X, keep, code)
    kernel = _kernel(code)
    if reference or not X.is_cuda or keep > _BEAM_MAX_KEEP or kernel is None or X.shape[0] == 0:
        return encode_tiles_ref(X, code, keep)
    if kernel == "split":
        if exact:
            return encode_tiles_ref(X, code, keep)
        X = X.contiguous()
        states, retry = fitq_q._ext().fitq_split_encode_tiles(X, *_split_args(code, keep))
        if retry.numel():
            states[retry] = encode_tiles_ref(X[retry].contiguous(), code, keep)
        return states
    states, status = _launch(kernel, X.contiguous(), code, keep, exact)
    bad = status != 0
    if bool(bad.any()):
        first = int(bad.nonzero()[0, 0])
        _raise_for(1 if int(status[first]) == -999999 else 2, f"sequence {first}")
    return states


# --------------------------------------------------------------------------------------------- block LDLQ
@torch.no_grad()
def ldlq_many(weights: list, Ls: list, code: StreamCode, keep: int = DEFAULT_KEEP, pb=None, *,
              reference: bool = False) -> list:
    """Block LDLQ (16 input rows per block, last block first) of one or more matrices of one [k, n] geometry and device, in
    lockstep: every matrix takes exactly the steps it would take alone, and each 16-row block is one encoder launch for the
    tiles of all of them. L may be None (no feedback). Returns [(weight_q, trellis int16 [k/16, n/16, 16K], srow)]."""
    from . import fitq

    count = len(weights)
    if count == 0 or len(Ls) != count:
        raise ValueError("block LDLQ needs matrices, each with its L (or None)")
    k, n = weights[0].shape
    device = weights[0].device
    if any(tuple(w.shape) != (k, n) or w.device != device for w in weights) or k % 16 or n % 16:
        raise ValueError("block LDLQ needs 16-aligned matrices of one geometry and device")
    tn, buf_k = n // 16, 128 if k % 128 == 0 else 16
    kernel = _kernel(code)
    fused = device.type == "cuda" and not reference and 1 <= keep <= _BEAM_MAX_KEEP and kernel is not None
    ext = fitq_q._ext() if fused else None
    from ....ext import _ExllamaV3TorchOpsFacade
    direct_pack = fused and isinstance(ext, _ExllamaV3TorchOpsFacade) and (
        kernel == "fitq2"
        or kernel == "v4"
        or kernel == "q2_l24"
        or (
            kernel == "split"
            and keep <= 1024
            and (
                (code.coarse == "q3" and code.f_bits in (0, 3))
                or (code.coarse == "q2" and code.f_bits == 1)
            )
        )
    )
    fitq2_direct = direct_pack and kernel == "fitq2"
    # Keep exact [count, k, n] layout for prod/diffs so baddbmm/addmm_ match solo strides bit-for-bit.
    srows = [fitq.rms_row_scale(w) for w in weights]
    scales = torch.cat(srows)
    feedback = any(L is not None for L in Ls)
    prod = torch.zeros((count, k, n), dtype=torch.float32, device=device)
    quant = torch.empty((count, k, n), dtype=torch.float32, device=device)
    diffs = torch.zeros((count, buf_k, n), dtype=torch.float32, device=device)
    status = torch.zeros(1, dtype=torch.int32, device=device)
    if direct_pack:
        trellises_u32 = torch.empty((count, k // 16, tn, code.words), dtype=torch.int32, device=device)
        states = None
    else:
        trellises_u32 = None
        states = torch.empty((count, k // 16, tn, code.steps), dtype=torch.int64, device=device)
    if count > 1 and not fitq2_direct:
        w_buf = torch.empty((16, count * n), dtype=torch.float32, device=device)
        c_buf = torch.empty((16, count * n), dtype=torch.float32, device=device)
        q_buf = torch.empty((16, count * n), dtype=torch.float32, device=device)
        diff_buf = torch.empty((16, count * n), dtype=torch.float32, device=device)
        tr_buf = torch.empty((count * tn, code.words), dtype=torch.int32, device=device) if direct_pack else None
        st_buf = None if direct_pack else torch.empty((count * tn, code.steps), dtype=torch.int64, device=device)
    done = 0
    for j in range(k, 0, -buf_k):
        i = j - buf_k
        span = torch.stack([w[i:j] for w in weights]) if count > 1 else None
        if feedback and buf_k > 16:
            diagonal = torch.stack([L[i:j, i:j] if L is not None else
                                    torch.zeros((buf_k, buf_k), device=device, dtype=torch.float32) for L in Ls])
        for bj in range(buf_k, 0, -16):
            bi = bj - 16
            blk_idx = (i + bi) // 16
            comp = prod[:, i + bi:i + bj]
            if feedback and bj < buf_k:
                torch.baddbmm(comp, diagonal[:, bj:, bi:bj].transpose(1, 2), diffs[:, bj:], out=comp)
            if fitq2_direct:
                w_blk = weights[0][i + bi:i + bj] if count == 1 else span[:, bi:bj]
                c_blk = comp[0] if count == 1 else comp
                q_blk = quant[0, i + bi:i + bj] if count == 1 else quant[:, i + bi:i + bj]
                d_blk = diffs[0, bi:bj] if count == 1 else diffs[:, bi:bj]
                tr_blk = trellises_u32[0, blk_idx] if count == 1 else trellises_u32[:, blk_idx]
                ext.fitq2_lowbit_encode_ldlq_block(
                    w_blk, c_blk, scales, q_blk, d_blk, tr_blk, status,
                    code.mode, code.V, code.L, code.kS, code.cmax, int(keep), code.centre, code.unit)
            else:
                if count == 1:
                    w_cat = weights[0][i + bi:i + bj]
                    c_cat = comp[0]
                    q_cat = quant[0, i + bi:i + bj]
                    diff_cat = diffs[0, bi:bj]
                    tr_cat = trellises_u32[0, blk_idx] if direct_pack else None
                    st_cat = None if direct_pack else states[0, blk_idx]
                else:
                    w_buf.view(16, count, n).copy_(span[:, bi:bj].transpose(0, 1))
                    c_buf.view(16, count, n).copy_(comp.transpose(0, 1))
                    w_cat, c_cat, q_cat, diff_cat = w_buf, c_buf, q_buf, diff_buf
                    tr_cat, st_cat = tr_buf, st_buf
                if direct_pack and kernel == "v4":
                    ext.fitq_v4_encode_ldlq_block(
                        w_cat, c_cat, scales, q_cat, diff_cat, tr_cat, status,
                        code.L, code.kS, code.f_bits, code.sc, code.delta, int(keep), code.centre, code.unit)
                elif direct_pack and kernel == "q2_l24":
                    ext.fitq_q2_l24_encode_ldlq_block_packed(
                        w_cat, c_cat, scales, q_cat, diff_cat, tr_cat, status,
                        code.f_bits, code.sc, code.delta, int(keep), code.centre, code.unit)
                elif direct_pack and kernel == "split":
                    ext.fitq_split_encode_ldlq_block_packed(
                        w_cat, c_cat, scales, q_cat, diff_cat, tr_cat, status,
                        *_split_args(code, keep), 2)
                elif fused and kernel == "split":
                    ext.fitq_split_encode_ldlq_block(w_cat, c_cat, scales, q_cat, diff_cat, st_cat, status,
                                                     *_split_args(code, keep))
                elif fused and kernel == "q2_l24":
                    ext.fitq_q2_l24_encode_ldlq_block(
                        w_cat, c_cat, scales, q_cat, diff_cat, st_cat, status, code.f_bits, code.sc, code.delta, int(keep),
                        code.centre, code.unit)
                else:
                    X = fitq._tile((w_cat + c_cat) / scales).reshape(count * tn, code.steps, code.V).contiguous()
                    if fused:
                        st_out, flags = _launch(kernel, X, code, keep, False)
                        st_cat.copy_(st_out)
                        status |= torch.where(flags == -999999, 1, (flags != 0) * 2).amax().to(torch.int32)
                    else:
                        st_cat.copy_(encode_tiles_ref(X, code, keep))
                    q = qbytes_to_values(states_to_qbytes(st_cat, code), code).reshape(1, count * tn, 256)
                    q_cat.copy_(fitq._untile(q) * scales)
                    torch.sub(w_cat, q_cat, out=diff_cat)
                if count > 1:
                    quant[:, i + bi:i + bj].copy_(q_cat.view(16, count, n).transpose(0, 1))
                    diffs[:, bi:bj].copy_(diff_cat.view(16, count, n).transpose(0, 1))
                    if direct_pack:
                        trellises_u32[:, blk_idx].copy_(tr_cat.view(count, tn, code.words))
                    else:
                        states[:, blk_idx].copy_(st_cat.view(count, tn, code.steps))
            done += 1
            if pb:
                pb.update(done)
        if i > 0:
            for m, L in enumerate(Ls):
                if L is not None:
                    prod[m][:i].addmm_(L[i:j][:, :i].T, diffs[m], alpha=1.0, beta=1.0)
    flags = int(status.item())
    if fused and kernel == "split" and flags & 2:
        # A tile the split kernel did not settle (its pruned search found no path, or a target above X_LIMIT) writes
        # neither its weights nor its error, so every later block took stale feedback from it, and may have reported
        # non-finite targets (bit 0) because of that. Redo every matrix from its inputs on the reference search, which
        # also rejects genuinely non-finite targets.
        return ldlq_many(weights, Ls, code, keep, pb, reference=True)
    _raise_for(flags, "block LDLQ")
    if not direct_pack and (not fused or kernel in ("v4", "fitq2")) and not bool(torch.isfinite(quant).all()):
        _raise_for(4, "block LDLQ")
    if direct_pack:
        return [(quant[m].clone() if count > 1 else quant[m],
                 (trellises_u32[m].clone() if count > 1 else trellises_u32[m]).view(torch.int16), srows[m])
                for m in range(count)]
    return [(quant[m].clone() if count > 1 else quant[m], fitq._words_to_trellis(states_to_words(states[m], code)),
             srows[m]) for m in range(count)]
