# SPDX-License-Identifier: Apache-2.0
#
# FITQ codes (t4, t6, plain8) as an EXL3 codebook, packed in the MC / EXL3 tensor layout.
#
# The code math (split-trellis value functions, value arithmetic, plain8 rounding and row-scale
# refit, tail-biting two-pass beam rule) is ported from FITQ, https://github.com/Morrowmake/fitq
# (Apache-2.0, Copyright 2026 Morrowmake): FORMAT.md sections 5.2, 6.3, 6.6, 6.7 and
# fitq/convert/{trellis,quantizers,rounding}.py, fitq/convert/enc/{pmvit.py,pmsplit.cu}.
# The CUDA encoder is the vendored gptqmodel_ext/exllamav3/quant/fitq_pmsplit.cu.
#
# Layout contract: docs/exl3-fitq-layout.md.

from __future__ import annotations

import math
import threading

import torch

M32 = 0xFFFFFFFF
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
_FV_CPU = torch.tensor(FITQ_K0 + FITQ_K1, dtype=torch.int64)
_CACHE_LOCK = threading.Lock()
_K0K1_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_UNIT_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_EMPTY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_BEAM_MAX_KEEP = 2048
SCALE_FLOOR = 2.0 ** -14  # smallest normal fp16 (FITQ tables.SCALE_FLOOR)
DEFAULT_KEEP = 1024       # FITQ effort "1x"
_L, _KSC, _LG = 32, 8, 24
_MASKG = (1 << _LG) - 1
_CMAX = 45


def _f32_from_bits(bits: int) -> float:
    return float(torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32).item())


class SplitCode:
    """One FITQ Q3 split-trellis code (L=32, 8 coarse bits per 4-value step, f uncoded bits per value)."""

    def __init__(self, name: str, bits: int, f_bits: int, sc: int, delta: int, centre: float, unit_bits: int):
        self.name, self.bits, self.f_bits, self.sc, self.delta = name, bits, f_bits, sc, delta
        self.centre = centre
        self.unit_bits = unit_bits
        self.unit = _f32_from_bits(unit_bits)
        self.words = 8 * bits            # u32 words per 16x16 tile
        self.fine_words = 4 * f_bits * 2  # 16 (t4), 32 (t6)


CODES = {
    4: SplitCode("fitq_t4", 4, 2, 1, 4, 28.5, 0x3DF62ACF),
    6: SplitCode("fitq_t6", 6, 4, 4, 3, 112.5, 0x3D16A4F8),
}
PLAIN8_BITS = 8
CODEBOOK_NAMES = {4: "fitq_t4", 6: "fitq_t6", 8: "fitq_plain8"}


def codebook_name(bits: int) -> str:
    if bits not in CODEBOOK_NAMES:
        raise ValueError(f"FITQ codebook supports K=4 (t4), K=6 (t6) and K=8 (plain8), not K={bits}")
    return CODEBOOK_NAMES[bits]


# --------------------------------------------------------------------------------------------- value functions
def _coarse_word(x: torch.Tensor, phase: int) -> torch.Tensor:
    """Q3 coarse value word of 32-bit states x (int64 tensor) at phase t mod 4; each byte is 0..45."""
    a = (x * FITQ_K0[phase & 3]) & M32
    b = (x * FITQ_K1[phase & 3]) & M32
    return (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)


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


def _coarse_words_all(x: torch.Tensor) -> torch.Tensor:
    """Coarse value words for states x [..., n] where step t has phase t mod 4."""
    n = x.shape[-1]
    key = (x.device, n)
    pair = _K0K1_CACHE.get(key)
    if pair is None:
        with _CACHE_LOCK:
            pair = _K0K1_CACHE.get(key)
            if pair is None:
                k0 = torch.tensor([FITQ_K0[t & 3] for t in range(n)], dtype=torch.int64, device=x.device)
                k1 = torch.tensor([FITQ_K1[t & 3] for t in range(n)], dtype=torch.int64, device=x.device)
                pair = (k0, k1)
                _K0K1_CACHE[key] = pair
    k0, k1 = pair
    a = (x * k0) & M32
    b = (x * k1) & M32
    return (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)


def states_to_qbytes(states: torch.Tensor, code: SplitCode) -> torch.Tensor:
    """u8 values [..., n, 4] of encoder states (low 32 bits = coarse state, bits 32..47 = four fine nibbles)."""
    st = states.to(torch.int64)
    c = _coarse_words_all(st & M32)
    fp = (st >> 32) & 0xFFFF
    f = (fp & 0xF) | ((fp & 0xF0) << 4) | ((fp & 0xF00) << 8) | ((fp & 0xF000) << 12)
    r = (code.sc * c + code.delta * f) & M32
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1).to(torch.uint8)


def qbytes_to_values(q: torch.Tensor, code: SplitCode) -> torch.Tensor:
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


def interleave_words(words: torch.Tensor, bits: int) -> torch.Tensor:
    """FITQ stream order (C[0..15], F[..]) -> MC tile order (docs/exl3-fitq-layout.md 3.2)."""
    c, f = words[..., :16], words[..., 16:]
    if bits == 4:
        return torch.stack([c, f], dim=-1).reshape(*words.shape[:-1], 32)
    f2 = f.reshape(*words.shape[:-1], 16, 2)
    return torch.cat([c.unsqueeze(-1), f2], dim=-1).reshape(*words.shape[:-1], 48)


def deinterleave_words(tile: torch.Tensor, bits: int) -> torch.Tensor:
    """MC tile order -> FITQ stream order."""
    if bits == 4:
        g = tile.reshape(*tile.shape[:-1], 16, 2)
        return torch.cat([g[..., 0], g[..., 1]], dim=-1)
    g = tile.reshape(*tile.shape[:-1], 16, 3)
    return torch.cat([g[..., 0], g[..., 1:].reshape(*tile.shape[:-1], 32)], dim=-1)


def decode_fitq_words(words: torch.Tensor, code: SplitCode) -> torch.Tensor:
    """FITQ reference decode (FORMAT.md 6.6 decode_tile) of stream words [..., W] -> q u8 [..., 256]."""
    w = words.to(torch.int64) & M32
    c, wf = w[..., :16], w[..., 16:]
    prev = torch.roll(c, 1, dims=-1)
    pair = (prev << 32) | c  # bit pattern of the u64 (P:C); arithmetic shift below is masked to 32 bits
    xs = [((pair >> (8 * (3 - i))) & M32) for i in range(4)]
    x = torch.stack(xs, dim=-1).reshape(*w.shape[:-1], 64)
    cw = _coarse_words_all(x)
    if code.f_bits == 2:
        f = torch.stack([(wf >> (2 * i)) & 0x03030303 for i in range(4)], dim=-1)
    else:
        f = torch.stack([(wf >> (4 * i)) & 0x0F0F0F0F for i in range(2)], dim=-1)
    f = f.reshape(*w.shape[:-1], 64)
    r = (code.sc * cw + code.delta * f) & M32
    q = torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)
    return q.reshape(*w.shape[:-1], 256).to(torch.uint8)


def _trellis_to_words(trellis: torch.Tensor) -> torch.Tensor:
    """int16 [..., 16K] -> little-endian u32 words [..., 8K] as int64."""
    t = trellis.contiguous().view(torch.int32).to(torch.int64) & M32
    return t


def _words_to_trellis(words: torch.Tensor) -> torch.Tensor:
    """u32 words (int64) [..., 8K] -> int16 [..., 16K]."""
    w = words & M32
    w = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32)
    return w.contiguous().view(torch.int16)


def decode_tiles(trellis: torch.Tensor) -> torch.Tensor:
    """Packed MC-FITQ tiles int16 [..., 16K] -> 256 integer codes per tile (int16) in tensor-core order:
    q in 0..57 (t4), 0..225 (t6), or u - 128 in -128..127 (plain8)."""
    bits = int(trellis.shape[-1]) // 16
    if bits == PLAIN8_BITS:
        u = trellis.contiguous().view(torch.uint8)
        return u.to(torch.int16) - 128
    if bits not in CODES:
        raise ValueError(f"FITQ tiles must be K=4, 6 or 8, got K={bits}")
    words = deinterleave_words(_trellis_to_words(trellis), bits)
    return decode_fitq_words(words, CODES[bits]).to(torch.int16)


def _untile(tiles: torch.Tensor) -> torch.Tensor:
    """[tk, tn, 256] in tensor-core order -> [tk*16, tn*16]."""
    tk, tn = tiles.shape[:2]
    return tiles.reshape(tk, tn, 8, 4, 2, 2, 2).permute(0, 5, 3, 6, 1, 4, 2).reshape(tk * 16, tn * 16)


def _tile(rows: torch.Tensor) -> torch.Tensor:
    """[tk*16, tn*16] -> [tk, tn, 256] in tensor-core order (same map as quantize.tile_core_permute)."""
    k, n = rows.shape
    tk, tn = k // 16, n // 16
    return rows.reshape(tk, 2, 4, 2, tn, 2, 8).permute(0, 4, 6, 2, 5, 1, 3).reshape(tk, tn, 256)


def reconstruct_rotated(trellis: torch.Tensor, srow: torch.Tensor) -> torch.Tensor:
    """Reference decode of the rotated matrix Wr [in, out] (fp32) from packed tiles and fitq_srow (fp16)."""
    bits = int(trellis.shape[-1]) // 16
    codes = _untile(decode_tiles(trellis)).to(torch.float32)
    s = srow.to(device=trellis.device, dtype=torch.float32).reshape(1, -1)
    if bits == PLAIN8_BITS:
        return s * codes
    code = CODES[bits]
    unit = torch.tensor(code.unit, dtype=torch.float32, device=trellis.device)
    return ((codes - code.centre) * unit) * s


def _codebook_markers() -> list[str]:
    from .codebooks import codebook_names, get_codebook

    return [m for m in (get_codebook(n).marker_suffix for n in codebook_names()) if m is not None]


def validate_fitq_tensors(tensors, *, name: str = "tensor", allow_meta: bool = False) -> int:
    """The one fail-closed check of a packed MC-FITQ tensor set (docs/exl3-fitq-layout.md); returns K.

    `tensors` maps EXL3 suffixes to tensors (absent or None = not stored). Every loader and reconstruction
    path calls this before decoding. It needs nothing but the tensors, so it holds for any caller:
      - exactly one codebook marker is stored, and it is `fitq`;
      - `trellis` is int16 [in/16, out/16, 16*K] with K in (4, 6, 8) and 128-aligned in / out;
      - `fitq` is one int32 equal to K;
      - `suh` is fp16 [in] of exactly +-1; `svh` is fp16 [out] of exactly +-1 or 0;
      - `fitq_srow` is fp16 [out], finite and > 0;
      - all of them are materialized on one device.

    Only storage metadata callers may pass allow_meta=True. If any required
    tensor is meta, validate the layout and infer K from the packed width.
    All materialized parts still undergo value validation and must share one
    device; only unavailable values are deferred until materialization.
    Fully materialized sets always undergo the complete validation."""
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
    if trellis.dtype != torch.int16 or trellis.ndim != 3 or trellis.shape[-1] not in (64, 96, 128):
        fail("`trellis` must be int16 [in/16, out/16, 16*K] with K in (4, 6, 8)")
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
    if marker.device.type != "meta" and int(marker.reshape(()).item()) != bits:
        fail(f"`fitq` marker {int(marker.reshape(()).item())} does not match the packed width K={bits}")
    if suh.device.type != "meta" and not bool((suh.abs() == 1).all()):
        fail("`suh` must be fp16 [in] of +-1")
    if svh.device.type != "meta" and not bool(((svh.abs() == 1) | (svh == 0)).all()):
        fail("`svh` must be fp16 [out] of +-1 or 0")
    if srow.device.type != "meta" and not bool((torch.isfinite(srow) & (srow > 0)).all()):
        fail("`fitq_srow` must be fp16 [out], finite and positive")
    return bits


def reconstruct_fitq_tensors(tensors: dict, *, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Reference reconstruction [in, out] of a packed MC-FITQ tensor set (trellis, suh, svh, fitq, fitq_srow)."""
    from .quantize import had_k, had_n, preapply_had_l, preapply_had_r

    validate_fitq_tensors(tensors)
    trellis, suh, svh, srow = (tensors[k] for k in ("trellis", "suh", "svh", "fitq_srow"))
    target = torch.device(device)
    w = reconstruct_rotated(trellis.to(target), srow.to(target))
    w = preapply_had_l(w, had_k)
    w *= suh.to(device=target, dtype=torch.float32).unsqueeze(1)
    w = preapply_had_r(w, had_n)
    w *= svh.to(device=target, dtype=torch.float32).unsqueeze(0)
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
    qv = code.sc * torch.arange(_CMAX + 1, device=dev)[:, None] + code.delta * torch.arange(nf, device=dev)[None]
    lev = qv.to(torch.float32) - code.centre
    if fma:  # d = fma(-(q - c), unit, x): the product is exact in fp64
        d = (X.double()[..., None, None] - lev.double() * code.unit).to(torch.float32)
    else:
        d = X[..., None, None] - lev * torch.tensor(code.unit, dtype=torch.float32, device=dev)
    e = d * d
    tab = e.amin(dim=-1)
    ar = torch.arange(nf, device=dev)
    fine = torch.where(e == tab[..., None], ar, nf).amin(dim=-1)
    return tab, fine


def _step_err(c: torch.Tensor, tab_t: torch.Tensor) -> torch.Tensor:
    """((tab0[c0] + tab1[c1]) + tab2[c2]) + tab3[c3] for value words c [B, ...]; tab_t [B, 4, 46]."""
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
        cst = m_s[:, :, None] + _step_err(_coarse_word(x, t), tab[:, t])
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
        tot = bM[:, :, None] + _step_err(_coarse_word(s, t0), tab[:, t0])
        for i in range(3):
            s = ((s << 8) | fix[i][:, None, None]) & M32
            tot = tot + _step_err(_coarse_word(s, t0 + 1 + i), tab[:, t0 + 1 + i])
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
    c = _coarse_words_all(xs)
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
        states, status = _ext().fitq_encode_pass(X, start, e, _L, _KSC, code.f_bits, 0, code.sc, code.delta,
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
        Xc, code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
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
    selects its unpruned reference pass); CPU tensors use the torch implementation of the same rule."""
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
    s = states & M32
    return bool(((s >> _KSC) == (torch.roll(s, 1, dims=1) & _MASKG)).all())


# --------------------------------------------------------------------------------------------- rounding
def fp16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(x.dtype)


def _row_scale(raw: torch.Tensor) -> torch.Tensor:
    """fp16 row scale with FITQ's floor: a scale that rounds to 0 becomes 2^-14."""
    s = fp16_round(raw)
    s = torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)
    if not bool((torch.isfinite(s) & (s > 0)).all()):
        raise ValueError("FITQ row scale is not representable in fp16 (overflow or non-finite weights)")
    return s


@torch.no_grad()
def _ldlq_split_impl(weight: torch.Tensor, L: torch.Tensor | None, code: SplitCode, keep: int, pb=None,
                     *, reference: bool = False, fma: bool = True, direct_trellis: bool = False,
                     use_beam: bool = True):
    device = weight.device
    k, n = weight.shape
    tn = n // 16
    srow = _row_scale(weight.square().mean(dim=0).sqrt())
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
            trellis = torch.empty((k // 16, tn, 16 * code.bits), dtype=torch.int16, device=device)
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
                    code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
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
            words[(i + bi) // 16] = interleave_words(states_to_fitq_words(st, code), code.bits)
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
    srows = [_row_scale(w.square().mean(dim=0).sqrt()) for w in weights]
    prod = [torch.zeros((k, n), dtype=torch.float32, device=device) for _ in weights]
    quant = [torch.empty((k, n), dtype=torch.float32, device=device) for _ in weights]
    diffs = [torch.empty((buf_k, n), dtype=torch.float32, device=device) for _ in weights]
    trellises = [torch.empty((k // 16, tn, 16 * code.bits), dtype=torch.int16, device=device) for _ in weights]
    status_acc = torch.zeros(1, dtype=torch.int32, device=device)
    empty_i64 = _empty_cached(device, torch.int64)
    srow_cat = torch.cat(srows)
    w_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    comp_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    q_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    diff_cat = torch.empty((16, count * n), dtype=torch.float32, device=device)
    trellis_cat = torch.empty((count * tn, 16 * code.bits), dtype=torch.int16, device=device)
    trellis_cat_u32 = trellis_cat.view(torch.int32)
    for j in range(k, 0, -buf_k):
        i = j - buf_k
        for bj in range(buf_k, 0, -16):
            bi = bj - 16
            blk_idx = (i + bi) // 16
            for m in range(count):
                comp = prod[m][i:j][bi:bj]
                if bj < buf_k:
                    comp.addmm_(Ls[m][i:j][bj:, i + bi:i + bj].T, diffs[m][bj:], alpha=1.0, beta=1.0)
                cols = slice(m * n, (m + 1) * n)
                w_cat[:, cols].copy_(weights[m][i:j][bi:bj])
                comp_cat[:, cols].copy_(comp)
            ext.fitq_encode_ldlq_block(
                w_cat, comp_cat, srow_cat, q_cat, diff_cat, empty_i64, trellis_cat_u32, status_acc,
                code.f_bits, code.sc, code.delta, keep, _FV_CPU, code.centre, code.unit,
            )
            for m in range(count):
                cols = slice(m * n, (m + 1) * n)
                quant[m][i:j][bi:bj].copy_(q_cat[:, cols])
                diffs[m][bi:bj].copy_(diff_cat[:, cols])
                trellises[m][blk_idx].copy_(trellis_cat[m * tn:(m + 1) * tn])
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
    return list(zip(quant, trellises, srows))


@torch.no_grad()
def ldlq_split(weight: torch.Tensor, L: torch.Tensor | None, code: SplitCode, keep: int, pb=None,
               *, reference: bool = False, fma: bool = True):
    """Block LDLQ (16 input features per block, last block first; same feedback as quantize.ldlq) with the FITQ
    split-trellis tile encoder and FITQ's per-output row scale.

    weight [k, n] rotated; L block-LDL factor of the conjugated Hessian with a zero diagonal, or None (no
    feedback). Returns (weight_q [k, n], tile words [k/16, n/16, 8K] int64 in MC order, srow fp32 [n])."""
    return _ldlq_split_impl(weight, L, code, keep, pb, reference=reference, fma=fma, direct_trellis=False)


@torch.no_grad()
def ldlq_plain8(weight: torch.Tensor, H: torch.Tensor | None, lazy: int = 128, H_refit: torch.Tensor | None = None):
    """FITQ plain8, op for op (quantizers.Plain8Quantizer driven by rounding._ldlq_steps with 1-feature
    blocks): symmetric absmax / 127 row scale, u = clamp(round(w / s) + 128, 1, 255), GPTQ feedback through the
    upper Cholesky factor of H^-1 (fp64 reverse Cholesky), then the closed-form Hessian-weighted row-scale
    refit on the fixed codes.

    weight [k, n] rotated (our [in, out] orientation); H [k, k] the already damped Hessian, or None (plain
    rounding, no refit); H_refit the Hessian of the refit (default H). Returns (weight_q [k, n],
    u uint8 [k, n], srow fp32 [n])."""
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("FITQ plain8: non-finite weights")
    W = weight.T.contiguous().clone()          # FITQ orientation [out, in]
    n_out, n_in = W.shape
    W_ref = W.clone()
    s = _row_scale(W.abs().amax(1, keepdim=True) / 127.0)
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
    Qm = torch.empty_like(W)
    for i1 in range(0, n_in, lazy):
        i2 = min(i1 + lazy, n_in)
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
        num = (qH.double() * W_ref.double()).sum(dim=1, keepdim=True)
        den = (qH.double() * q.double()).sum(dim=1, keepdim=True)
        valid = (den > 0) & (num > 0)
        s_cand = fp16_round(torch.where(valid, (num / den.clamp_min(1e-30)).float(), s))
        ok = valid & torch.isfinite(s_cand) & (s_cand > 0)
        delta = (s_cand.double() - s.double()) * ((s_cand.double() + s.double()) * den - 2.0 * num)
        s = torch.where(ok & (delta <= 0.0), s_cand, s)
        Qm = s * q
    return Qm.T.contiguous(), u8.T.contiguous(), s.flatten()


# --------------------------------------------------------------------------------------------- quantizer entry
@torch.no_grad()
def _fitq_prepare(weight: torch.Tensor, H_data: dict, quant_args: dict, verbose: bool = False, *,
                  swap_to_device: torch.device | None = None, save_reg: str | None = None) -> dict:
    """Phase 1 of quantize_fitq: sign streams, rotation and the finalized Hessian of one matrix.

    ``swap_to_device`` and ``save_reg`` mean what they mean for the shared EXL3 body: the device the
    matrix is quantized on when it differs from ``quant_args["devices"][0]``, and a path for an image of
    the rotated (regularized) weight."""
    from . import quantize as Q

    bits = int(quant_args["K"])
    name = codebook_name(bits)
    assert weight.dtype == torch.float32
    device = torch.device(quant_args["devices"][0] if swap_to_device is None else swap_to_device)
    weight = weight.to(device)
    k, n = weight.shape
    if k % 128 or n % 128:
        raise ValueError("FITQ codebook needs 128-aligned stored dimensions")
    generator = None
    if "seed" in quant_args:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(quant_args["seed"]))

    # Same sign streams, in the same order, as the MCG / MUL1 path.
    q_fallback, su, _diag_skew, _diag_reg = Q.prepare_capture_H(H_data, quant_args, verbose, generator=generator)
    su = su.to(device)
    sv = (torch.randn(n, device=device, generator=generator).sign() + 1e-5).sign().to(torch.float).unsqueeze(0)

    zero_out = (weight.abs().amax(dim=0, keepdim=True) <= 1e-30)
    weight *= sv                                   # signs, then Hadamard (FITQ 7.1)
    Q.blockwise_preapply_had_r_(weight, Q.had_n)
    weight *= su
    Q.blockwise_preapply_had_l_(weight, Q.had_k)
    sv = sv.clone()
    sv[zero_out] = 0.0
    quant_args["zeros"] = bool(zero_out.all())
    if save_reg:
        Q.save_tensor_image(weight, save_reg)

    q_fallback, H, L, _su, _diag = Q.finalize_capture_H(H_data, quant_args, verbose, generator=generator,
                                                        su_scale=su)
    if H_data.get("L") is not None and H_data.get("single_use"):
        H_data["L"] = None
    H = None if q_fallback else H.to(device)
    L = None if (q_fallback or L is None) else L.to(device)

    keep = int(quant_args.get("fitq_keep", DEFAULT_KEEP))
    return dict(weight=weight, su=su, sv=sv, H=H, L=L, q_fallback=q_fallback, bits=bits, name=name, k=k, n=n,
                keep=keep, count=int(H_data["count"]))


def _fitq_ldlq(state: dict, pb=None):
    """Phase 2 of quantize_fitq for one prepared matrix: (weight_q, trellis, srow)."""
    weight, H, L, bits, keep, k, n = (state[key] for key in ("weight", "H", "L", "bits", "keep", "k", "n"))
    state["L"] = None
    if bits == PLAIN8_BITS:
        del L
        # FITQ's rule with the feedback running from the last input feature to the first, the direction of
        # our block LDLQ (ldlq_split, quantize.ldlq), so K8 sees the Hessian the way K4 / K6 do.
        weight_q, u8, srow = ldlq_plain8(weight.flip(0), None if H is None else H.flip(0, 1))
        weight_q, u8 = weight_q.flip(0), u8.flip(0)
        return weight_q, _tile(u8).contiguous().view(torch.int16), srow
    return _ldlq_split_impl(weight, L, CODES[bits], keep, pb, direct_trellis=True)


@torch.no_grad()
def _fitq_finish(state: dict, weight_q: torch.Tensor, trellis: torch.Tensor, srow: torch.Tensor, quant_args: dict,
                 return_weight_q: bool):
    """Phase 3 of quantize_fitq: error metrics and the packed tensors of one matrix."""
    from . import quantize as Q

    weight, su, sv, H, q_fallback, bits, name, keep, k, n, count = (state[key] for key in (
        "weight", "su", "sv", "H", "q_fallback", "bits", "name", "keep", "k", "n", "count"))
    state.clear()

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
        "reported_metric_kind": ("unweighted_reconstruction_mse" if q_fallback
                                 else "hessian_weighted_relative_error"),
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
        "fitq_keep": None if bits == PLAIN8_BITS else keep,
        "reconstruction": error_metrics,
    }
    del E, H, weight

    out = {
        "suh": su.flatten().contiguous().to(dtype=torch.half, copy=True),
        "svh": sv.flatten().contiguous().to(dtype=torch.half, copy=True),
        "trellis": trellis.reshape(k // 16, n // 16, 16 * bits).contiguous(),
        "fitq": torch.tensor(bits, dtype=torch.int32),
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
def quantize_fitq(weight: torch.Tensor, H_data: dict, quant_args: dict, return_weight_q: bool = False,
                  verbose: bool = False, pb=None, *, swap_to_device: torch.device | None = None,
                  save_reg: str | None = None):
    """Quantize one matrix with the FITQ codebook, in the EXL3 calling convention of quantize_exl3.

    weight: fp32 [in, out] (out a multiple of 128; padded output channels all zero), consumed.
    H_data: the usual raw Hessian mapping (H / count / finalized).
    quant_args: codebook "fitq", K (4 -> t4, 6 -> t6, 8 -> plain8), seed, sigma_reg, devices, optional fitq_keep.
    swap_to_device / save_reg: as for the shared EXL3 body (see `_fitq_prepare`).
    Returns (weight_q or None, proxy_err, packed tensors: trellis, suh, svh, fitq, fitq_srow)."""
    state = _fitq_prepare(weight, H_data, quant_args, verbose, swap_to_device=swap_to_device, save_reg=save_reg)
    del weight
    weight_q, trellis, srow = _fitq_ldlq(state, pb)
    return _fitq_finish(state, weight_q, trellis, srow, quant_args, return_weight_q)


MANY_MAX_BATCH = 16                  # matrices per lockstep LDLQ batch


def batch_entry_bytes(k: int, n: int) -> int:
    """Device bytes one prepared matrix holds through a batched LDLQ: the rotated weight, its reconstruction and
    product cache ([k, n] FP32 each), and the finalized Hessian and its LDL factor ([k, k] FP32 each)."""
    return 3 * 4 * k * n + 2 * 4 * k * k


def _batch_key(weight: torch.Tensor, quant_args: dict):
    """The lockstep batch a matrix can join, from its arguments alone (before any mutation); None = alone."""
    bits = int(quant_args["K"])
    keep = int(quant_args.get("fitq_keep", DEFAULT_KEEP))
    device = torch.device(quant_args["devices"][0])
    k, n = weight.shape
    if bits == PLAIN8_BITS or device.type != "cuda" or not 1 <= keep <= _BEAM_MAX_KEEP or k % 128 or n % 128:
        return None
    return bits, keep, k, n, str(device)


@torch.no_grad()
def quantize_fitq_many(entries: list, return_weight_q: bool = False, verbose: bool = False, *,
                       max_batch: int = MANY_MAX_BATCH, max_batch_bytes: int | None = None) -> list:
    """`quantize_fitq` of several matrices, bit-identical to calling it on each in order.

    entries: [(weight, H_data, quant_args)] as quantize_fitq takes them (weights consumed; a list's items are
    cleared as they are taken, so the caller holds no matrix past its turn); each quant_args gets
    its own error_metrics. t4/t6 matrices that share a geometry, keep and device run their block LDLQ in lockstep
    (`_ldlq_split_batch`, one fused encoder launch per 16-row block for the batch), in batches of at most
    `max_batch` matrices and `max_batch_bytes` of prepared state (`batch_entry_bytes`; default half the device's
    free memory). Everything else, and any call whose entries share a quant_args or H_data mapping (the prepare
    writes per-matrix metadata into both), runs as quantize_fitq runs it, one matrix at a time. Each matrix's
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
    for (bits, keep, k, n, device), members in groups.items():
        budget = max_batch_bytes
        if budget is None:
            budget = torch.cuda.mem_get_info(torch.device(device))[0] // 2
        size = max(1, min(int(max_batch), budget // batch_entry_bytes(k, n)))
        for start in range(0, len(members), size):
            chunk = members[start:start + size]
            states = {}
            for index in chunk:
                weight, H_data, args = entries[index]
                entries[index] = None
                states[index] = _fitq_prepare(weight, H_data, args, verbose)
                del weight, H_data
            # A matrix whose Hessian fell back has no LDL factor: it finishes alone, as quantize_fitq would.
            lockstep = [index for index in chunk if states[index]["L"] is not None]
            results = None
            if len(lockstep) > 1:
                results = _ldlq_split_batch([states[i]["weight"] for i in lockstep],
                                            [states[i]["L"] for i in lockstep], CODES[bits], keep)
            fitted = dict(zip(lockstep, results)) if results is not None else {}
            del results
            for index in chunk:
                state = states.pop(index)
                fit = fitted.pop(index, None)
                if fit is None:
                    fit = _fitq_ldlq(state)                # alone, or the batch handed a pmsplit retry back
                else:
                    state["L"] = None
                weight_q, trellis, srow = fit
                del fit
                out[index] = _fitq_finish(state, weight_q, trellis, srow, arguments[index], return_weight_q)
                del state, weight_q, trellis, srow
    return out


@torch.no_grad()
def quantize_fitq_layer(weights: dict, hessians: dict, bits: dict | int, *, seed: int = 787, sigma: float = 0.025,
                        device="cuda:0", keep: int = DEFAULT_KEEP):
    """Per-layer entry point: quantize a layer's projections to packed MC-FITQ tensors.

    weights:  {name: native weight [out, in]} (bf16 / fp16 / fp32); in must be a multiple of 128.
    hessians: {name: raw Hessian mapping {"H": fp32 XTX [in, in], "count": rows}} (not mutated); several names
              may share one mapping object.
    bits:     K per name or one K for all: 4 -> fitq_t4, 6 -> fitq_t6, 8 -> fitq_plain8.
    Returns ({f"{name}.{suffix}": tensor (cpu)}, {name: error metrics}); suffixes are trellis, suh, svh, fitq,
    fitq_srow, exactly as an MCG / MUL1 tensor set plus the row scale."""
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
        args = {"K": int(K), "seed": int(seed), "sigma_reg": float(sigma), "devices": [target], "codebook": "fitq",
                "fitq_keep": int(keep)}
        _, _, out = quantize_fitq(working, H_data, args)
        for suffix, tensor in out.items():
            packed[f"{name}.{suffix}"] = tensor.detach().cpu()
        metrics[name] = args["error_metrics"]
    return packed, metrics
