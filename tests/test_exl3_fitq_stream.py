# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
#
# The value functions in `_coarse_bytes` are from the FITQ project by Morrowmake (Apache-2.0); changed here: one step at a
# time on plain integers.
"""The FITQ split-trellis codes in stream order (docs/exl3-fitq-layout.md sections 3.6, 3.7): 2 (fq2), 2.5 (Q3), 3 (fq3), 3.5,
4.5, 5 and 5.5 bits.

  - decode: a scalar decoder written from the format text, every window assembled bit by bit, agrees with the torch decoder
    and the golden tiles;
  - pack is the inverse of decode, and the marker names the code;
  - search: the torch reference against the goldens and against the rules written out in plain Python; with CUDA, the fused
    kernels and their exact paths against the torch reference on random and adversarial tiles; the block LDLQ, alone and in
    lockstep, against the same LDLQ on the reference search.
"""
import base64
import fractions
import functools
import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S


M32 = 0xFFFFFFFF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# name: (code, marker, K, u32 words, coarse words, largest code, centre, unit, bits (L, kS, f), q = sc c + delta f, width of `fitq`)
FACTS = {
    "fitq_fq2": (F.FQ2, 2020, 2, 16, 16, 45, 22.5, 0x3E004030, (32, 8, 0), (1, 0)),
    "fitq_fq3": (F.FQ3, 2030, 3, 24, 16, 38, 19.0, 0x3E18A01C, (32, 8, 1), (1, 8)),
    "fitq_q3k2p5": (F.Q3K2P5, 10325, 2.5, 20, 20, 45, 22.5, 0x3E05617A, (32, 10, 0), (1, 0)),
    "fitq_q2k3p5": (F.Q2K3P5, 10235, 3.5, 28, 12, 42, 21.0, 0x3E14F4B8, (24, 6, 2), (1, 4)),
    "fitq_q3k4p5": (F.Q3K4P5, 10345, 4.5, 36, 20, 57, 28.5, 0x3DFCE181, (32, 10, 2), (1, 4)),
    "fitq_q3k5": (F.Q3K5, 1035, 5, 40, 16, 229, 114.5, 0x3D073D59, (32, 8, 3), (4, 7)),
    "fitq_q3k5p5": (F.Q3K5P5, 10355, 5.5, 44, 12, 195, 97.5, 0x3D1DDC2B, (24, 6, 4), (3, 4)),
}
CODES = [facts[0] for facts in FACTS.values()]
codes = pytest.mark.parametrize("code", CODES, ids=lambda code: code.name)


@functools.cache
def _gold(code):
    return json.loads((Path(__file__).parent / "data" / "fitq" / f"mc_{code.name}_golden.json").read_text())


def _arr(b64, dtype, shape):
    return torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype=dtype).copy()).reshape(shape)


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _coarse_bytes(x, t, code):
    A = (x * K0[t & 3]) & M32
    c = [((A >> (8 * v)) & 15) + ((A >> (8 * v + 4)) & 15) for v in range(4)]
    if code.coarse == "q3":
        B = (x * K1[t & 3]) & M32
        c = [c[v] + ((B >> (8 * v)) & 15) for v in range(4)]
    return c


def _fine_value(words, t, v, f_bits):
    """Fine value of lane v at step t from the fine words, read bit by bit (section 3.6)."""
    if f_bits == 0:
        return 0
    if f_bits != 3:
        per = 8 // f_bits
        return (words[t // per] >> (8 * v + f_bits * (t % per))) & ((1 << f_bits) - 1)
    u, i = words[3 * (t // 8):], t % 8
    if i < 6:
        return (u[i // 2] >> (8 * v + 3 * (i % 2))) & 7
    places = ((0, 6), (0, 7), (1, 6)) if i == 6 else ((1, 7), (2, 6), (2, 7))      # (word, bit of the byte), bit 0 first
    return sum(((u[w] >> (8 * v + bit)) & 1) << n for n, (w, bit) in enumerate(places))


def _decode_tile(words, code):
    """The tile's 256 codes: step t's window is the L coarse bits that end before bit kS (t + 1), most significant bit
    first, around the ring of 64 kS bits."""
    L, kS, size = code.L, code.kS, 64 * code.kS
    bits = [(words[k >> 5] >> (31 - (k & 31))) & 1 for k in range(size)]
    q = []
    for t in range(64):
        x = 0
        for k in range(kS * (t + 1) - L, kS * (t + 1)):
            x = (x << 1) | bits[k % size]
        q += [code.sc * c + code.delta * _fine_value(words[size // 32:], t, v, code.f_bits)
              for v, c in enumerate(_coarse_bytes(x, t, code))]
    return q


def _golden_tiles(code):
    d = _gold(code)["decode"]
    tk, tn, width = d["shape"]
    return (_arr(d["trellis_i16_b64"], np.int16, (tk, tn, width)), _arr(d["q_u8_b64"], np.uint8, (tk, tn, 256)),
            _arr(d["srow_f32_b64"], np.float32, (16 * tn,)), _arr(d["rotated_f32_b64"], np.float32, (16 * tk, 16 * tn)))


@pytest.mark.parametrize("name", FACTS)
def test_the_codes_and_their_golden_headers(name):
    code, marker, bits, words, coarse_words, top, centre, unit, (L, kS, f), (sc, delta) = FACTS[name]
    assert (code.name, code.code_id, code.bits, code.rate, code.words, code.tile_width) == (name, marker, bits, bits, words, 32 * bits / 2)
    coarse = {"fitq_fq2": "q3", "fitq_fq3": "q2"}.get(name, name[5:7])        # FITQ 2.0 names do not spell the value function
    assert (code.coarse_words, code.coarse, code.L, code.kS, code.f_bits) == (coarse_words, coarse, L, kS, f)
    assert (code.sc, code.delta) == (sc, delta) and code.default_keep == 1024 and code.unit == _f32(unit)
    assert code.centre == centre == top / 2 == (sc * code.cmax + delta * (2 ** f - 1)) / 2
    assert [_gold(code)[key] for key in ("code", "marker", "centre", "unit_f32_hex")] == [name, marker, centre, f"{unit:08X}"]
    assert F.code_of_id(marker) is code
    assert F.FITQP_CODES[bits] is code


@codes
def test_decode_matches_the_scalar_decoder(code):
    trellis, q, _, _ = _golden_tiles(code)
    words = trellis.contiguous().view(torch.int32).to(torch.int64) & M32
    assert words[0, 0].tolist() == [int(w, 16) for w in _gold(code)["decode"]["words_tile0_hex"]]
    for a in range(trellis.shape[0]):
        for b in range(trellis.shape[1]):
            assert _decode_tile(words[a, b].tolist(), code) == q[a, b].tolist()
    assert torch.equal(F.decode_tiles(trellis, code), q.to(torch.int16))
    assert int(q.min()) == 0 and int(q.max()) <= 2 * code.centre
    assert bool((q[0, 1] == 0).all())


@codes
def test_rotated_matrix_value_arithmetic(code):
    trellis, q, srow, rotated = _golden_tiles(code)
    got = F.reconstruct_rotated(trellis, srow, code)
    assert torch.equal(got.view(torch.int32), rotated.view(torch.int32))
    unit = np.float32(_f32(code.unit_bits))
    for p in range(0, 256, 7):                                   # docs/exl3-fitq-layout.md 3.1 and 4
        b, a, qq, nn, m = p >> 5, (p >> 3) & 3, (p >> 2) & 1, (p >> 1) & 1, p & 1
        row, col = 16 + 8 * nn + 2 * a + m, 16 * 3 + 8 * qq + b
        want = np.float32(np.float32(np.float32(int(q[1, 3, p])) - np.float32(code.centre)) * unit) * np.float32(float(srow[col]))
        assert float(got[row, col]) == float(want)


@codes
def test_the_marker_names_the_code(code):
    trellis, _, srow, _ = _golden_tiles(code)
    inputs, marker = 16 * trellis.shape[0], code.code_id
    trellis = trellis.repeat(128 // inputs, 1, 1)
    tensors = {"trellis": trellis, "suh": torch.ones(1, 128, dtype=torch.float16), "svh": torch.ones(1, 128, dtype=torch.float16),
               "fitq": torch.tensor(marker, dtype=torch.int32), "fitq_srow": srow}
    assert F.validate_fitq_tensors(tensors, declared=code.name) is code
    with pytest.raises(ValueError, match="disagrees"):
        F.validate_fitq_tensors(tensors, declared="fitq_t4")
    with pytest.raises(ValueError, match=f"{code.tile_width}-int16 tiles"):
        F.validate_fitq_tensors({**tensors, "trellis": trellis[..., :16]})
    meta = {**tensors, "fitq": torch.empty((), dtype=torch.int32, device="meta")}
    assert F.validate_fitq_tensors(meta, allow_meta=True, declared=code.name) is code
    assert F.validate_fitq_tensors(meta, allow_meta=True) is code


@pytest.mark.parametrize("f_bits", [1, 2, 3, 4])
def test_fine_words_round_trip(f_bits):
    g = torch.Generator().manual_seed(f_bits)
    f = sum(torch.randint(0, 1 << f_bits, (5, 64), generator=g) << (8 * v) for v in range(4))
    words = S._pack_fine(f, f_bits)
    assert words.shape == (5, 8 * f_bits) and int(words.max()) <= M32
    assert torch.equal(S._unpack_fine(words, f_bits), f)


def _plain_errors(x, code):
    """Per step and value the smallest fp32 squared error over the fine codes, by coarse value, and the error of a state."""
    f32, unit = np.float32, float(code.unit)
    tabs = [[[min(f32(f32(float(x[t][v]) - (code.sc * c + code.delta * f - code.centre) * unit) ** 2)
                  for f in range(1 << code.f_bits)) for c in range(code.cmax + 1)] for v in range(4)] for t in range(64)]

    def err(state, t):
        e = None
        for v, c in enumerate(_coarse_bytes(state, t, code)):
            e = tabs[t][v][c] if e is None else f32(e + tabs[t][v][c])
        return e
    return err


def _plain_states(path, start, code):
    states, g = [], start
    for s in path:
        states.append((g << code.kS) | s)
        g = states[-1] & code.maskG
    return states


def _plain_beam_pass(x, start, end, keep, code):
    """One beam pass of one tile in plain Python: every step keeps the `keep` successor groups (low LG state bits) with the
    smallest (cost, group), a group's cost being the minimum over the kept groups that reach it, the earliest in the beam on
    ties; with an end group only the last LG / kS + 1 steps that lead into it are closed, the smallest (cost, beam index,
    symbol) winning."""
    f32, err, kS, close = np.float32, _plain_errors(x, code), code.kS, code.LG // code.kS + 1
    beam = [(f32(0.0), start, ())]
    for t in range(64 if end is None else 64 - close):
        best = {}
        for cost, g, path in beam:
            for s in range(1 << kS):
                state = (g << kS) | s
                total, u = f32(cost + err(state, t)), state & code.maskG
                if u not in best or total < best[u][0]:
                    best[u] = (total, u, path + (s,))
        beam = sorted(best.values(), key=lambda e: (e[0], e[1]))[:keep]
    if end is None:
        return _plain_states(beam[0][2], start, code)
    tail = [(end >> (kS * i)) & ((1 << kS) - 1) for i in range(close - 2, -1, -1)]
    closed = []
    for j, (cost, g, path) in enumerate(beam):
        for s in range(1 << kS):
            state, total = g, cost
            for i, sym in enumerate([s] + tail):
                state = ((state << kS) | sym) & code.maskL
                total = f32(total + err(state, 64 - close + i))
            closed.append((total, j, s, path + (s, *tail)))
    return _plain_states(min(closed)[3], start, code)


def _plain_capped_pass(x, start, end, keep, code, cap=4096):
    """The capped rule in plain Python: a step takes the `cap` transitions with the smallest (cost, state), the best one per
    successor group and of those the `keep` with the smallest (cost, group). With an end group every state whose surviving
    bits already disagree with it is left out."""
    f32, err, kS, LG = np.float32, _plain_errors(x, code), code.kS, code.LG
    beam = [(f32(0.0), start, ())]
    for t in range(64):
        rest, moves = kS * (63 - t), []
        for cost, g, path in beam:
            for s in range(1 << kS):
                state = (g << kS) | s
                # After `rest` more bits, bits rest .. LG - 1 of the final group are this state's bits 0 .. LG - 1 - rest.
                if end is not None and rest < LG and (state ^ (end >> rest)) & ((1 << min(kS, LG - rest)) - 1):
                    continue
                moves.append((f32(cost + err(state, t)), state, path + (s,)))
        best = {}
        for total, state, path in sorted(moves, key=lambda e: (e[0], e[1]))[:cap]:
            best.setdefault(state & code.maskG, (total, state & code.maskG, path))
        beam = sorted(best.values(), key=lambda e: (e[0], e[1]))[:keep]
    return _plain_states(beam[0][2], start, code)


@codes
@pytest.mark.parametrize("kind", ["random", "levels"])
def test_reference_search_follows_the_rule(code, kind):
    """The torch reference, both passes, against the rule written out in plain Python."""
    g = torch.Generator().manual_seed(35)
    keep = 6 if code.kS == 6 else 5
    x = torch.randn(64, 4, generator=g)
    if kind == "levels":                                         # exact levels: many equal costs
        x = (torch.round(x / code.unit) * code.unit).float()
    plain = _plain_capped_pass if code.capped else _plain_beam_pass
    first = plain(torch.roll(x, 32, dims=0).numpy(), 0, None, keep, code)
    overlap = first[32] >> code.kS
    want = plain(x.numpy(), overlap, overlap, keep, code)
    assert (S.encode_tiles(x[None], code, keep)[0] & M32).tolist() == want
    assert code.capped == (code in (F.Q3K2P5, F.Q3K4P5, F.Q3K5P5))


@codes
@pytest.mark.parametrize("keep", [64, 1024])
def test_reference_search_matches_golden_and_packs(code, keep):
    X = _arr(_gold(code)["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    states = S.encode_tiles(X, code, keep)
    assert torch.equal(states, _arr(_gold(code)["encode"][f"keep{keep}"], np.int64, (-1, 64)))
    assert S.check_tailbiting(states, code)
    q = S.states_to_qbytes(states, code)
    tile = F._words_to_trellis(S.states_to_words(states, code))
    assert torch.equal(F.decode_tiles(tile, code).to(torch.int64).reshape(-1, 64, 4), q)
    assert _decode_tile(S.states_to_words(states, code)[0].tolist(), code) == q[0].flatten().tolist()
    # The fine values are the best ones for the chosen coarse values.
    c = q - code.delta * torch.stack([(states >> (32 + 4 * v)) & 15 for v in range(4)], -1)
    levels = (c[..., None] + code.delta * torch.arange(1 << code.f_bits) - code.centre).float() * code.unit
    best = (X[..., None] - levels).square().amin(-1)
    assert torch.allclose((X - S.qbytes_to_values(q, code)).square(), best, rtol=0, atol=1e-9)


@codes
def test_block_ldlq_on_the_cpu_decodes_to_its_weights(code):
    g = torch.Generator().manual_seed(36)
    W = torch.randn(128, 32, generator=g) * 0.05
    L = torch.tril(torch.randn(128, 128, generator=g) * 0.01, diagonal=-1)
    q, trellis, srow = S.ldlq_many([W], [L], code, 16)[0]
    assert torch.equal(F.reconstruct_rotated(trellis, srow, code), q)
    assert float((q - W).square().sum() / W.square().sum()) < 4 * 4.0 ** -code.bits       # 6 dB above the bound: beam 16


def _f32_nearest(value):
    """A Fraction rounded to fp32, to nearest with ties to even."""
    a = np.float32(float(value))
    near = (np.nextafter(a, np.float32(-np.inf)), a, np.nextafter(a, np.float32(np.inf)))
    return min(near, key=lambda c: (abs(fractions.Fraction(float(c)) - value), int(np.array(c).view(np.uint32)) & 1))


def test_reference_levels_round_once_like_fmaf():
    """The reference's target minus level is the kernels' fmaf(-(q - centre), unit, x): one rounding. A tiny target next to
    a level whose exact product lies halfway between two fp32 values decides the rounding; subtracting in fp64 and rounding
    again to fp32 loses it, and that turned the encoders' search at some beams."""
    old_wrong = 0
    for code in CODES:
        q = code.sc * np.arange(code.cmax + 1)[:, None] + code.delta * np.arange(1 << code.f_bits)[None]
        lev = torch.tensor(q, dtype=torch.float32).flatten() - code.centre
        unit = torch.tensor(code.unit, dtype=torch.float32)
        for x in (1e-42, -1e-42, 2.0 ** -149, 1e-30, 3e-8, 0.0, 1.0, -7.25):
            xs = torch.full_like(lev, x)
            got = fitq_q.fma_f32(-lev, unit, xs)
            old = (xs.double() - lev.double() * float(code.unit)).float()
            for i in range(len(lev)):
                want = _f32_nearest(fractions.Fraction(float(xs[i])) - fractions.Fraction(float(lev[i])) * fractions.Fraction(float(unit)))
                assert float(got[i]) == float(want), (code.name, x, float(lev[i]))
                old_wrong += float(old[i]) != float(want)
    assert old_wrong > 0                                   # the cases that pin it are in the set


def test_fma_f32_rounds_products_and_sums_once():
    g = torch.Generator().manual_seed(977)
    a = torch.randn(4096, generator=g) * torch.exp2(torch.randint(-40, 40, (4096,), generator=g).float())
    b = torch.randn(4096, generator=g)
    c = torch.randn(4096, generator=g) * torch.exp2(torch.randint(-80, 80, (4096,), generator=g).float())
    c[::7] = -(a[::7].double() * b[::7].double()).float()                # cancellations
    got = fitq_q.fma_f32(a, b, c)
    for i in range(len(a)):
        want = _f32_nearest(fractions.Fraction(float(a[i])) * fractions.Fraction(float(b[i])) + fractions.Fraction(float(c[i])))
        assert float(got[i]) == float(want), i
    big = torch.tensor([3e38], dtype=torch.float32)
    assert torch.isinf(fitq_q.fma_f32(big, torch.tensor([2.0]), torch.tensor([0.0]))).all()


# ---------------------------------------------------------------------------------------------- CUDA encoder
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _stress_targets(code):
    """Ties (constant tiles, exact levels, level midpoints and their neighbours, repeated rows), both ends of the range and
    far beyond, tiny and huge magnitudes, one large value among small ones."""
    g = torch.Generator().manual_seed(20261216)
    top_code = int(2 * code.centre)
    q = torch.randint(0, top_code + 1, (64, 4), generator=g).double()
    levels = ((q - code.centre) * code.unit).float()
    mid = ((q.clamp_max(top_code - 1) + 0.5 - code.centre) * code.unit).float()
    up, down = torch.full((64, 4), 9.0), torch.full((64, 4), -9.0)
    top = torch.full((64, 4), code.centre * code.unit)
    alternating = torch.where(torch.arange(64)[:, None] % 2 == 0, 4.3, -4.3).expand(64, 4)
    spike = torch.randn(64, 4, generator=g) * 1e-3
    spike[17, 2] = 1e6
    tiles = [torch.zeros(64, 4), torch.full((64, 4), -0.0), torch.full((64, 4), 0.5), up, down, top, -top, alternating, levels,
             torch.nextafter(levels, up), torch.nextafter(levels, down), mid, torch.nextafter(mid, up),
             torch.nextafter(mid, down), torch.randn(1, 4, generator=g).expand(64, 4), spike,
             torch.randint(-2, 3, (64, 4), generator=g).float() * 0.25, torch.full((64, 4), 1e-42)]
    tiles += [torch.randn(64, 4, generator=g) * 10.0 ** e for e in (-6, 0, 1, 2, 3, 4, 8, 14)]
    return torch.stack([t.contiguous() for t in tiles])


@cuda
@codes
@pytest.mark.parametrize("keep", [1, 3, 33, 64, 511, 512, 513, 1024, 1025, 2048])
def test_cuda_kernels_equal_the_torch_reference(code, keep):
    g = torch.Generator().manual_seed(20261217 + keep)
    X = torch.cat([_stress_targets(code), torch.randn(24, 64, 4, generator=g)]).cuda()
    want = S.encode_tiles_ref(X, code, keep)
    assert torch.equal(S.encode_tiles(X, code, keep), want)
    assert torch.equal(S.encode_tiles(X, code, keep, exact=True), want)
    assert S.check_tailbiting(want, code)
    if keep in (64, 1024):
        X = _arr(_gold(code)["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda()
        assert torch.equal(S.encode_tiles(X, code, keep).cpu(), _arr(_gold(code)["encode"][f"keep{keep}"], np.int64, (-1, 64)))


@cuda
@codes
@pytest.mark.parametrize("keep", [512, 1024, 2048])
def test_cuda_batch_sizes_equal_the_torch_reference(code, keep):
    """The kernel takes other launch shapes as the batch grows; the largest has more tiles than resident blocks, so that
    every block encodes several tiles with stale shared memory."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    B = 12 * sms + 136
    X = torch.randn(B, 64, 4, generator=torch.Generator().manual_seed(20261218)).cuda()
    stress = _stress_targets(code).cuda()
    X[::9] = stress.repeat(B // (9 * len(stress)) + 1, 1, 1)[:len(X[::9])]
    states = S.encode_tiles(X, code, keep)
    pick = torch.cat([torch.arange(0, B, 9), torch.arange(1, B, 9)]).cuda()
    assert torch.equal(states[pick], S.encode_tiles_ref(X[pick], code, keep))
    assert torch.equal(states, S.encode_tiles(X, code, keep, exact=True))
    for size in (sms, 3 * sms, 7 * sms):
        assert torch.equal(S.encode_tiles(X[:size], code, keep), states[:size])


@cuda
def test_v4_shared_stream_concurrent_enqueues():
    """Two host callers share one stream. Neither may reset the other's work counters or retry list."""
    code = F.Q3K5P5
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device)
    # More than eight 256-thread blocks per SM forces persistent scheduling.
    batch = 8 * torch.cuda.get_device_properties(device).multi_processor_count + 17
    g = torch.Generator().manual_seed(20261221)
    inputs = [torch.randn(batch, 64, 4, generator=g).cuda() for _ in range(2)]
    for i, x in enumerate(inputs):
        x[i::257, 11, 2] = 2e15  # distinct exact-retry indices, with finite squared error

    # Resolve the operator before starting workers. The dispatcher releases the GIL.
    want = [S.encode_tiles(x, code, 64, exact=True) for x in inputs]
    encode = torch.ops.gptqmodel_exllamav3.fitq_v4_encode_tiles
    barrier = threading.Barrier(2, timeout=30)

    def run(x):
        torch.cuda.set_device(device)
        outputs = []
        with torch.cuda.stream(stream):
            for _ in range(8):
                barrier.wait()
                outputs.append(encode(x, code.L, code.kS, code.f_bits, code.sc, code.delta, 64,
                                      code.centre, code.unit, False))
        return outputs

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(run, inputs))
    for expected, outputs in zip(want, results):
        for states, status in outputs:
            assert torch.equal(states, expected)
            assert not status.any()


@cuda
@codes
def test_cuda_overflowing_errors_end_like_the_reference(code):
    """Finite targets whose squared errors overflow near the float limit: the encoder returns the reference's states, or,
    where no path stays finite, fails as the reference does."""
    g = torch.Generator().manual_seed(20261218)
    outcomes = set()
    for v in (1.7e19, 1.8e19, 1.844e19, 1.8446e19, 1.8447e19, 1.85e19, 3e19):
        one, two = torch.randn(64, 4, generator=g), torch.randn(64, 4, generator=g)
        one[7, 1] = v
        two[3, 0], two[40, 2] = 0.75 * v, -0.75 * v
        for t in (one, two):
            X = t[None].cuda()
            try:
                want = S.encode_tiles_ref(X, code, 64)
            except RuntimeError as error:
                assert "no finite" in str(error)
                with pytest.raises(RuntimeError, match="no finite path"):
                    S.encode_tiles(X, code, 64)
                outcomes.add("none")
                continue
            assert torch.equal(S.encode_tiles(X, code, 64), want)
            outcomes.add("path")
    assert outcomes == {"none", "path"}


@cuda
@codes
def test_cuda_first_pass_overflow_fails_the_tile(code):
    """Costs that overflow in the first pass's order only: the rolled pass adds eight squares of 2**51 before the square of
    2**64 - 2**40, which is just below the fp32 limit, and overflows; the unrolled order rounds the small squares away
    and stays finite. The reference fails on its first pass, and so must every kernel."""
    X = _first_pass_overflow_tile()[None].cuda()
    for keep in (1, 64):
        with pytest.raises(RuntimeError, match="no finite"):
            S.encode_tiles_ref(X, code, keep)
        for exact in (False, True):
            with pytest.raises(RuntimeError, match="no finite path"):
                S.encode_tiles(X, code, keep, exact=exact)
        # The same targets unrolled by half a tile overflow in the second pass instead.
        with pytest.raises(RuntimeError, match="no finite"):
            S.encode_tiles(torch.roll(X, 32, dims=1).contiguous(), code, keep)


def _first_pass_overflow_tile():
    x = torch.zeros(64, 4)
    x[0, 0] = 2.0 ** 64 - 2.0 ** 40
    x[32:40, 0] = 2.0 ** 51
    return x


@cuda
@pytest.mark.parametrize("keep", [1, 64])
@pytest.mark.parametrize("code", [c for c in CODES if S._kernel(c) in ("v4", "q2_l24")], ids=lambda code: code.name)
def test_cuda_mixed_batch_reports_every_tile(code, keep):
    """More tiles than the exact kernel has blocks, with tiles that overflow in the first or only in the second pass among
    valid ones (also right after them, and at the start): every block takes several tiles, and each tile has its own
    status and, when valid, the reference's states. The first-pass overflow comes at the step right after the one where
    a first pass may stop once its survivors agree on the overlap."""
    g = torch.Generator().manual_seed(31345)
    B = 2 * torch.cuda.get_device_properties(0).multi_processor_count + 16
    X = torch.randn(B, 64, 4, generator=g)
    first = [0, 1, 5, 31, 32, 33, 70, B - 2]
    second = [2, 40, B - 1]
    for i in first:
        X[i] = _first_pass_overflow_tile()
    for i in second:
        X[i] = torch.roll(_first_pass_overflow_tile(), 32, dims=0)
    good = [i for i in range(B) if i not in first + second]
    X = X.cuda()
    want = S.encode_tiles_ref(X[good], code, keep)
    for exact in (False, True):
        states, status = S._launch(S._kernel(code), X.contiguous(), code, keep, exact)
        status = status.cpu()
        bad = status[first + second]
        assert ((bad < 0) & (bad != -999999)).all(), (exact, bad.tolist())     # no finite path
        assert (status[good] == 0).all(), exact
        assert torch.equal(states[good], want), exact


@cuda
@pytest.mark.parametrize("keep", [1, 64])
def test_cuda_q2_retry_statuses_in_a_mixed_batch(keep):
    """The 3.5-bit kernel's retry path, which takes every tile with a target above its pruning limit, in a batch larger
    than its grid. Its first pass may stop once the survivors agree on the overlap; a tile with such targets runs it to
    the end, so an overflow right after that point still fails the tile. Per group of eight: overflow in the first pass,
    only in the second, at the last step, a finite tile with one target at the limit, its sign flipped, one just below
    the limit, a non-finite target next to a large one, and a plain tile."""
    code = F.Q2K3P5
    groups = 2 * torch.cuda.get_device_properties(0).multi_processor_count // 8 + 2
    x = torch.randn(8 * groups, 64, 4, generator=torch.Generator().manual_seed(919))
    for i in range(0, len(x), 8):
        x[i] = _first_pass_overflow_tile()
        x[i + 1] = x[i].roll(32, 0)
        x[i + 2] = x[i]
        x[i + 2, 31, 0], x[i + 2, 0, 0] = x[i, 0, 0], 0.0
        x[i + 3, 31, 0] = -(2.0 ** 64 - 2.0 ** 40)
        x[i + 4] = x[i]
        x[i + 4, 0, 0] = 2.0 ** 64 - 2.0 ** 41
        x[i + 5, 5, 1] = 2e15
        x[i + 6, 5, 1] = float("nan")
        x[i + 6, 9, 3] = 2e15
    x = x.cuda()
    expected = torch.tensor([-33, -33, -64, 0, 0, 0, -999999, 0], dtype=torch.int32).repeat(groups)
    good = expected == 0
    want = S.encode_tiles_ref(x[good], code, keep)
    for exact in (False, True):
        states, status = S._launch("q2_l24", x, code, keep, exact)
        assert torch.equal(status.cpu(), expected), (exact, status[:8].tolist())
        assert torch.equal(states[good], want), exact


@cuda
@codes
def test_cuda_large_and_non_finite_targets(code):
    X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(20261219)).cuda()
    X[5, 11, 2] = 2e15                                    # beyond the pruned search, squares still finite
    assert torch.equal(S.encode_tiles(X, code, 512), S.encode_tiles_ref(X, code, 512))
    X[5, 11, 2] = 1e20                                    # its square overflows
    with pytest.raises(RuntimeError, match="no finite path"):
        S.encode_tiles(X, code, 512)
    for bad in (float("nan"), float("inf"), float("-inf")):
        X[5, 11, 2] = bad
        with pytest.raises(RuntimeError, match="non-finite targets"):
            S.encode_tiles(X, code, 512)


@cuda
@codes
def test_cuda_block_ldlq_equals_the_reference_and_its_batch(code):
    """One launch per 16-row block (load, encode, decode) against the reference search, the torch decoder and packer."""
    g = torch.Generator().manual_seed(20261220)
    n = 256
    Ws = [(torch.randn(256, n, generator=g) * 0.05 * (m + 1)).cuda() for m in range(3)]
    Ls = [torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda(), None,
          torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda()]
    want = [S.ldlq_many([W], [L], code, 256, reference=True)[0] for W, L in zip(Ws, Ls)]
    alone = [S.ldlq_many([W], [L], code, 256)[0] for W, L in zip(Ws, Ls)]
    for results in (alone, S.ldlq_many(Ws, Ls, code, 256)):
        for (q, trellis, srow), (q_ref, trellis_ref, srow_ref) in zip(results, want):
            assert torch.equal(trellis, trellis_ref) and torch.equal(srow, srow_ref)
            assert torch.equal(q.view(torch.int32), q_ref.view(torch.int32))
            assert torch.equal(F.reconstruct_rotated(trellis, srow, code).view(torch.int32), q.view(torch.int32))
    Ls[0][200, 3] = float("nan")                                 # the weights are checked before; this reaches the targets
    with pytest.raises(RuntimeError, match="non-finite targets in block LDLQ"):
        S.ldlq_many([Ws[0]], [Ls[0]], code, 256)


@cuda
@codes
def test_cuda_quantize_stores_and_decodes(code):
    g = torch.Generator().manual_seed(20261221)
    W = torch.randn(192, 256, generator=g) * 0.05
    x = torch.randn(1024, 256, generator=g)
    raw = {"H": x.T @ x, "count": 1024}
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, code.bits, rotation=(128, 128), device="cuda:0")
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is code and int(tensors["fitq"]) == code.code_id
    assert metrics["p"]["codebook"] == code.name and metrics["p"]["hessian_metric_status"] == "ok"
    out = F.reconstruct_fitq_tensors(tensors)[:, :192].T
    assert float((out - W).square().sum() / W.square().sum()) < 2 * 4.0 ** -code.bits


def test_2p5_bits_end_to_end_through_the_core_and_module_readers():
    """A 2.5-bit projection: 40-int16 tiles under its marker, and every reader in this repository (the core-tensor
    validator, the reference reconstruction, the torch module and its tensor-storage entry) takes it."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    g = torch.Generator().manual_seed(5)
    W = torch.randn(128, 128, generator=g) * (0.02 + 0.03 * torch.rand(128, 1, generator=g))
    mix = torch.randn(128, 128, generator=g) * torch.logspace(-1.5, 0.5, 128)
    acts = torch.randn(1024, 128, generator=g) @ mix / 128 ** 0.5
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": {"H": acts.T @ acts, "count": 1024}}, 2.5, rotation=(128, 128),
                                            device="cpu", keep=32)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert tuple(tensors["trellis"].shape) == (8, 8, 40) and int(tensors["fitq"]) == 10325
    assert metrics["p"]["codebook"] == "fitq_q3k2p5" and metrics["p"]["fitq_keep"] == 32
    evidence = validate_core_tensors(tensors, [128, 128], codebook="fitq")
    assert evidence["bits"] == 2.5
    ref = reconstruct_exl3_tensors(tensors, device="cpu")
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        layer = cls.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
        entry = layer.tensor_storage_entry()
        assert entry["codebook"] == "fitq_q3k2p5" and entry["bits_per_weight"] == 2.5
        shell = cls(in_features=128, out_features=128, name="p", tensor_storage=entry)
        assert shell.tensor_storage_entry() == entry
    # the Torch backend runs 2.5 bits (review 2235): its geometry check takes the 40-int16 FITQ tile
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    assert layer._stored_features() == (128, 128)
    assert torch.allclose(layer.get_weight_tensor(torch.float32), ref, atol=1e-6)
    x = torch.randn(3, 128)
    assert torch.allclose(layer(x).float(), x @ ref, atol=2e-3)
    # int(2.5) would have been fq2: its marker on 40-int16 tiles is refused by every reader
    bad = dict(tensors, fitq=torch.tensor(F.FQ2.code_id, dtype=torch.int32))
    with pytest.raises(ValueError):
        validate_core_tensors(bad, [128, 128], codebook="fitq")
    with pytest.raises(ValueError):
        reconstruct_exl3_tensors(bad, device="cpu")
