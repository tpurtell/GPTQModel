# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
#
# The value function of the 3.5-bit code in `_decode_tile` is from the FITQ project by Morrowmake (Apache-2.0); changed
# here: one tile at a time on plain integers.
"""fitq_q2k3p5: the 3.5-bit FITQ split-trellis code (docs/exl3-fitq-layout.md section 3.6).

  - decode: a scalar decoder written from the format text, every window assembled bit by bit, agrees with the torch decoder
    and the golden tiles;
  - pack is the inverse of decode, and the marker names the code;
  - search: the torch reference against the goldens and against the rule written out in plain Python; with CUDA, the fused
    kernel and its exact retry kernel against the torch reference on random and adversarial tiles; the block LDLQ, alone and
    in lockstep, against the same LDLQ on the reference search.
"""
import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S


GOLD = json.loads((Path(__file__).parent / "data" / "fitq" / "mc_fitq_q2k3p5_golden.json").read_text())
CODE = F.Q2K3P5
M32 = 0xFFFFFFFF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)


def _arr(b64, dtype, shape):
    return torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype=dtype).copy()).reshape(shape)


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _coarse_bytes(x, t):
    A = (x * K0[t & 3]) & M32
    return [((A >> (8 * v)) & 15) + ((A >> (8 * v + 4)) & 15) for v in range(4)]


def _decode_tile(words):
    """The tile's 256 codes from its 28 words: step t's window is the 24 coarse bits that end before bit 6 (t + 1), most
    significant bit first, around the ring of 384 bits; the fine bits of 4 steps share a word."""
    bits = [(words[k >> 5] >> (31 - (k & 31))) & 1 for k in range(384)]
    q = []
    for t in range(64):
        x = 0
        for k in range(6 * (t + 1) - 24, 6 * (t + 1)):
            x = (x << 1) | bits[k % 384]
        fine = words[12 + (t >> 2)]
        q += [c + 4 * ((fine >> (8 * v + 2 * (t & 3))) & 3) for v, c in enumerate(_coarse_bytes(x, t))]
    return q


def _golden_tiles():
    d = GOLD["decode"]
    tk, tn, width = d["shape"]
    return (_arr(d["trellis_i16_b64"], np.int16, (tk, tn, width)), _arr(d["q_u8_b64"], np.uint8, (tk, tn, 256)),
            _arr(d["srow_f16_b64"], np.float16, (16 * tn,)), _arr(d["rotated_f32_b64"], np.float32, (16 * tk, 16 * tn)))


def test_the_code_and_its_golden_header():
    assert (CODE.name, CODE.code_id, CODE.bits, CODE.rate) == ("fitq_q2k3p5", 10235, 3.5, 3.5)
    assert (CODE.tile_width, CODE.words, CODE.coarse_words) == (56, 28, 12)
    assert (CODE.coarse, CODE.L, CODE.kS, CODE.f_bits, CODE.sc, CODE.delta) == ("q2", 24, 6, 2, 1, 4)
    assert CODE.unit == _f32(0x3E14F4B8) and CODE.centre == 21.0 == (30 + 4 * 3) / 2 and CODE.default_keep == 1024
    assert (GOLD["code"], GOLD["marker"], GOLD["centre"], GOLD["unit_f32_hex"]) == ("fitq_q2k3p5", 10235, 21.0, "3E14F4B8")
    assert F.FITQP_CODES[3.5] is CODE and F.code_of_id(10235) is CODE


def test_decode_matches_the_scalar_decoder():
    trellis, q, _, _ = _golden_tiles()
    words = trellis.contiguous().view(torch.int32).to(torch.int64) & M32
    assert words[0, 0].tolist() == [int(w, 16) for w in GOLD["decode"]["words_tile0_hex"]]
    for a in range(trellis.shape[0]):
        for b in range(trellis.shape[1]):
            assert _decode_tile(words[a, b].tolist()) == q[a, b].tolist()
    assert torch.equal(F.decode_tiles(trellis, CODE), q.to(torch.int16))
    assert int(q.min()) == 0 and int(q.max()) == 42
    assert bool((q[0, 1] == 0).all())


def test_rotated_matrix_value_arithmetic():
    trellis, q, srow, rotated = _golden_tiles()
    got = F.reconstruct_rotated(trellis, srow, CODE)
    assert torch.equal(got.view(torch.int32), rotated.view(torch.int32))
    unit = np.float32(_f32(0x3E14F4B8))
    for p in range(0, 256, 7):                                   # docs/exl3-fitq-layout.md 3.1 and 4
        b, a, qq, nn, m = p >> 5, (p >> 3) & 3, (p >> 2) & 1, (p >> 1) & 1, p & 1
        row, col = 16 * 2 + 8 * nn + 2 * a + m, 16 * 3 + 8 * qq + b
        want = np.float32(np.float32(np.float32(int(q[2, 3, p])) - np.float32(21.0)) * unit) * np.float32(float(srow[col]))
        assert float(got[row, col]) == float(want)


def test_the_marker_names_the_code():
    trellis, _, srow, _ = _golden_tiles()
    tensors = {"trellis": trellis, "suh": torch.ones(1, 128, dtype=torch.float16), "svh": torch.ones(1, 128, dtype=torch.float16),
               "fitq": torch.tensor(10235, dtype=torch.int32), "fitq_srow": srow}
    assert F.validate_fitq_tensors(tensors, declared="fitq_q2k3p5") is CODE
    with pytest.raises(ValueError, match="disagrees"):
        F.validate_fitq_tensors(tensors, declared="fitq_t4")
    with pytest.raises(ValueError, match="56-int16 tiles"):
        F.validate_fitq_tensors({**tensors, "trellis": trellis[..., :48]})
    meta = {**tensors, "fitq": torch.empty((), dtype=torch.int32, device="meta")}
    assert F.validate_fitq_tensors(meta, allow_meta=True) is CODE


@pytest.mark.parametrize("f_bits", [1, 2, 3, 4])
def test_fine_words_round_trip(f_bits):
    g = torch.Generator().manual_seed(f_bits)
    f = sum(torch.randint(0, 1 << f_bits, (5, 64), generator=g) << (8 * v) for v in range(4))
    words = S._pack_fine(f, f_bits)
    assert words.shape == (5, 8 * f_bits) and int(words.max()) <= M32
    assert torch.equal(S._unpack_fine(words, f_bits), f)


def _plain_beam_pass(x, start, end, keep):
    """One beam pass of one tile in plain Python: every step keeps the `keep` successor groups (low 18 state bits) with the
    smallest (cost, group), a group's cost being the minimum over the kept groups that reach it, the earliest in the beam on
    ties; with an end group only the last four steps that lead into it are closed, the smallest (cost, beam index, symbol)
    winning. Costs are fp32: per value the smallest squared error over the fine codes."""
    f32, unit = np.float32, float(CODE.unit)
    tabs = [[[min(f32(f32(float(x[t][v]) - (c + 4 * f - 21.0) * unit) ** 2) for f in range(4)) for c in range(31)]
             for v in range(4)] for t in range(64)]

    def err(state, t):
        e = None
        for v, c in enumerate(_coarse_bytes(state, t)):
            e = tabs[t][v][c] if e is None else f32(e + tabs[t][v][c])
        return e

    beam = [(f32(0.0), start, ())]
    for t in range(60 if end is not None else 64):
        best = {}
        for cost, g, path in beam:
            for s in range(64):
                state = (g << 6) | s
                total, u = f32(cost + err(state, t)), state & 0x3FFFF
                if u not in best or total < best[u][0]:
                    best[u] = (total, u, path + (s,))
        beam = sorted(best.values(), key=lambda e: (e[0], e[1]))[:keep]
    if end is not None:
        tail = [(end >> 12) & 63, (end >> 6) & 63, end & 63]
        closed = []
        for j, (cost, g, path) in enumerate(beam):
            for s in range(64):
                state, total = g, cost
                for i, sym in enumerate([s] + tail):
                    state = ((state << 6) | sym) & 0xFFFFFF
                    total = f32(total + err(state, 60 + i))
                closed.append((total, j, s, path + (s, *tail)))
        path = min(closed)[3]
    else:
        path = beam[0][2]
    states, g = [], start
    for s in path:
        states.append((g << 6) | s)
        g = states[-1] & 0x3FFFF
    return states


@pytest.mark.parametrize("kind", ["random", "levels"])
def test_reference_search_follows_the_rule(kind):
    """The torch reference, both passes, against the rule written out in plain Python (beam 6)."""
    g = torch.Generator().manual_seed(35)
    x = torch.randn(64, 4, generator=g)
    if kind == "levels":                                         # exact levels: many equal costs
        x = (torch.round(x / CODE.unit) * CODE.unit).float()
    first = _plain_beam_pass(torch.roll(x, 32, dims=0).numpy(), 0, None, 6)
    overlap = first[32] >> 6
    want = _plain_beam_pass(x.numpy(), overlap, overlap, 6)
    assert (S.encode_tiles(x[None], CODE, 6)[0] & M32).tolist() == want


@pytest.mark.parametrize("keep", [64, 1024])
def test_reference_search_matches_golden_and_packs(keep):
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    states = S.encode_tiles(X, CODE, keep)
    assert torch.equal(states, _arr(GOLD["encode"][f"keep{keep}"], np.int64, (-1, 64)))
    assert S.check_tailbiting(states, CODE)
    q = S.states_to_qbytes(states, CODE)
    tile = F._words_to_trellis(S.states_to_words(states, CODE))
    assert torch.equal(F.decode_tiles(tile, CODE).to(torch.int64).reshape(-1, 64, 4), q)
    assert _decode_tile(S.states_to_words(states, CODE)[0].tolist()) == q[0].flatten().tolist()
    # The fine values are the best ones for the chosen coarse values.
    c = q - 4 * torch.stack([(states >> (32 + 4 * v)) & 15 for v in range(4)], -1)
    levels = (c[..., None] + 4 * torch.arange(4) - 21).float() * CODE.unit
    best = (X[..., None] - levels).square().amin(-1)
    assert torch.allclose((X - S.qbytes_to_values(q, CODE)).square(), best, rtol=0, atol=1e-9)


def test_block_ldlq_on_the_cpu_decodes_to_its_weights():
    g = torch.Generator().manual_seed(36)
    W = torch.randn(128, 32, generator=g) * 0.05
    L = torch.tril(torch.randn(128, 128, generator=g) * 0.01, diagonal=-1)
    q, trellis, srow = S.ldlq_many([W], [L], CODE, 8)[0]
    assert torch.equal(F.reconstruct_rotated(trellis, srow.half(), CODE), q)
    assert float((q - W).square().sum() / W.square().sum()) < 0.03


# ---------------------------------------------------------------------------------------------- CUDA encoder
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _stress_targets():
    """Ties (constant tiles, exact levels, level midpoints and their neighbours, repeated rows), both ends of the range and
    far beyond, tiny and huge magnitudes, one large value among small ones."""
    g = torch.Generator().manual_seed(20261216)
    q = torch.randint(0, 43, (64, 4), generator=g).double()
    levels = ((q - 21) * CODE.unit).float()
    mid = ((q.clamp_max(41) + 0.5 - 21) * CODE.unit).float()
    up, down = torch.full((64, 4), 9.0), torch.full((64, 4), -9.0)
    top = torch.full((64, 4), 21 * CODE.unit)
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
@pytest.mark.parametrize("keep", [1, 3, 33, 64, 511, 512, 513, 1024, 1025, 2048])
def test_cuda_kernels_equal_the_torch_reference(keep):
    g = torch.Generator().manual_seed(20261217 + keep)
    X = torch.cat([_stress_targets(), torch.randn(24, 64, 4, generator=g)]).cuda()
    want = S.encode_tiles_ref(X, CODE, keep)
    assert torch.equal(S.encode_tiles(X, CODE, keep), want)
    assert torch.equal(S.encode_tiles(X, CODE, keep, exact=True), want)
    assert S.check_tailbiting(want, CODE)
    if keep in (64, 1024):
        X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda()
        assert torch.equal(S.encode_tiles(X, CODE, keep).cpu(), _arr(GOLD["encode"][f"keep{keep}"], np.int64, (-1, 64)))


@cuda
@pytest.mark.parametrize("keep", [512, 1024, 2048])
def test_cuda_batch_sizes_equal_the_torch_reference(keep):
    """The kernel takes other launch shapes as the batch grows; the largest has more tiles than resident blocks, so that
    every block encodes several tiles with stale shared memory."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    B = 12 * sms + 136
    X = torch.randn(B, 64, 4, generator=torch.Generator().manual_seed(20261218)).cuda()
    stress = _stress_targets().cuda()
    X[::9] = stress.repeat(B // (9 * len(stress)) + 1, 1, 1)[:len(X[::9])]
    states = S.encode_tiles(X, CODE, keep)
    pick = torch.cat([torch.arange(0, B, 9), torch.arange(1, B, 9)]).cuda()
    assert torch.equal(states[pick], S.encode_tiles_ref(X[pick], CODE, keep))
    assert torch.equal(states, S.encode_tiles(X, CODE, keep, exact=True))
    for size in (sms, 3 * sms, 7 * sms):
        assert torch.equal(S.encode_tiles(X[:size], CODE, keep), states[:size])


@cuda
def test_cuda_large_and_non_finite_targets():
    X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(20261219)).cuda()
    X[5, 11, 2] = 2e15                                    # beyond the pruned search, squares still finite
    assert torch.equal(S.encode_tiles(X, CODE, 512), S.encode_tiles_ref(X, CODE, 512))
    X[5, 11, 2] = 1e20                                    # its square overflows
    with pytest.raises(RuntimeError, match=r"no finite path in sequence 5\b"):
        S.encode_tiles(X, CODE, 512)
    for bad in (float("nan"), float("inf"), float("-inf")):
        X[5, 11, 2] = bad
        with pytest.raises(RuntimeError, match=r"non-finite targets in sequence 5\b"):
            S.encode_tiles(X, CODE, 512)


@cuda
def test_cuda_block_ldlq_equals_the_reference_and_its_batch():
    """One launch per 16-row block (load, encode, decode) against the reference search, the torch decoder and packer."""
    g = torch.Generator().manual_seed(20261220)
    n = 256
    Ws = [(torch.randn(256, n, generator=g) * 0.05 * (m + 1)).cuda() for m in range(3)]
    Ls = [torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda(), None,
          torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda()]
    want = [S.ldlq_many([W], [L], CODE, 256, reference=True)[0] for W, L in zip(Ws, Ls)]
    alone = [S.ldlq_many([W], [L], CODE, 256)[0] for W, L in zip(Ws, Ls)]
    for results in (alone, S.ldlq_many(Ws, Ls, CODE, 256)):
        for (q, trellis, srow), (q_ref, trellis_ref, srow_ref) in zip(results, want):
            assert torch.equal(trellis, trellis_ref) and torch.equal(srow, srow_ref)
            assert torch.equal(q.view(torch.int32), q_ref.view(torch.int32))
            assert torch.equal(F.reconstruct_rotated(trellis, srow.half(), CODE).view(torch.int32), q.view(torch.int32))
    Ls[0][200, 3] = float("nan")                                 # the weights are checked before; this reaches the targets
    with pytest.raises(RuntimeError, match="non-finite targets in block LDLQ"):
        S.ldlq_many([Ws[0]], [Ls[0]], CODE, 256)


@cuda
def test_cuda_quantize_stores_and_decodes():
    g = torch.Generator().manual_seed(20261221)
    W = torch.randn(192, 256, generator=g) * 0.05
    x = torch.randn(1024, 256, generator=g)
    raw = {"H": x.T @ x, "count": 1024}
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, 3.5, rotation=(128, 128), device="cuda:0")
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is CODE and int(tensors["fitq"]) == 10235
    assert metrics["p"]["codebook"] == "fitq_q2k3p5" and metrics["p"]["hessian_metric_status"] == "ok"
    out = F.reconstruct_fitq_tensors(tensors)[:, :192].T
    assert float((out - W).square().sum() / W.square().sum()) < 0.015
