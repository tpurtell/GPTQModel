# SPDX-License-Identifier: Apache-2.0
"""MC-FITQ SyAv codes: FITQ t2 / t2p5 / t3 as EXL3 codebook widths K = 2 / 2.5 / 3 (t2p5: code id 25, 40 int16 tiles,
docs/exl3-fitq-layout.md 2.1).

Bit-exact checks against FITQ's own references (https://github.com/Morrowmake/fitq, FORMAT.md 6.1, 6.2, 6.6-6.8):
  - decode: every SyAv test vector of FORMAT.md 6.8 (t2, t2p5, t3 tiles; t2p5 and t3 rings of 160 and 32 values) and
    the value arithmetic of 6.7, plus an independent scalar decoder written from the normative C code;
  - encode: the states of FITQ's reference SyAv encoder (pmvit.beam_ref driven by FITQ's two-pass tail-biting rule,
    tests/data/fitq/mc_fitq_syav_golden.json, made by tests/data/fitq/make_syav_golden.py), reproduced by the CPU
    encoder and, with CUDA, by the vendored syav_fused kernel;
  - round trips: encode -> stream words -> MC tile -> decode, and the whole quantizer on a random matrix.
"""
import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F


# SyAv codes by rate. FITQp writes t2p5 only; t2 / t3 are the codes earlier versions wrote at 2 / 3 bits, still
# decoded by their marker, and encoded here through the code-table argument.
SYAV = F.SYAV_CODES                       # width-keyed, as `codes=` takes it
NAMED = {"t2": F.T2, "t2p5": F.T2P5, "t3": F.T3}
GOLD = json.loads((Path(__file__).parent / "data" / "fitq" / "mc_fitq_syav_golden.json").read_text())
M32 = 0xFFFFFFFF
K_SPEC = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
KS = {"t2": 8, "t2p5": 10, "t3": 12}

# FITQ FORMAT.md 6.8, SyAv items. Tiles: stream = the first W words of xorshift32 from 0x12345678; s_row = fp16 bits
# 0x3555. Rings: the listed words.
TILE_VECTORS = {
    "t2": dict(unit=0x3C99E99B, total=32953, check=0x0043D88E,
               q64=[18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66,
                    54, 76, 73, 41, 142, 204, 104, 135, 168, 135, 16, 89, 222, 27, 166, 134,
                    120, 120, 85, 160, 32, 40, 111, 57, 120, 105, 44, 59, 184, 162, 184, 105,
                    174, 0, 65, 115, 102, 133, 77, 121, 176, 99, 91, 170, 56, 9, 66, 40],
               w8=[0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6]),
    "t2p5": dict(unit=0x3CA84241, total=31815, check=0x003F11F1,
                 q64=[148, 86, 115, 106, 90, 81, 219, 165, 106, 71, 83, 228, 130, 106, 159, 126,
                      120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
                      170, 143, 121, 73, 72, 104, 148, 220, 112, 229, 148, 222, 128, 116, 104, 124,
                      206, 62, 121, 104, 54, 80, 63, 122, 66, 0, 246, 183, 104, 105, 100, 44],
                 w8=[0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A,
                     0x3E876E60]),
    "t3": dict(unit=0x3CAB35F1, total=33981, check=0x0040FF36,
               q64=[246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90,
                    204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
                    162, 150, 128, 88, 112, 183, 35, 139, 206, 122, 24, 166, 84, 183, 206, 126,
                    72, 211, 110, 115, 58, 118, 135, 102, 148, 156, 155, 117, 90, 60, 165, 180],
               w8=[0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7]),
}
RING_VECTORS = [
    ("t2p5", 160, [0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC, 0xA095D974,
                   0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000],
     [48, 91, 215, 128, 182, 173, 77, 129, 26, 220, 116, 159, 98, 81, 159, 51,
      222, 171, 126, 67, 106, 127, 127, 9, 196, 120, 94, 152, 106, 164, 175, 126,
      142, 120, 135, 54, 114, 98, 126, 135, 98, 97, 63, 133, 90, 229, 123, 158,
      62, 78, 133, 89, 130, 81, 65, 165, 202, 106, 81, 142, 162, 66, 185, 140], 20388, 0x00199276),
    ("t2p5", 32, [0x87985AA5, 0x155B24A3, 0x48200000],
     [148, 166, 115, 121, 90, 81, 155, 79, 106, 71, 83, 228, 130, 106, 159, 126,
      120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79], 3584, 0x0000DE96),
    ("t3", 160, [0xECDB3505, 0xC501D738, 0x0333B1AB, 0xD5DB8E28, 0x27C558C7, 0x17622B89, 0x10777280, 0x3AC6BFF3,
                 0x4A2D848F, 0xAD3F23F1, 0x6165CD71, 0xC1BBA394, 0x0CE65770, 0x070EBAF4, 0xDA5A095C],
     [62, 137, 138, 56, 138, 92, 110, 153, 96, 71, 164, 148, 194, 205, 96, 97,
      138, 122, 145, 156, 54, 18, 177, 221, 126, 189, 104, 203, 198, 156, 68, 183,
      174, 154, 120, 161, 116, 99, 114, 50, 132, 107, 96, 72, 114, 36, 51, 71,
      88, 126, 187, 141, 142, 144, 220, 159, 36, 191, 81, 41, 170, 93, 79, 43], 20040, 0x0018BCCD),
    ("t3", 32, [0x87985AA5, 0x155B24A3, 0x4820F4C4],
     [246, 124, 135, 107, 124, 140, 148, 190, 18, 62, 26, 238, 182, 120, 57, 90,
      204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105], 4353, 0x00011CC9),
]


def _xorshift(n):
    x, out = 0x12345678, []
    for _ in range(n):
        x ^= (x << 13) & M32
        x ^= x >> 17
        x ^= (x << 5) & M32
        out.append(x)
    return out


def _arr(b64, dtype, shape=None):
    a = torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype=dtype).copy())
    return a if shape is None else a.reshape(shape)


def _spec_decode_ring(w, kS, nvals):
    """Scalar transcription of FORMAT.md 6.6 (stream_bit, window, word_syav, decode_ring) for a SyAv ring."""
    n = nvals // 4
    B = n * kS

    def bit(x):
        x %= B
        return (w[x >> 5] >> (31 - (x & 31))) & 1

    q = []
    for t in range(n):
        e = (t + 1) * kS
        x = 0
        for i in range(32):
            x = (x << 1) | bit(e - 32 + i)
        r1 = (x * K_SPEC[t & 3]) & M32
        r = ((r1 & 0x87878787) * 0x11 + r1) & M32
        q += [(r >> (8 * v)) & 255 for v in range(4)]
    return q


def _doc_decode_tile(T, kS):
    """Scalar decoder written from docs/exl3-fitq-layout.md section 3.3 (word-window form, the engine's view)."""
    W, B, q = len(T), 64 * kS, []
    for t in range(64):
        a = (kS * (t + 1) - 32) % B
        w0, o = a >> 5, a & 31
        x = T[w0] if o == 0 else (((T[w0] << 32) | T[(w0 + 1) % W]) >> (32 - o)) & M32
        r1 = (x * K_SPEC[t & 3]) & M32
        r = ((r1 & 0x87878787) * 0x11 + r1) & M32
        q += [(r >> (8 * v)) & 255 for v in range(4)]
    return q


def _sum_check(q):
    return sum(q), sum((p + 1) * v for p, v in enumerate(q)) & M32


@pytest.mark.parametrize("name", ["t2", "t2p5", "t3"])
def test_decode_matches_fitq_spec_tile_vectors(name):
    vec, code = TILE_VECTORS[name], NAMED[name]
    assert (code.kS, code.words, code.centre) == (KS[name], 2 * KS[name], 32347 / 256)
    words = torch.tensor(_xorshift(code.words), dtype=torch.int64)
    q = F.decode_fitq_words(words, code).tolist()
    assert q[:64] == vec["q64"]
    assert _sum_check(q) == (vec["total"], vec["check"])
    assert q == _spec_decode_ring(words.tolist(), code.kS, 256)
    assert code.unit_bits == vec["unit"]
    assert struct.unpack("<I", struct.pack("<f", code.unit))[0] == vec["unit"]
    # 6.7 value arithmetic with the vector's fp16 row scale, bit for bit
    s = torch.tensor([0x3555], dtype=torch.int16).view(torch.float16).float()
    w = F.qbytes_to_values(torch.tensor(q[:8], dtype=torch.uint8), code) * s
    assert [b & M32 for b in w.view(torch.int32).tolist()] == vec["w8"]


@pytest.mark.parametrize("name,nvals,words,q_head,total,check", RING_VECTORS)
def test_decode_matches_fitq_spec_ring_vectors(name, nvals, words, q_head, total, check):
    code = NAMED[name]
    q = F.decode_syav_words(torch.tensor(words, dtype=torch.int64), code, nvals).tolist()
    assert len(q) == nvals and q[:len(q_head)] == q_head
    assert _sum_check(q) == (total, check)
    assert q == _spec_decode_ring(words, code.kS, nvals)


@pytest.mark.parametrize("name", ["t2", "t2p5", "t3"])
def test_all_zero_stream_and_random_streams(name):
    code = NAMED[name]
    assert F.decode_fitq_words(torch.zeros(code.words, dtype=torch.int64), code).tolist() == [0] * 256
    g = torch.Generator().manual_seed(code.kS)
    rnd = torch.randint(0, 1 << 32, (4, code.words), generator=g, dtype=torch.int64)
    dec = F.decode_fitq_words(rnd, code)
    for i in range(4):
        assert dec[i].tolist() == _spec_decode_ring(rnd[i].tolist(), code.kS, 256)


@pytest.mark.parametrize("bits", [2, 2.5, 3])
def test_mc_tile_is_the_stream(bits):
    code = SYAV[bits]
    gold = GOLD["decode"][code.name]
    tile = _arr(gold["tile_int16_b64"], np.int16)
    assert tile.numel() == SYAV[bits].tile_width == 16 * bits and 32 * bits == 4 * code.words  # K bits/weight, W words
    words = [int(w, 16) for w in gold["fitq_words_hex"]]
    assert words == _xorshift(code.words)
    T = [w & M32 for w in tile.view(torch.int32).to(torch.int64).tolist()]
    assert T == words  # docs/exl3-fitq-layout.md 3.3: T[w] = stream word w
    expected = _arr(gold["q_u8_b64"], np.uint8).tolist()
    assert _spec_decode_ring(T, code.kS, 256) == expected == _doc_decode_tile(T, code.kS)
    assert F.decode_tiles(tile, code).tolist() == expected
    g = torch.Generator().manual_seed(code.kS)
    rnd = torch.randint(-32768, 32768, (3, 5, SYAV[bits].tile_width), generator=g).to(torch.int16)
    dec = F.decode_tiles(rnd, code)
    for a in range(3):
        for b in range(5):
            Tr = [w & M32 for w in rnd[a, b].view(torch.int32).to(torch.int64).tolist()]
            assert dec[a, b].tolist() == _spec_decode_ring(Tr, code.kS, 256) == _doc_decode_tile(Tr, code.kS)


@pytest.mark.parametrize("bits", [2.5, 3])
def test_reconstruct_rotated_value_arithmetic(bits):
    code = SYAV[bits]
    words = torch.tensor(_xorshift(code.words), dtype=torch.int64)
    tile = F._words_to_trellis(words).reshape(1, 1, SYAV[bits].tile_width)
    srow = torch.tensor([0x3EAAAAAB] * 16, dtype=torch.int32).view(torch.float32)
    w = F.reconstruct_rotated(tile, srow, code)
    q = F.decode_tiles(tile, code).reshape(-1).tolist()
    s, c, u = np.float32(float(srow[0])), np.float32(code.centre), np.float32(code.unit)
    expect = torch.tensor([((np.float32(v) - c) * u) * s for v in q], dtype=torch.float32)
    perm = F._untile(torch.arange(256).reshape(1, 1, 256))
    assert torch.equal(w.view(torch.int32), expect[perm].view(torch.int32))


@pytest.mark.parametrize("name,keep", [(n, k) for n, ks in (("t2", (64, 2048)), ("t2p5", (64, 512)),
                                                             ("t3", (64, 128))) for k in ks])
def test_cpu_encoder_matches_fitq_reference_encoder(name, keep):
    code = NAMED[name]
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
    states = F.encode_tiles(X, code, keep)
    assert torch.equal(states, gold)
    assert F.check_tailbiting(states, code)
    # states -> FITQ stream -> FITQ reference decode == the encoder's own values
    words = F.states_to_fitq_words(states, code)
    assert torch.equal(F.decode_fitq_words(words, code).reshape(-1, 64, 4), F.states_to_qbytes(states, code))
    for i in range(words.shape[0]):
        assert F.decode_fitq_words(words[i], code).tolist() == _spec_decode_ring(words[i].tolist(), code.kS, 256)
    tile = F._words_to_trellis(F.interleave_words(words, code))
    assert tile.shape[-1] == code.tile_width
    assert torch.equal(F.decode_tiles(tile, code).to(torch.uint8).reshape(-1, 64, 4), F.states_to_qbytes(states, code))


@pytest.mark.parametrize("name", ["t2", "t3"])
def test_cpu_syav_strided_chunk_tail_matches_reference(name):
    """A repeated tile in a singleton tail must keep its own overlap and packed stream."""
    code = NAMED[name]
    targets = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    expected = _arr(GOLD["encode"][f"{code.name}_keep64"], np.int64, (-1, 64))
    order = [7, 0, 4, 1, 7]
    # Interleave unused lanes with different targets to catch a contiguous read of the view.
    storage = torch.stack((targets[order], targets[order[::-1]]), dim=-1)
    view = storage[..., 0]
    assert not view.is_contiguous()
    states = F.encode_tiles(view, code, 64, chunk=4)
    assert torch.equal(states, expected[order])
    assert F.check_tailbiting(states, code)
    words = F.states_to_fitq_words(states, code)
    assert torch.equal(F.syav_stream_states(words, code), expected[order])
    assert torch.equal(view, targets[order])


def test_encoder_beats_plain_rounding_and_keep_helps():
    """The beam finds better paths with a wider beam (sanity bound, not a quality gate)."""
    g = torch.Generator().manual_seed(7)
    X = torch.randn(4, 64, 4, generator=g)
    for name in ("t2", "t2p5", "t3"):
        code = NAMED[name]
        mse = []
        for keep in (4, 64):
            v = F.qbytes_to_values(F.states_to_qbytes(F.encode_tiles(X, code, keep), code), code)
            mse.append(float(((v - X) ** 2).mean()))
        assert mse[1] < mse[0] < 1.0


def test_encoder_rejects_non_finite_targets():
    X = torch.zeros(2, 64, 4)
    X[1, 5, 2] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        F.encode_tiles(X, SYAV[3], 8)


def _synthetic(seed=0, n=256, rows=4096):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g) * (0.02 + 0.03 * torch.rand(n, 1, generator=g))
    mix = torch.randn(n, n, generator=g) * torch.logspace(-1.5, 0.5, n)
    acts = torch.randn(rows, n, generator=g) @ mix / n ** 0.5
    return W, {"H": acts.T @ acts, "count": rows}


# Hessian-weighted relative error and plain NMSE of the whole quantizer on the 128 x 128 matrix below at keep 64 on
# the CPU: t2 3.2e-2 / 2.4e-1, t2p5 1.1e-2 / 6.9e-2, t3 7.5e-3 / 6.0e-2 (FITQ's codes alone: MSE about 0.08 (t2)
# and 0.02 (t3) per unit-variance Gaussian weight at keep 64).
ROUND_TRIP_BARS = {2: (5e-2, 3.5e-1), 2.5: (2.5e-2, 1.6e-1), 3: (1.2e-2, 9e-2)}


@pytest.mark.parametrize("bits", [2, 2.5, 3])
def test_round_trip_random_matrix_with_synthetic_hessian(bits):
    W, raw = _synthetic(n=128, rows=1024)
    packed, metrics = F.quantize_fitq_layer({"proj": W}, {"proj": raw}, bits, rotation=(128, 128), device="cpu", keep=64, codes=SYAV)
    assert set(packed) == {f"proj.{s}" for s in ("trellis", "suh", "svh", "fitq", "fitq_srow")}
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert tensors["trellis"].shape == (8, 8, 16 * bits) and tensors["trellis"].dtype == torch.int16
    assert int(tensors["fitq"]) == SYAV[bits].code_id and tensors["fitq"].dtype == torch.int32
    assert F.validate_fitq_tensors(tensors) is SYAV[bits]
    m = metrics["proj"]
    assert m["codebook"] == SYAV[bits].name and m["hessian_metric_status"] == "ok" and m["fitq_keep"] == 64

    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    Wq = reconstruct_exl3_tensors(tensors, device="cpu").T.double()
    H = (raw["H"] / raw["count"]).double()
    dW = Wq - W.double()
    rel = float(((dW @ H) * dW).sum() / ((W.double() @ H) * W.double()).sum())
    assert rel == pytest.approx(m["hessian_weighted_relative_error"], rel=2e-2)
    nmse = float(dW.square().sum() / W.double().square().sum())
    assert rel < ROUND_TRIP_BARS[bits][0] and nmse < ROUND_TRIP_BARS[bits][1]
    # every tile is a tail-biting stream: its decode reproduces the tile values the LDLQ used
    words = F._trellis_to_words(tensors["trellis"])
    states = F.syav_stream_states(words, SYAV[bits])
    assert F.check_tailbiting(states.reshape(-1, 64), SYAV[bits])


def test_default_keep_is_fitqs_default_effort():
    assert [SYAV[b].default_keep for b in (2, 2.5, 3)] == [2048, 512, 128]
    assert (F.T4.default_keep, F.T6.default_keep) == (1024, 1024)
    assert all(code.default_keep == 1024 for code in (F.Q2K2, F.Q2K3, F.Q3K2, F.Q3K3))


def test_lockstep_ldlq_equals_one_matrix_at_a_time():
    g = torch.Generator().manual_seed(11)
    code = SYAV[3]
    Ws = [torch.randn(128, 128, generator=g) * 0.02 for _ in range(2)]
    Ls = [torch.randn(128, 128, generator=g).tril(-1) * 0.05 for _ in range(2)]
    many = F._ldlq_syav_many([w.clone() for w in Ws], Ls, code, 16)
    for w, L, (q, trellis, srow) in zip(Ws, Ls, many):
        q1, t1, s1 = F._ldlq_split_impl(w.clone(), L, code, 16, direct_trellis=True)
        assert torch.equal(q, q1) and torch.equal(trellis, t1) and torch.equal(srow, s1)
    for bad_weights, bad_Ls in (([], []), (Ws, Ls[:1]), ([Ws[0], Ws[1][:64]], Ls)):
        with pytest.raises(ValueError, match="lockstep SyAv LDLQ"):
            F._ldlq_syav_many(bad_weights, bad_Ls, code, 16)


def test_code_ids_and_tile_widths():
    """docs/exl3-fitq-layout.md 2.1: the marker is the code id, each code has its own 16 * rate int16 tile, and no
    width is ever truncated (2.5 is q3k2p5, not q3k2). 32-, 40-, 48- and 96-int16 tiles are shared by several codes, so only
    the marker names their code."""
    assert sorted(F.CODES_BY_ID) == [2, 3, 4, 6, 8, 25, 1022, 1023, 1032, 1033, 1035, 1046, 10235, 10325, 10345, 10355]
    assert {b: c.code_id for b, c in F.FITQP_CODES.items()} == {2: 1032, 2.5: 10325, 3: 1033, 3.5: 10235, 4: 4, 4.5: 10345, 5: 1035,
                                                                     5.5: 10355, 6: 1046, 8: 8}
    assert {b: c.tile_width for b, c in F.FITQP_CODES.items()} == {2: 32, 2.5: 40, 3: 48, 3.5: 56, 4: 64, 4.5: 72, 5: 80, 5.5: 88,
                                                                       6: 96, 8: 128}
    assert {b: c.code_id for b, c in F.Q2_CODES.items()} == {2: 1022, 3: 1023}
    assert F.TILE_WIDTHS == {32, 40, 48, 56, 64, 72, 80, 88, 96, 128}
    assert F.width_key(2.0) == 2 and isinstance(F.width_key(2.0), int) and F.width_key(2.5) == 2.5
    assert F.code_for_width(2.5).name == "fitq_q3k2p5" and F.code_of_id(25) is SYAV[2.5]
    assert F.code_for_width(2, F.Q2_CODES) is F.Q2K2
    for bad in (2.4, 7, 25, True, "2.5", None):
        with pytest.raises(ValueError):
            F.code_for_width(bad)
    with pytest.raises(ValueError):
        F.code_of_id(5)


def test_the_syav_table_is_width_keyed_like_every_code_table():
    """`codes=SYAV_CODES` is documented beside FITQP_CODES, Q2_CODES and T6_CODES: all are keyed by MC width."""
    assert F.SYAV_CODES == {2: F.T2, 2.5: F.T2P5, 3: F.T3}
    assert [F.code_for_width(bits, F.SYAV_CODES).name for bits in (2, 2.5, 3)] == ["fitq_t2", "fitq_t2p5", "fitq_t3"]
    for table in (F.FITQP_CODES, F.Q2_CODES, F.T6_CODES, F.SYAV_CODES):
        assert all(F.code_for_width(bits, table) is code for bits, code in table.items())


def test_registry_widths_and_validation():
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks as cb

    fitq = cb.get_codebook("fitq")
    assert fitq.supports(2) and fitq.supports(2.5) and fitq.supports(3)
    assert not fitq.supports(7) and not fitq.supports(2.4) and not fitq.supports(True) and not fitq.supports("2.5")
    assert (fitq.code(2), fitq.code(2.5), fitq.code(3)) == ("fitq_q3k2", "fitq_q3k2p5", "fitq_q3k3")
    assert int(fitq.marker_tensors(3)["fitq"]) == 1033 and int(fitq.marker_tensors(2.5)["fitq"]) == 10325
    assert fitq.marker(2.5) == ("fitq", 10325) and fitq.tile_width(2.5) == 40
    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 2, rotation=(128, 128), device="cpu", keep=16, codes=SYAV)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is SYAV[2]
    # the same 32-int16 tiles under a Q marker are a Q code: the marker, not the width, names the code
    assert F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(1032, dtype=torch.int32))) is F.Q3K2
    with pytest.raises(ValueError, match="has 48-int16 tiles, not 32"):
        F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(3, dtype=torch.int32)))
    # 40-int16 tiles need the marker of a 2.5-bit code, and marker 25 needs 40-int16 tiles
    bad = dict(tensors, trellis=torch.zeros(8, 8, 40, dtype=torch.int16))
    with pytest.raises(ValueError, match="has 32-int16 tiles, not 40"):
        F.validate_fitq_tensors(bad)
    assert F.validate_fitq_tensors(dict(bad, fitq=torch.tensor(25, dtype=torch.int32))).rate == 2.5
    with pytest.raises(ValueError, match="has 40-int16 tiles, not 32"):
        F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(25, dtype=torch.int32)))
    with pytest.raises(ValueError, match="not a FITQ code id"):
        F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(5, dtype=torch.int32)))
    for width in (16, 36, 44, 112):
        with pytest.raises(ValueError, match="trellis"):
            F.validate_fitq_tensors(dict(tensors, trellis=torch.zeros(8, 8, width, dtype=torch.int16)))
        with pytest.raises(ValueError):
            F.decode_tiles(torch.zeros(1, 1, width, dtype=torch.int16), SYAV[2.5])
    assert F.decode_tiles(torch.zeros(1, 1, 40, dtype=torch.int16), SYAV[2.5]).tolist() == [[[0] * 256]]


@pytest.mark.parametrize("codes,name,marker", [(None, "fitq_q3k2p5", 10325), (SYAV, "fitq_t2p5", 25)])
def test_2p5_bits_end_to_end_through_the_core_and_module_readers(codes, name, marker):
    """A 2.5-bit projection of either code: 40-int16 tiles, told apart by the marker, and every reader in this repository
    (the core-tensor validator, the reference reconstruction, the torch module and its tensor-storage entry) takes it."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    W, raw = _synthetic(seed=5, n=128, rows=1024)
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, 2.5, rotation=(128, 128), device="cpu", keep=32,
                                            **({} if codes is None else {"codes": codes}))
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert tuple(tensors["trellis"].shape) == (8, 8, 40) and int(tensors["fitq"]) == marker
    assert metrics["p"]["codebook"] == name and metrics["p"]["fitq_keep"] == 32
    evidence = validate_core_tensors(tensors, [128, 128], codebook="fitq")
    assert evidence["bits"] == 2.5
    ref = reconstruct_exl3_tensors(tensors, device="cpu")
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        layer = cls.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
        entry = layer.tensor_storage_entry()
        assert entry["codebook"] == name and entry["bits_per_weight"] == 2.5
        shell = cls(in_features=128, out_features=128, name="p", tensor_storage=entry)
        assert shell.tensor_storage_entry() == entry
    # the Torch backend runs 2.5 bits (review 2235): its geometry check takes the 40-int16 FITQ tile
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    assert layer._stored_features() == (128, 128)
    assert torch.allclose(layer.get_weight_tensor(torch.float32), ref, atol=1e-6)
    x = torch.randn(3, 128)
    assert torch.allclose(layer(x).float(), x @ ref, atol=2e-3)
    # int(2.5) would have been t2: a wrong marker or width is refused by every reader
    for bad in (dict(tensors, fitq=torch.tensor(2, dtype=torch.int32)),):
        with pytest.raises(ValueError):
            validate_core_tensors(bad, [128, 128], codebook="fitq")
        with pytest.raises(ValueError):
            reconstruct_exl3_tensors(bad, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["t2", "t3"])
def test_cuda_default_beam_expert_batch_matches_golden(name):
    """The eight reference tiles alone miss the large-batch t3 dispatch and persistent tile loop."""
    code = NAMED[name]
    keep = code.default_keep
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda()
    gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
    states = F.encode_tiles(X.repeat(64, 1, 1), code, keep)
    assert torch.equal(states.cpu(), gold.repeat(64, 1))


def _default_beam_targets(code, n_random):
    g = torch.Generator().manual_seed(20261211)
    q = torch.randperm(256, generator=g).reshape(64, 4).double()
    levels = ((q - code.centre) * code.unit).float()
    mid = ((q.clamp_max(254) + 0.5 - code.centre) * code.unit).float()
    # Compute each threshold in double, then straddle its nearest fp32 input by one ULP.
    edges = []
    for x in (levels, mid):
        edges.extend([torch.nextafter(x, x - 1), x, torch.nextafter(x, x + 1)])

    # Pass 1 begins at row 32. Keep the golden first step, then force overflow
    # with a full beam at row 33. All byte residuals round to 2**28 in fp32,
    # and adding any first-step cost to 2**58 rounds back to 2**58. A threshold
    # admitting one hit admits all 128 * 4096 at t3, forcing the mate retry.
    overflow = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))[0]
    overflow[33] = 2**28

    lattice = torch.randint(-2, 3, (64, 4), generator=g).float() * 0.25
    cases = torch.stack([overflow, torch.zeros_like(mid), mid.sign() * 0,
                         *[torch.full_like(mid, v) for v in (-2.5, -0.25, 0.25, 2.5)],
                         *edges, lattice, lattice[:4].repeat(16, 1), mid * 1e-6, mid * 1e4])
    return torch.cat([cases, torch.randn(n_random, 64, 4, generator=g)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["t2", "t3"])
def test_cuda_default_beam_stress_matches_reference(name):
    """The t2 5120-slot path runs only where two_blk_fits is false and opt-in shared memory suffices."""
    code = NAMED[name]
    sm = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    X = _default_beam_targets(code, max(2 * sm, 512 if name == "t2" else 0)).cuda()
    states = F.encode_tiles(X, code, code.default_keep)
    ref = F.encode_tiles(X, code, code.default_keep, reference=True)
    torch.testing.assert_close(states, ref, rtol=0, atol=0)
    assert F.check_tailbiting(states, code)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_default_beam_t3_dispatch_boundary():
    """Changing from B=SM to B=SM+1 must preserve all states of the shared tiles."""
    code = NAMED["t3"]
    sm = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    X = _default_beam_targets(code, sm + 1)[:sm + 1].cuda()
    small = F.encode_tiles(X[:sm], code, code.default_keep)
    large = F.encode_tiles(X, code, code.default_keep)
    torch.testing.assert_close(small, large[:sm], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_t2_keep2048_stress_retry_and_edge_cases():
    """Stress the specialized t2 keep=2048 kernel on ties, large-M, dp4a-off, retry (>X_LIMIT), odd B, n<64, and NaN."""
    code = NAMED["t2"]
    keep = 2048
    g = torch.Generator().manual_seed(20261212)
    q = torch.randperm(256, generator=g).reshape(64, 4)
    mid = ((q.double() + 0.5 - code.centre) * code.unit).float()
    stress = torch.stack([
        torch.randn(64, 4, generator=g),
        torch.zeros(64, 4),
        torch.full((64, 4), -0.0),
        torch.full((64, 4), -2.5),
        torch.full((64, 4), 19.5),
        mid,
        torch.nextafter(mid, mid + 1.0),
        torch.nextafter(mid, mid - 1.0),
        ((q.double() - code.centre) * code.unit).float(),
        torch.randn(64, 4, generator=g) * 1e-6,
        torch.randn(64, 4, generator=g) * 1e4,
        torch.randn(64, 4, generator=g) * 1e16,
        torch.randint(-2, 3, (64, 4), generator=g).float() * 0.25,
    ]).cuda()
    ref = F.encode_tiles(stress, code, keep, reference=True)
    for b in (1, 7, stress.shape[0]):
        fast = F.encode_tiles(stress[:b], code, keep)
        assert torch.equal(fast, ref[:b])
        assert F.check_tailbiting(fast, code)
    # Persistent grid path (B > 144 on 48-SM 3-blk/SM GPUs) with mixed normal + retry (>X_LIMIT) tiles.
    rep = 14
    fast_big = F.encode_tiles(stress.repeat(rep, 1, 1), code, keep)
    assert torch.equal(fast_big, ref.repeat(rep, 1))
    # Non-2048 t2 keeps stay on the general path and match the Torch reference.
    for other_keep in (1025, 1536, 2047):
        xs_k = stress[:3].contiguous()
        assert torch.equal(F.encode_tiles(xs_k, code, other_keep), F.encode_tiles(xs_k, code, other_keep, reference=True))
    # Direct extension checks: non-finite tile status == -999999 and short rings (n = 8, 32).
    bad = stress[:4].clone()
    bad[2, 5, 1] = float("nan")
    bad[3, 1, 0] = float("inf")
    _, st = F._ext().fitq_syav_encode_tiles(bad.contiguous(), code.kS, keep, F.SYAV_K[0], F.SYAV_K[1],
                                             F._SYAV_FV_CPU, code.centre, code.unit)
    assert st.cpu().tolist() == [0, 0, -999999, -999999]
    for n_short in (8, 32):
        xs = stress[:3, :n_short, :].contiguous()
        st_fast, status = F._ext().fitq_syav_encode_tiles(xs, code.kS, keep, F.SYAV_K[0], F.SYAV_K[1],
                                                          F._SYAV_FV_CPU, code.centre, code.unit)
        assert int((status != 0).sum()) == 0
        assert torch.equal(st_fast, F._syav_encode_torch(xs, code, keep))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_t2_keep2048_supernova_dedup_ties_and_clustering():
    """Exercise Zero-Ring Supernova SMEM dedup on heavy exact-cost tie tiles and repeated-step mate clustering."""
    code = NAMED["t2"]
    keep = 2048
    g = torch.Generator().manual_seed(20261213)
    c_val = float(code.centre)
    u_val = float(code.unit)
    # Exact lattice midpoints & 2-level / repeated-step tiles trigger frequent exact FP32 ties and mate clustering.
    row_rep = torch.randn(1, 4, generator=g).expand(64, 4).contiguous()
    alt_rows = torch.randn(2, 4, generator=g).repeat(32, 1).contiguous()
    half_step = torch.full((64, 4), (126.5 - c_val) * u_val, dtype=torch.float32)
    sym_grid = (torch.randint(-1, 2, (64, 4), generator=g).float() * u_val).contiguous()
    zero_tail = torch.randn(64, 4, generator=g)
    zero_tail[32:] = 0.0
    tiles = torch.stack([row_rep, alt_rows, half_step, sym_grid, zero_tail]).cuda()
    ref = F.encode_tiles(tiles, code, keep, reference=True)
    fast = F.encode_tiles(tiles, code, keep)
    assert torch.equal(fast, ref)
    assert F.check_tailbiting(fast, code)
    # Also verify under persistent multi-wave launch (> 144 blocks on 48-SM 3-blk/SM GPUs) with mixed tie + high-rho Gaussian tiles.
    extra = torch.stack([
        torch.randn(64, 4, generator=g),
        torch.randn(64, 4, generator=g) * 1.5,
        torch.randn(64, 4, generator=g) * 2.5,
    ]).cuda()
    base8 = torch.cat([tiles, extra], dim=0)
    base8_ref = torch.cat([ref, F.encode_tiles(extra, code, keep, reference=True)], dim=0)
    mix_fast = F.encode_tiles(base8.repeat(20, 1, 1), code, keep)
    assert torch.equal(mix_fast, base8_ref.repeat(20, 1))
    assert F.check_tailbiting(mix_fast, code)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["t2", "t2p5", "t3"])
def test_cuda_kernel_equals_reference_and_golden(name):
    code = NAMED[name]
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda()
    for keep in {"t2": (64, 2048), "t2p5": (64, 512), "t3": (64, 128)}[name]:
        gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
        assert torch.equal(F.encode_tiles(X, code, keep).cpu(), gold)
        assert torch.equal(F.encode_tiles(X, code, keep, reference=True).cpu(), gold)
    g = torch.Generator().manual_seed(20261211)
    stress = torch.cat([torch.randn(16, 64, 4, generator=g), torch.zeros(4, 64, 4),
                        torch.full((2, 64, 4), -2.5), torch.randn(4, 64, 4, generator=g) * 1e-6,
                        torch.randn(4, 64, 4, generator=g) * 1e4,
                        torch.randint(-2, 3, (4, 64, 4), generator=g).float() * 0.25]).cuda()
    for keep in (256, 1024):
        fast = F.encode_tiles(stress, code, keep)
        assert torch.equal(fast, F.encode_tiles(stress, code, keep, reference=True))
        assert F.check_tailbiting(fast, code)
    bad = stress.clone()
    bad[3, 7, 1] = float("nan")
    with pytest.raises(RuntimeError):
        F.encode_tiles(bad, code, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [2, 2.5, 3])
def test_cuda_ldlq_kernel_equals_torch_rule_and_lockstep(bits):
    """On CUDA the block LDLQ with the vendored kernel equals the same LDLQ with the torch rule, and the lockstep
    run equals one matrix at a time. (CPU and CUDA runs differ legitimately: the feedback GEMMs round per device.)"""
    code = SYAV[bits]
    g = torch.Generator().manual_seed(5)
    Ws = [torch.randn(256, 256, generator=g) * 0.02 for _ in range(2)]
    Ls = [torch.randn(256, 256, generator=g).tril(-1).cuda() * 0.05 for _ in range(2)]
    many = F._ldlq_syav_many([w.cuda() for w in Ws], Ls, code, 128)
    for w, L, (q, trellis, srow) in zip(Ws, Ls, many):
        q1, t1, s1 = F._ldlq_split_impl(w.cuda(), L, code, 128, direct_trellis=True)
        q2, t2, s2 = F._ldlq_split_impl(w.cuda(), L, code, 128, direct_trellis=True, reference=True)
        assert torch.equal(q, q1) and torch.equal(trellis, t1) and torch.equal(srow, s1)
        assert torch.equal(q, q2) and torch.equal(trellis, t2) and torch.equal(srow, s2)
    W, raw = _synthetic(n=128, rows=1024)
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, bits, rotation=(128, 128), device="cuda:0", keep=64, codes=SYAV)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is SYAV[bits]
    assert metrics["p"]["hessian_weighted_relative_error"] < ROUND_TRIP_BARS[bits][0]
