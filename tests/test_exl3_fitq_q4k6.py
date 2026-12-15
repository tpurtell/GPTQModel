# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
#
# The value function of the 6-bit Q4 code and the SWAR form of it in `_decode_stream` are from the FITQ project by
# Morrowmake (Apache-2.0); changed here: one tile at a time on plain integers, in the order of our tile format.
"""fitq_q4k6: the second 6-bit FITQ split-trellis code (docs/exl3-fitq-layout.md section 3.2).

  - decode: two scalar decoders written from the format text, one per tile in the MC word order and one over the FITQ
    stream (every window assembled bit by bit), agree with each other, with the torch decoder and with the golden tiles;
  - the marker names the code: fitq_t6 has the same tile width;
  - search: the torch reference beam against the goldens and against an exhaustive small-beam model of its rule; with
    CUDA, the fused kernel and the pmsplit kernels against the torch reference on random and adversarial tiles.
"""
import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q as S


GOLD = json.loads((Path(__file__).parent / "data" / "fitq" / "mc_fitq_q4k6_golden.json").read_text())
CODE = F.Q4K6
M32 = 0xFFFFFFFF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
NIB = 0x0F0F0F0F


def _arr(b64, dtype, shape):
    return torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype=dtype).copy()).reshape(shape)


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _decode_mc_tile(T):
    """The tile's 256 codes from its 48 words in MC order: nibble by nibble, no SWAR."""
    q = []
    for t in range(64):
        j, i = t >> 2, t & 3
        x = (((T[3 * ((j - 1) & 15)] << 32) | T[3 * j]) >> (8 * (3 - i))) & M32
        A, B = (x * K0[i]) & M32, (x * K1[i]) & M32
        fine = T[3 * j + 1 + (i >> 1)]
        for v in range(4):
            c = sum((w >> (8 * v + s)) & 15 for w in (A, B) for s in (0, 4))
            q.append(3 * c + 4 * ((fine >> (8 * v + 4 * (i & 1))) & 15))
    return q


def _decode_stream(words):
    """The codes from the FITQ stream order (16 coarse, then 32 fine words): step t's window is the 32 coarse bits
    that end before bit 8 (t + 1), most significant bit first, around the ring; then the code's SWAR form
    c = (A - 15 ((A >> 4) & m)) + (B - 15 ((B >> 4) & m)), r = 3 c + 4 f."""
    bits = [(words[k >> 5] >> (31 - (k & 31))) & 1 for k in range(512)]
    q = []
    for t in range(64):
        x = 0
        for k in range(8 * (t + 1) - 32, 8 * (t + 1)):
            x = (x << 1) | bits[k % 512]
        A, B = (x * K0[t & 3]) & M32, (x * K1[t & 3]) & M32
        c = ((A - 15 * ((A >> 4) & NIB)) + (B - 15 * ((B >> 4) & NIB))) & M32
        r = 3 * c + 4 * ((words[16 + (t >> 1)] >> (4 * (t & 1))) & NIB)
        q += [(r >> (8 * v)) & 255 for v in range(4)]
    return q


def _golden_tiles():
    d = GOLD["decode"]
    tk, tn, width = d["shape"]
    return (_arr(d["trellis_i16_b64"], np.int16, (tk, tn, width)), _arr(d["q_u8_b64"], np.uint8, (tk, tn, 256)),
            _arr(d["srow_f16_b64"], np.float16, (16 * tn,)), _arr(d["rotated_f32_b64"], np.float32, (16 * tk, 16 * tn)))


def test_the_code_and_its_golden_header():
    assert (CODE.name, CODE.code_id, CODE.bits, CODE.rate, CODE.tile_width, CODE.words) == ("fitq_q4k6", 1046, 6, 6, 96, 48)
    assert (CODE.coarse, CODE.f_bits, CODE.sc, CODE.delta, CODE.centre, CODE.unit_bits) == ("q4", 4, 3, 4, 120.0, 0x3D116618)
    assert CODE.unit == _f32(0x3D116618) and CODE.centre == (3 * 60 + 4 * 15) / 2
    assert (GOLD["code"], GOLD["marker"], GOLD["centre"], GOLD["unit_f32_hex"]) == ("fitq_q4k6", 1046, 120.0, "3D116618")


def test_decode_matches_both_scalar_decoders():
    trellis, q, _, _ = _golden_tiles()
    words = trellis.contiguous().view(torch.int32).to(torch.int64) & M32
    stream = F.deinterleave_words(words, CODE)
    assert stream[0, 0].tolist() == [int(w, 16) for w in GOLD["decode"]["fitq_words_tile0_hex"]]
    for a in range(trellis.shape[0]):
        for b in range(trellis.shape[1]):
            want = q[a, b].tolist()
            assert _decode_mc_tile(words[a, b].tolist()) == want
            assert _decode_stream(stream[a, b].tolist()) == want
    assert torch.equal(F.decode_tiles(trellis, CODE), q.to(torch.int16))
    # The goldens reach both ends of the range (no carry between lanes at 240). Byte lane 0 takes its coarse value from
    # the step's own 8 bits alone; over all 4 phases c = 57 .. 60 never occurs there.
    lanes = q.reshape(-1, 4)
    assert lanes.amin(0).tolist() == [0] * 4 and lanes.amax(0).tolist() == [228, 240, 240, 240]
    lane0 = torch.stack([S.coarse_word(torch.arange(256), ph, "q4") & 0xFF for ph in range(4)])
    assert int(lane0.max()) == 56
    assert bool((q[0, 1] == 0).all())


def test_rotated_matrix_value_arithmetic():
    trellis, q, srow, rotated = _golden_tiles()
    got = F.reconstruct_rotated(trellis, srow, CODE)
    assert torch.equal(got.view(torch.int32), rotated.view(torch.int32))
    unit = np.float32(_f32(0x3D116618))
    for p in range(0, 256, 7):                                   # docs/exl3-fitq-layout.md 3.1 and 4
        b, a, qq, nn, m = p >> 5, (p >> 3) & 3, (p >> 2) & 1, (p >> 1) & 1, p & 1
        row, col = 16 * 2 + 8 * nn + 2 * a + m, 16 * 3 + 8 * qq + b
        want = np.float32(np.float32(np.float32(int(q[2, 3, p])) - np.float32(120.0)) * unit) * np.float32(float(srow[col]))
        assert float(got[row, col]) == float(want)


def test_the_marker_names_the_code_not_the_width():
    trellis, _, srow, _ = _golden_tiles()
    tensors = {"trellis": trellis, "suh": torch.ones(1, 128, dtype=torch.float16), "svh": torch.ones(1, 128, dtype=torch.float16),
               "fitq": torch.tensor(1046, dtype=torch.int32), "fitq_srow": srow}
    assert F.validate_fitq_tensors(tensors) is F.Q4K6
    assert F.validate_fitq_tensors(tensors, declared="fitq_q4k6") is F.Q4K6
    with pytest.raises(ValueError, match="disagrees"):
        F.validate_fitq_tensors(tensors, declared="fitq_t6")
    t6 = {**tensors, "fitq": torch.tensor(6, dtype=torch.int32)}
    assert F.validate_fitq_tensors(t6) is F.T6
    assert not torch.equal(F.reconstruct_fitq_tensors(tensors), F.reconstruct_fitq_tensors(t6))
    with pytest.raises(ValueError, match="96-int16 tiles"):
        F.validate_fitq_tensors({**tensors, "trellis": trellis[..., :64]})
    meta = {**tensors, "fitq": torch.empty((), dtype=torch.int32, device="meta")}
    for name, code in (("fitq_q4k6", F.Q4K6), ("fitq_t6", F.T6)):
        assert F.validate_fitq_tensors(meta, allow_meta=True, declared=name) is code
    with pytest.raises(ValueError, match="cannot name the code"):
        F.validate_fitq_tensors(meta, allow_meta=True)


def test_published_t6_metadata_names_its_code():
    """Storage records copied from the K6 views of published packages name fitq_t6, not the code the codebook writes at 6
    bits now. They state no rotation, so they are refused as they are; with the widths of their flat sign records (128)
    they read as t6, and the stored marker decides once it is materialized."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    packages = json.loads((Path(__file__).parent / "data" / "fitq" / "published_t6_storage.json").read_text())
    assert len(packages) == 3
    for package in packages.values():
        for name, published in package["tensor_storage"].items():
            (inputs,), (outputs,) = (published["stored_tensors"][f"{name}.{key}"]["shape"] for key in ("suh", "svh"))
            stored = {key: dict(value) for key, value in published["stored_tensors"].items()}
            stored[f"{name}.suh"]["shape"], stored[f"{name}.svh"]["shape"] = [inputs // 128, 128], [outputs // 128, 128]
            record = dict(published, stored_tensors=stored, rotation={"input": 128, "output": 128})
            for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
                with pytest.raises(ValueError, match="FITQ format 1 .* is not read here"):
                    cls(in_features=inputs, out_features=outputs, name=name, tensor_storage=published).tensor_storage_entry()
                shell = cls(in_features=inputs, out_features=outputs, name=name, tensor_storage=record)
                entry = shell.tensor_storage_entry()
                assert (entry["codebook"], entry["bits_per_weight"]) == ("fitq_t6", 6)
                assert entry["stored_tensors"] == stored
                shell.fitq = torch.tensor(6, dtype=torch.int32)
                assert shell.tensor_storage_entry()["codebook"] == "fitq_t6"
                shell.fitq = torch.tensor(1046, dtype=torch.int32)
                with pytest.raises(ValueError, match="disagrees with the declared code fitq_t6"):
                    shell.tensor_storage_entry()


def test_the_codebook_writes_q4k6_and_t6_needs_its_table():
    assert F.FITQP_CODES[6] is F.Q4K6 and F.T6_CODES == {6: F.T6}
    assert F.code_for_width(6) is F.Q4K6 and F.code_for_width(6, F.T6_CODES) is F.T6
    with pytest.raises(ValueError):
        F.code_for_width(4, F.T6_CODES)


def _plain_beam_pass(x, start, end, keep):
    """One beam pass of one tile in plain Python: every step keeps the `keep` successor groups (low 24 state bits) with
    the smallest (cost, group), a group's cost being the minimum over the kept groups that reach it, the earliest in the
    beam on ties; with an end group only the last four steps that lead into it are closed, the smallest (cost, beam
    index, symbol) winning. Costs are fp32: per value the smallest squared error over the fine codes."""
    f32, unit = np.float32, float(CODE.unit)

    def table(xv):
        tab = []
        for c in range(61):
            errs = [f32(f32(float(xv) - (3 * c + 4 * f - 120.0) * unit) ** 2) for f in range(16)]
            tab.append(min(errs))
        return tab

    tabs = [[table(x[t][v]) for v in range(4)] for t in range(64)]

    def err(state, t):
        A, B = (state * K0[t & 3]) & M32, (state * K1[t & 3]) & M32
        e = None
        for v in range(4):
            c = sum((w >> (8 * v + s)) & 15 for w in (A, B) for s in (0, 4))
            e = tabs[t][v][c] if e is None else f32(e + tabs[t][v][c])
        return e

    beam = [(f32(0.0), start, ())]
    for t in range(60 if end is not None else 64):
        best = {}
        for cost, g, path in beam:
            for s in range(256):
                state = ((g << 8) | s) & M32
                total, u = f32(cost + err(state, t)), state & 0xFFFFFF
                if u not in best or total < best[u][0]:
                    best[u] = (total, u, path + (s,))
        beam = sorted(best.values(), key=lambda e: (e[0], e[1]))[:keep]
    if end is not None:
        tail = [(end >> 16) & 255, (end >> 8) & 255, end & 255]
        closed = []
        for j, (cost, g, path) in enumerate(beam):
            for s in range(256):
                state, total = g, cost
                for i, sym in enumerate([s] + tail):
                    state = ((state << 8) | sym) & M32
                    total = f32(total + err(state, 60 + i))
                closed.append((total, j, s, path + (s, *tail)))
        path = min(closed)[3]
    else:
        path = beam[0][2]
    states, g = [], start
    for s in path:
        states.append(((g << 8) | s) & M32)
        g = states[-1] & 0xFFFFFF
    return states


@pytest.mark.parametrize("kind", ["random", "levels"])
def test_reference_beam_follows_the_rule(kind):
    """The torch reference, both passes, against the rule written out in plain Python (beam 6)."""
    g = torch.Generator().manual_seed(847)
    x = torch.randn(64, 4, generator=g)
    if kind == "levels":                                         # exact levels: many equal costs
        x = (torch.round(x / CODE.unit / 4) * 4 * CODE.unit).float()
    rolled = torch.roll(x, 32, dims=0)
    first = _plain_beam_pass(rolled.numpy(), 0, None, 6)
    overlap = first[32] >> 8
    want = _plain_beam_pass(x.numpy(), overlap, overlap, 6)
    got = F.encode_tiles(x[None], CODE, 6)[0]
    assert (got & M32).tolist() == want


@pytest.mark.parametrize("keep", [64, 1024])
def test_reference_beam_matches_golden_and_packs(keep):
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    states = F.encode_tiles(X, CODE, keep)
    assert torch.equal(states, _arr(GOLD["encode"][f"keep{keep}"], np.int64, (-1, 64)))
    assert F.check_tailbiting(states)
    q = F.states_to_qbytes(states, CODE)
    tile = F._words_to_trellis(F.interleave_words(F.states_to_fitq_words(states, CODE), CODE))
    assert torch.equal(F.decode_tiles(tile, CODE).to(torch.uint8).reshape(-1, 64, 4), q)
    # The fine nibbles are the best ones for the chosen coarse values.
    c = q.to(torch.int64) - 4 * torch.stack([(states >> (32 + 4 * v)) & 15 for v in range(4)], -1)
    levels = (c[..., None] + 4 * torch.arange(16) - 120).float() * CODE.unit
    best = (X[..., None] - levels).square().amin(-1)
    assert torch.allclose((X - F.qbytes_to_values(q, CODE)).square(), best, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------------------------- CUDA encoders
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _torch_reference(X, keep):
    """The torch reference beam on X's device (`encode_tiles` runs the kernels on CUDA tensors)."""
    out = []
    for x in X.split(max(1, (1 << 16) // keep)):
        zero = torch.zeros(len(x), dtype=torch.int64, device=x.device)
        first = F._beam_pass_torch(torch.roll(x, 32, dims=1).contiguous(), zero, None, CODE, keep, True)
        overlap = ((first[:, 32] & M32) >> 8) & 0xFFFFFF
        out.append(F._beam_pass_torch(x.contiguous(), overlap, overlap, CODE, keep, True))
    return torch.cat(out)


def _stress_targets():
    """Ties (constant tiles, exact levels, level midpoints and their neighbours, repeated rows), both ends of the range and
    far beyond, tiny and huge magnitudes, one large value among small ones."""
    g = torch.Generator().manual_seed(20261216)
    q = torch.randint(0, 241, (64, 4), generator=g).double()
    levels = ((q - 120) * CODE.unit).float()
    mid = ((q.clamp_max(239) + 0.5 - 120) * CODE.unit).float()
    up, down = torch.full((64, 4), 9.0), torch.full((64, 4), -9.0)
    top = torch.full((64, 4), 120 * CODE.unit)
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
@pytest.mark.parametrize("keep", [1, 3, 33, 64, 512, 1024, 1025, 2048])
def test_cuda_encoders_equal_the_torch_reference(keep):
    g = torch.Generator().manual_seed(20261217 + keep)
    X = torch.cat([_stress_targets(), torch.randn(24, 64, 4, generator=g)]).cuda()
    want = _torch_reference(X, keep)
    assert torch.equal(F.encode_tiles(X, CODE, keep), want)                                # the fused kernel
    assert torch.equal(F._encode_two_pass(X, CODE, keep, False, True), want)               # its retry kernel
    if keep in (64, 1024):
        assert torch.equal(F.encode_tiles(X, CODE, keep, reference=True), want)            # the unpruned kernel
        assert torch.equal(F.encode_tiles(_arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda(), CODE, keep).cpu(),
                           _arr(GOLD["encode"][f"keep{keep}"], np.int64, (-1, 64)))
    assert F.check_tailbiting(want)


@cuda
def test_cuda_q4k6_is_not_t6_on_the_same_kernel():
    X = torch.randn(4, 64, 4, generator=torch.Generator().manual_seed(1)).cuda()
    assert not torch.equal(F.encode_tiles(X, CODE, 64), F.encode_tiles(X, F.T6, 64))


@cuda
@pytest.mark.parametrize("keep", [1024, 2048])
def test_cuda_persistent_batch_equals_the_torch_reference(keep):
    """More tiles than resident blocks, so that every block encodes several tiles with stale shared memory."""
    B = 2 * torch.cuda.get_device_properties(0).multi_processor_count + 136
    X = torch.randn(B, 64, 4, generator=torch.Generator().manual_seed(20261218)).cuda()
    X[::9] = _stress_targets().cuda().repeat(B // 100 + 1, 1, 1)[:len(X[::9])]
    states = F.encode_tiles_batch(X, CODE, keep, segments=[100, B - 100])
    pick = torch.cat([torch.arange(0, B, 9), torch.arange(1, B, 9)]).cuda()
    assert torch.equal(states[pick], _torch_reference(X[pick], keep))
    assert torch.equal(states, torch.cat([F._encode_two_pass(x, CODE, keep, False, True) for x in X.split(128)]))


@cuda
@pytest.mark.parametrize("keep", [512, 2048])
def test_cuda_retry_and_non_finite_targets(keep):
    X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(20261219)).cuda()
    X[5, 11, 2] = 2e15                                    # beyond the fused kernel's range, squares still finite
    states, retry = F._ext().fitq_encode_tiles(X, CODE.qmode, CODE.f_bits, CODE.sc, CODE.delta, keep, F._FV_CPU, CODE.centre,
                                               CODE.unit)
    assert retry.tolist() == [5]
    assert torch.equal(F.encode_tiles(X, CODE, keep), _torch_reference(X, keep))
    X[5, 11, 2] = 1e20                                    # its square overflows
    with pytest.raises(RuntimeError, match=r"sequence 5\b"):
        F.encode_tiles(X, CODE, keep)
    for bad in (float("nan"), float("inf"), float("-inf")):
        X[5, 11, 2] = bad
        with pytest.raises(RuntimeError, match="non-finite"):
            F.encode_tiles(X, CODE, keep)


@cuda
@pytest.mark.parametrize("keep", [1024, 2048])
def test_cuda_fused_ldlq_equals_the_tile_encoder(keep):
    """One launch per 16-row block (load, encode, decode, pack) against the encoder, the torch decoder and packer."""
    g = torch.Generator().manual_seed(20261220)
    n = 256 if keep == 2048 else 16 * (2 * torch.cuda.get_device_properties(0).multi_processor_count + 64)
    W = (torch.randn(128, n, generator=g) * 0.05).cuda()
    L = torch.tril(torch.randn(128, 128, generator=g) * 0.01, diagonal=-1).cuda()
    want = F._ldlq_split_impl(W, L, CODE, keep, direct_trellis=True, use_beam=False)
    for direct in (True, False):
        q, packed, srow = F._ldlq_split_impl(W, L, CODE, keep, direct_trellis=direct, use_beam=True)
        trellis = packed if direct else F._words_to_trellis(packed)
        assert torch.equal(trellis, want[1]) and torch.equal(q.view(torch.int32), want[0].view(torch.int32))
        assert torch.equal(F.reconstruct_rotated(trellis, srow.half(), CODE).view(torch.int32), q.view(torch.int32))
    pair = F._ldlq_split_batch([W, W * 2], [L, L], CODE, keep)
    assert all(torch.equal(a, b) for a, b in zip(pair[0], want))


@cuda
def test_cuda_quantize_stores_and_decodes():
    g = torch.Generator().manual_seed(20261221)
    W = torch.randn(192, 256, generator=g) * 0.05
    x = torch.randn(1024, 256, generator=g)
    raw = {"H": x.T @ x, "count": 1024}
    packed, metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, 6, rotation=(128, 128), device="cuda:0")
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is CODE and int(tensors["fitq"]) == 1046
    assert metrics["p"]["codebook"] == "fitq_q4k6" and metrics["p"]["hessian_metric_status"] == "ok"
    out = F.reconstruct_fitq_tensors(tensors)[:, :192].T
    assert float((out - W).square().sum() / W.square().sum()) < 6e-4
