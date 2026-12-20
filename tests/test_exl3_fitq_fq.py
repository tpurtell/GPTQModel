# SPDX-License-Identifier: Apache-2.0
#
# The value functions and fine-word rule below are FITQ 2.0's (FORMAT_2_DEV.md sections 2.1 and 3, FITQ project by
# Morrowmake, Apache-2.0), written out one step at a time on plain integers.
"""FITQ 2.0's 2- and 3-bit codes fq2 (marker 2020) and fq3 (2030), and the 2.0 identity of every FITQp code.

  - every FITQp code is the FITQ 2.0 code of its width with 2.0's canonical unit and centre (FORMAT_2_DEV.md section 2);
  - a decoder written from the 2.0 text (its subtracting form of the value functions, the planar 1-bit fine words)
    agrees with the fork's decoder on random, edge and golden tiles;
  - with CUDA, the fused encoders equal the torch reference on tiles of real expert matrices (set FITQ_REAL_MATRICES to
    a directory holding layer0-experts.safetensors: `<expert>.<projection>.weight` BF16 matrices).
The search, LDLQ and quantize tests of both codes run with the other stream-order codes in test_exl3_fitq_stream.py.
"""
import os
import struct
from pathlib import Path

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S


M32 = 0xFFFFFFFF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# FITQ 2.0 (FORMAT_2_DEV.md section 2): width -> (2.0 name, value function, L, kS_c, f_bits, sc, delta, centre, unit bits)
FITQ_2_0 = {
    0.5: ("fq0p5", "lin", 32, 8, 0, 1, 0, 1.5, 0x3F40BFF2),
    0.75: ("fq0p75", "tern", 32, 12, 0, 1, 0, 1.0, 0x3FA43882),
    1: ("fq1", "u4", 32, 8, 0, 1, 0, 7.5, 0x3E56958A),
    1.25: ("fq1p25", "q2", 32, 10, 0, 1, 0, 15.0, 0x3E18AD25),
    1.5: ("fq1p5", "q2", 32, 12, 0, 1, 0, 15.0, 0x3E19EED5),
    1.75: ("fq1p75", "q2", 32, 7, 0, 1, 0, 15.0, 0x3E24ED9B),
    2: ("fq2", "q3", 32, 8, 0, 1, 0, 22.5, 0x3E004030),
    2.5: ("fq2p5", "q3", 32, 10, 0, 1, 0, 22.5, 0x3E05617A),
    3: ("fq3", "q2", 32, 8, 1, 1, 8, 19.0, 0x3E18A01C),
    3.5: ("fq3p5", "q2", 24, 6, 2, 1, 4, 21.0, 0x3E14F4B8),
    4: ("fq4", "q3", 32, 8, 2, 1, 4, 28.5, 0x3DF62ACF),
    4.5: ("fq4p5", "q3", 32, 10, 2, 1, 4, 28.5, 0x3DFCE181),
    5: ("fq5", "q3", 32, 8, 3, 4, 7, 114.5, 0x3D073D59),
    5.5: ("fq5p5", "q3", 24, 6, 4, 3, 4, 97.5, 0x3D1DDC2B),
    6: ("fq6", "q4", 32, 8, 4, 3, 4, 120.0, 0x3D116618),
}
FQ = [F.FQ2, F.FQ3]
fq = pytest.mark.parametrize("code", FQ, ids=lambda code: code.name)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


@pytest.mark.parametrize("bits", sorted(FITQ_2_0))
def test_every_fitqp_code_is_the_fitq_2_0_code_of_its_width(bits):
    """The marker fixes unit and centre: the MC format stores no unit, and each is 2.0's canonical default."""
    name, coarse, L, kS, f_bits, sc, delta, centre, unit = FITQ_2_0[bits]
    code = F.FITQP_CODES[bits]
    assert (code.coarse, code.f_bits, code.sc, code.delta, code.centre, code.unit_bits) == (coarse, f_bits, sc, delta,
                                                                                          centre, unit)
    assert code.unit == _f32(unit)
    if isinstance(code, S.StreamCode):
        assert (code.L, code.kS) == (L, kS)
    else:                                                   # t4 and q4k6: the split trellis of 32-bit windows, 8 bits a step
        assert (L, kS) == (32, 8)
    assert F.FITQP_CODES[8] is F.PLAIN8 and sorted(F.FITQP_CODES) == sorted(FITQ_2_0) + [8]


def test_fq2_and_fq3_markers_and_tiles():
    assert (F.FQ2.name, F.FQ2.code_id, F.FQ2.tile_width, F.FQ2.coarse_words, F.FQ2.words) == ("fitq_fq2", 2020, 32, 16, 16)
    assert (F.FQ3.name, F.FQ3.code_id, F.FQ3.tile_width, F.FQ3.coarse_words, F.FQ3.words) == ("fitq_fq3", 2030, 48, 16, 24)
    assert F.code_of_id(2020) is F.FQ2 and F.code_of_id(2030) is F.FQ3
    assert S._kernel(F.FQ2) == S._kernel(F.FQ3) == "split"


def _value_word(x, t, coarse):
    """FORMAT_2_DEV.md 2.1: Q2 / Q3 in their subtracting form."""
    A, B = (x * K0[t & 3]) & M32, (x * K1[t & 3]) & M32
    q2 = (A - 15 * ((A >> 4) & 0x0F0F0F0F)) & M32
    return q2 if coarse == "q2" else (q2 + (B & 0x0F0F0F0F)) & M32


def _decode_2_0(words, code):
    """One ring of 64 steps as FORMAT_2_DEV.md 3 stores it: W_c coarse words read most significant bit first, then the
    planar fine words. Step t's state is the L coarse bits that end before bit kS (t + 1) of the ring."""
    kS, L, wc = code.kS, code.L, 2 * code.kS
    ring = 0
    for word in words[:wc]:
        ring = (ring << 32) | word
    size = 32 * wc
    twice = ring << size | ring                      # the ring twice: a window may reach back over its start
    q = []
    for t in range(64):
        x = (twice >> (size - kS * (t + 1))) & ((1 << L) - 1)
        cw = _value_word(x, t, code.coarse)
        fw = 0 if code.f_bits == 0 else (words[wc + (t >> 3)] >> (t & 7)) & 0x01010101     # f_bits 1: 8 steps a word
        r = code.sc * cw + code.delta * fw
        q += [(r >> (8 * v)) & 0xFF for v in range(4)]
    return q


@fq
def test_the_fork_decodes_like_the_2_0_text(code):
    g = torch.Generator().manual_seed(code.code_id)
    words = torch.randint(0, 1 << 32, (6, code.words), generator=g, dtype=torch.int64)
    words[0], words[1] = 0, M32
    words[2, :code.coarse_words] = 0                                                     # fine bits alone
    got = F.decode_tiles(F._words_to_trellis(words), code)
    for w, q in zip(words.tolist(), got.tolist()):
        assert _decode_2_0(w, code) == q
    assert got[0].tolist() == [0] * 256 and int(got.max()) <= 2 * code.centre


@fq
def test_fq_quantize_stores_its_marker_and_fp32_row_scales(code):
    g = torch.Generator().manual_seed(7)
    k = n = 128
    acts = torch.randn(1024, k, generator=g) * torch.logspace(-1, 0.5, k)
    raw = {"p": {"H": acts.T @ acts, "count": 1024}}
    packed, _ = F.quantize_fitq_layer({"p": torch.randn(n, k, generator=g) * 0.02}, raw, code.rate,
                                      rotation=(128, 128), device="cpu", keep=16)
    tensors = {key.split(".", 1)[1]: value for key, value in packed.items()}
    assert int(tensors["fitq"]) == code.code_id and tensors["trellis"].shape[-1] == code.tile_width
    assert tensors["fitq_srow"].dtype == torch.float32 and F.validate_fitq_tensors(tensors) is code


def _real_tiles(count):
    """Encoder targets of real expert matrices: each Hadamard-rotated, in units of its row scale, cut into tiles."""
    from safetensors import safe_open

    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import preapply_had_l, preapply_had_r

    root = os.environ.get("FITQ_REAL_MATRICES")
    if not root:
        pytest.skip("FITQ_REAL_MATRICES names no real-matrix capture")
    tiles = []
    with safe_open(str(Path(root) / "layer0-experts.safetensors"), framework="pt", device="cpu") as data:
        for name in sorted(key for key in data.keys() if key.endswith(".weight")):
            weight = data.get_tensor(name).float().T.contiguous().cuda()           # [in, out]
            rotated = preapply_had_r(preapply_had_l(weight, 128), 128)
            block = rotated[:64] / F.rms_row_scale(rotated)
            tiles.append(F._tile(block).reshape(-1, 64, 4)[:count])
    return torch.cat(tiles).contiguous()


@cuda
@fq
@pytest.mark.parametrize("keep", [512, 1024, 2048])
def test_cuda_equals_the_torch_reference_on_real_tiles(code, keep):
    X = _real_tiles(128 if keep == 2048 else 256)
    fast = S.encode_tiles(X, code, keep)
    assert torch.equal(fast, S.encode_tiles(X, code, keep, reference=True))
    assert S.check_tailbiting(fast, code)


@cuda
@fq
def test_cuda_takes_non_contiguous_targets(code):
    g = torch.Generator().manual_seed(code.code_id + 1)
    sliced = torch.randn(16, 64, 4, generator=g).cuda()[::2]
    transposed = torch.randn(64, 8, 4, generator=g).cuda().transpose(0, 1)
    for X in (sliced, transposed):
        assert not X.is_contiguous()
        assert torch.equal(S.encode_tiles(X, code, 128), S.encode_tiles(X.contiguous(), code, 128, reference=True))


@cuda
def test_cuda_split_kernel_is_thread_safe():
    """Eight threads encode fq2, fq3 and q3k5 (all on the split kernel) at once, on one stream and on their own."""
    import threading

    codes = [(F.FQ2, F.FQ3, F.Q3K5)[i % 3] for i in range(8)]
    inputs, refs = [], []
    for t, code in enumerate(codes):
        X = torch.randn(16, 64, 4, generator=torch.Generator().manual_seed(7520 + t)).cuda()
        if t == 1:
            X[3, 5, 1] = 2e15                                       # a retried tile among normal ones
        inputs.append(X)
        refs.append(S.encode_tiles(X, code, 256))
    torch.cuda.synchronize()
    for own_stream in (False, True):
        barrier, errors = threading.Barrier(len(codes)), []

        def worker(i):
            try:
                torch.cuda.set_device(0)
                stream = torch.cuda.Stream(device=0) if own_stream else torch.cuda.current_stream(0)
                barrier.wait()
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        assert torch.equal(S.encode_tiles(inputs[i], codes[i], 256), refs[i])
                stream.synchronize()
            except BaseException as exc:                            # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(codes))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, f"own_stream={own_stream}: {errors!r}"


SPLIT = [code for code in (F.FQ2, F.FQ3, F.Q3K5) if S._kernel(code) == "split"]
split = pytest.mark.parametrize("code", SPLIT, ids=lambda code: code.name)


class _UnsettledFirstTile:
    """The split kernel's block LDLQ, except that tile 0 of the first block it encodes is left as the kernel leaves a tile
    it did not settle: status bit 1, and neither its weights nor its error written (NaN here, as reused memory may hold).
    The blocks after it take that error as feedback, so their targets are not finite and the kernel adds bit 0."""

    def __init__(self, ext):
        self.ext, self.calls, self.flags = ext, 0, None

    def __getattr__(self, name):
        return getattr(self.ext, name)

    def fitq_split_encode_ldlq_block(self, b_w, comp, srow, q_out, diff_out, states_out, status, *args):
        self.ext.fitq_split_encode_ldlq_block(b_w, comp, srow, q_out, diff_out, states_out, status, *args)
        if self.calls == 0:
            q_out[:, :16] = float("nan")
            diff_out[:, :16] = float("nan")
            status.bitwise_or_(2)
        self.calls += 1
        self.flags = int(status.item())


def _ldlq_case(seed):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(256, 128, generator=g) * 0.05).cuda()
    L = torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda()
    return W, L


@cuda
@split
def test_cuda_block_ldlq_redoes_an_unsettled_tile_from_its_inputs(code, monkeypatch):
    """Status 3 (an unsettled tile, then targets made non-finite by its unwritten error) is not a non-finite input: the
    matrix is redone on the reference search, and comes out exactly as the reference LDLQ."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q

    W, L = _ldlq_case(code.code_id)
    want = S.ldlq_many([W], [L], code, 256, reference=True)[0]
    proxy = _UnsettledFirstTile(fitq_q._ext())
    monkeypatch.setattr(fitq_q, "_ext", lambda: proxy)
    got = S.ldlq_many([W], [L], code, 256)[0]
    assert proxy.calls == 256 // 16 and proxy.flags == 3
    for a, b in zip(got, want):
        assert torch.equal(a.view(torch.int32) if a.is_floating_point() else a,
                           b.view(torch.int32) if b.is_floating_point() else b)


@cuda
@split
@pytest.mark.parametrize("unsettled", [False, True])
def test_cuda_block_ldlq_still_rejects_non_finite_targets(code, unsettled, monkeypatch):
    """A non-finite target is rejected by the kernel alone (status 1) and by the reference search the matrix is redone on
    when a tile is also unsettled (status 3)."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q

    W, L = _ldlq_case(code.code_id + 1)
    L[200, 3] = float("nan")                                      # the weights are checked before; this reaches the targets
    if unsettled:
        proxy = _UnsettledFirstTile(fitq_q._ext())
        monkeypatch.setattr(fitq_q, "_ext", lambda: proxy)
    with pytest.raises(RuntimeError, match="non-finite targets"):
        S.ldlq_many([W], [L], code, 256)
    if unsettled:
        assert proxy.flags == 3
