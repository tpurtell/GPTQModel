# SPDX-License-Identifier: Apache-2.0
"""MC-FITQ: FITQ t4 / t6 / plain8 as an EXL3 codebook (docs/exl3-fitq-layout.md).

Bit-exact checks against FITQ's own references:
  - decode: the normative test vectors of FITQ FORMAT.md 6.8 (t4, t6) and the value arithmetic of 6.7 / 5.2;
  - encode t4 / t6: states of the FITQ pmsplit reference kernel (tests/data/fitq/mc_fitq_golden.json, made by
    tests/data/fitq/make_golden.py on a GB10), reproduced by the CPU encoder and, with CUDA, by both kernels;
  - encode plain8: codes and row scales of FITQ's Plain8Quantizer with and without its LDLQ.
Plus the tile layout against an independent scalar decoder written from the spec, and a round trip of the
whole quantizer on a random 256 x 256 matrix with a synthetic Hessian.
"""
import base64
import json
import math
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F


GOLD = json.loads((Path(__file__).parent / "data" / "fitq" / "mc_fitq_golden.json").read_text())
M32 = 0xFFFFFFFF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# FITQ FORMAT.md 6.8 (stream = xorshift32 from 0x12345678; unit bits; s_row bits 0x3555).
# The Q3 split codes of these vectors and goldens; at 6 bits the codebook writes fitq_q4k6 (test_exl3_fitq_q4k6.py).
SPLIT_CODES = {4: F.T4, 6: F.T6}
SPEC_VECTORS = {
    4: dict(unit=0x3DF62ACF, total=7444, check=0x000E8E63,
            q64=[32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
                 36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
                 25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
                 17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13],
            w8=[0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092]),
    6: dict(unit=0x3D16A4F8, total=29236, check=0x0038D490,
            q64=[102, 110, 116, 167, 91, 120, 156, 160, 107, 121, 118, 98, 131, 118, 119, 150,
                 155, 77, 98, 121, 136, 92, 124, 154, 64, 154, 120, 60, 99, 169, 108, 64,
                 129, 150, 148, 127, 57, 81, 111, 78, 130, 140, 109, 90, 153, 133, 138, 182,
                 104, 113, 113, 135, 56, 94, 73, 86, 111, 187, 149, 177, 118, 138, 88, 72],
            w8=[0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF]),
}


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


def _spec_decode_tile(T, bits):
    """Scalar decoder written from docs/exl3-fitq-layout.md section 3.2 (MC word order)."""
    q = []
    step = 2 if bits == 4 else 3
    for t in range(64):
        j, i = t >> 2, t & 3
        C, P = T[step * j], T[step * ((j - 1) & 15)]
        x = (((P << 32) | C) >> (8 * (3 - i))) & M32
        A, B = (x * K0[i]) & M32, (x * K1[i]) & M32
        c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)
        if bits == 4:
            r = c + 4 * ((T[2 * j + 1] >> (2 * i)) & 0x03030303)
        else:
            r = 4 * c + 3 * ((T[3 * j + 1 + (i >> 1)] >> (4 * (i & 1))) & 0x0F0F0F0F)
        q += [(r >> (8 * v)) & 255 for v in range(4)]
    return q


@pytest.mark.parametrize("bits", [4, 6])
def test_decode_matches_fitq_spec_vectors(bits):
    vec, code = SPEC_VECTORS[bits], SPLIT_CODES[bits]
    words = torch.tensor(_xorshift(8 * bits), dtype=torch.int64)
    q = F.decode_fitq_words(words, code).tolist()
    assert q[:64] == vec["q64"]
    assert sum(q) == vec["total"]
    assert sum((p + 1) * v for p, v in enumerate(q)) & M32 == vec["check"]
    assert code.unit_bits == vec["unit"]
    assert struct.unpack("<I", struct.pack("<f", code.unit))[0] == vec["unit"]
    # 6.7 value arithmetic with the vector's fp16 row scale, bit for bit
    s = torch.tensor([0x3555], dtype=torch.int16).view(torch.float16).float()
    w = F.qbytes_to_values(torch.tensor(q[:8], dtype=torch.uint8), code) * s
    assert [b & M32 for b in w.view(torch.int32).tolist()] == vec["w8"]


@pytest.mark.parametrize("bits", [4, 6])
def test_mc_tile_layout_matches_spec_decoder(bits):
    code = SPLIT_CODES[bits]
    gold = GOLD["decode"][code.name]
    tile = _arr(gold["tile_int16_b64"], np.int16)
    assert tile.numel() == 16 * bits
    words = [int(w, 16) for w in gold["fitq_words_hex"]]
    assert words == _xorshift(8 * bits)
    T = [w & M32 for w in tile.view(torch.int32).to(torch.int64).tolist()]
    # interleave: t4 T[2j]=C[j], T[2j+1]=F[j]; t6 T[3j]=C[j], T[3j+1]=F[2j], T[3j+2]=F[2j+1]
    for j in range(16):
        if bits == 4:
            assert (T[2 * j], T[2 * j + 1]) == (words[j], words[16 + j])
        else:
            assert (T[3 * j], T[3 * j + 1], T[3 * j + 2]) == (words[j], words[16 + 2 * j], words[17 + 2 * j])
    expected = _arr(gold["q_u8_b64"], np.uint8).tolist()
    assert _spec_decode_tile(T, bits) == expected
    assert F.decode_tiles(tile, code).tolist() == expected
    g = torch.Generator().manual_seed(bits)
    rnd = torch.randint(-32768, 32768, (3, 5, 16 * bits), generator=g).to(torch.int16)
    dec = F.decode_tiles(rnd, code)
    for a in range(3):
        for b in range(5):
            Tr = [w & M32 for w in rnd[a, b].view(torch.int32).to(torch.int64).tolist()]
            assert dec[a, b].tolist() == _spec_decode_tile(Tr, bits)


def test_plain8_tile_and_value_arithmetic():
    gold = GOLD["decode"]["fitq_plain8"]
    tile = _arr(gold["tile_int16_b64"], np.int16)
    q = F.decode_tiles(tile, F.PLAIN8)
    assert q.tolist() == _arr(gold["q_i16_b64"], np.int16).tolist()
    assert q.tolist() == [b - 128 for b in tile.numpy().tobytes()]   # byte p of the tile is value p
    srow = torch.tensor([0x3555] * 16, dtype=torch.int16).view(torch.float16)
    w = F.reconstruct_rotated(tile.reshape(1, 1, 128), srow, F.PLAIN8)
    s = float(srow[0])
    perm = F._untile(torch.arange(256).reshape(1, 1, 256))
    expect = torch.tensor([np.float32(s) * np.float32(v) for v in q.tolist()], dtype=torch.float32)[perm]
    assert torch.equal(w.view(torch.int32), expect.view(torch.int32))


def test_tile_order_is_tensor_core_perm():
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import tensor_core_perm, tile_core_permute

    rows = torch.arange(16 * 48, dtype=torch.float32).reshape(16, 48)
    tiles = F._tile(rows)
    assert torch.equal(tiles[0], tile_core_permute(rows, 3))
    assert torch.equal(tiles[0, 0], rows[:, :16].reshape(-1)[tensor_core_perm("cpu").long()])
    assert torch.equal(F._untile(tiles), rows)
    for p in range(256):  # docs/exl3-fitq-layout.md 3.1
        b, a, qq, nn, m = p >> 5, (p >> 3) & 3, (p >> 2) & 1, (p >> 1) & 1, p & 1
        assert tiles[0, 1, p] == rows[8 * nn + 2 * a + m, 16 + 8 * qq + b]


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("keep", [64, 1024])
def test_cpu_encoder_matches_fitq_reference_kernel(bits, keep):
    code = SPLIT_CODES[bits]
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
    states = F.encode_tiles(X, code, keep)
    assert torch.equal(states, gold)
    assert F.check_tailbiting(states)
    # states -> FITQ stream -> FITQ reference decode == the encoder's own values
    words = F.states_to_fitq_words(states, code)
    assert torch.equal(F.decode_fitq_words(words, code).reshape(-1, 64, 4), F.states_to_qbytes(states, code))
    tile = F._words_to_trellis(F.interleave_words(words, code))
    assert torch.equal(F.decode_tiles(tile, code).to(torch.uint8).reshape(-1, 64, 4), F.states_to_qbytes(states, code))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [4, 6])
def test_cuda_encoder_fast_equals_reference_and_golden(bits):
    code = SPLIT_CODES[bits]
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4)).cuda()
    for keep in (64, 1024):
        gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
        assert torch.equal(F.encode_tiles(X, code, keep).cpu(), gold)
        assert torch.equal(F.encode_tiles(X, code, keep, reference=True).cpu(), gold)
    g = torch.Generator().manual_seed(20261201)
    stress = torch.cat([torch.randn(16, 64, 4, generator=g), torch.zeros(4, 64, 4),
                        torch.full((2, 64, 4), -2.5), torch.randn(4, 64, 4, generator=g) * 1e-6,
                        torch.randn(4, 64, 4, generator=g) * 1e4,
                        torch.randint(-2, 3, (4, 64, 4), generator=g).float() * 0.25]).cuda()
    for keep in (512, 2048):
        fast = F.encode_tiles(stress, code, keep)
        assert torch.equal(fast, F.encode_tiles(stress, code, keep, reference=True))
        assert F.check_tailbiting(fast)
    bad = stress.clone()
    bad[3, 7, 1] = float("nan")
    with pytest.raises(RuntimeError):
        F.encode_tiles(bad, code, 512)


def test_plain8_matches_fitq_quantizer():
    g = GOLD["plain8"]
    n_out, n_in = g["shape"]
    W = _arr(g["w_f32_b64"], np.float32, (n_out, n_in))
    H = _arr(g["h_f32_b64"], np.float32, (n_in, n_in))
    # plain rounding (Plain8Quantizer.fit_group + quantize)
    q, u, s = F.ldlq_plain8(W.T.contiguous(), None)
    assert torch.equal(u.T, _arr(g["round_u8_b64"], np.uint8, (n_out, n_in)))
    assert torch.equal(s.half(), _arr(g["round_s_f16_b64"], np.float16))
    assert torch.equal(q.T, _arr(g["round_q_f32_b64"], np.float32, (n_out, n_in)))
    assert int(u.min()) >= 1
    # LDLQ + row-scale refit (rounding.ldlq): FITQ damps with damp * mean(diag) in fp64 and refits on the raw H
    Hd = H.double()
    Hd = 0.5 * (Hd + Hd.T)
    Hd.diagonal().add_(g["damp"] * torch.diagonal(Hd).mean())
    q, u, s = F.ldlq_plain8(W.T.contiguous(), Hd, H_refit=H)
    assert torch.equal(u.T, _arr(g["ldlq_u8_b64"], np.uint8, (n_out, n_in)))
    assert torch.equal(s.half(), _arr(g["ldlq_s_f16_b64"], np.float16))
    assert torch.equal(q.T, _arr(g["ldlq_q_f32_b64"], np.float32, (n_out, n_in)))
    assert float(s[5]) == F.SCALE_FLOOR and bool((u.T[5] == 128).all())   # all-zero row: floor scale, code 0


def _synthetic(seed=0, n=256, rows=4096):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g) * (0.02 + 0.03 * torch.rand(n, 1, generator=g))
    mix = torch.randn(n, n, generator=g) * torch.logspace(-1.5, 0.5, n)
    acts = torch.randn(rows, n, generator=g) @ mix / n ** 0.5
    return W, {"H": acts.T @ acts, "count": rows}


# Hessian-weighted relative error tr(dW H dW^T) / tr(W H W^T) and plain NMSE of the whole quantizer on this
# matrix, measured on a GB10 at keep 1024: t4 1.61e-3 / 1.29e-2, t6 1.10e-4 / 8.9e-4, plain8 1.58e-5 / 1.4e-4.
# The MUL1 codebook on the same matrix and Hessian gives 1.65e-3 (K4), 1.39e-4 (K6) and 3.97e-5 (K8). For
# scale, FITQ's codes alone reach an MSE of 4.5e-3 (t4) and 3.1e-4 (t6) per unit-variance Gaussian weight.
ROUND_TRIP_BARS = {4: (2.5e-3, 2e-2), 6: (2e-4, 1.5e-3), 8: (4e-5, 3e-4)}


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_round_trip_random_matrix_with_synthetic_hessian(bits):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    W, raw = _synthetic()
    keep = 1024 if device != "cpu" else 256
    packed, metrics = F.quantize_fitq_layer({"proj": W}, {"proj": raw}, bits, rotation=(128, 128), device=device, keep=keep)
    assert set(packed) == {f"proj.{s}" for s in ("trellis", "suh", "svh", "fitq", "fitq_srow")}
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert tensors["trellis"].shape == (16, 16, 16 * bits) and tensors["trellis"].dtype == torch.int16
    assert int(tensors["fitq"]) == F.FITQP_CODES[bits].code_id and tensors["fitq"].dtype == torch.int32
    assert tensors["fitq_srow"].dtype == torch.float16 and tensors["fitq_srow"].shape == (256,)
    assert bool((tensors["suh"].abs() == 1).all()) and bool((tensors["svh"].abs() == 1).all())
    m = metrics["proj"]
    assert m["codebook"] == F.FITQP_CODES[bits].name and m["hessian_metric_status"] == "ok"

    # the packed tensors alone reproduce the quantizer's reported error
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    Wq = reconstruct_exl3_tensors(tensors, device="cpu").T.double()
    H = (raw["H"] / raw["count"]).double()
    dW = Wq - W.double()
    rel = float(((dW @ H) * dW).sum() / ((W.double() @ H) * W.double()).sum())
    assert rel == pytest.approx(m["hessian_weighted_relative_error"], rel=2e-2)
    nmse = float(dW.square().sum() / W.double().square().sum())
    assert rel < ROUND_TRIP_BARS[bits][0] and nmse < ROUND_TRIP_BARS[bits][1]


def _packed(bits, seed=3):
    W, raw = _synthetic(seed=seed, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, bits, rotation=(128, 128), device="cpu", keep=64)
    return {k.split(".", 1)[1]: v for k, v in packed.items()}


@pytest.mark.parametrize("bits", [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 8])
def test_torch_linear_decodes_fitq(bits):
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    tensors = _packed(bits)
    assert F.validate_fitq_tensors(tensors).rate == bits
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    assert layer.tensor_storage_entry()["codebook"] == F.FITQP_CODES[bits].name
    ref = reconstruct_exl3_tensors(tensors, device="cpu")
    assert torch.allclose(layer.get_weight_tensor(torch.float32), ref, atol=1e-6)
    x = torch.randn(3, 128)
    assert torch.allclose(layer(x).float(), x @ ref, atol=2e-3)


@pytest.mark.parametrize("bits", [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 8])
def test_fitq_storage_entry_meta_shell(bits):
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    # Metadata-only shells have no storage values; use the documented layout,
    # not fabricated materialized quantized values.
    stored_tensors = {
        "p.trellis": {"shape": [8, 8, F.FITQP_CODES[bits].tile_width], "torch_dtype": "int16"},
        "p.suh": {"shape": [1, 128], "torch_dtype": "float16"},
        "p.svh": {"shape": [1, 128], "torch_dtype": "float16"},
        "p.fitq": {"shape": [], "torch_dtype": "int32"},
        "p.fitq_srow": {"shape": [128], "torch_dtype": "float16"},
    }
    # The storage map names the code (32- and 48-int16 tiles are shared by SyAv and Q codes) and the rotation.
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        layer = cls(in_features=128, out_features=128, name="p",
                    tensor_storage={"stored_tensors": stored_tensors, "codebook": F.FITQP_CODES[bits].name,
                                    "rotation": {"input": 128, "output": 128}})
        entry = layer.tensor_storage_entry()
        assert entry["stored_tensors"] == stored_tensors
        assert entry["bits_per_weight"] == bits
        assert entry["codebook"] == F.FITQP_CODES[bits].name
        assert entry["rotation"] == {"input": 128, "output": 128}
        with pytest.raises(ValueError, match="not materialized"):
            F.validate_fitq_tensors(dict(layer.named_buffers()))
        # Every metadata part is still subject to dtype and shape checks.
        for name in ("trellis", "suh", "svh", "fitq", "fitq_srow"):
            original = getattr(layer, name)
            for malformed in (original.float() if original.dtype != torch.float32 else original.long(),
                              original.reshape(-1).repeat(2)):
                setattr(layer, name, malformed)
                with pytest.raises(ValueError, match=name):
                    layer.tensor_storage_entry()
            setattr(layer, name, original)


def test_fitq_meta_storage_validation_is_not_materialized_validation():
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    packed = _packed(4)
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        materialized = cls.from_tensors(in_features=128, out_features=128, name="p", tensors=packed)
        entry = materialized.tensor_storage_entry()
        shell = cls(in_features=128, out_features=128, name="p", tensor_storage=entry)
        assert shell.tensor_storage_entry() == entry
        # Partially materialized shells also preserve the checkpoint geometry.
        shell.fitq = packed["fitq"].clone()
        assert shell.tensor_storage_entry() == entry
        shell.fitq_srow = packed["fitq_srow"].clone()
        assert shell.tensor_storage_entry() == entry
        assert shell.trellis.device.type == "meta"
        # Do not defer available value checks merely because trellis is meta.
        for name, malformed in (
            ("fitq", packed["fitq"] + 2),
            ("fitq_srow", packed["fitq_srow"].clone().fill_(0)),
            ("suh", packed["suh"].clone().fill_(0)),
            ("svh", packed["svh"].clone().fill_(2)),
        ):
            setattr(shell, name, malformed)
            with pytest.raises(ValueError, match=name):
                shell.tensor_storage_entry()
            setattr(shell, name, packed[name].clone())
            assert shell.tensor_storage_entry() == entry
        for name, value in packed.items():
            setattr(shell, name, value.clone())
        assert shell.tensor_storage_entry() == entry
        # A metadata lookup must not cache a successful check of values.
        # The materialized marker names t6 against the storage map's t4: refused before any width check.
        shell.fitq = packed["fitq"] + 2
        with pytest.raises(ValueError, match="disagrees with the declared code fitq_t4"):
            shell.tensor_storage_entry()


@pytest.mark.parametrize("codebook,multiplier", [("mcg", 0xCBAC1FED), ("mul1", 0x83DCD12D)])
@pytest.mark.parametrize("include_multiplier", [False, True])
def test_exl3_meta_multiplier_storage(codebook, multiplier, include_multiplier):
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    stored_tensors = {
        "p.trellis": {"shape": [8, 8, 64], "torch_dtype": "int16"},
        f"p.{codebook}": {"shape": [], "torch_dtype": "int32"},
    }
    storage = {"stored_tensors": stored_tensors}
    key = f"{codebook}_multiplier"
    if include_multiplier:
        storage[key] = multiplier
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        shell = cls(in_features=128, out_features=128, name="p", tensor_storage=storage)
        entry = shell.tensor_storage_entry()
        assert entry["stored_tensors"] == stored_tensors
        assert entry.get(key) == (multiplier if include_multiplier else None)
        setattr(shell, codebook, torch.tensor(multiplier, dtype=torch.uint32).view(torch.int32))
        assert shell.tensor_storage_entry()[key] == multiplier


def _malformed():
    half = lambda v: torch.tensor(v, dtype=torch.float16)
    def edit(key, fn):
        def apply(t):
            t[key] = fn(t[key].clone())
        return apply
    def poke(index, value):
        def fn(x):
            x[index] = value
            return x
        return fn
    return {
        "marker value": edit("fitq", lambda x: x + 2),
        "marker dtype": edit("fitq", lambda x: x.to(torch.int64)),
        "marker shape": edit("fitq", lambda x: x.reshape(1).repeat(2)),
        "marker missing": lambda t: t.pop("fitq"),
        "second marker mul1": lambda t: t.update(mul1=torch.tensor(0x03DCD12D, dtype=torch.int32)),
        "second marker mcg": lambda t: t.update(mcg=torch.tensor(0x4BAC1FED, dtype=torch.int32)),
        "srow zero": edit("fitq_srow", poke(5, 0.0)),
        "srow negative": edit("fitq_srow", poke(5, -1.0)),
        "srow nan": edit("fitq_srow", poke(5, float("nan"))),
        "srow inf": edit("fitq_srow", poke(5, float("inf"))),
        "srow dtype": edit("fitq_srow", lambda x: x.float()),
        "srow shape": edit("fitq_srow", lambda x: x[:-1]),
        "srow missing": lambda t: t.pop("fitq_srow"),
        "suh zero": edit("suh", poke(0, 0.0)),
        "suh nan": edit("suh", poke(0, float("nan"))),
        "suh inf": edit("suh", poke(0, float("inf"))),
        "suh dtype": edit("suh", lambda x: x.float()),
        "suh shape": edit("suh", lambda x: x[:, :-16]),
        "suh flat": edit("suh", lambda x: x.flatten()),
        "suh block 64": edit("suh", lambda x: x.reshape(-1, 64)),
        "svh flat": edit("svh", lambda x: x.flatten()),
        "svh scale": edit("svh", poke(0, 2.0)),
        "svh dtype": edit("svh", lambda x: x.float()),
        "trellis dtype": edit("trellis", lambda x: x.to(torch.int32)),
        "trellis width": edit("trellis", lambda x: x[..., :48]),
        "trellis alignment": edit("trellis", lambda x: x[:, :7]),
    }


@pytest.mark.parametrize("case", sorted(_malformed()))
def test_malformed_fitq_tensors_fail_closed_everywhere(case):
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    tensors = _packed(4)
    _malformed()[case](tensors)
    with pytest.raises(ValueError):
        F.validate_fitq_tensors(tensors)
    with pytest.raises(ValueError):
        F.reconstruct_fitq_tensors(tensors)
    with pytest.raises(ValueError):
        validate_core_tensors(tensors, [128, 128], codebook="fitq")
    # Either FITQ tensor selects FITQ in every loader, so a set that lost its marker (or its row scales) is
    # refused rather than decoded with another codebook.
    with pytest.raises(ValueError):
        reconstruct_exl3_tensors(tensors, device="cpu")
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    with pytest.raises(ValueError):
        layer.get_weight_tensor(torch.float32)
    with pytest.raises(ValueError):
        layer(torch.randn(2, 128))
    with pytest.raises(ValueError):
        layer.tensor_storage_entry()
    native = ExllamaV3Linear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    with pytest.raises(ValueError):
        native._ensure_inner()
    with pytest.raises(ValueError):
        native.tensor_storage_entry()


def test_native_linear_wide_forward_checks_the_declared_code():
    """A t3 marker under a storage map that declares q3k3 (both 48-int16 tiles) is refused on the BF16 / FP32 forward
    too, not only by _ensure_inner and tensor_storage_entry."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear

    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 3, rotation=(128, 128), device="cpu", keep=8, codes=F.SYAV_CODES)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is F.T3
    native = ExllamaV3Linear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    native.forward(torch.randn(2, 128, dtype=torch.bfloat16))               # valid under its own code
    native.tensor_storage.update(codebook="fitq_q3k3", rotation=F.rotation_record((128, 128)))  # no stale helper
    for dtype in (torch.bfloat16, torch.float32):
        with pytest.raises(ValueError, match="disagrees with the declared code fitq_q3k3"):
            native.forward(torch.randn(2, 128, dtype=dtype))


def test_torch_linear_revalidates_when_the_declared_code_changes():
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 3, rotation=(128, 128), device="cpu", keep=8, codes=F.SYAV_CODES)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    assert layer._validate_fitq() is F.T3                                  # cached
    layer.tensor_storage["codebook"] = "fitq_q3k3"
    with pytest.raises(ValueError, match="FITQ format 1 "):                 # a storage record states its widths
        layer._validate_fitq()
    layer.tensor_storage["rotation"] = F.rotation_record((128, 128))
    with pytest.raises(ValueError, match="disagrees with the declared code fitq_q3k3"):
        layer._validate_fitq()


def test_input_scales_are_a_bool_option_and_never_reach_the_encode_as_nan():
    for bad in (1, None, torch.ones(128)):
        with pytest.raises(ValueError, match="fitq_input_scales"):
            F.input_scales_requested({"fitq_input_scales": bad})
    assert not F.input_scales_requested({}) and F.input_scales_requested({"fitq_input_scales": True})
    with pytest.raises(ValueError, match="after fp16 rounding"):
        F._normalized_input_scales(torch.full((128,), float("inf")))


@pytest.mark.parametrize("option", ["refit_scales", "plain_scales"])
def test_fitq_refuses_the_refit_options_of_the_other_codebooks(option):
    args = {"K": 4, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 8, option: 1}
    H = {"H": torch.eye(128), "count": 64, "finalized": False, "single_use": True}
    with pytest.raises(ValueError, match="FITQ always refits"):
        F.quantize_fitq(torch.randn(128, 128), H, args, False)


def test_fitq_refuses_a_hessian_finalized_with_another_matrix_suh():
    """With input scales suh differs per matrix: a Hessian finalized for one matrix (single use, no H_mean) cannot encode
    another; the batched private factors (finalized for this very suh) and a fresh capture still can."""
    g = torch.Generator().manual_seed(4)
    A, B = (torch.randn(128, 128, generator=g) * torch.logspace(-1, 0.5, 128)[:, None] for _ in range(2))
    X = torch.randn(512, 128, generator=g)
    args = lambda: {"K": 4, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 8,
                    "fitq_input_scales": True}
    H = {"H": X.T @ X, "count": 512, "finalized": False, "single_use": True}
    F.quantize_fitq(A.clone(), H, args(), False)
    assert H["finalized"] and "H_mean" not in H
    with pytest.raises(ValueError, match="finalized with another suh"):
        F.quantize_fitq(B.clone(), H, args(), False)
    F.quantize_fitq(B.clone(), {"H": X.T @ X, "count": 512, "finalized": False, "single_use": True}, args(), False)


def test_native_linear_refuses_valid_fitq():
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear

    native = ExllamaV3Linear.from_tensors(in_features=128, out_features=128, name="p", tensors=_packed(4))
    assert native.tensor_storage_entry()["codebook"] == "fitq_t4"
    with pytest.raises(NotImplementedError, match="FITQ"):
        native._ensure_inner()


def test_fitq_is_a_registry_codebook():
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks as cb
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    from gptqmodel.quantization.config import EXL3Config

    fitq = cb.get_codebook("fitq")
    assert cb.codebook_for_quant_args({"K": 4, "codebook": "fitq", "rotation": (128, 128)}) is fitq
    assert (fitq.marker_suffix, fitq.extra_suffixes) == ("fitq", ("fitq_srow",))
    assert [bits for bits in range(10) if fitq.supports(bits)] == [2, 3, 4, 5, 6, 8] and not fitq.supports(True)
    assert [fitq.code(bits) for bits in (2, 3, 4, 5, 6, 8)] == ["fitq_q3k2", "fitq_q3k3", "fitq_t4", "fitq_q3k5", "fitq_q4k6",
                                                                 "fitq_plain8"]
    assert [fitq.code(bits) for bits in (2.5, 3.5, 4.5, 5.5)] == ["fitq_q3k2p5", "fitq_q2k3p5", "fitq_q3k4p5", "fitq_q3k5p5"]
    assert EXL3Config(bits=6, codebook="fitq").codebook == "fitq"
    for bits in (4, 6, 8):
        marker = fitq.marker_tensors(bits)["fitq"]
        written = _packed(bits)["fitq"]
        assert marker.dtype == written.dtype and marker.shape == written.shape and int(marker) == int(written)
    with pytest.raises(ValueError, match="does not support K=7"):
        quantize_exl3(torch.zeros(128, 128), {}, {"K": 7, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128)}, False)
    with pytest.raises(ValueError, match="must name a codebook"):
        cb.codebook_for_quant_args({"K": 4, "fitq": True})

    # Either FITQ tensor selects FITQ; a set with another codebook's marker as well is refused.
    names = set(_packed(4))
    assert cb.codebook_for_tensors(names) is fitq
    assert cb.codebook_for_tensors(names - {"fitq"}) is fitq
    assert cb.codebook_for_tensors(names - {"fitq_srow"}) is fitq
    for other in ("mcg", "mul1"):
        with pytest.raises(ValueError, match="more than one codebook"):
            cb.codebook_for_tensors(names | {other})
        with pytest.raises(ValueError, match="more than one codebook"):
            cb.codebook_for_tensors(names - {"fitq"} | {other})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_operands_are_checked_before_launch():
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext

    code = F.FITQP_CODES[4]
    X = torch.randn(4, 64, 4, device="cuda")
    z = torch.zeros(4, dtype=torch.int32, device="cuda")
    e = torch.empty(0, dtype=torch.int32, device="cuda")
    fv = torch.tensor(F.FITQ_K0 + F.FITQ_K1, dtype=torch.int64)
    def run(X=X, cstart=z, cend=e, fv=fv):
        return ext.fitq_encode_pass(X, cstart, cend, 32, 8, code.f_bits, code.qmode, code.sc, code.delta, 64, 0, fv,
                                    code.centre, code.unit, False)
    states, status = run()
    assert states.shape == (4, 64) and int(status.abs().sum()) == 0
    bad = [dict(cstart=z.cpu()), dict(cstart=z.long()), dict(cstart=z[:3]), dict(cstart=torch.zeros(5, dtype=torch.int32, device="cuda")),
           dict(cend=z.cpu()), dict(cend=z.long()), dict(cend=z[:2]), dict(X=X.double()), dict(X=X[..., :3]),
           dict(X=X.reshape(4, 256)), dict(fv=fv[:7]), dict(fv=fv.int())]
    for kwargs in bad:
        with pytest.raises(RuntimeError):
            run(**kwargs)
    # a tensor set split across devices is refused by the validator
    tensors = _packed(4)
    tensors["fitq_srow"] = tensors["fitq_srow"].cuda()
    with pytest.raises(ValueError, match="different devices"):
        F.validate_fitq_tensors(tensors)


def test_encode_tiles_batch_contract_cpu():
    code = F.FITQP_CODES[4]
    empty = torch.empty(0, 64, 4, dtype=torch.float32)
    out_empty = F.encode_tiles_batch(empty, code, 64, segments=[])
    assert out_empty.shape == (0, 64) and out_empty.dtype == torch.int64
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    segs = [1, X.shape[0] - 1]
    batched = F.encode_tiles_batch(X, code, 64, segments=segs)
    ref = torch.cat([F.encode_tiles(X[:1], code, 64), F.encode_tiles(X[1:], code, 64)])
    assert torch.equal(batched, ref)
    with pytest.raises(ValueError, match="segments"):
        F.encode_tiles_batch(X, code, 64, segments=[1, 1])
    with pytest.raises(ValueError, match="segments"):
        F.encode_tiles_batch(X, code, 64, segments=[-1, X.shape[0] + 1])
    with pytest.raises(TypeError, match="SplitCode"):
        F.encode_tiles_batch(X, "not_a_code", 64)
    with pytest.raises(ValueError, match="keep"):
        F.encode_tiles_batch(X, code, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [4, 6])
def test_cuda_encode_tiles_batch_and_fused_ldlq_exact(bits):
    code = SPLIT_CODES[bits]
    g = torch.Generator().manual_seed(20261208 + bits)
    # Cover small (B <= sm_count), medium, and persistent-CTA (B > nres) batches plus tie-heavy tiles.
    X = torch.cat([
        torch.randn(500, 64, 4, generator=g),
        torch.zeros(4, 64, 4),
        torch.full((4, 64, 4), -1.75),
        torch.randint(-2, 3, (4, 64, 4), generator=g).float() * 0.25,
    ]).cuda()
    segs = [128, 128, 256]
    for keep in (1024, 2048):
        st_batch = F.encode_tiles_batch(X, code, keep, segments=segs)
        st_ref = torch.cat([F.encode_tiles(X[:128], code, keep, reference=True),
                            F.encode_tiles(X[128:256], code, keep, reference=True),
                            F.encode_tiles(X[256:], code, keep, reference=True)])
        assert torch.equal(st_batch, st_ref)
        assert F.check_tailbiting(st_batch)

    # Fused LDLQ path must be bit-identical to the pmsplit LDLQ fallback for both words and direct trellis.
    W, raw = _synthetic(seed=7 + bits, n=256, rows=2048)
    Wd = W.cuda()
    L = torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda()
    for direct in (False, True):
        wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=True)
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=False)
        assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr_fast, tr_ref)
        assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [4, 6])
def test_cuda_persistent_ldlq_exact(bits):
    """Exercise persistent-CTA dynamic tile work-stealing in fused LDLQ (B > nres on both SM121 and SM120)."""
    code = SPLIT_CODES[bits]
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    # On 48-SM SM121 nres=96 and on 188-SM SM120 nres=376; B >= max(512, 2*sm_count + 64) forces persistent=1.
    B = max(512, sm_count * 2 + 64)
    n = B * 16
    g = torch.Generator().manual_seed(20261209 + bits)
    Wd = (torch.randn(32, n, generator=g) * 0.05).cuda()
    L = torch.tril(torch.randn(32, 32, generator=g) * 0.01, diagonal=-1).cuda()
    for direct in (False, True):
        wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=True)
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=False)
        assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr_fast, tr_ref)
        assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))
    if bits == 4:
        # Also cover the KM=2048 persistent LDLQ specialization (16-row single block keeps runtime tiny).
        wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd[:16], None, code, 2048, direct_trellis=True, use_beam=True)
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd[:16], None, code, 2048, direct_trellis=True, use_beam=False)
        assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr_fast, tr_ref)
        assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_cuda_nonfinite_targets_raise(bad_val):
    code = F.FITQP_CODES[4]
    g = torch.Generator().manual_seed(20261210)
    X = torch.randn(8, 64, 4, generator=g).cuda()
    X[5, 19, 2] = bad_val
    with pytest.raises(RuntimeError, match="non-finite"):
        F.encode_tiles(X, code, 512)
    with pytest.raises(RuntimeError, match="non-finite"):
        F.encode_tiles_batch(X, code, 512, segments=[3, 5])
    # Fused LDLQ status_acc bit 1 path: finite weights/srow with non-finite feedback L -> non-finite target.
    Wd = (torch.randn(32, 256, generator=g) * 0.05).cuda()
    L = torch.zeros(32, 32, device="cuda", dtype=torch.float32)
    L[16, 0] = bad_val
    with pytest.raises(RuntimeError, match="non-finite"):
        F._ldlq_split_impl(Wd, L, code, 512, direct_trellis=True, use_beam=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_large_magnitude_retry_path():
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext

    code = F.FITQP_CODES[4]
    g = torch.Generator().manual_seed(20261211)
    X = torch.randn(8, 64, 4, generator=g).cuda()
    # Recoverable >1e15 target: triggers fitq_beam.cu X_LIMIT retry while squared error (~4e30) stays finite in fp32.
    X[5, 11, 2] = 2e15
    _, retry_idx = ext.fitq_encode_tiles(
        X, code.qmode, code.f_bits, code.sc, code.delta, 512, F._FV_CPU, code.centre, code.unit,
    )
    assert retry_idx.tolist() == [5]
    ref = F.encode_tiles(X, code, 512, reference=True)
    assert torch.equal(F.encode_tiles(X, code, 512), ref)
    assert torch.equal(F.encode_tiles_batch(X, code, 512, segments=[3, 5]), ref)

    # Unrecoverable >1e15 target (1e20^2 overflows fp32 to +inf): retry fails and must report ORIGINAL tile index 5.
    X_unrec = X.clone()
    X_unrec[5, 11, 2] = 1e20
    _, retry_idx_unrec = ext.fitq_encode_tiles(
        X_unrec, code.qmode, code.f_bits, code.sc, code.delta, 512, F._FV_CPU, code.centre, code.unit,
    )
    assert retry_idx_unrec.tolist() == [5]
    with pytest.raises(RuntimeError, match=r"sequence 5\b"):
        F.encode_tiles(X_unrec, code, 512)
    with pytest.raises(RuntimeError, match=r"sequence 5\b"):
        F.encode_tiles(X_unrec, code, 512, chunk=4)
    with pytest.raises(RuntimeError, match=r"sequence 5\b"):
        F.encode_tiles_batch(X_unrec, code, 512, segments=[3, 5])

    # Fused LDLQ transparent retry on |x| > 1e15 via large feedback L (squared error still finite in fp32).
    Wd = (torch.randn(32, 256, generator=g) + 0.5).cuda()
    srow_16 = F._row_scale(Wd[:16].square().mean(dim=0).sqrt())
    comp_big = torch.zeros_like(Wd[:16])
    comp_big[0, 0] = 2e15
    bq_tmp = torch.empty_like(Wd[:16])
    tr_tmp = torch.empty((16, 32), dtype=torch.int32, device="cuda")
    status_acc = torch.zeros(1, dtype=torch.int32, device="cuda")
    empty_f32 = F._empty_cached(Wd.device, torch.float32)
    empty_i64 = F._empty_cached(Wd.device, torch.int64)
    ext.fitq_encode_ldlq_block(
        Wd[:16], comp_big, srow_16, bq_tmp, empty_f32, empty_i64, tr_tmp, status_acc,
        code.qmode, code.f_bits, code.sc, code.delta, 512, F._FV_CPU, code.centre, code.unit,
    )
    assert int(status_acc.item()) == 2

    L = torch.zeros(32, 32, device="cuda", dtype=torch.float32)
    L[16, 0] = 2e16
    wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd, L, code, 512, direct_trellis=True, use_beam=True)
    wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd, L, code, 512, direct_trellis=True, use_beam=False)
    assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
    assert torch.equal(tr_fast, tr_ref)
    assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_noncontiguous_inputs_exact():
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext

    code = F.FITQP_CODES[4]
    g = torch.Generator().manual_seed(20261212)
    X_big = torch.randn(16, 64, 4, generator=g).cuda()
    X_slice = X_big[::2]
    X_trans = torch.randn(64, 8, 4, generator=g).cuda().transpose(0, 1)
    assert not X_slice.is_contiguous() and not X_trans.is_contiguous()

    for X_nc in (X_slice, X_trans):
        X_c = X_nc.contiguous()
        ref = F.encode_tiles(X_c, code, 512)
        assert torch.equal(F.encode_tiles(X_nc, code, 512), ref)
        assert torch.equal(F.encode_tiles_batch(X_nc, code, 512, segments=[3, 5]), ref)
        st_nc, retry_nc = ext.fitq_encode_tiles(
            X_nc, code.qmode, code.f_bits, code.sc, code.delta, 512, F._FV_CPU, code.centre, code.unit,
        )
        assert retry_nc.numel() == 0 and torch.equal(st_nc, ref)

    # Non-contiguous LDLQ inputs (b_w, comp, srow).
    W_big = torch.randn(32, 512, generator=g).cuda()
    W_nc = W_big[:, ::2]
    assert not W_nc.is_contiguous()
    wq_nc, tr_nc, sr_nc = F._ldlq_split_impl(W_nc, None, code, 512, direct_trellis=True, use_beam=True)
    wq_c, tr_c, sr_c = F._ldlq_split_impl(W_nc.contiguous(), None, code, 512, direct_trellis=True, use_beam=False)
    assert torch.equal(wq_nc.view(torch.int32), wq_c.view(torch.int32))
    assert torch.equal(tr_nc, tr_c)
    assert torch.equal(sr_nc.view(torch.int32), sr_c.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_concurrent_same_stream_thread_safety():
    """Verify BeamWorkspace per-workspace mutex serializes concurrent host threads sharing (dev, stream)."""
    code = F.FITQP_CODES[4]
    n_threads = 4
    inputs = []
    expected = []
    for t in range(n_threads):
        g = torch.Generator().manual_seed(20261220 + t)
        X = torch.randn(16, 64, 4, generator=g).cuda()
        if t == 1:
            # Exercise concurrent h_hdr/retry readback alongside normal tiles on the same stream.
            X[3, 5, 1] = 2e15
        inputs.append(X)
        expected.append(F.encode_tiles(X, code, 512))
    torch.cuda.synchronize()

    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        try:
            torch.cuda.set_device(0)
            X = inputs[idx]
            ref = expected[idx]
            barrier.wait()
            for it in range(4):
                out = (
                    F.encode_tiles(X, code, 512)
                    if (it & 1) == 0
                    else F.encode_tiles_batch(X, code, 512, segments=[4, 12])
                )
                assert torch.equal(out, ref), f"thread {idx} iter {it} mismatch"
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, f"concurrent same-stream errors: {errors!r}"


def test_input_scales_are_the_channel_rms():
    g = torch.Generator().manual_seed(31)
    a = torch.randn(256, 384, generator=g) * torch.linspace(0.1, 2.0, 256).reshape(-1, 1)
    got = F.input_scales(a)
    assert got.shape == (256,) and got.dtype == torch.float32
    torch.testing.assert_close(got.double(), a.double().square().mean(1).sqrt(), rtol=1e-5, atol=0)


def test_normalized_input_scales_are_unit_rms_fp16_with_live_floor():
    s = torch.tensor([0.0, 1.0, 4.0, 1e-9, 2.0] + [1.0] * 123)
    n = F._normalized_input_scales(s)
    assert torch.equal(n, n.half().float())                                    # exactly what suh stores
    assert float(n.double().square().mean()) == pytest.approx(1.0, rel=2e-3)
    assert float(n[0]) == float(n[3])                                          # a dead channel takes the smallest live
    assert bool((n >= F.SCALE_FLOOR).all())
    assert float(n[2] / n[1]) == pytest.approx(4.0, rel=1e-3)


def _quantize_with(W, raw, bits, **extra):
    # The FITQ quantizer body on the CPU (quantize_exl3's dispatch needs a CUDA stream).
    args = {"K": bits, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 32,
            **extra}
    H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
    _, _, packed = F.quantize_fitq(W.T.contiguous(), H, args, False)
    return packed, args["error_metrics"]


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_suh_holds_signs_alone_unless_input_scales_are_asked_for(bits):
    """Same sign stream either way; with the option the magnitudes are the matrix's own. Both stored sets reproduce
    the quantizer's own error."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    W, raw = _synthetic(seed=40, n=128, rows=1024)
    signs, sign_metrics = _quantize_with(W, raw, bits)
    own, own_metrics = _quantize_with(W, raw, bits, fitq_input_scales=True)
    assert bool((signs["suh"].abs() == 1).all())
    assert (sign_metrics["fitq_input_scales"], own_metrics["fitq_input_scales"]) == (False, True)
    assert torch.equal(own["suh"].float().sign(), signs["suh"].float())
    assert torch.equal(own["suh"].float().abs().flatten(), F._normalized_input_scales(F.input_scales(W.T)))
    H = (raw["H"] / raw["count"]).double()
    for packed, metrics in ((signs, sign_metrics), (own, own_metrics)):
        dW = reconstruct_exl3_tensors(packed, device="cpu").T.double() - W.double()
        rel = float(((dW @ H) * dW).sum() / ((W.double() @ H) * W.double()).sum())
        assert rel == pytest.approx(metrics["hessian_weighted_relative_error"], rel=2e-2)


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("scales", [False, True])
def test_held_out_errors_match_a_row_by_row_oracle(bits, scales):
    """Exact and int8 error of an encode on held-out rows, against an oracle in FP64 that rotates one row and one
    128-block at a time as the engine's A8 prefill kernel does. Padded outputs are cropped."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    W, raw = _synthetic(seed=50, rows=1024)
    W, inputs = W[:200], W.shape[1]                                            # stored with 256 outputs
    working = torch.zeros(inputs, 256)
    working[:, :200] = W.T
    args = {"K": bits, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 16,
            "fitq_input_scales": scales}
    H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
    _, _, packed = F.quantize_fitq(working, H, args, False)
    rows = (torch.randn(9, inputs, generator=torch.Generator().manual_seed(3)) * torch.logspace(-1, 1, inputs)).bfloat16()
    exact, int8 = F.held_out_errors(W, packed, rows)

    hadamard = torch.ones(1, 1, dtype=torch.float64)
    while len(hadamard) < 128:
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1)))
    hadamard /= math.sqrt(128)
    wr = F.reconstruct_rotated(packed["trellis"], packed["fitq_srow"], F.code_for_width(bits)).double()
    dense = reconstruct_exl3_tensors(packed, device="cpu").double()
    suh, svh = packed["suh"].double().flatten(), packed["svh"].double().flatten()
    num, num8, den = 0.0, 0.0, 0.0
    for row in rows.double():
        want = W.double() @ row
        got = torch.zeros(256, dtype=torch.float64)
        for block in range(inputs // 128):
            part = slice(128 * block, 128 * block + 128)
            v = hadamard @ (row[part] * suh[part])
            scale = v.abs().max() / 127
            got += (torch.round(v / scale) * scale) @ wr[part]
        got = torch.cat([hadamard @ got[:128], hadamard @ got[128:]]) * svh
        num += float(((row @ dense)[:200] - want).square().sum())
        num8 += float((got[:200] - want).square().sum())
        den += float(want.square().sum())
    assert exact == pytest.approx(num / den, rel=1e-2)
    assert int8 == pytest.approx(num8 / den, rel=1e-2)
    assert int8 > exact
    with pytest.raises(ValueError, match="held-out rows"):
        F.held_out_errors(W, packed, rows[:0])


def test_suh_magnitudes_scale_input_rows_in_every_reader():
    """suh holds real input-channel scales, not only +-1: input row i of the decoded weight scales by |suh_i|."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    tensors = _packed(4)
    base = reconstruct_exl3_tensors(tensors, device="cpu")
    g = torch.Generator().manual_seed(9)
    mags = (torch.rand(128, generator=g) * 3 + 0.05).half().float()
    scaled = dict(tensors, suh=(tensors["suh"].float().sign() * mags).half())
    assert F.validate_fitq_tensors(scaled) is F.T4
    validate_core_tensors(scaled, [128, 128], codebook="fitq")
    got = reconstruct_exl3_tensors(scaled, device="cpu")
    torch.testing.assert_close(got, base / tensors["suh"].float().abs().reshape(-1, 1) * mags.reshape(-1, 1),
                               rtol=1e-5, atol=1e-7)
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=scaled)
    torch.testing.assert_close(layer.get_weight_tensor(torch.float32), got, rtol=0, atol=1e-6)


def test_the_projection_entry_checks_the_fitq_options():
    from gptqmodel.utils import glm5_core

    weight = torch.randn(128, 128)
    raw = {"H": torch.eye(128), "count": 8, "finalized": False}

    def stage(codebook="fitq", **options):
        rotation = {"rotation": (128, 128)} if codebook == "fitq" else {}
        return glm5_core._projection_inputs(weight, raw, bits=4, seed=1, sigma=.025, device="cpu", codebook=codebook,
                                            apply_out_scales=None, fitq_keep=None, **rotation, **options)[2]
    for bad in (dict(fitq_input_scales=torch.ones(128)), dict(fitq_input_scales=1),
                dict(codebook="mul1", fitq_input_scales=True)):
        with pytest.raises(ValueError, match="fitq_input_scales is a bool"):
            stage(**bad)
    with pytest.raises(ValueError, match="FITQ always refits"):
        stage(refit_scales=1)
    assert stage(fitq_input_scales=True)["fitq_input_scales"] is True and "fitq_input_scales" not in stage()

