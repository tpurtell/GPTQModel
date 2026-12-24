# SPDX-License-Identifier: Apache-2.0
"""MC-FITQ: FITQ t4 / plain8 as an EXL3 codebook (docs/exl3-fitq-layout.md).

Bit-exact checks against FITQ's own references:
  - decode: the normative test vectors of FITQ FORMAT.md 6.8 (t4) and the value arithmetic of 6.7 / 5.2;
  - encode t4: states of the FITQ pmsplit reference kernel (tests/data/fitq/mc_fitq_golden.json, made by
    tests/data/fitq/make_golden.py on a GB10), reproduced by the CPU encoder and, with CUDA, by both kernels;
  - encode plain8: codes and row scales of FITQ's Plain8Quantizer with and without its LDLQ.
Plus the tile layout against an independent scalar decoder written from the spec, and a round trip of the
whole quantizer on a random 256 x 256 matrix with a synthetic Hessian.
"""
import base64
import json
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

# FITQ FORMAT.md 6.8 (stream = xorshift32 from 0x12345678; unit bits; s_row bits 0x3555) for t4. At 6 bits the codebook
# writes fitq_q4k6 (test_exl3_fitq_q4k6.py).
SPEC_VECTOR = dict(unit=0x3DF62ACF, total=7444, check=0x000E8E63,
                   q64=[32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
                        36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
                        25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
                        17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13],
                   w8=[0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092])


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


def _spec_decode_tile(T):
    """Scalar fq4 (t4) decoder written from FITQ 2.0 planar stream layout (16 coarse then 16 fine words)."""
    q = []
    for t in range(64):
        j, i = t >> 2, t & 3
        C, P = T[j], T[(j - 1) & 15]
        x = (((P << 32) | C) >> (8 * (3 - i))) & M32
        A, B = (x * K0[i]) & M32, (x * K1[i]) & M32
        c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)
        r = c + 4 * ((T[16 + j] >> (2 * i)) & 0x03030303)
        q += [(r >> (8 * v)) & 255 for v in range(4)]
    return q


def test_decode_matches_fitq_spec_vectors():
    vec, code = SPEC_VECTOR, F.T4
    words = torch.tensor(_xorshift(32), dtype=torch.int64)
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


def test_planar_tile_layout_matches_spec_decoder():
    code = F.T4
    gold = GOLD["decode"][code.name]
    tile = _arr(gold["tile_int16_b64"], np.int16)
    assert tile.numel() == 64
    words = [int(w, 16) for w in gold["fitq_words_hex"]]
    assert words == _xorshift(32)
    T = [w & M32 for w in tile.view(torch.int32).to(torch.int64).tolist()]
    # FITQ 2.0 planar stream: T[0..15]=C[0..15], T[16..31]=F[0..15]
    assert T == words
    expected = _arr(gold["q_u8_b64"], np.uint8).tolist()
    assert _spec_decode_tile(T) == expected
    assert F.decode_tiles(tile, code).tolist() == expected
    g = torch.Generator().manual_seed(4)
    rnd = torch.randint(-32768, 32768, (3, 5, 64), generator=g).to(torch.int16)
    dec = F.decode_tiles(rnd, code)
    for a in range(3):
        for b in range(5):
            Tr = [w & M32 for w in rnd[a, b].view(torch.int32).to(torch.int64).tolist()]
            assert dec[a, b].tolist() == _spec_decode_tile(Tr)


def test_plain8_raw_row_major_and_value_arithmetic():
    gold = GOLD["decode"]["fitq_plain8"]
    u = _arr(gold["q_u8_b64"], np.uint8, (16, 16))
    q_i16 = _arr(gold["q_i16_b64"], np.int16, (16, 16))
    assert torch.equal(u.to(torch.int16) - 128, q_i16)
    srow = torch.tensor([0x3EAAAAAB] * 16, dtype=torch.int32).view(torch.float32)
    w = F.reconstruct_rotated(u, srow, F.PLAIN8)
    s = float(srow[0])
    expect = torch.tensor([[np.float32(s) * np.float32(int(q_i16[n, k])) for n in range(16)] for k in range(16)],
                          dtype=torch.float32)
    assert torch.equal(w.view(torch.int32), expect.view(torch.int32))
    # decode_tiles returns FITQ 2.0 row-major tiled int16 codes matching _untile -> q_i16.T
    assert torch.equal(F._untile(F.decode_tiles(u, F.PLAIN8)), q_i16.T)


def test_tile_order_is_fitq2_row_major():
    rows = torch.arange(16 * 48, dtype=torch.float32).reshape(16, 48)
    tiles = F._tile(rows)
    assert torch.equal(F._untile(tiles), rows)
    for p in range(256):  # FITQ 2.0 row-major in-tile order: p = 16*n + k
        assert tiles[0, 1, p] == rows[p & 15, 16 + (p >> 4)]


@pytest.mark.parametrize("keep", [64, 1024])
def test_cpu_encoder_matches_fitq_reference_kernel(keep):
    code = F.T4
    X = _arr(GOLD["encode"]["x_f32_b64"], np.float32, (-1, 64, 4))
    gold = _arr(GOLD["encode"][f"{code.name}_keep{keep}"], np.int64, (-1, 64))
    states = F.encode_tiles(X, code, keep)
    assert torch.equal(states, gold)
    assert F.check_tailbiting(states)
    # states -> FITQ 2.0 planar stream -> FITQ reference decode == the encoder's own values
    words = F.states_to_fitq_words(states, code)
    assert torch.equal(F.decode_fitq_words(words, code).reshape(-1, 64, 4), F.states_to_qbytes(states, code))
    tile = F._words_to_trellis(words)
    assert torch.equal(F.decode_tiles(tile, code).to(torch.uint8).reshape(-1, 64, 4), F.states_to_qbytes(states, code))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_encoder_fast_equals_reference_and_golden():
    code = F.T4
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
    assert s.dtype == torch.float32 and torch.equal(s, _arr(g["round_s_f32_b64"], np.float32))
    assert torch.equal(q.T, _arr(g["round_q_f32_b64"], np.float32, (n_out, n_in)))
    assert int(u.min()) >= 1
    # LDLQ + row-scale refit (rounding.ldlq): FITQ damps with damp * mean(diag) in fp64 and refits on the raw H
    Hd = H.double()
    Hd = 0.5 * (Hd + Hd.T)
    Hd.diagonal().add_(g["damp"] * torch.diagonal(Hd).mean())
    q, u, s = F.ldlq_plain8(W.T.contiguous(), Hd, H_refit=H)
    assert torch.equal(u.T, _arr(g["ldlq_u8_b64"], np.uint8, (n_out, n_in)))
    assert s.dtype == torch.float32 and torch.equal(s, _arr(g["ldlq_s_f32_b64"], np.float32))
    assert torch.equal(q.T, _arr(g["ldlq_q_f32_b64"], np.float32, (n_out, n_in)))
    assert float(s[5]) == F.SCALE_FLOOR and bool((u.T[5] == 128).all())   # all-zero row: floor scale, code 0
    # Row scales below 1e-30: FITQ 2.0 limits the ratio of the optimum to max(s, 1e-30), so these rows keep their scale.
    tiny = GOLD["plain8_tiny"]
    q, u, s = F.ldlq_plain8((W * 2.0 ** -110).T.contiguous(), Hd, H_refit=H)
    assert int((s < 1e-30).sum()) == n_out - 1 and bool((s >= F.FP32_NORMAL_MIN).all())
    assert torch.equal(u.T, _arr(tiny["ldlq_u8_b64"], np.uint8, (n_out, n_in)))
    assert torch.equal(s, _arr(tiny["ldlq_s_f32_b64"], np.float32))
    assert torch.equal(q.T, _arr(tiny["ldlq_q_f32_b64"], np.float32, (n_out, n_in)))


def _synthetic(seed=0, n=256, rows=4096):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g) * (0.02 + 0.03 * torch.rand(n, 1, generator=g))
    mix = torch.randn(n, n, generator=g) * torch.logspace(-1.5, 0.5, n)
    acts = torch.randn(rows, n, generator=g) @ mix / n ** 0.5
    return W, {"H": acts.T @ acts, "count": rows}


# Hessian-weighted relative error tr(dW H dW^T) / tr(W H W^T) and plain NMSE of the whole quantizer on this
# matrix, measured on a GB10 at keep 1024: t4 1.61e-3 / 1.29e-2, plain8 1.58e-5 / 1.4e-4. The MUL1 codebook on the same
# matrix and Hessian gives 1.65e-3 (K4), 1.39e-4 (K6) and 3.97e-5 (K8). For scale, FITQ's t4 alone reaches an MSE of
# 4.5e-3 per unit-variance Gaussian weight.
ROUND_TRIP_BARS = {4: (2.5e-3, 2e-2), 6: (2e-4, 1.5e-3), 8: (4e-5, 3e-4)}


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_round_trip_random_matrix_with_synthetic_hessian(bits):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    W, raw = _synthetic()
    keep = 1024 if device != "cpu" else 256
    packed, metrics = F.quantize_fitq_layer({"proj": W}, {"proj": raw}, bits, rotation=(128, 128), device=device, keep=keep)
    assert set(packed) == {f"proj.{s}" for s in ("trellis", "suh", "svh", "fitq", "fitq_srow")}
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    if bits == 8:
        assert tensors["trellis"].shape == (256, 256) and tensors["trellis"].dtype == torch.uint8
    else:
        assert tensors["trellis"].shape == (16, 16, 16 * bits) and tensors["trellis"].dtype == torch.int16
    assert int(tensors["fitq"]) == F.FITQP_CODES[bits].code_id and tensors["fitq"].dtype == torch.int32
    assert tensors["fitq_srow"].dtype == torch.float32 and tensors["fitq_srow"].shape == (256,)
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


@pytest.mark.parametrize("bits", list(F.FITQP_CODES), ids=lambda bits: F.FITQP_CODES[bits].name)
def test_every_fitq_code_stores_fp32_row_scales(bits):
    """FITQ 2.0 stores every linear matrix's s_row in FP32 (FORMAT_2_DEV.md §1.2 rule 9): every code we encode writes
    fitq_srow as FP32 [out] of finite normal values. Readers also take the FP16 row scales of the packages encoded
    before, and decode them exactly as their FP32 values."""
    code = F.FITQP_CODES[bits]
    g = torch.Generator().manual_seed(code.code_id)
    k, n, rows = 128, 128, 2048
    acts = torch.randn(rows, k, generator=g) * torch.logspace(-1, 0.5, k)
    weight = torch.randn(k, n, generator=g) * 0.02
    args = {"K": bits, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq",
            "rotation": (128, 128), "fitq_keep": 8}
    H = {"H": acts.T @ acts, "count": rows, "finalized": False, "single_use": True}
    _, _, packed = F.quantize_fitq(weight, H, args, False)
    srow = packed["fitq_srow"]
    assert srow.dtype == torch.float32 and srow.shape == (n,)
    assert bool((torch.isfinite(srow) & (srow >= F.FP32_NORMAL_MIN)).all())
    assert not torch.equal(srow, srow.half().float())               # FP32 values, not FP16 ones stored wide
    assert F.validate_fitq_tensors(packed) is code
    old = dict(packed, fitq_srow=srow.half())
    assert F.validate_fitq_tensors(old) is code
    assert torch.equal(F.reconstruct_fitq_tensors(old), F.reconstruct_fitq_tensors(dict(packed, fitq_srow=srow.half().float())))
    with pytest.raises(ValueError, match="fitq_srow` must be fp32"):
        F.validate_fitq_tensors(dict(packed, fitq_srow=srow.bfloat16()))


@pytest.mark.parametrize("kind", ["native", "torch"])
def test_a_model_cast_keeps_the_fp32_row_scales(kind):
    """``.half()``, ``.to(bfloat16)`` and ``.float()`` on either module class move the row scales but never round them."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    cls = {"native": ExllamaV3Linear, "torch": ExllamaV3TorchLinear}[kind]
    packed = _packed(4)
    assert packed["fitq_srow"].dtype == torch.float32
    assert not torch.equal(packed["fitq_srow"].half().float(), packed["fitq_srow"])    # FP16 would round them
    layer = cls.from_tensors(in_features=128, out_features=128, name="p", tensors=packed)
    for cast in (lambda m: m.half(), lambda m: m.to(torch.bfloat16), lambda m: m.float(), lambda m: m.to(torch.float16)):
        layer = cast(layer)
        assert layer.fitq_srow.dtype == torch.float32 and torch.equal(layer.fitq_srow, packed["fitq_srow"])
    F.validate_fitq_tensors(dict(layer.named_buffers()))
    old = cls.from_tensors(in_features=128, out_features=128, name="p",
                           tensors=dict(packed, fitq_srow=packed["fitq_srow"].half()))
    assert old.to(torch.bfloat16).float().fitq_srow.dtype == torch.float16      # an FP16 package keeps its FP16 scales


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
        "p.trellis": ({"shape": [128, 128], "torch_dtype": "uint8"} if bits == 8
                      else {"shape": [8, 8, F.FITQP_CODES[bits].tile_width], "torch_dtype": "int16"}),
        "p.suh": {"shape": [1, 128], "torch_dtype": "float16"},
        "p.svh": {"shape": [1, 128], "torch_dtype": "float16"},
        "p.fitq": {"shape": [], "torch_dtype": "int32"},
        "p.fitq_srow": {"shape": [128], "torch_dtype": "float32"},
    }
    # The storage map names the code and the rotation.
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
        # The materialized marker names q4k6 against the storage map's t4: refused before any width check.
        shell.fitq = torch.tensor(F.Q4K6.code_id, dtype=torch.int32)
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
        "srow subnormal": edit("fitq_srow", poke(5, 2.0 ** -127)),
        "srow dtype bf16": edit("fitq_srow", lambda x: x.bfloat16()),
        "srow dtype fp64": edit("fitq_srow", lambda x: x.double()),
        "srow fp16 zero": edit("fitq_srow", lambda x: poke(5, 0.0)(x.half())),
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
    """An fq3 marker under a storage map that declares fq2 is refused on the BF16 / FP32 forward too, not only by
    _ensure_inner and tensor_storage_entry."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear

    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 3, rotation=(128, 128), device="cpu", keep=8)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is F.FQ3
    native = ExllamaV3Linear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    native.forward(torch.randn(2, 128, dtype=torch.bfloat16))               # valid under its own code
    native.tensor_storage.update(codebook="fitq_fq2", rotation=F.rotation_record((128, 128)))  # no stale helper
    for dtype in (torch.bfloat16, torch.float32):
        with pytest.raises(ValueError, match="disagrees with the declared code fitq_fq2"):
            native.forward(torch.randn(2, 128, dtype=dtype))


def test_torch_linear_revalidates_when_the_declared_code_changes():
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 3, rotation=(128, 128), device="cpu", keep=8)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=tensors)
    assert layer._validate_fitq() is F.FQ3                                 # cached
    layer.tensor_storage["codebook"] = "fitq_fq2"
    with pytest.raises(ValueError, match="FITQ format 1 "):                 # a storage record states its widths
        layer._validate_fitq()
    layer.tensor_storage["rotation"] = F.rotation_record((128, 128))
    with pytest.raises(ValueError, match="disagrees with the declared code fitq_fq2"):
        layer._validate_fitq()


@pytest.mark.parametrize("option", ["refit_scales", "plain_scales"])
def test_fitq_refuses_the_refit_options_of_the_other_codebooks(option):
    args = {"K": 4, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 8, option: 1}
    H = {"H": torch.eye(128), "count": 64, "finalized": False, "single_use": True}
    with pytest.raises(ValueError, match="FITQ always refits"):
        F.quantize_fitq(torch.randn(128, 128), H, args, False)


def test_fitq_refuses_to_reuse_a_finalized_single_use_hessian():
    """A single-use Hessian, once finalized for one matrix, keeps neither H_mean nor the suh it was conjugated with
    (su_scale): it encodes no other matrix, even one of the same seed and sign stream; a fresh capture still can."""
    g = torch.Generator().manual_seed(4)
    A, B = (torch.randn(128, 128, generator=g) * torch.logspace(-1, 0.5, 128)[:, None] for _ in range(2))
    X = torch.randn(512, 128, generator=g)
    args = lambda: {"K": 4, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq",
                    "rotation": (128, 128), "fitq_keep": 8}
    H = {"H": X.T @ X, "count": 512, "finalized": False, "single_use": True}
    F.quantize_fitq(A.clone(), H, args(), False)
    assert H["finalized"] and "H_mean" not in H and H.get("su_scale") is None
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
    assert [bits for bits in range(10) if fitq.supports(bits)] == [1, 2, 3, 4, 5, 6, 8] and not fitq.supports(True)
    assert [fitq.code(bits) for bits in (2, 3, 4, 5, 6, 8)] == ["fitq_fq2", "fitq_fq3", "fitq_t4", "fitq_q3k5", "fitq_q4k6",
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
def test_cuda_encode_tiles_batch_and_fused_ldlq_exact():
    code = F.T4
    g = torch.Generator().manual_seed(20261212)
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
    W, raw = _synthetic(seed=11, n=256, rows=2048)
    Wd = W.cuda()
    L = torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).cuda()
    for direct in (False, True):
        wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=True)
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=False)
        assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr_fast, tr_ref)
        assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_persistent_ldlq_exact():
    """Exercise persistent-CTA dynamic tile work-stealing in fused LDLQ (B > nres on both SM121 and SM120)."""
    code = F.T4
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    # On 48-SM SM121 nres=96 and on 188-SM SM120 nres=376; B >= max(512, 2*sm_count + 64) forces persistent=1.
    B = max(512, sm_count * 2 + 64)
    n = B * 16
    g = torch.Generator().manual_seed(20261213)
    Wd = (torch.randn(32, n, generator=g) * 0.05).cuda()
    L = torch.tril(torch.randn(32, 32, generator=g) * 0.01, diagonal=-1).cuda()
    for direct in (False, True):
        wq_fast, tr_fast, sr_fast = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=True)
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(Wd, L, code, 1024, direct_trellis=direct, use_beam=False)
        assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr_fast, tr_ref)
        assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))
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
    srow_16 = F.rms_row_scale(Wd[:16])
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


def _quantize_with(W, raw, bits, **extra):
    # The FITQ quantizer body on the CPU (quantize_exl3's dispatch needs a CUDA stream).
    args = {"K": bits, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": (128, 128), "fitq_keep": 32,
            **extra}
    H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
    _, _, packed = F.quantize_fitq(W.T.contiguous(), H, args, False)
    return packed, args["error_metrics"]


@pytest.mark.parametrize("bits", list(F.FITQP_CODES))
def test_every_fitq_encode_stores_suh_of_signs_alone(bits):
    """suh is +-1 everywhere, at every width of the codebook, with uneven input channels; the stored set passes the
    validator and reproduces the quantizer's own error."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    W, raw = _synthetic(seed=40, n=128, rows=1024)
    W = W * torch.logspace(-2, 0.5, W.shape[1])                                   # ~300x input-channel spread
    packed, metrics = _quantize_with(W, raw, bits)
    assert packed["suh"].dtype == torch.float16 and bool((packed["suh"].abs() == 1).all())
    assert "fitq_input_scales" not in metrics
    F.validate_fitq_tensors(packed)
    H = (raw["H"] / raw["count"]).double()
    dW = reconstruct_exl3_tensors(packed, device="cpu").T.double() - W.double()
    rel = float(((dW @ H) * dW).sum() / ((W.double() @ H) * W.double()).sum())
    assert rel == pytest.approx(metrics["hessian_weighted_relative_error"], rel=2e-2)


@pytest.mark.parametrize("value", [2.0, 0.5, 0.0, float("nan"), float("inf")])
def test_every_reader_refuses_a_suh_that_is_not_signs(value):
    """FITQ stores no input-channel scales: one suh entry other than +-1 fails the tensor-set check, and with it the
    core-format check and the reference reconstruction."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    tensors = _packed(4)
    suh = tensors["suh"].clone()
    suh.view(-1)[5] = value
    scaled = dict(tensors, suh=suh)
    for read in (F.validate_fitq_tensors, lambda t: validate_core_tensors(t, [128, 128], codebook="fitq"),
                 lambda t: reconstruct_exl3_tensors(t, device="cpu")):
        with pytest.raises(ValueError, match=r"`suh` must be fp16 \[in / R, R\] of \+-1"):
            read(scaled)


def test_the_projection_entry_checks_the_fitq_options():
    from gptqmodel.utils import glm5_core

    weight = torch.randn(128, 128)
    raw = {"H": torch.eye(128), "count": 8, "finalized": False}

    def stage(codebook="fitq", **options):
        rotation = {"rotation": (128, 128)} if codebook == "fitq" else {}
        return glm5_core._projection_inputs(weight, raw, bits=4, seed=1, sigma=.025, device="cpu", codebook=codebook,
                                            apply_out_scales=None, fitq_keep=None, **rotation, **options)[2]
    with pytest.raises(ValueError, match="FITQ always refits"):
        stage(refit_scales=1)
    assert stage()["rotation"] == (128, 128)



def test_code_ids_and_tile_widths():
    """docs/exl3-fitq-layout.md 2.1: the marker is the code id, each code has its own 16 * rate int16 tile, and no width
    is ever truncated (2.5 is q3k2p5, not fq2)."""
    assert sorted(F.CODES_BY_ID) == [4, 8, 1035, 1046, 2020, 2030, 10235, 10325, 10345, 10355,
                                     20050, 20075, 20100, 20125, 20150, 20175]
    assert {b: c.code_id for b, c in F.FITQP_CODES.items()} == {0.5: 20050, 0.75: 20075, 1: 20100, 1.25: 20125,
                                                                1.5: 20150, 1.75: 20175, 2: 2020, 2.5: 10325, 3: 2030,
                                                                3.5: 10235, 4: 4, 4.5: 10345, 5: 1035, 5.5: 10355,
                                                                6: 1046, 8: 8}
    assert {b: c.tile_width for b, c in F.FITQP_CODES.items()} == {0.5: 8, 0.75: 12, 1: 16, 1.25: 20, 1.5: 24, 1.75: 28,
                                                                   2: 32, 2.5: 40, 3: 48, 3.5: 56, 4: 64, 4.5: 72, 5: 80,
                                                                   5.5: 88, 6: 96, 8: 128}
    assert set(F.CODES_BY_ID.values()) == set(F.FITQP_CODES.values())
    assert F.TILE_WIDTHS == {8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96}
    # FORMAT_2_DEV.md section 2 default keeps (effort 1x): 1024 from fq2 up, per code below 2 bits.
    assert {c.name: c.default_keep for c in F.LOWBIT_CODES} == {
        "fitq_fq0p5": 2048, "fitq_fq0p75": 512, "fitq_fq1": 1024, "fitq_fq1p25": 1024, "fitq_fq1p5": 512,
        "fitq_fq1p75": 2048}
    assert all(code.default_keep == 1024 for code in F.CODES_BY_ID.values() if code not in F.LOWBIT_CODES)
    assert F.width_key(2.0) == 2 and isinstance(F.width_key(2.0), int) and F.width_key(2.5) == 2.5
    assert F.code_for_width(2.5).name == "fitq_q3k2p5" and F.code_of_id(10325) is F.Q3K2P5
    for bad in (2.4, 7, 25, True, "2.5", None):
        with pytest.raises(ValueError):
            F.code_for_width(bad)
    for bad in (0, 5, 9, 1000):
        with pytest.raises(ValueError):
            F.code_of_id(bad)


def test_registry_widths_and_validation():
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks as cb

    fitq = cb.get_codebook("fitq")
    assert fitq.supports(2) and fitq.supports(2.5) and fitq.supports(3)
    assert not fitq.supports(7) and not fitq.supports(2.4) and not fitq.supports(True) and not fitq.supports("2.5")
    assert (fitq.code(2), fitq.code(2.5), fitq.code(3)) == ("fitq_fq2", "fitq_q3k2p5", "fitq_fq3")
    assert int(fitq.marker_tensors(3)["fitq"]) == 2030 and int(fitq.marker_tensors(2.5)["fitq"]) == 10325
    assert fitq.marker(2) == ("fitq", 2020) and fitq.marker(2.5) == ("fitq", 10325)
    assert (fitq.tile_width(2), fitq.tile_width(2.5), fitq.tile_width(3)) == (32, 40, 48)
    W, raw = _synthetic(seed=3, n=128, rows=1024)
    packed, _ = F.quantize_fitq_layer({"p": W}, {"p": raw}, 2, rotation=(128, 128), device="cpu", keep=16)
    tensors = {k.split(".", 1)[1]: v for k, v in packed.items()}
    assert F.validate_fitq_tensors(tensors) is F.FQ2
    # the marker, not the width, names the code
    with pytest.raises(ValueError, match="has 48-int16 tiles, not 32"):
        F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(2030, dtype=torch.int32)))
    # 40-int16 tiles need the marker of a 2.5-bit code, and marker 10325 needs 40-int16 tiles
    bad = dict(tensors, trellis=torch.zeros(8, 8, 40, dtype=torch.int16))
    with pytest.raises(ValueError, match="has 32-int16 tiles, not 40"):
        F.validate_fitq_tensors(bad)
    assert F.validate_fitq_tensors(dict(bad, fitq=torch.tensor(10325, dtype=torch.int32))).rate == 2.5
    with pytest.raises(ValueError, match="has 40-int16 tiles, not 32"):
        F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(10325, dtype=torch.int32)))
    for marker in (0, 5, 1000):
        with pytest.raises(ValueError, match="not a FITQ code id"):
            F.validate_fitq_tensors(dict(tensors, fitq=torch.tensor(marker, dtype=torch.int32)))
    for width in (16, 36, 44, 112):
        with pytest.raises(ValueError, match="trellis"):
            F.validate_fitq_tensors(dict(tensors, trellis=torch.zeros(8, 8, width, dtype=torch.int16)))
        with pytest.raises(ValueError):
            F.decode_tiles(torch.zeros(1, 1, width, dtype=torch.int16), F.Q3K2P5)
    assert F.decode_tiles(torch.zeros(1, 1, 40, dtype=torch.int16), F.Q3K2P5).tolist() == [[[0] * 256]]


def test_one_fitq_codebook_writes_fitqp_and_reads_every_code_by_marker():
    """`fitq` is the only codebook with the `fitq` marker: it writes FITQp and selects every stored FITQ code by marker
    value. No second FITQ codebook is registered."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks as cb

    assert [name for name in cb.codebook_names() if name.startswith("fitq")] == ["fitq"]
    assert cb.codebook_tensor_suffixes() == ("mcg", "mul1", "fitq", "fitq_srow")
    fitq = cb.get_codebook("fitq")
    assert not hasattr(fitq, "marker_values") and not hasattr(fitq, "codes")
    base = {"trellis", "suh", "svh", "fitq_srow"}
    assert cb.codebook_for_tensors(base | {"fitq"}).name == "fitq"
    with pytest.raises(ValueError, match="more than one codebook"):
        cb.codebook_for_tensors({"trellis", "suh", "svh", "mcg", "fitq"})

    class _Second(cb.Codebook):
        name, marker_suffix, extra_suffixes = "fitq_second", "fitq", ("fitq_srow",)

    with pytest.raises(ValueError, match="share the marker"):
        cb.register(_Second())


@pytest.mark.parametrize("bits", [2, 3])
def test_2_and_3_bits_quantize_store_and_decode(bits):
    """FITQp at 2 / 3 bits (fq2 / fq3): marker id, tile width, storage entry name, and a decode that every reader
    (reference, torch linear, core validator) takes from the marker."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    code = F.FITQP_CODES[bits]
    W, raw = _synthetic(seed=7600 + bits, n=128, rows=1024)
    packed, metrics = _quantize_with(W, raw, bits)
    assert int(packed["fitq"]) == code.code_id and packed["trellis"].shape == (8, 8, code.tile_width)
    assert metrics["codebook"] == code.name
    assert F.validate_fitq_tensors(packed) is code
    assert validate_core_tensors(packed, [128, 128], codebook="fitq")["bits"] == bits
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=packed)
    assert layer.tensor_storage_entry()["codebook"] == code.name
    ref = reconstruct_exl3_tensors(packed, device="cpu")
    assert torch.allclose(layer.get_weight_tensor(torch.float32), ref, atol=1e-6)
    rel = float((ref.T - W).square().sum() / W.square().sum())
    assert rel < (0.2 if bits == 2 else 0.08)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [2, 3])
def test_cuda_2_and_3_bits_quantize_projection_and_many(bits):
    """End-to-end FITQp (`fitq`) quantize_projection, batched quantize_projections, and reconstruct."""
    from gptqmodel.utils import glm5_core, kimi_k3_core_format

    code = F.FITQP_CODES[bits]
    gen = torch.Generator().manual_seed(7600 + code.code_id)
    w0 = (torch.randn(200, 256, generator=gen, dtype=torch.float32) * 0.05).cuda()
    w1 = (torch.randn(200, 256, generator=gen, dtype=torch.float32) * 0.05).cuda()
    x0 = torch.randn(512, 256, generator=gen, dtype=torch.float32).cuda()
    x1 = torch.randn(512, 256, generator=gen, dtype=torch.float32).cuda()
    h0 = {"H": (x0.T @ x0).contiguous(), "count": 512, "finalized": False}
    h1 = {"H": (x1.T @ x1).contiguous(), "count": 512, "finalized": False}
    common = dict(bits=bits, seed=787, sigma=0.025, device="cuda:0", codebook="fitq", fitq_keep=128, rotation=(128, 128))

    p0, m0, e0 = glm5_core.quantize_projection(w0, h0, **common)
    p1, m1, e1 = glm5_core.quantize_projection(w1, h1, **common)
    many = glm5_core.quantize_projections([(w0, h0), (w1, h1)], **common)

    assert int(p0["fitq"].item()) == code.code_id and e0["bits"] == bits
    assert m0["hessian_metric_status"] == "ok" and 0.0 < m0["hessian_weighted_relative_error"] < 0.25
    for single_p, (batch_p, _, _) in zip((p0, p1), many):
        assert set(single_p) == set(batch_p) == {"trellis", "suh", "svh", "fitq", "fitq_srow"}
        for k in single_p:
            assert torch.equal(single_p[k], batch_p[k]), f"K={bits} {k} single vs many mismatch"

    rec0 = kimi_k3_core_format.reconstruct_core_projection(p0, [200, 256], device="cuda:0", dtype=torch.float32, codebook="fitq")
    assert rec0.shape == (200, 256) and bool(torch.isfinite(rec0).all())
    rel_err = float((rec0 - w0).pow(2).sum().item() / w0.pow(2).sum().item())
    assert rel_err < 0.20, f"K={bits} unexpectedly large rel_err={rel_err}"
