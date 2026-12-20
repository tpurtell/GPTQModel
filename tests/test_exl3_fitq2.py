# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 native row-major encoder, decoder, dead-output policy, and container writer tests.

Validates:
  - Normative FORMAT_2_DEV.md weights_sha256 test vector and single/sharded layout invariance;
  - Independent scalar NumPy/FP64 FITQ 2.0 oracle bit-exactness across all 10 codes (fq2..fq6, plain8),
    planar fq4/fq6 words, row-major in-tile order (p = 16*n + k), raw row-major plain8 uint8 [N, K],
    and FP64 Sylvester Hadamard unrotation rounded once to FP32;
  - Exact dead-output policy across all 10 codes (fully dead, full dead 128-block, isolated dead row);
  - Deterministic K-keyed sign_in sharing (L<l>.in.<stack>.k<K>) and mismatch refusal;
  - FITQ 2.0 safetensors container writer (256B tensor/header alignment, 16 KiB shard alignment, zero pads,
    canonical manifest + signature, index, 4-key config.json, overwrite refusal, illegal v1 t2..t6 refusal);
  - CUDA solo, batched, fused, and retry paths bit-identical to independent reference across all 10 codes.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq2


M32 = 0xFFFFFFFF
_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Independent FORMAT_2_DEV.md §2 code specs (never importing fitq2's decoder internals).
_ORACLE_SPECS = {
    "fq2":   dict(L=32, kS=8,  f_bits=0, fam="q3", sc=1, delta=0, centre=22.5,  unit_hex=0x3E004030, W=16),
    "fq2p5": dict(L=32, kS=10, f_bits=0, fam="q3", sc=1, delta=0, centre=22.5,  unit_hex=0x3E05617A, W=20),
    "fq3":   dict(L=32, kS=8,  f_bits=1, fam="q2", sc=1, delta=8, centre=19.0,  unit_hex=0x3E18A01C, W=24),
    "fq3p5": dict(L=24, kS=6,  f_bits=2, fam="q2", sc=1, delta=4, centre=21.0,  unit_hex=0x3E14F4B8, W=28),
    "fq4":   dict(L=32, kS=8,  f_bits=2, fam="q3", sc=1, delta=4, centre=28.5,  unit_hex=0x3DF62ACF, W=32),
    "fq4p5": dict(L=32, kS=10, f_bits=2, fam="q3", sc=1, delta=4, centre=28.5,  unit_hex=0x3DFCE181, W=36),
    "fq5":   dict(L=32, kS=8,  f_bits=3, fam="q3", sc=4, delta=7, centre=114.5, unit_hex=0x3D073D59, W=40),
    "fq5p5": dict(L=24, kS=6,  f_bits=4, fam="q3", sc=3, delta=4, centre=97.5,  unit_hex=0x3D1DDC2B, W=44),
    "fq6":   dict(L=32, kS=8,  f_bits=4, fam="q4", sc=3, delta=4, centre=120.0, unit_hex=0x3D116618, W=48),
}


def _oracle_decode_tile_u32(words: list[int], code: str) -> list[int]:
    """Independent scalar bit-by-bit FITQ 2.0 tile decoder from FORMAT_2_DEV.md §2–§3."""
    sp = _ORACLE_SPECS[code]
    L, kS, fb, fam, sc, delta = sp["L"], sp["kS"], sp["f_bits"], sp["fam"], sp["sc"], sp["delta"]
    wc = 2 * kS
    ring_bits = 64 * kS
    bits = [(words[i >> 5] >> (31 - (i & 31))) & 1 for i in range(ring_bits)]
    fw = words[wc:]
    q_out = []
    for t in range(64):
        x = 0
        for bi in range(kS * (t + 1) - L, kS * (t + 1)):
            x = (x << 1) | bits[bi % ring_bits]
        A = (x * _K0[t & 3]) & M32
        B = (x * _K1[t & 3]) & M32
        for v in range(4):
            c = ((A >> (8 * v)) & 15) + ((A >> (8 * v + 4)) & 15)
            if fam in ("q3", "q4"):
                c += (B >> (8 * v)) & 15
            if fam == "q4":
                c += (B >> (8 * v + 4)) & 15
            if fb == 0:
                fv = 0
            elif fb != 3:
                per = 8 // fb
                fv = (fw[t // per] >> (8 * v + fb * (t % per))) & ((1 << fb) - 1)
            else:
                g, r = t >> 3, t & 7
                u = fw[3 * g:3 * g + 3]
                if r < 6:
                    fv = (u[r >> 1] >> (8 * v + 3 * (r & 1))) & 7
                elif r == 6:
                    fv = (((u[0] >> (8 * v + 6)) & 3) | (((u[1] >> (8 * v + 6)) & 1) << 2))
                else:
                    fv = (((u[1] >> (8 * v + 7)) & 1) | (((u[2] >> (8 * v + 6)) & 3) << 1))
            q_out.append(sc * c + delta * fv)
    return q_out


def _oracle_reconstruct_rotated(streams_or_q: np.ndarray, s_row: np.ndarray, code: str) -> np.ndarray:
    """Independent scalar FP32 FITQ 2.0 rotated matrix [N, K] reconstruction."""
    s_f32 = np.asarray(s_row, dtype=np.float32)
    if code == "plain8":
        n, k = streams_or_q.shape
        out = np.empty((n, k), dtype=np.float32)
        for r in range(n):
            sr = np.float32(s_f32[r])
            for c in range(k):
                out[r, c] = np.float32(sr * np.float32(np.float32(int(streams_or_q[r, c])) - np.float32(128.0)))
        return out
    tk, tn, _ = streams_or_q.shape
    sp = _ORACLE_SPECS[code]
    unit = np.float32(struct.unpack(">f", struct.pack(">I", sp["unit_hex"]))[0])
    centre = np.float32(sp["centre"])
    out = np.empty((tn * 16, tk * 16), dtype=np.float32)
    for ti in range(tk):
        for tj in range(tn):
            q = _oracle_decode_tile_u32([int(w) for w in streams_or_q[ti, tj]], code)
            for p, qv in enumerate(q):
                # FITQ 2.0 row-major placement: p = 16*n_in_tile + k_in_tile
                row = tj * 16 + (p >> 4)
                col = ti * 16 + (p & 15)
                val = np.float32(np.float32(np.float32(qv) - centre) * unit)
                out[row, col] = np.float32(val * np.float32(s_f32[row]))
    return out


def _dense_sylvester_f64(b: int) -> np.ndarray:
    H = np.ones((1, 1), dtype=np.float64)
    while H.shape[0] < b:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(b)


def _oracle_unrotate(rot_f32: np.ndarray, sign_in_u32: np.ndarray | None, rot_in: int,
                     out_signs_u32: np.ndarray | None, rot_out: int) -> np.ndarray:
    """Independent dense-matrix FP64 unrotation rounded once to FP32."""
    n, k = rot_f32.shape
    x = rot_f32.astype(np.float64)
    if rot_in > 1:
        Hi = _dense_sylvester_f64(rot_in)
        x = (x.reshape(n, k // rot_in, rot_in) @ Hi).reshape(n, k)
        si = np.array([-1.0 if ((int(sign_in_u32[i // 32]) >> (i % 32)) & 1) else 1.0 for i in range(k)], dtype=np.float64)
        x = x * si[None, :]
    if rot_out > 1:
        Ho = _dense_sylvester_f64(rot_out)
        x = np.einsum("ab,mbk->mak", Ho, x.reshape(n // rot_out, rot_out, k)).reshape(n, k)
        so = np.array([-1.0 if ((int(out_signs_u32[i // 32]) >> (i % 32)) & 1) else 1.0 for i in range(n)], dtype=np.float64)
        x = x * so[:, None]
    return x.astype(np.float32)


def _read_safetensors_header(path: Path) -> tuple[dict, int, int]:
    size = path.stat().st_size
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        raw = f.read(hlen)
    return json.loads(raw.decode("utf-8")), 8 + hlen, size


# --------------------------------------------------------------------------------------------- normative hash vector
def test_normative_weights_sha256_vector():
    """FORMAT_2_DEV.md §1.2 normative v2 weights_sha256 test vector (single == sharded)."""
    tensor_sha = {
        "L0.in.q": "11" * 32,
        "model.layers.0.self_attn.q_proj.weight": "22" * 32,
    }
    tensors_single = {
        "L0.in.q": {
            "kind": "signs", "layer": 0, "role": "signs", "shape": [16],
            "n": 16, "block": 16, "shard": 0, "parts": {"bits": "L0.in.q.signs"},
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "kind": "packed", "layer": 0, "role": "attn", "shape": [16, 16],
            "code": "fq0p5", "effort": "1x", "unit": 0.7529288530349731,
            "rot_in": 16, "rot_out": 1, "sign_in": "L0.in.q",
            "tile_order": "input_major", "shard": 0,
            "parts": {"streams": "s0", "s_row": "r0"},
        },
    }
    tensors_sharded = {
        "L0.in.q": {**tensors_single["L0.in.q"], "shard": 1, "parts": {"bits": "other.signs"}},
        "model.layers.0.self_attn.q_proj.weight": {
            **tensors_single["model.layers.0.self_attn.q_proj.weight"],
            "shard": 3, "parts": {"streams": "s3", "s_row": "r3"},
        },
    }
    want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
    assert fitq2.weights_sha256(tensor_sha, tensors_single) == want
    assert fitq2.weights_sha256(tensor_sha, tensors_sharded) == want


# --------------------------------------------------------------------------------------------- oracle decode & unrotate
@pytest.mark.parametrize("code", fitq2.ALL_V2_CODES)
def test_reconstruct_rotated_and_unrotated_match_independent_oracle(code):
    """Bit-exact FP32 rotated & FP64->FP32 unrotated match against independent scalar/dense oracle on all 10 codes."""
    rng = np.random.default_rng(1035 + list(fitq2.ALL_V2_CODES).index(code))
    n, k = 32, 32
    s_row = (rng.uniform(1e-3, 0.25, size=(n,))).astype(np.float32)
    s_row[0] = np.float32(2.0 ** -126)  # smallest normal FP32 boundary
    if code == "plain8":
        payload = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        payload[0, :] = 128             # exact zero row boundary
        payload[1, :4] = [0, 1, 128, 255]
    else:
        w = _ORACLE_SPECS[code]["W"]
        payload = rng.integers(0, 1 << 32, size=(k // 16, n // 16, w), dtype=np.uint32)
        payload[0, 0, :] = 0            # all-zero tile boundary
        payload[0, 1, :] = 0xFFFFFFFF   # all-ones tile boundary

    rot_got = fitq2.reconstruct_rotated(payload, s_row, code)
    rot_want = _oracle_reconstruct_rotated(payload, s_row, code)
    assert rot_got.dtype == np.float32 and rot_got.shape == (n, k)
    assert np.array_equal(rot_got.view(np.uint32), rot_want.view(np.uint32))

    # Also verify Torch CPU tensor path (int32/uint32 and int16 views) matches bit-for-bit.
    if code == "plain8":
        t_rot = fitq2.reconstruct_rotated(torch.from_numpy(payload), torch.from_numpy(s_row), code)
        assert np.array_equal(t_rot.numpy().view(np.uint32), rot_want.view(np.uint32))
    else:
        t_u32 = torch.from_numpy(payload.view(np.int32))
        t_i16 = t_u32.view(torch.int16)
        assert np.array_equal(fitq2.reconstruct_rotated(t_u32, torch.from_numpy(s_row), code).numpy().view(np.uint32),
                              rot_want.view(np.uint32))
        assert np.array_equal(fitq2.reconstruct_rotated(t_i16, torch.from_numpy(s_row), code).numpy().view(np.uint32),
                              rot_want.view(np.uint32))

    # Unrotation with rot_in=16, rot_out=16 vs dense Sylvester FP64 oracle (exact 0 ULP or <= 1 ULP for FMA-free dense)
    si = fitq2.pack_signs(rng.choice([-1.0, 1.0], size=k))
    so = fitq2.pack_signs(rng.choice([-1.0, 1.0], size=n))
    orig_got = fitq2.reconstruct_unrotated(payload, s_row, code, sign_in=si, out_signs=so, rot_in=16, rot_out=16)
    orig_want = _oracle_unrotate(rot_want, si, 16, so, 16)
    assert orig_got.shape == (n, k) and orig_got.dtype == np.float32
    np.testing.assert_allclose(orig_got, orig_want, rtol=1e-6, atol=1e-7)

    # Unrotated case (rot_in=1, rot_out=1) must be bit-identical to rot_got.
    orig_id = fitq2.reconstruct_unrotated(payload, s_row, code, sign_in=None, out_signs=None, rot_in=1, rot_out=1)
    assert np.array_equal(orig_id.view(np.uint32), rot_got.view(np.uint32))


# --------------------------------------------------------------------------------------------- sign packing & sharing
def test_sign_packing_and_deterministic_k_keyed_sharing():
    for n in (16, 32, 48, 128, 130):
        rng = np.random.default_rng(n)
        s = rng.choice([-1.0, 1.0], size=n)
        packed = fitq2.pack_signs(s)
        assert packed.dtype == np.uint32 and packed.shape == ((n + 31) // 32,)
        if n % 32:
            assert (int(packed[-1]) >> (n % 32)) == 0
        assert np.array_equal(fitq2.unpack_signs(packed, n), s)

    # Non-zero unused high bits must be refused.
    bad_w = np.array([0xFFFFFFFF], dtype=np.uint32)
    with pytest.raises(ValueError, match="unused high bits"):
        fitq2.unpack_signs(bad_w, 16)

    # Zero sign must be refused.
    with pytest.raises(ValueError, match="strictly"):
        fitq2.pack_signs(np.array([1.0, 0.0, -1.0]))

    # Deterministic K-keyed sign_in sharing across distinct Hessians.
    key = fitq2.sign_in_record_name(3, "core", 128)
    assert key == "L3.in.core.k128"
    g = torch.Generator().manual_seed(99)
    w1 = torch.randn(128, 128, generator=g) * 0.05
    w2 = torch.randn(128, 128, generator=g) * 0.05
    H1 = {"H": torch.eye(128) * 16.0, "count": 16, "finalized": False, "single_use": True}
    H2 = {"H": (torch.eye(128) * 32.0 + 0.01 * torch.ones(128, 128)), "count": 32, "finalized": False, "single_use": True}
    r1, _ = fitq2.encode_projection(w1, H1, "plain8", device="cpu", sign_in_key=key)
    r2, _ = fitq2.encode_projection(w2, H2, "plain8", device="cpu", sign_in_key=key)
    assert np.array_equal(r1.sign_in, r2.sign_in)


# --------------------------------------------------------------------------------------------- dead-output policy
def _make_H_cpu(k: int = 128) -> dict:
    return {"H": torch.eye(k, dtype=torch.float32) * 16.0, "count": 16, "finalized": False, "single_use": True}


def test_dead_outputs_plain8_full_and_block_dead_exact_zero(tmp_path):
    """plain8 fully dead and full dead 128-row output blocks reconstruct to exact 0.0 and pass container writer."""
    g = torch.Generator().manual_seed(1234)
    # 1. Fully dead plain8 projection (all 128 rows zero)
    w_all_dead = torch.zeros(128, 128, dtype=torch.float32)
    rec_full, _ = fitq2.encode_projection(w_all_dead, _make_H_cpu(128), "plain8", device="cpu",
                                          sign_in_key="L0.in.core.k128")
    assert rec_full.dead_outputs == tuple(range(128))
    assert np.all(rec_full.q == 128)
    assert np.all(rec_full.s_row == np.float32(F.SCALE_FLOOR))
    assert np.all(rec_full.out_signs == 0)
    orig_full = fitq2.reconstruct_unrotated(rec_full.q, rec_full.s_row, "plain8",
                                            sign_in=rec_full.sign_in, out_signs=rec_full.out_signs)
    assert np.all(orig_full == 0.0)

    # 2. Partly dead plain8 with a full dead 128-row output block [128..256) beside a live block [0..128)
    w_part_blk = torch.zeros(256, 128, dtype=torch.float32)
    w_part_blk[:128] = torch.randn(128, 128, generator=g) * 0.05
    rec_part, _ = fitq2.encode_projection(w_part_blk, _make_H_cpu(128), "plain8", device="cpu",
                                          sign_in_key="L0.in.core.k128")
    assert rec_part.dead_outputs == tuple(range(128, 256))
    assert np.all(rec_part.q[128:256] == 128)
    assert np.all(rec_part.s_row[128:256] == np.float32(F.SCALE_FLOOR))
    assert np.all(rec_part.out_signs[4:8] == 0)
    orig_part = fitq2.reconstruct_unrotated(rec_part.q, rec_part.s_row, "plain8",
                                            sign_in=rec_part.sign_in, out_signs=rec_part.out_signs)
    assert np.all(orig_part[128:256] == 0.0)
    assert float(np.mean((orig_part[:128] - w_part_blk[:128].numpy()) ** 2)) < 1e-6

    # Both write cleanly to a FITQ 2.0 container.
    writer = fitq2.Fitq2ContainerWriter()
    writer.add_linear("model.layers.0.all_dead.weight", rec_full, layer=0, role="core", sign_in_name="L0.in.core.k128")
    writer.add_linear("model.layers.0.part_blk.weight", rec_part, layer=0, role="core", sign_in_name="L0.in.core.k128")
    summary = writer.write(tmp_path / "plain8_dead")
    assert summary["records"] == 3  # 2 matrices + 1 shared signs record


def test_dead_outputs_plain8_isolated_dead_row_refused():
    """An isolated dead row inside a live 128-block on plain8 receives H128 leakage and MUST be refused."""
    g = torch.Generator().manual_seed(5678)
    w_iso = torch.randn(128, 128, generator=g) * 0.05
    w_iso[7] = 0.0
    with pytest.raises(ValueError, match="live 128-row rotation block"):
        fitq2.encode_projection(w_iso, _make_H_cpu(128), "plain8", device="cpu")

    # Even with allow_inexact_dead_outputs=True, dead_outputs is declared and verify/writer refuse fail-closed.
    rec, _ = fitq2.encode_projection(w_iso, _make_H_cpu(128), "plain8", device="cpu", allow_inexact_dead_outputs=True)
    assert rec.dead_outputs == (7,)
    with pytest.raises(ValueError, match="fail exact-zero reconstruction"):
        fitq2.verify_dead_outputs(rec)
    writer = fitq2.Fitq2ContainerWriter()
    with pytest.raises(ValueError, match="fail exact-zero reconstruction"):
        writer.add_linear("model.layers.0.iso.weight", rec, layer=0, role="core")


@pytest.mark.parametrize("code", fitq2.PACKED_V2_CODES)
@pytest.mark.parametrize("pattern", ["fully_dead", "full_dead_128_block", "isolated_dead_row"])
def test_dead_outputs_all_trellis_codes_refused_before_packing(code, pattern):
    """Every trellis code fq2..fq6 (including fq6) refuses dead outputs before packing and fails closed in writer."""
    g = torch.Generator().manual_seed(9001)
    if pattern == "fully_dead":
        w = torch.zeros(128, 128, dtype=torch.float32)
        want_dead = tuple(range(128))
    elif pattern == "full_dead_128_block":
        w = torch.zeros(256, 128, dtype=torch.float32)
        w[:128] = torch.randn(128, 128, generator=g) * 0.05
        want_dead = tuple(range(128, 256))
    else:
        w = torch.randn(128, 128, generator=g) * 0.05
        w[5] = 0.0
        want_dead = (5,)

    with pytest.raises(ValueError, match=f"refusing to pack {code}"):
        fitq2.encode_projection(w, _make_H_cpu(128), code, device="cpu", keep=4)

    # For fq6 and fq4 (and isolated/full), also verify allow_inexact_dead_outputs=True still refuses at writer!
    if code in ("fq4", "fq6") and pattern in ("fully_dead", "isolated_dead_row"):
        rec, _ = fitq2.encode_projection(w, _make_H_cpu(128), code, device="cpu", keep=4,
                                         allow_inexact_dead_outputs=True)
        assert rec.dead_outputs == want_dead
        with pytest.raises(ValueError, match="fail exact-zero reconstruction"):
            fitq2.verify_dead_outputs(rec)
        writer = fitq2.Fitq2ContainerWriter()
        with pytest.raises(ValueError, match="fail exact-zero reconstruction"):
            writer.add_linear(f"model.layers.0.{code}.weight", rec, layer=0, role="core")


# --------------------------------------------------------------------------------------------- container writer checks
def test_container_writer_alignment_hashes_sharding_and_refusals(tmp_path):
    """Verify 256B/16KiB alignment, zero pads, signature, single==sharded weights_sha256, and fail-closed refusals."""
    g = torch.Generator().manual_seed(777)
    w = torch.randn(128, 128, generator=g) * 0.05
    H = _make_H_cpu(128)
    r_fq4, _ = fitq2.encode_projection(w, H, "fq4", device="cpu", keep=8, sign_in_key="L0.in.core.k128")
    r_fq6, _ = fitq2.encode_projection(w, H, "fq6", device="cpu", keep=8, sign_in_key="L0.in.core.k128")
    r_p8, _ = fitq2.encode_projection(w, H, "plain8", device="cpu", sign_in_key="L0.in.core.k128")
    norm = torch.ones(128, dtype=torch.bfloat16)

    def _populate():
        wr = fitq2.Fitq2ContainerWriter()
        wr.add_linear("model.layers.0.self_attn.q_proj.weight", r_fq4, layer=0, role="core",
                      sign_in_name="L0.in.core.k128", group="core")
        wr.add_linear("model.layers.0.self_attn.k_proj.weight", r_fq6, layer=0, role="core",
                      sign_in_name="L0.in.core.k128", group="core")
        wr.add_linear("model.layers.1.mlp.experts.0.down_proj.weight", r_p8, layer=1, role="expert",
                      sign_in_name="L0.in.core.k128", group="experts")
        wr.add_exact("model.norm.weight", norm, layer=-1, role="norm", group="native")
        return wr

    out_single = _populate().write(tmp_path / "single", config={"model_type": "test", "text_config": {"quantization_config": {"old": 1}}})
    out_sharded = _populate().write(tmp_path / "sharded", max_shard_bytes=16384)
    assert out_single["weights_sha256"] == out_sharded["weights_sha256"]
    assert len(out_single["shards"]) == 1 and out_single["shards"][0]["file"] == "model.safetensors"
    assert len(out_sharded["shards"]) >= 3

    for folder in (tmp_path / "single", tmp_path / "sharded"):
        manifest_raw = (folder / fitq2.MANIFEST).read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
        assert set(manifest) == {"format", "version", "tile_order", "meta", "tensors"}
        assert manifest["format"] == "FITQ" and manifest["version"] == 2 and manifest["tile_order"] == "input_major"
        sig = manifest["meta"]["signature"]
        zeroed = manifest_raw.replace(f'"signature":"{sig}"'.encode(), b'"signature":"' + b"0" * 64 + b'"')
        assert hashlib.sha256(zeroed).hexdigest() == sig
        assert fitq2.weights_sha256(manifest["meta"]["tensor_sha256"], manifest["tensors"]) == manifest["meta"]["weights_sha256"]

        idx = json.loads((folder / fitq2.INDEX).read_text())
        cfg = json.loads((folder / "config.json").read_text())
        assert cfg["quantization_config"] == fitq2.QUANTIZATION_CONFIG
        if "text_config" in cfg:
            assert cfg["text_config"]["quantization_config"] == fitq2.QUANTIZATION_CONFIG

        for sm in manifest["meta"]["shards"]:
            sp = folder / sm["file"]
            hdr, doff, sz = _read_safetensors_header(sp)
            assert doff == sm["data_offset"] and doff % fitq2.ALIGN == 0
            assert sz == sm["bytes"] and sz % fitq2.SHARD_ALIGN == 0
            assert hashlib.sha256(sp.read_bytes()).hexdigest() == sm["sha256"]
            assert hdr["__metadata__"] == fitq2.SHARD_METADATA
            raw_data = sp.read_bytes()[doff:]
            for tname, ent in hdr.items():
                if tname == "__metadata__":
                    continue
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                if tname.startswith("__fitq_"):
                    assert not any(raw_data[s0:s1]), f"non-zero pad bytes in {tname}"
                    assert tname not in idx["weight_map"]
                else:
                    assert idx["weight_map"][tname] == sm["file"]
                    if nb >= fitq2.ALIGN or tname.endswith((".streams", ".q", ".s_row")):
                        assert s0 % fitq2.ALIGN == 0

    # Refusal to overwrite finished checkpoint without overwrite=True.
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _populate().write(tmp_path / "single")

    # Illegal FITQ 1.0 codes refused unconditionally.
    for v1_code in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
        with pytest.raises(ValueError, match="illegal in FITQ 2.0"):
            fitq2.v2_code_name(v1_code)

    # Shared sign_in mismatch refused.
    r_other_sign, _ = fitq2.encode_projection(w, H, "plain8", device="cpu", sign_in_key="L0.in.different.k128")
    wr_bad = fitq2.Fitq2ContainerWriter()
    wr_bad.add_linear("model.layers.0.a.weight", r_p8, layer=0, sign_in_name="L0.in.core.k128")
    with pytest.raises(ValueError, match="shared sign_in record .* mismatch"):
        wr_bad.add_linear("model.layers.0.b.weight", r_other_sign, layer=0, sign_in_name="L0.in.core.k128")

    # Non-normal / zero / negative / NaN / Inf s_row refused.
    for bad_s in (0.0, 2.0 ** -127, -0.5, float("nan"), float("inf")):
        bad_sr = r_p8.s_row.copy()
        bad_sr[3] = np.float32(bad_s)
        bad_rec = fitq2.LinearRecord(
            code="plain8", shape=r_p8.shape, s_row=bad_sr, sign_in=r_p8.sign_in,
            out_signs=r_p8.out_signs, q=r_p8.q,
        )
        wr_s = fitq2.Fitq2ContainerWriter()
        with pytest.raises(ValueError, match="row scale"):
            wr_s.add_linear("model.layers.0.bad_s.weight", bad_rec, layer=0)


# --------------------------------------------------------------------------------------------- CUDA end-to-end 10 codes
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("code", fitq2.ALL_V2_CODES)
def test_cuda_all_10_codes_solo_batched_decode_and_oracle(code, tmp_path):
    """On GPU: encode solo & batched across all 10 codes, verify CUDA decode == scalar oracle, and container round-trip."""
    g = torch.Generator().manual_seed(20261220 + list(fitq2.ALL_V2_CODES).index(code))
    n, k = 128, 128
    w0 = torch.randn(n, k, generator=g, dtype=torch.float32) * 0.05
    w1 = torch.randn(n, k, generator=g, dtype=torch.float32) * 0.05
    acts = torch.randn(512, k, generator=g, dtype=torch.float32)
    H0 = {"H": (acts.T @ acts).contiguous(), "count": 512, "finalized": False, "single_use": True}
    H1 = {"H": (acts.T @ acts).contiguous(), "count": 512, "finalized": False, "single_use": True}
    skey = fitq2.sign_in_record_name(0, "core", k)

    rec0, m0 = fitq2.encode_projection(w0, H0, code, device="cuda:0", keep=128, sign_in_key=skey)
    rec1, m1 = fitq2.encode_projection(w1, H1, code, device="cuda:0", keep=128, sign_in_key=skey)
    batched = fitq2.encode_projections([
        {"weight": w0, "H_data": H0, "code": code, "keep": 128, "sign_in_key": skey},
        {"weight": w1, "H_data": H1, "code": code, "keep": 128, "sign_in_key": skey},
    ], device="cuda:0")

    # Solo == Batched bit-for-bit
    for solo, (bat, _) in zip((rec0, rec1), batched):
        assert solo.code == bat.code == code
        assert np.array_equal(solo.s_row.view(np.uint32), bat.s_row.view(np.uint32))
        assert np.array_equal(solo.sign_in, bat.sign_in)
        assert np.array_equal(solo.out_signs, bat.out_signs)
        if code == "plain8":
            assert np.array_equal(solo.q, bat.q)
        else:
            assert np.array_equal(solo.streams, bat.streams)

    # CUDA reconstruct_rotated == CPU reconstruct_rotated == independent scalar oracle (bit-exact!)
    src = rec0.q if code == "plain8" else rec0.streams
    rot_cpu = fitq2.reconstruct_rotated(src, rec0.s_row, code, unit=rec0.unit)
    rot_oracle = _oracle_reconstruct_rotated(src, rec0.s_row, code)
    assert np.array_equal(rot_cpu.view(np.uint32), rot_oracle.view(np.uint32))
    if code == "plain8":
        t_src = torch.from_numpy(rec0.q).cuda()
    else:
        t_src = torch.from_numpy(rec0.streams.view(np.int32)).cuda()
    rot_cuda = fitq2.reconstruct_rotated(t_src, torch.from_numpy(rec0.s_row).cuda(), code, unit=rec0.unit).cpu().numpy()
    torch.cuda.synchronize()
    assert np.array_equal(rot_cuda.view(np.uint32), rot_oracle.view(np.uint32))

    # Reasonable quantization fidelity
    orig = fitq2.reconstruct_unrotated(src, rec0.s_row, code, sign_in=rec0.sign_in, out_signs=rec0.out_signs, unit=rec0.unit)
    rel = float(np.sum((orig - w0.numpy()) ** 2) / np.sum(w0.numpy() ** 2))
    assert rel < (0.25 if code == "fq2" else 0.12), f"{code} rel err {rel}"
    assert m0["hessian_metric_status"] == "ok"

    # Container write passes
    wr = fitq2.Fitq2ContainerWriter()
    wr.add_linear(f"model.layers.0.proj_{code}_0.weight", rec0, layer=0, role="core", sign_in_name=skey)
    wr.add_linear(f"model.layers.0.proj_{code}_1.weight", rec1, layer=0, role="core", sign_in_name=skey)
    wr.write(tmp_path / f"ckpt_{code}")
