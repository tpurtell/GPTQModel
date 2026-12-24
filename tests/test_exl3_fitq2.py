# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 native row-major encoder, decoder, dead-output policy, and container writer tests.

Validates:
  - Normative FORMAT_2_DEV.md weights_sha256 test vector and single/sharded layout invariance;
  - Independent scalar NumPy/FP64 FITQ 2.0 oracle bit-exactness across all 16 codes (fq0p5..fq6, plain8),
    planar fq4/fq6 words, row-major in-tile order (p = 16*n + k), raw row-major plain8 uint8 [N, K],
    and FP64 Sylvester Hadamard unrotation rounded once to FP32;
  - Exact dead-output policy across all 16 codes (fully dead, full dead 128-block, isolated dead row);
  - Deterministic K-keyed sign_in sharing (L<l>.in.<stack>.k<K>) and mismatch refusal;
  - FITQ 2.0 safetensors container writer (256B tensor/header alignment, 16 KiB shard alignment, zero pads,
    canonical manifest + signature, index, 4-key config.json, overwrite refusal, illegal v1 t2..t6 refusal);
  - CUDA solo, batched, fused, and retry paths bit-identical to independent reference across all 16 codes.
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

# Independent FORMAT_2_DEV.md §2 code specs (never importing fitq2's decoder internals). V is the values per step
# (256 / V steps per tile, 4 when absent); the codes below 2 bits use the families of §2.1 by name.
_ORACLE_SPECS = {
    "fq0p5":  dict(L=32, kS=8,  f_bits=0, fam="v16_lin",  V=16, sc=1, delta=0, centre=1.5,  unit_hex=0x3F40BFF2, W=4),
    "fq0p75": dict(L=32, kS=12, f_bits=0, fam="v16_tern", V=16, sc=1, delta=0, centre=1.0,  unit_hex=0x3FA43882, W=6),
    "fq1":    dict(L=32, kS=8,  f_bits=0, fam="u4_v8",    V=8,  sc=1, delta=0, centre=7.5,  unit_hex=0x3E56958A, W=8),
    "fq1p25": dict(L=32, kS=10, f_bits=0, fam="q2",       V=8,  sc=1, delta=0, centre=15.0, unit_hex=0x3E18AD25, W=10),
    "fq1p5":  dict(L=32, kS=12, f_bits=0, fam="q2",       V=8,  sc=1, delta=0, centre=15.0, unit_hex=0x3E19EED5, W=12),
    "fq1p75": dict(L=32, kS=7,  f_bits=0, fam="q2",       V=4,  sc=1, delta=0, centre=15.0, unit_hex=0x3E24ED9B, W=14),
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


# Tight ~1.5x measured Gaussian/Wishart relative MSE bounds ||W_oracle - W||_F^2 / ||W||_F^2 per code.
_MAX_SOURCE_REL_ERR: dict[str, float] = {
    "fq0p5":  0.87,     # measured 0.579 (test seed), 0.574..0.579 over 5 seeds
    "fq0p75": 0.62,     # measured 0.413, 0.407..0.413
    "fq1":    0.47,     # measured 0.307, 0.306..0.310
    "fq1p25": 0.34,     # measured 0.222, 0.217..0.222
    "fq1p5":  0.24,     # measured 0.156, 0.154..0.156
    "fq1p75": 0.18,     # measured 0.120, 0.120..0.121
    "fq2":    0.125,
    "fq2p5":  0.065,
    "fq3":    0.032,
    "fq3p5":  0.016,
    "fq4":    0.008,
    "fq4p5":  0.004,
    "fq5":    0.002,
    "fq5p5":  0.00125,
    "fq6":    0.00055,
    "plain8": 0.00008,
}


# Per-code seed offsets: the first 10 codes keep the offsets they had in the 10-code ladder, the codes below 2 bits
# follow.
_SEED_INDEX: dict[str, int] = {c: i for i, c in enumerate(
    ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8",
     "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"))}


def _oracle_decode_tile_u32(words: list[int], code: str) -> list[int]:
    """Independent scalar bit-by-bit FITQ 2.0 tile decoder from FORMAT_2_DEV.md §2–§3."""
    sp = _ORACLE_SPECS[code]
    L, kS, fb, fam, sc, delta = sp["L"], sp["kS"], sp["f_bits"], sp["fam"], sp["sc"], sp["delta"]
    V = sp.get("V", 4)
    steps = 256 // V
    ring_bits = steps * kS
    wc = (ring_bits + 31) // 32
    bits = [(words[i >> 5] >> (31 - (i & 31))) & 1 for i in range(ring_bits)]
    fw = words[wc:]
    q_out = []
    for t in range(steps):
        x = 0
        for bi in range(kS * (t + 1) - L, kS * (t + 1)):
            x = (x << 1) | bits[bi % ring_bits]
        A = (x * _K0[t & 3]) & M32
        B = (x * _K1[t & 3]) & M32
        if fam in ("v16_lin", "v16_tern", "u4_v8") or V == 8:
            # Lane v = 4 * quad + byte e, scalar per lane from §2.1.
            for v in range(V):
                quad, e = v >> 2, v & 3
                if fam == "v16_lin":
                    c = (A >> (8 * e + 2 * quad)) & 3
                elif fam == "v16_tern":
                    two = (A >> (8 * e + 2 * quad)) & 3
                    c = (two & 1) + (two >> 1)
                elif fam == "u4_v8":
                    c = (A >> (8 * e + 4 * quad)) & 15
                else:
                    X = A if quad == 0 else B
                    c = ((X >> (8 * e)) & 15) + ((X >> (8 * e + 4)) & 15)
                q_out.append(sc * c)
            continue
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
    """Bit-exact FP32 rotated & FP64->FP32 unrotated match against independent scalar/dense oracle on all 16 codes."""
    rng = np.random.default_rng(1035 + _SEED_INDEX[code])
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
    """Every trellis code fq0p5..fq6 (including fq6) refuses dead outputs before packing and fails closed in writer."""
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
        assert "required_features" not in manifest["meta"]
        assert "model" not in manifest["meta"] and "model_type" not in manifest["meta"]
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

    # Manifest schema alignment (NIT 4): omit empty required_features, emit DESIGN §4 meta.model object.
    out_model = _populate().write(
        tmp_path / "with_model_auto",
        config={"model_type": "qwen4_moe"},
        model_type="qwen4_moe",
        required_features=[],
    )
    m_auto = json.loads((tmp_path / "with_model_auto" / fitq2.MANIFEST).read_text())
    assert "required_features" not in m_auto["meta"]
    assert "model_type" not in m_auto["meta"]
    cfg_sha = hashlib.sha256((tmp_path / "with_model_auto" / "config.json").read_bytes()).hexdigest()
    assert m_auto["meta"]["model"] == {"model_type": "qwen4_moe", "config_sha256": cfg_sha}
    assert out_model["weights_sha256"] == out_single["weights_sha256"]

    explicit_sha = "ab" * 32
    _populate().write(
        tmp_path / "with_model_explicit",
        config={"model_type": "qwen4_moe"},
        model_type="qwen4_moe",
        config_sha256=explicit_sha,
    )
    m_exp = json.loads((tmp_path / "with_model_explicit" / fitq2.MANIFEST).read_text())
    assert m_exp["meta"]["model"] == {"model_type": "qwen4_moe", "config_sha256": explicit_sha}

    with pytest.raises(ValueError, match="config_sha256"):
        _populate().write(tmp_path / "bad_sha", model_type="qwen4_moe", config_sha256="not-hex")


def test_container_writer_overwrite_crash_safe_and_cleans_stale_shards(tmp_path, monkeypatch):
    """overwrite=True stages into a sibling dir and atomically swaps: crash leaves prior checkpoint intact,
    and overwriting a multi-shard checkpoint with a smaller single-shard one removes all stale shards."""
    g = torch.Generator().manual_seed(888)
    w = torch.randn(128, 128, generator=g) * 0.05
    H = _make_H_cpu(128)
    r_fq4, _ = fitq2.encode_projection(w, H, "fq4", device="cpu", keep=8, sign_in_key="L0.in.core.k128")
    r_fq6, _ = fitq2.encode_projection(w, H, "fq6", device="cpu", keep=8, sign_in_key="L0.in.core.k128")
    r_p8, _ = fitq2.encode_projection(w, H, "plain8", device="cpu", sign_in_key="L0.in.core.k128")

    wr_large = fitq2.Fitq2ContainerWriter()
    wr_large.add_linear("model.layers.0.self_attn.q_proj.weight", r_fq4, layer=0, role="core",
                        sign_in_name="L0.in.core.k128", group="core")
    wr_large.add_linear("model.layers.1.self_attn.k_proj.weight", r_fq6, layer=1, role="core",
                        sign_in_name="L0.in.core.k128", group="core")
    wr_large.add_linear("model.layers.2.mlp.experts.0.down_proj.weight", r_p8, layer=2, role="expert",
                        sign_in_name="L0.in.core.k128", group="experts")

    ckpt_dir = tmp_path / "ckpt"
    res_large = wr_large.write(ckpt_dir, max_shard_bytes=16384)
    assert len(res_large["shards"]) >= 3
    orig_shards = sorted(p.name for p in ckpt_dir.glob("*.safetensors"))
    orig_manifest = (ckpt_dir / fitq2.MANIFEST).read_bytes()

    wr_small = fitq2.Fitq2ContainerWriter()
    wr_small.add_linear("model.layers.0.self_attn.q_proj.weight", r_p8, layer=0, role="core",
                        sign_in_name="L0.in.core.k128", group="core")

    # Simulate mid-write failure during overwrite=True: prior checkpoint must stay intact and zero staging dirs leak.
    orig_write_shard = fitq2.Fitq2ContainerWriter._write_shard

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated disk error during overwrite")

    monkeypatch.setattr(fitq2.Fitq2ContainerWriter, "_write_shard", staticmethod(_boom))
    with pytest.raises(RuntimeError, match="simulated disk error"):
        wr_small.write(ckpt_dir, overwrite=True)
    assert sorted(p.name for p in ckpt_dir.glob("*.safetensors")) == orig_shards
    assert (ckpt_dir / fitq2.MANIFEST).read_bytes() == orig_manifest
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt"]

    # Real overwrite=True: smaller single-shard write atomically replaces multi-shard dir with zero stale shards.
    monkeypatch.setattr(fitq2.Fitq2ContainerWriter, "_write_shard", staticmethod(orig_write_shard))
    res_small = wr_small.write(ckpt_dir, max_shard_bytes=None, overwrite=True)
    assert len(res_small["shards"]) == 1
    assert sorted(p.name for p in ckpt_dir.glob("*.safetensors")) == ["model.safetensors"]
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt"]
    new_manifest_raw = (ckpt_dir / fitq2.MANIFEST).read_bytes()
    new_manifest = json.loads(new_manifest_raw.decode("utf-8"))
    assert len(new_manifest["meta"]["shards"]) == 1
    assert new_manifest["meta"]["weights_sha256"] == res_small["weights_sha256"]


def test_encode_projections_reuses_canonical_sign_in_and_content_dedup_key(monkeypatch):
    """encode_projections reuses one canonical fitq_su per (sign_in_key, K, seed) and tags shared raw Hessians;
    fitq._su_dedup_key keys on sign content (not object id)."""
    su_a = fitq2.derive_sign_in("L0.in.core.k128", 128, seed=787)
    su_a_copy = su_a.clone()
    su_b = fitq2.derive_sign_in("L0.in.other.k128", 128, seed=787)
    assert su_a is not su_a_copy
    assert F._su_dedup_key(su_a, su_a.reshape(128, 1)) == F._su_dedup_key(su_a_copy, su_a_copy.reshape(128, 1))
    assert F._su_dedup_key(su_a, su_a.reshape(128, 1)) != F._su_dedup_key(su_b, su_b.reshape(128, 1))

    captured_entries = []
    real_many = F.quantize_fitq_many

    def _spy_many(entries, *args, **kwargs):
        captured_entries.extend([(h, qa) for _, h, qa in entries])
        return real_many(entries, *args, **kwargs)

    monkeypatch.setattr(F, "quantize_fitq_many", _spy_many)
    g = torch.Generator().manual_seed(111)
    H_shared = _make_H_cpu(128)
    skey = fitq2.sign_in_record_name(0, "core", 128)
    specs = [
        {"weight": torch.randn(128, 128, generator=g) * 0.05, "H_data": H_shared, "code": "plain8", "sign_in_key": skey}
        for _ in range(3)
    ]
    fitq2.encode_projections(specs, device="cpu")
    assert len(captured_entries) == 3
    sus = [qa["fitq_su"] for _, qa in captured_entries]
    raw_keys = [h["_shared_raw_key"] for h, _ in captured_entries]
    assert sus[0] is sus[1] is sus[2]
    assert raw_keys[0] == raw_keys[1] == raw_keys[2]


# --------------------------------------------------------------------------------------------- CUDA end-to-end 10 codes
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("code", [c for c in fitq2.PACKED_V2_CODES if fitq2.V2_CODES[c]["bits"] >= 2])
def test_cuda_fitq_decode_rotated_alignment(code):
    """Compare the fused 2–6 bit decoder on equivalent packed views with the scalar oracle."""
    from unittest.mock import patch

    from gptqmodel.exllamav3.ext import exllamav3_ext

    rng = np.random.default_rng(1197 + _SEED_INDEX[code])
    words = rng.integers(0, 1 << 32, size=(2, 5, _ORACLE_SPECS[code]["W"]), dtype=np.uint32)
    scales = rng.uniform(1e-3, 0.25, size=80).astype(np.float32)
    i32 = torch.from_numpy(words.view(np.int32)).cuda()
    i16 = i32.view(torch.int16)
    buf = i16.new_empty(i16.numel() + 1)
    odd = buf[1:].view_as(i16)
    odd.copy_(i16)
    assert odd.is_contiguous() and odd.storage_offset() == 1 and odd.data_ptr() % 4 == 2

    icode = fitq2.internal_code(code)
    with patch.object(exllamav3_ext, "fitq_decode_rotated", wraps=exllamav3_ext.fitq_decode_rotated) as decode:
        for cols in (slice(0, 5), slice(1, 4)):
            for dtype in (torch.float32, torch.float16):
                sr = torch.from_numpy(scales[16 * cols.start:16 * cols.stop]).to(device=i16.device, dtype=dtype)
                want = _oracle_reconstruct_rotated(words[:, cols], sr.float().cpu().numpy(), code).T
                for packed in (i16, i32, i32.view(torch.uint32), odd):
                    view = packed[:, cols]
                    assert view.is_contiguous() == (cols.start == 0)
                    decode.reset_mock()
                    got = F.reconstruct_rotated(view, sr, icode)
                    decode.assert_called_once()
                    assert got.is_cuda and got.dtype == torch.float32
                    assert np.array_equal(got.cpu().numpy().view(np.uint32), want.view(np.uint32))


@cuda
@pytest.mark.parametrize("code", fitq2.ALL_V2_CODES)
def test_cuda_all_10_codes_solo_batched_decode_and_oracle(code, tmp_path):
    """On GPU: encode solo & batched across all 16 codes, verify CUDA decode == scalar oracle, and container round-trip."""
    g = torch.Generator().manual_seed(20261220 + _SEED_INDEX[code])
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

    # Tight per-code independent oracle check against original source weight W (never trusting fitq2's own decoder!)
    orig_oracle = _oracle_unrotate(rot_oracle, rec0.sign_in, fitq2.ROTATION, rec0.out_signs, fitq2.ROTATION)
    orig_f2 = fitq2.reconstruct_unrotated(src, rec0.s_row, code, sign_in=rec0.sign_in, out_signs=rec0.out_signs, unit=rec0.unit)
    np.testing.assert_allclose(orig_f2, orig_oracle, rtol=1e-6, atol=1e-7)
    w_np = w0.numpy()
    rel = float(np.sum((orig_oracle - w_np) ** 2) / np.sum(w_np ** 2))
    assert rel < _MAX_SOURCE_REL_ERR[code], f"{code} source rel err {rel:.6e} >= {_MAX_SOURCE_REL_ERR[code]}"
    diff = (orig_oracle - w_np).astype(np.float64)
    H_np = H0["H"].numpy().astype(np.float64)
    h_rel = float(np.sum((diff @ H_np) * diff) / np.sum((w_np.astype(np.float64) @ H_np) * w_np.astype(np.float64)))
    assert h_rel < _MAX_SOURCE_REL_ERR[code], f"{code} independent hessian rel err {h_rel:.6e} >= {_MAX_SOURCE_REL_ERR[code]}"
    assert abs(h_rel - m0["hessian_weighted_relative_error"]) <= max(1e-6, 1e-3 * m0["hessian_weighted_relative_error"])
    assert m0["hessian_metric_status"] == "ok"

    # Container write passes
    wr = fitq2.Fitq2ContainerWriter()
    wr.add_linear(f"model.layers.0.proj_{code}_0.weight", rec0, layer=0, role="core", sign_in_name=skey)
    wr.add_linear(f"model.layers.0.proj_{code}_1.weight", rec1, layer=0, role="core", sign_in_name=skey)
    wr.write(tmp_path / f"ckpt_{code}")


@cuda
@pytest.mark.parametrize("code", ("fq4", "fq6"))
def test_cuda_beam_ldlq_keep_2048_fused_vs_ref_and_oracle(code):
    """Exercise fitq_beam.cu keep in 1025..2048 (ldlq_load_tile / ldlq_finalize_tile) for fq4 & fq6:
    fused-vs-ref exact match (both direct_trellis=True and False) + independent oracle vs source weight."""
    icode = fitq2.internal_code(code)
    g = torch.Generator().manual_seed(20480 + (0 if code == "fq4" else 1))
    Wd = (torch.randn(128, 128, generator=g, dtype=torch.float32) * 0.05).cuda()
    L_mat = torch.tril(torch.randn(128, 128, generator=g, dtype=torch.float32) * 0.01, diagonal=-1).cuda()

    # 1. Fused (fitq_beam_kernel KM=2048, NT=1024, LDLQ_MODE=true) == pmsplit ref bit-for-bit
    wq_f, tr_f, sr_f = F._ldlq_split_impl(Wd.clone(), L_mat, icode, 2048, direct_trellis=True, use_beam=True)
    wq_r, tr_r, sr_r = F._ldlq_split_impl(Wd.clone(), L_mat, icode, 2048, direct_trellis=True, use_beam=False)
    assert torch.equal(wq_f.view(torch.int32), wq_r.view(torch.int32))
    assert torch.equal(tr_f, tr_r)
    assert torch.equal(sr_f.view(torch.int32), sr_r.view(torch.int32))

    # Also verify words_out path (direct_trellis=False) in ldlq_finalize_tile at keep=2048.
    wq_w_f, wd_f, sr_w_f = F._ldlq_split_impl(Wd[:32].clone(), L_mat[:32, :32], icode, 2048, direct_trellis=False, use_beam=True)
    wq_w_r, wd_r, sr_w_r = F._ldlq_split_impl(Wd[:32].clone(), L_mat[:32, :32], icode, 2048, direct_trellis=False, use_beam=False)
    assert torch.equal(wq_w_f.view(torch.int32), wq_w_r.view(torch.int32))
    assert torch.equal(wd_f, wd_r)
    assert torch.equal(sr_w_f.view(torch.int32), sr_w_r.view(torch.int32))

    # 2. End-to-end encode_projection(keep=2048) -> independent oracle decode vs source weight W
    n, k = 128, 128
    w0 = torch.randn(n, k, generator=g, dtype=torch.float32) * 0.05
    acts = torch.randn(512, k, generator=g, dtype=torch.float32)
    H0 = {"H": (acts.T @ acts).contiguous(), "count": 512, "finalized": False, "single_use": True}
    skey = fitq2.sign_in_record_name(0, "core", k)
    rec, m = fitq2.encode_projection(w0, H0, code, device="cuda:0", keep=2048, sign_in_key=skey)
    rot_oracle = _oracle_reconstruct_rotated(rec.streams, rec.s_row, code)
    rot_cuda = fitq2.reconstruct_rotated(
        torch.from_numpy(rec.streams.view(np.int32)).cuda(),
        torch.from_numpy(rec.s_row).cuda(),
        code,
        unit=rec.unit,
    ).cpu().numpy()
    torch.cuda.synchronize()
    assert np.array_equal(rot_cuda.view(np.uint32), rot_oracle.view(np.uint32))
    orig_oracle = _oracle_unrotate(rot_oracle, rec.sign_in, fitq2.ROTATION, rec.out_signs, fitq2.ROTATION)
    rel = float(np.sum((orig_oracle - w0.numpy()) ** 2) / np.sum(w0.numpy() ** 2))
    assert rel < _MAX_SOURCE_REL_ERR[code], f"{code} keep=2048 source rel err {rel:.6e} >= {_MAX_SOURCE_REL_ERR[code]}"
    assert m["hessian_metric_status"] == "ok"


@cuda
@pytest.mark.parametrize("code", ("fq4", "fq6"))
def test_cuda_supernova_gt_2xsm_tiles_fused_vs_ref_and_oracle(code):
    """Exercise fitq_beam.cu Supernova > 2*SM tiles branch (NT=256, 4 blk/SM) for fq4 & fq6:
    dynamically size N >= 32*SM + 128 (rounded up to multiple of 128), verify fused == ref bit-for-bit,
    and verify independent oracle decode vs source weight W within tight per-code bound."""
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    n = ((32 * sm_count + 128 + 127) // 128) * 128
    assert n % 128 == 0 and (n // 16) > 2 * sm_count
    icode = fitq2.internal_code(code)
    g = torch.Generator().manual_seed(32000 + (0 if code == "fq4" else 1))

    # 1. Fused (Supernova > 2*SM NT=256) == pmsplit ref bit-for-bit across 2 K-blocks with LDLQ feedback.
    Wd = (torch.randn(32, n, generator=g, dtype=torch.float32) * 0.05).cuda()
    L_mat = torch.tril(torch.randn(32, 32, generator=g, dtype=torch.float32) * 0.01, diagonal=-1).cuda()
    wq_f, tr_f, sr_f = F._ldlq_split_impl(Wd.clone(), L_mat, icode, 128, direct_trellis=True, use_beam=True)
    wq_r, tr_r, sr_r = F._ldlq_split_impl(Wd.clone(), L_mat, icode, 128, direct_trellis=True, use_beam=False)
    assert torch.equal(wq_f.view(torch.int32), wq_r.view(torch.int32))
    assert torch.equal(tr_f, tr_r)
    assert torch.equal(sr_f.view(torch.int32), sr_r.view(torch.int32))

    # 2. End-to-end encode_projection on [N, 128] -> independent oracle decode on head/mid/tail 128-row blocks
    #    (including the >2*SM tail tiles!) + full matrix rel error vs source weight W.
    k = 128
    w0 = torch.randn(n, k, generator=g, dtype=torch.float32) * 0.05
    acts = torch.randn(512, k, generator=g, dtype=torch.float32)
    H0 = {"H": (acts.T @ acts).contiguous(), "count": 512, "finalized": False, "single_use": True}
    skey = fitq2.sign_in_record_name(0, "core", k)
    rec, m = fitq2.encode_projection(w0, H0, code, device="cuda:0", keep=128, sign_in_key=skey)
    rot_cuda = fitq2.reconstruct_rotated(
        torch.from_numpy(rec.streams.view(np.int32)).cuda(),
        torch.from_numpy(rec.s_row).cuda(),
        code,
        unit=rec.unit,
    ).cpu().numpy()
    torch.cuda.synchronize()
    # Independent scalar oracle verification on head, middle, and >2*SM tail 128-row blocks.
    w_np = w0.numpy()
    for blk_row in (0, (n // 256) * 128, n - 128):
        t0, t1 = blk_row // 16, (blk_row + 128) // 16
        rot_blk_oracle = _oracle_reconstruct_rotated(rec.streams[:, t0:t1, :], rec.s_row[blk_row:blk_row + 128], code)
        assert np.array_equal(rot_cuda[blk_row:blk_row + 128].view(np.uint32), rot_blk_oracle.view(np.uint32))
        blk_os = rec.out_signs[blk_row // 32:(blk_row + 128) // 32]
        orig_blk = _oracle_unrotate(rot_blk_oracle, rec.sign_in, fitq2.ROTATION, blk_os, fitq2.ROTATION)
        blk_rel = float(np.sum((orig_blk - w_np[blk_row:blk_row + 128]) ** 2) / np.sum(w_np[blk_row:blk_row + 128] ** 2))
        assert blk_rel < _MAX_SOURCE_REL_ERR[code], f"{code} supernova >2*SM blk@{blk_row} rel {blk_rel:.6e}"
    orig_full = fitq2.reconstruct_unrotated(
        rec.streams, rec.s_row, code, sign_in=rec.sign_in, out_signs=rec.out_signs, unit=rec.unit
    )
    full_rel = float(np.sum((orig_full - w_np) ** 2) / np.sum(w_np ** 2))
    assert full_rel < _MAX_SOURCE_REL_ERR[code], f"{code} supernova >2*SM full rel {full_rel:.6e}"
    assert m["hessian_metric_status"] == "ok"


@cuda
def test_cuda_qkv_shared_sign_in_factors_hessian_once(monkeypatch):
    """q/k/v sharing H and sign_in (via sign_in_key OR distinct cloned sign_in tensors) factor H only once,
    while distinct sign_in vectors never falsely deduplicate."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q

    calls = 0
    real_finalize = Q.finalize_capture_H

    def _counting_finalize(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_finalize(*args, **kwargs)

    monkeypatch.setattr(Q, "finalize_capture_H", _counting_finalize)

    g = torch.Generator().manual_seed(4242)
    n, k = 128, 128
    ws = [torch.randn(n, k, generator=g, dtype=torch.float32) * 0.05 for _ in range(3)]
    acts = torch.randn(512, k, generator=g, dtype=torch.float32)
    H_shared = {"H": (acts.T @ acts).contiguous(), "count": 512, "finalized": False, "single_use": True}
    skey = fitq2.sign_in_record_name(0, "core", k)

    # 1. Shared sign_in_key -> H factored once for all 3 (q, k, v).
    calls = 0
    res_key = fitq2.encode_projections(
        [{"weight": w, "H_data": H_shared, "code": "fq4", "keep": 64, "sign_in_key": skey} for w in ws],
        device="cuda:0",
    )
    assert calls == 1, f"expected 1 H factorization for q/k/v sharing sign_in_key, got {calls}"

    # 2. Distinct cloned sign_in tensors with identical values -> still factored once (content hash dedup!).
    su_base = fitq2.derive_sign_in(skey, k, seed=787)
    calls = 0
    res_clones = fitq2.encode_projections(
        [{"weight": w, "H_data": H_shared, "code": "fq4", "keep": 64, "sign_in": su_base.clone()} for w in ws],
        device="cuda:0",
    )
    assert calls == 1, f"expected 1 H factorization for q/k/v with distinct cloned sign_in tensors, got {calls}"
    for (r_a, _), (r_b, _) in zip(res_key, res_clones):
        assert np.array_equal(r_a.streams, r_b.streams)
        assert np.array_equal(r_a.s_row.view(np.uint32), r_b.s_row.view(np.uint32))

    # 3. Two distinct sign_in keys across 3 projections -> factored exactly twice (no false dedup!).
    calls = 0
    fitq2.encode_projections(
        [
            {"weight": ws[0], "H_data": H_shared, "code": "fq4", "keep": 64, "sign_in_key": "L0.in.a.k128"},
            {"weight": ws[1], "H_data": H_shared, "code": "fq4", "keep": 64, "sign_in_key": "L0.in.a.k128"},
            {"weight": ws[2], "H_data": H_shared, "code": "fq4", "keep": 64, "sign_in_key": "L0.in.b.k128"},
        ],
        device="cuda:0",
    )
    assert calls == 2, f"expected 2 H factorizations for 2 distinct sign_in keys, got {calls}"


@cuda
@pytest.mark.parametrize("code", [c for c in fitq2.PACKED_V2_CODES if fitq2.V2_CODES[c]["bits"] < 2])
def test_cuda_lowbit_overflowing_targets_refused_and_large_finite_exact(code):
    """Codes below 2 bits: a tile whose every path overflows FP32 (one target of 1e20 squares to +inf) has no finite path.
    The fused encoder, its exact fallback and the reference search all refuse it, never storing a path. A tile of large
    but finite costs (1e17) still encodes bit-identically on the three."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S
    icode = fitq2.internal_code(code)
    g = torch.Generator().manual_seed(1051 + _SEED_INDEX[code])
    X = torch.randn(4, icode.steps, icode.V, generator=g, dtype=torch.float32).cuda() * 4.0
    big = X.clone()
    big[1, 3, 0] = 1e17
    want = S.encode_tiles(big, icode, 64, reference=True)
    assert torch.equal(S.encode_tiles(big, icode, 64), want)
    assert torch.equal(S.encode_tiles(big, icode, 64, exact=True), want)
    over = X.clone()
    over[2, 5, 1] = 1e20
    for kwargs in ({}, {"exact": True}, {"reference": True}):
        with pytest.raises(RuntimeError, match="no finite path"):
            S.encode_tiles(over, icode, 64, **kwargs)


@cuda
@pytest.mark.parametrize("code", [c for c in fitq2.PACKED_V2_CODES if fitq2.V2_CODES[c]["bits"] < 2])
def test_cuda_lowbit_direct_ldlq_and_cuda_decode_bit_exact(code, monkeypatch):
    """Fused direct-pack LDLQ (solo + lockstep multi-matrix, with and without L) and CUDA rotated decode
    (fp32/fp16 srow, int16/int32/uint32 trellis, odd-offset int16 view, strided interior slice) match the
    reference path and scalar oracle bit-for-bit across all 6 low-bit codes."""
    from gptqmodel.exllamav3 import ext as ext_mod
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S

    icode = fitq2.internal_code(code)
    g = torch.Generator().manual_seed(10690 + _SEED_INDEX[code])
    w0 = (torch.randn(32, 64, generator=g, dtype=torch.float32) * 0.05).cuda()
    w1 = (torch.randn(32, 64, generator=g, dtype=torch.float32) * 0.05).cuda()
    L0 = torch.tril(torch.randn(32, 32, generator=g, dtype=torch.float32) * 0.01, diagonal=-1).cuda()
    L1 = torch.tril(torch.randn(32, 32, generator=g, dtype=torch.float32) * 0.01, diagonal=-1).cuda()

    for ws, Ls in (([w0], [L0]), ([w0, w1], [L0, L1]), ([w0, w1], [None, None])):
        got = S.ldlq_many(ws, Ls, icode, 32, reference=False)
        ref = S.ldlq_many(ws, Ls, icode, 32, reference=True)
        for (wq_g, tr_g, sr_g), (wq_r, tr_r, sr_r) in zip(got, ref):
            assert torch.equal(wq_g.view(torch.int32), wq_r.view(torch.int32))
            assert torch.equal(tr_g, tr_r)
            assert torch.equal(sr_g.view(torch.int32), sr_r.view(torch.int32))

    # Spy on the fused CUDA op to prove reconstruct_rotated dispatches it rather than falling back to Python.
    fused_decode_calls = 0
    real_fused_decode = ext_mod.exllamav3_ext.fitq2_lowbit_decode_rotated

    def _spy_fused_decode(*args, **kwargs):
        nonlocal fused_decode_calls
        fused_decode_calls += 1
        return real_fused_decode(*args, **kwargs)

    monkeypatch.setattr(ext_mod.exllamav3_ext, "fitq2_lowbit_decode_rotated", _spy_fused_decode)

    def _assert_cuda_decode_matches(tr_t: torch.Tensor, sr_t: torch.Tensor, want_rot: np.ndarray) -> None:
        before = fused_decode_calls
        got_rot = F.reconstruct_rotated(tr_t, sr_t, icode)
        assert fused_decode_calls == before + 1, (
            f"expected fused fitq2_lowbit_decode_rotated dispatch for {code} "
            f"(trellis={tr_t.dtype} {tuple(tr_t.shape)} contig={tr_t.is_contiguous()} offset={tr_t.storage_offset()})"
        )
        assert got_rot.is_cuda and got_rot.dtype == torch.float32
        assert np.array_equal(got_rot.cpu().numpy().view(np.uint32), want_rot.view(np.uint32))

    # 1. CUDA reconstruct_rotated on int16, int32, actual uint32, and odd-offset misaligned int16 views
    #    with both fp32 and fp16 srow matches the scalar oracle bit-for-bit.
    _, tr_i16, sr_f32 = S.ldlq_many([w0], [L0], icode, 32)[0]
    tr_i32 = tr_i16.view(torch.int32)
    tr_u32 = tr_i16.view(torch.uint32)
    assert tr_i32.dtype == torch.int32 and tr_u32.dtype == torch.uint32

    odd_buf = torch.full((tr_i16.numel() + 1,), 0x5A5A, dtype=torch.int16, device=tr_i16.device)
    odd_buf[1:].copy_(tr_i16.reshape(-1))
    tr_i16_odd = odd_buf[1:].view(tr_i16.shape)
    assert tr_i16_odd.is_contiguous()
    assert tr_i16_odd.storage_offset() == 1
    assert (tr_i16_odd.data_ptr() & 3) == 2

    streams_np = tr_i32.cpu().numpy().view(np.uint32)
    for sr_t in (sr_f32, sr_f32.to(torch.float16)):
        want_rot = _oracle_reconstruct_rotated(streams_np, sr_t.to(torch.float32).cpu().numpy(), code).T
        for tr_t in (tr_i16, tr_i32, tr_u32, tr_i16_odd):
            _assert_cuda_decode_matches(tr_t, sr_t, want_rot)

    # Also verify Python fallback (_trellis_to_words) handles odd-offset int16 views on both CUDA and CPU.
    assert torch.equal(F.decode_tiles(tr_i16_odd, icode), F.decode_tiles(tr_i16, icode))
    odd_cpu_buf = torch.full((tr_i16.numel() + 1,), 0x5A5A, dtype=torch.int16)
    odd_cpu_buf[1:].copy_(tr_i16.cpu().reshape(-1))
    tr_i16_odd_cpu = odd_cpu_buf[1:].view(tr_i16.shape)
    assert tr_i16_odd_cpu.is_contiguous() and tr_i16_odd_cpu.storage_offset() == 1
    want_rot_f32 = _oracle_reconstruct_rotated(streams_np, sr_f32.cpu().numpy(), code).T
    got_odd_cpu = F.reconstruct_rotated(tr_i16_odd_cpu, sr_f32.cpu(), icode).numpy()
    assert np.array_equal(got_odd_cpu.view(np.uint32), want_rot_f32.view(np.uint32))

    # 2. Strided / non-contiguous interior inference slices (both [tk0:tk1, tn0:tn1] and inference-style [:, tn0:tn1])
    #    across int16, int32, uint32, and odd-offset int16 backing buffers, plus strided srow.
    w_big = (torch.randn(64, 96, generator=g, dtype=torch.float32) * 0.05).cuda()
    _, tr_big_i16, sr_big_f32 = S.ldlq_many([w_big], [None], icode, 32)[0]
    tr_big_i32 = tr_big_i16.view(torch.int32)
    tr_big_u32 = tr_big_i16.view(torch.uint32)
    odd_big_buf = torch.full((tr_big_i16.numel() + 1,), 0x5A5A, dtype=torch.int16, device=tr_big_i16.device)
    odd_big_buf[1:].copy_(tr_big_i16.reshape(-1))
    tr_big_odd = odd_big_buf[1:].view(tr_big_i16.shape)
    streams_big_np = tr_big_i32.cpu().numpy().view(np.uint32)

    for tk_sl, tn_sl in ((slice(1, 3), slice(1, 4)), (slice(None), slice(2, 5))):
        n0, n1 = tn_sl.start * 16, tn_sl.stop * 16
        sr_sl_f32 = sr_big_f32[n0:n1]
        sr_sl_f16 = sr_sl_f32.to(torch.float16)
        sr_sl_strided = torch.stack([sr_sl_f32, torch.full_like(sr_sl_f32, float("nan"))], dim=-1)[:, 0]
        assert not sr_sl_strided.is_contiguous()
        for sr_t in (sr_sl_f32, sr_sl_f16, sr_sl_strided):
            want_sl = _oracle_reconstruct_rotated(
                streams_big_np[tk_sl, tn_sl, :], sr_t.to(torch.float32).cpu().numpy(), code
            ).T
            for tr_big in (tr_big_i16, tr_big_i32, tr_big_u32, tr_big_odd):
                tr_sl = tr_big[tk_sl, tn_sl, :]
                assert not tr_sl.is_contiguous()
                _assert_cuda_decode_matches(tr_sl, sr_t, want_sl)

    # Non-finite and overflowing LDLQ updates raise cleanly through fused status_acc.
    L_nan = L0.clone()
    L_nan[16, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        S.ldlq_many([w0], [L_nan], icode, 32)
    L_over = L0.clone()
    L_over[16, 0] = 1e25
    with pytest.raises(RuntimeError, match="no finite path"):
        S.ldlq_many([w0], [L_over], icode, 32)
