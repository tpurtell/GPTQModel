# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression, oracle, and portability tests for EXL3 SM120 Viterbi & LDLQ optimizations."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q


def test_quantize_cu_rocm_and_compact_guards_clean():
    """Verify quantize.cu guards CUDA-only PTX/intrinsics and retains 64 KiB compact K=2."""
    cu_path = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "exllamav3" / "quant" / "quantize.cu"
    text = cu_path.read_text(encoding="utf-8")

    # Compact 64 KiB LDS K=2 path must remain intact
    assert "quantize_tiles_compact_instances" in text
    assert "if constexpr (compact) __syncthreads();" in text

    # Track active preprocessor #if/#else/#endif stack and verify every
    # CUDA-only intrinsic/PTX mnemonic appears inside a HIP/ROCm exclusion guard.
    cuda_only_tokens = (
        "dp4a.u32.u32",
        "lop3.b32",
        "__hlt2_mask",
        "__hmin2",
        "cudaDevAttrMaxSharedMemoryPerBlockOptin",
    )
    found = {tok: 0 for tok in cuda_only_tokens}
    guard_stack: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("#if"):
            excludes_rocm = (
                "!defined(__HIP_PLATFORM_AMD__)" in stripped
                and "!defined(USE_ROCM)" in stripped
            )
            is_rocm_only = (
                "defined(__HIP_PLATFORM_AMD__)" in stripped
                and "!defined(__HIP_PLATFORM_AMD__)" not in stripped
            )
            if excludes_rocm:
                guard_stack.append("cuda_only")
            elif is_rocm_only:
                guard_stack.append("rocm_only")
            else:
                guard_stack.append("other")
        elif stripped.startswith("#else"):
            if guard_stack:
                top = guard_stack[-1]
                if top == "rocm_only":
                    guard_stack[-1] = "cuda_only"
                elif top == "cuda_only":
                    guard_stack[-1] = "rocm_only"
        elif stripped.startswith("#endif"):
            if guard_stack:
                guard_stack.pop()

        for tok in cuda_only_tokens:
            if tok in raw_line:
                found[tok] += 1
                assert "cuda_only" in guard_stack, (
                    f"CUDA-only {tok} at quantize.cu:{lineno} is not guarded against HIP/ROCm "
                    f"(stack={guard_stack})"
                )

    for tok, count in found.items():
        assert count > 0, f"expected {tok} in quantize.cu"


def test_edge_row_bytes_compact_sizing():
    assert exl3_q._edge_row_bytes(1) == 16384
    assert exl3_q._edge_row_bytes(2) == 8192
    assert exl3_q._edge_row_bytes(3) == 4096
    assert exl3_q._edge_row_bytes(4) == 2048
    assert exl3_q._edge_row_bytes(5) == 2048
    assert exl3_q._edge_row_bytes(6) == 1024
    assert exl3_q._edge_row_bytes(7) == 512
    assert exl3_q._edge_row_bytes(8) == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_compact_edges_and_persistent_wrap_match_legacy_exact(K: int, codebook: str):
    """Compact uint8 temp_edges and persistent multi-tile wrap-around must match
    legacy int16 single-wave execution bit-for-bit across all K=2..8 and codebooks."""
    from gptqmodel.exllamav3.ext import exllamav3_ext

    edges = 65536 >> K
    row_bytes = exl3_q._edge_row_bytes(K)
    mcg = codebook == "mcg"
    mul1 = codebook == "mul1"

    cb_id = {"3inst": 1, "mcg": 2, "mul1": 3}[codebook]
    gen = torch.Generator().manual_seed(9100 + K * 31 + cb_id)
    num_tiles = 7
    src = torch.randn((num_tiles, 256), generator=gen, dtype=torch.float32).cuda()

    # Reference: legacy int16 temp_edges with 1 slot per tile (no wrap-around)
    ref_out = torch.empty_like(src)
    ref_idx = torch.empty_like(src, dtype=torch.int16)
    ref_costs = torch.empty((num_tiles, 2, edges), device="cuda", dtype=torch.float16)
    ref_edges = torch.empty((num_tiles, 256, edges), device="cuda", dtype=torch.int16)
    exllamav3_ext.quantize_tiles(src, ref_out, ref_idx, ref_costs, ref_edges, K, mcg, mul1)

    # Candidate: compact uint8 temp_edges with persistent wrap-around (slots < num_tiles)
    for slots in (1, 2, 3):
        cand_out = torch.empty_like(src)
        cand_idx = torch.empty_like(src, dtype=torch.int16)
        cand_costs = torch.empty((slots, 2, edges), device="cuda", dtype=torch.float16)
        cand_edges = torch.empty((slots, 256, row_bytes), device="cuda", dtype=torch.uint8)
        exllamav3_ext.quantize_tiles(src, cand_out, cand_idx, cand_costs, cand_edges, K, mcg, mul1)
        torch.cuda.synchronize()
        assert torch.equal(cand_out, ref_out), f"output mismatch K={K} cb={codebook} slots={slots}"
        assert torch.equal(cand_idx, ref_idx), f"index mismatch K={K} cb={codebook} slots={slots}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [4, 6, 8])
def test_quantize_tiles_large_outlier_inputs_stay_finite(K: int):
    """Verify half2/FP32 trellis search handles large-magnitude inputs without NaN/crash."""
    gen = torch.Generator().manual_seed(4242 + K)
    src = torch.randn((4, 256), generator=gen, dtype=torch.float32).cuda()
    src[1] *= 15.0   # severe outlier (~50)
    src[2] *= 60.0   # extreme outlier (~200)
    src[3, ::8] = 300.0  # beyond FP16 sqrt(65504) saturation threshold

    out, idx = exl3_q.quantize_tiles(src, {"K": K, "mul1": True})
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert out.shape == src.shape
    assert idx.shape == src.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_vectorized_block_ldl_matches_reference_loop():
    """Batched block_ldl must match the reference per-block-column loop within FP32 tol."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(777)
    n, b = 512, 16
    A = torch.randn((n, n), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / n + 0.05 * torch.eye(n, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5

    # Reference implementation (original Python loop)
    L_ref = torch.linalg.cholesky(H.clone())
    m = n // b
    DL = torch.diagonal(L_ref.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL = torch.linalg.inv(DL)
    L_ref = L_ref.view(n, m, b)
    for i in range(m):
        L_ref[:, i, :] = L_ref[:, i, :] @ DL[i, :, :]
    L_ref = L_ref.reshape(n, n).contiguous()
    L_blk = L_ref.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device="cuda")
    L_blk[dr, dr] = torch.stack([torch.eye(b, device="cuda", dtype=torch.float32)] * m)

    L_opt, H_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    rel_err = (L_opt - L_ref).norm().item() / L_ref.norm().item()
    max_abs = (L_opt - L_ref).abs().max().item()
    assert rel_err < 1e-6, f"block_ldl rel_err={rel_err}"
    assert max_abs < 1e-6, f"block_ldl max_abs={max_abs}"
    assert H_cpu.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_optimized_ldlq_matches_reference_prod_cache():
    """Single-GPU zero-copy ldlq + sliced prod_cache[:i] must match full prod_cache."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(2026)
    k, n = 512, 256
    W = torch.randn((k, n), device="cuda", generator=gen, dtype=torch.float32) * 0.5
    A = torch.randn((k, k), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / k + 0.05 * torch.eye(k, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5
    L, _ = exl3_q.block_ldl(H, 16, verbose=False)
    L.diagonal().zero_()

    quant_args = {"K": 4, "mul1": True, "devices": [torch.device("cuda:0")], "buf_size_k": 128}
    wq_opt, enc_opt = exl3_q.ldlq(W.clone(), L.clone(), quant_args)

    # Independent reference LDLQ using full prod_cache and unshared buffers
    prod = torch.zeros((k, n), dtype=torch.float32, device="cuda")
    wq_ref = torch.empty((k, n), dtype=torch.float32, device="cuda")
    enc_ref = torch.empty((k // 16, n // 16, 256), dtype=torch.int16, device="cuda")
    for j in range(k, 0, -128):
        i = j - 128
        bw = W[i:j]
        bwq = wq_ref[i:j]
        benc = enc_ref[i // 16 : j // 16]
        bp = prod[i:j]
        bL = L[i:j]
        for bj in range(128, 0, -16):
            bi = bj - 16
            bb_err = bw[bj:] - bwq[bj:]
            bb_L = bL[bj:, i + bi : i + bj]
            comp = bp[bi:bj]
            comp.addmm_(bb_L.T, bb_err, alpha=1.0, beta=1.0)
            rows = bw[bi:bj] + comp
            tiles = exl3_q.tile_core_permute(rows, n // 16)
            qw, qi = exl3_q.quantize_tiles(tiles, quant_args)
            bwq[bi:bj] = exl3_q.tile_core_permute_i(qw, n // 16, n)
            benc[bi // 16 : bj // 16] = qi.unsqueeze(0)
        prod.addmm_(bL.T, bw - bwq, alpha=1.0, beta=1.0)

    torch.cuda.synchronize()
    assert torch.equal(wq_opt, wq_ref)
    assert torch.equal(enc_opt, enc_ref)
