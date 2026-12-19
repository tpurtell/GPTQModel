// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/torch.h>
#include <vector>

// Base-254 symmetric FP64->INT8 slicer for undamped refit Hessian G = 0.5*(H + H^T) - reg*I.
// Returns {G_slices_i8 [S, k, k], G_scale_f64 [k]}.
std::vector<at::Tensor> fitq_ozaki_slice_sym_g_i8(
    at::Tensor H_fp32,
    double reg_addend,
    int64_t num_slices);

// Base-254 column-scaled FP64->INT8 slicer for batched refit matrices W_batch, B_batch [M, k, n].
// Builds transposed M^T = [X_0..X_{M-1}, Wc_0..Wc_{M-1}]^T of shape [S, 2*M*n, k] directly in registers
// for native TN INT8 Tensor Core cublasGemmEx accumulation.
// Returns {M_slices_T_i8 [S, 2*M*n, k], M_scale_f64 [2*M*n], x_gs_f64 [M*n], w_gs_f64 [M*n]}.
std::vector<at::Tensor> fitq_ozaki_slice_refit_m_i8(
    at::Tensor W_batch_fp32,
    at::Tensor B_batch_fp32,
    at::Tensor G_scale_f64,
    int64_t num_slices);

// Native cublasGemmEx INT8 Tensor-Core diagonal accumulator with hardware beta=1 accumulation
// (zero intermediate int32 allocations, zero add_/copy_ passes):
//   trans_b == 1 (native TN IMMA): A_slices [SA, M, K], B_slices [SB, N, K] -> D[d] = sum_{a+b=d} A[a] @ B[b]^T
//   trans_b == 0:                  A_slices [SA, M, K], B_slices [SB, K, N] -> D[d] = sum_{a+b=d} A[a] @ B[b]
// Returns diag_i32 [max_diag + 1, M, N].
at::Tensor fitq_ozaki_int8_gemm_diags(
    at::Tensor A_slices_i8,
    at::Tensor B_slices_i8,
    int64_t max_diag,
    int64_t trans_b);

// Fused diagonal-sum FP64 reconstruction & refit quadratic reduction from int32 Ozaki diagonal sums.
// diag_i32 has shape [P+1, k, 2*M*n]. Returns {e, g, a, e_abs, g_abs, a_abs}, each [M*n] fp64.
std::vector<at::Tensor> fitq_ozaki_refit_reduce(
    at::Tensor W_batch_fp32,
    at::Tensor B_batch_fp32,
    at::Tensor diag_i32,
    at::Tensor G_scale_f64,
    at::Tensor M_scale_f64);

// General base-254 FP64->INT8 slicer along scale_dim (1 = row-scaled [R], 0 = col-scaled [C]).
// Returns {slices_i8 [S, R, C], scale_f64 [R or C]}.
std::vector<at::Tensor> fitq_ozaki_slice_f64_i8(
    at::Tensor X_f64,
    int64_t scale_dim,
    int64_t num_slices);

// General base-254 diagonal-sum FP64 accumulator:
//   sub_mode == 0: out_f64 = recon(diag_i32) * row_scale[:, None] * col_scale[None, :]
//   sub_mode == 1: out_f64 -= recon(diag_i32) * row_scale[:, None] * col_scale[None, :]
void fitq_ozaki_accum_f64(
    at::Tensor diag_i32,
    at::Tensor row_scale_f64,
    at::Tensor col_scale_f64,
    at::Tensor out_f64,
    int64_t sub_mode);
