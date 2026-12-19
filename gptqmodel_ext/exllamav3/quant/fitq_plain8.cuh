// SPDX-License-Identifier: Apache-2.0
// Host entry points of the FITQ plain8 lazy-block and finalize kernels (fitq_plain8.cu).
#pragma once

#include <ATen/Tensor.h>
#include <vector>

// One lazy block (columns i1..i2) of fitq.ldlq_plain8's column loop for every row at once, op for op:
//   u = clamp(round(w / s) + 128, 1, 255), q = s * (u - 128), then, with U, e = (w - q) / U[j, j] and the
//   rest of the block's row updated as w[c] -= e * U[j, c] (one rounded product, one rounded difference).
void fitq_plain8_block(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u);

// Batched lazy block for M matrices [M, rows, cols] sharing deduplicated U_unique [U_cnt, cols, cols] indexed by u_idx [M] int32.
void fitq_plain8_block_batch(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U_unique,
    at::Tensor u_idx,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u);

// Fused plain8 finalize for M matrices: takes u8 [M, n_out, n_in] (flipped-input orientation) and s [M, n_out, 1],
// writes weight_q [M, n_in, n_out] = (s * (u8 - 128)).T.flip(0) and trellis [M, n_in/16, n_out/16, 128] int16 = _tile(u8.T.flip(0)).view(int16).
void fitq_plain8_finalize_tile(
    at::Tensor u8,
    at::Tensor s,
    at::Tensor weight_q_out,
    at::Tensor trellis_out);

// Certified fused FP64 row-scale refit reduction for FITQ 2.0 plain8 (FP32 row scales): computes
// num = sum(qH * W_ref), den = sum(qH * (u8 - 128)), and certifies every row via IEEE directed-rounding
// interval arithmetic against FP64 summation-order drift. Returns {s_out, ambig_cnt [1], ambig_idx [total_rows]}.
std::vector<at::Tensor> fitq_plain8_refit_reduce(
    at::Tensor qH,
    at::Tensor W_ref,
    at::Tensor u8,
    at::Tensor s);
