// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/torch.h>

// Fused bit-exact FP32 -> FP64 Hessian scaling and diagonal regularization:
//   out_f64[r, c] = __dadd_rn(__dmul_rn(__dmul_rn(double(H_f32[r, c]), double(su_f32[c])), double(su_f32[r])),
//                             r == c ? reg_addend : 0.0)
void fitq_hessian_scale_diag_f64(
    at::Tensor H_f32,
    at::Tensor su_f32,
    double reg_addend,
    at::Tensor out_f64);

// Fused bit-exact FP64 symmetrization + max symmetry correction + FP32 cast:
//   sym = __dmul_rn(__dadd_rn(in_f64[r, c], in_f64[c, r]), 0.5)
//   H_f32_out[r, c] = float(sym)
// Returns 1-element FP64 tensor holding max_{r,c} |in_f64[r, c] - sym|.
at::Tensor fitq_hessian_sym_cast_f32(
    at::Tensor in_f64,
    at::Tensor H_f32_out);
