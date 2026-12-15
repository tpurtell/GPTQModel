// SPDX-License-Identifier: Apache-2.0
// Host entry points of the vendored FITQ split-trellis beam encoder (fitq_pmsplit.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// One beam pass over targets X [B, n, 4] (CUDA fp32) with value function qmode (2 = Q2, 3 = Q3, 4 = Q4): states [B, n]
// int64 (low 32 bits coarse state, bits 32..47 four fine nibbles) and status [B] int32 (0 = ok). `reference` selects the unpruned reference kernel.
std::vector<at::Tensor> fitq_pmsplit_encode_pass(
    at::Tensor X, at::Tensor cstart, at::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t qmode, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, at::Tensor fv, double centre, double unit, bool reference);

void fitq_pmsplit_clear_workspace();
