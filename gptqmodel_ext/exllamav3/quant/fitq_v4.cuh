// SPDX-License-Identifier: Apache-2.0
// Host entry point of the fused FITQ encoder for Q3 codes with 10 coarse bits per step or a 24-bit window (fitq_v4.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Tail-biting encode (both passes) of targets X [B, 64, 4] (CUDA fp32): {states [B, 64] int64, status [B] int32}. States as
// everywhere: bits 0..31 the coarse state, bits 32 + 4v .. 35 + 4v the fine value of lane v. Status 0 = encoded,
// -999999 = non-finite targets, other values = no finite path. `exact` runs the exact kernel on every tile.
std::vector<at::Tensor> fitq_v4_encode_tiles(
    at::Tensor X, int64_t L, int64_t kS, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, double centre, double unit,
    bool exact);

// One 16-row block of projections side by side. Returns the raw states,
// per-tile status, reconstructed rows and feedback differences.
std::vector<at::Tensor> fitq_v4_encode_ldlq_block(
    at::Tensor weight, at::Tensor comp, at::Tensor scales, int64_t L, int64_t kS,
    int64_t f_bits, int64_t sc, int64_t delta, int64_t K, double centre, double unit);
