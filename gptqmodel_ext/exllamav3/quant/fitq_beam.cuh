// SPDX-License-Identifier: Apache-2.0
// Host entry point of the class-list FITQ beam encoder (fitq_beam.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Status of a tile the kernel did not settle; the caller encodes it with fitq_pmsplit_encode_pass.
constexpr int FITQ_BEAM_RETRY = -777777;

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32) with a Q3 split-trellis code (L = 32,
// kS_c = 8): states [B, n] int64 as fitq_pmsplit_encode_pass and status [B] int32 (0 = ok, FITQ_BEAM_RETRY,
// -999999 = non-finite targets).
std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit);
