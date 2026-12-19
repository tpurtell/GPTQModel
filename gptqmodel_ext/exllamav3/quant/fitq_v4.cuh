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

// Zero-sync fused 16-row LDLQ block encoder for the V4 stream codes (L=32 kS=10 or L=24 kS=6, Q3):
// reads (b_w + comp) / srow directly in MC tile order, runs both tail-biting passes (with on-stream exact retry),
// writes dequantized b_q_out [16, out], optional diff_out [16, out], and packed stream-order trellis_u32_out [out/16, W].
// Accumulates status bits into status_acc [1] int32 (bit 0 non-finite target, bit 1 no finite path, bit 2 non-finite b_q).
void fitq_v4_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor trellis_u32_out,
    at::Tensor status_acc,
    int64_t L,
    int64_t kS,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    double centre,
    double unit);
