// SPDX-License-Identifier: Apache-2.0
// Host entry points of the Round-2 fused class-list FITQ beam encoder (fitq_beam.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

constexpr int FITQ_BEAM_RETRY = -777777;

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32) with a split-trellis code
// (L = 32, kS_c = 8) of value function qmode (3 = Q3, 4 = Q4). Returns {states [B, n] int64, retry_idx [M] int32}.
// Throws RuntimeError synchronously if any tile has non-finite targets.
// Uses a persistent CTA grid and stream-keyed resident backtrack workspace so arbitrary batch sizes
// (e.g. 73,728 tiles across 288 experts) run in one launch with bounded L2-friendly memory.
std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t qmode, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre,
    double unit);

// Zero-sync fused LDLQ 16-row block quantizer:
// Reads (b_w + comp) / srow directly in FITQ 2.0 row-major tile order (p = 16*n + k), runs both
// tail-biting beam passes, writes dequantized b_q_out [16, out], optional diff_out = b_w - b_q_out [16, out],
// and either FITQ 2.0 planar words_out (int64 [out/16, 8*bits]) or packed trellis_u32_out (int32 [out/16, 8*bits]).
// Accumulates non-finite / retry flags into status_acc [1] int32 on device (zero host sync).
void fitq_beam_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor words_out,
    at::Tensor trellis_u32_out,
    at::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit);

void fitq_beam_clear_workspace();
