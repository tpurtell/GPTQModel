// SPDX-License-Identifier: Apache-2.0
// Host entry points of the experimental FITQ Q2/Q3 split-trellis beam encoder (fitq_split_beam.cu).
// Research-only additive kernel: bit-packing is kept completely separate from beam search.
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32) with an experimental
// split-trellis code (L = 32, kS_c = 8, qmode in {2=Q2, 3=Q3}, f_bits in 0..4).
// Returns {states [B, n] int64, retry_idx [M] int32}.
// State format: bits 0..31 = 32-bit coarse state x_t; bits 32 + 4*v .. 35 + 4*v = fine value of lane v
// (upper 32 bits are zero when f_bits == 0).
// Throws RuntimeError synchronously if any tile has non-finite targets.
std::vector<at::Tensor> fitq_split_encode_tiles(
    at::Tensor X,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit);

// Zero-sync fused LDLQ 16-row block quantizer for experimental Q2/Q3 split-trellis codes.
// Reads (b_w + comp) / srow directly in FITQ 2.0 row-major tile order (p = 16*n + k), runs both tail-biting beam passes,
// writes dequantized b_q_out [16, out], optional diff_out = b_w - b_q_out [16, out], and raw unpacked
// states_out [out/16, 64] int64 (decoupled from tile word packing).
// Accumulates status flags into status_acc [1] int32 on device (bit 0: non-finite target,
// bit 1: unsettled/retry tile, bit 2: non-finite reconstructed b_q).
void fitq_split_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor states_out,
    at::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit);

// Zero-sync fused LDLQ 16-row block quantizer with direct tile-word packing into trellis_u32_out:
// pack_mode: 1 = Q0 (16 u32/tile for QCode f_bits=0), 2 = STREAM (16 + 8*f_bits u32/tile for StreamCode).
void fitq_split_encode_ldlq_block_packed(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor trellis_u32_out,
    at::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit,
    int64_t pack_mode);

void fitq_split_clear_workspace();
