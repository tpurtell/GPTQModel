// SPDX-License-Identifier: Apache-2.0
// Fast 1-kernel CUDA decoder for all FITQ trellis codes (bit-identical to fitq.reconstruct_rotated).
#pragma once

#include <ATen/Tensor.h>

// Decode packed FITQ trellis int16 [tk, tn, tile_width] + row scales [tn*16] (fp16 or fp32)
// into rotated weights fp32 [tk*16, tn*16].
// layout:
//   0 = QCode (L=32, kS=8, f_bits in {0, 1})
//   1 = StreamCode (L in {24, 32}, kS in {6, 8, 10}, f_bits in {0, 1, 2, 3, 4})
//   2 = SplitCode interleaved MC2/MC4 (L=32, kS=8, f_bits in {2, 4})
// qmode: 2=Q2, 3=Q3, 4=Q4
at::Tensor fitq_decode_rotated(
    at::Tensor trellis,
    at::Tensor srow,
    int64_t layout,
    int64_t qmode,
    int64_t L_bits,
    int64_t kS,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    double centre,
    double unit);
