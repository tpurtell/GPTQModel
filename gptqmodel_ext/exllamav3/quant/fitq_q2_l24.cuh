// SPDX-License-Identifier: Apache-2.0
// Host entry points of the tail-biting beam encoder for FITQ split codes with the Q2 value function, a 24-bit coarse window
// and 6 coarse bits per step (fitq_q2_l24.cu; fitq_q2k3p5).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Both passes on targets X [B, 64, 4] (CUDA fp32, in units of the row scale). Returns {states [B, 64] int64 (bits 0..23 the
// coarse state, bits 32 + 4v .. 35 + 4v the fine value of lane v), status [B] int32 (0 = ok, -999999 = non-finite target,
// other negative = no finite path)}. `exact` runs the unpruned retry kernel on every tile.
std::vector<at::Tensor> fitq_q2_l24_encode_tiles(
    at::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, double centre, double unit, bool exact);

// One 16-row LDLQ block [16, out]: encodes (b_w + comp) / srow in the MC tile order, writes the decoded weights b_q_out,
// diff_out = b_w - b_q_out and states_out [out / 16, 64]. status_acc [1] accumulates on the device: bit 0 non-finite target,
// bit 1 no finite path, bit 2 non-finite decoded weight.
void fitq_q2_l24_encode_ldlq_block(
    at::Tensor b_w, at::Tensor comp, at::Tensor srow, at::Tensor b_q_out, at::Tensor diff_out, at::Tensor states_out,
    at::Tensor status_acc, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, double centre, double unit);

// Same as fitq_q2_l24_encode_ldlq_block, but packs stream-order tile words directly into trellis_u32_out [out/16, 12 + 8*f_bits].
void fitq_q2_l24_encode_ldlq_block_packed(
    at::Tensor b_w, at::Tensor comp, at::Tensor srow, at::Tensor b_q_out, at::Tensor diff_out, at::Tensor trellis_u32_out,
    at::Tensor status_acc, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, double centre, double unit);
