// SPDX-License-Identifier: Apache-2.0
// Host entry points of the class-list FITQ beam encoder (fitq_beam.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Status of a tile whose targets are too large for the fp32 error tables (|x| > 1e15) or whose closing search
// found no finite path; the caller encodes it with fitq_pmsplit_encode_pass.
constexpr int FITQ_BEAM_RETRY = -777777;
// Status of a tile with non-finite targets.
constexpr int FITQ_BEAM_BAD = -999999;

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32) with a Q3 split-trellis code (L = 32,
// kS_c = 8): states [B, n] int64 as fitq_pmsplit_encode_pass and status [B] int32 (0 = ok, FITQ_BEAM_RETRY,
// FITQ_BEAM_BAD). One launch for any B: the grid is the resident block count and blocks take tiles in turn.
std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit);

// One LDLQ step of a whole projection in one launch: rows [16, out] (CUDA fp32, already in row-scale units) are
// read in tensor-core tile order, both passes run per tile, and the kernel writes b_q_out [16, out] (decoded
// values times srow) and words_out [out / 16, 8 * bits] (MC-interleaved u32 words as int64). The first non-zero
// tile status is left in status_acc [1] (no host sync).
void fitq_beam_encode_rows(
    at::Tensor rows, at::Tensor srow, at::Tensor b_q_out, at::Tensor words_out, at::Tensor status_acc,
    int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit);
