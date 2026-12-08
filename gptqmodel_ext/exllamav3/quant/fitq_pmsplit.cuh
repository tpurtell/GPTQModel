// SPDX-License-Identifier: Apache-2.0
// Host entry points of the vendored FITQ split-trellis beam encoder (fitq_pmsplit.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// One beam pass over targets X [B, n, 4] (CUDA fp32): states [B, n] int64 (low 32 bits coarse state, bits 32..47
// four fine nibbles) and status [B] int32 (0 = ok). `reference` selects the unpruned reference kernel.
std::vector<at::Tensor> fitq_pmsplit_encode_pass(
    at::Tensor X, at::Tensor cstart, at::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, at::Tensor fv, double centre, double unit, bool reference);

// Fused two-pass tail-biting encode over targets X [B, n, 4] (CUDA fp32): single kernel launch running
// rolled pass 1 (group 0, free end) + overlap pass 2 (fused close). Returns {states [B, n], status [B]}.
std::vector<at::Tensor> fitq_pmsplit_encode_tiles(
    at::Tensor X, int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, at::Tensor fv, double centre, double unit, bool reference);

// Fused two-pass tail-biting LDLQ block quantizer: reads rows [16, out] directly in tensor-core order,
// runs both passes in one kernel, writes untiled b_q_out [16, out] (* srow) and MC-interleaved
// words_out [out/16, 8*bits] int64, and accumulates any non-zero status into status_acc [1] int32.
void fitq_pmsplit_encode_ldlq_block(
    at::Tensor rows, at::Tensor srow, at::Tensor b_q_out, at::Tensor words_out, at::Tensor status_acc,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, at::Tensor fv, double centre, double unit, bool reference);

void fitq_pmsplit_clear_workspace();
