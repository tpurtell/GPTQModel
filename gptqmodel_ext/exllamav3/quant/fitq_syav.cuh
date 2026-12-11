// SPDX-License-Identifier: Apache-2.0
// Host entry points of the vendored FITQ SyAv beam encoder (fitq_syav.cu).
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32, n a multiple of 8 in 8..64) for the FITQ SyAv
// codes (L = 32, kS = 8 / 10 / 12, keep K in 1..2048; C0, C1 and fv = (K2, K3, C2, M1, M2, R | A1 << 8) are the
// FORMAT.md 6.2 constants): states [B, n] int64 (the 32-bit state of every step) and status [B] int32 (0 = ok).
std::vector<at::Tensor> fitq_syav_encode_tiles(
    at::Tensor X, int64_t kS, int64_t K, int64_t C0, int64_t C1, at::Tensor fv, double centre, double unit);

void fitq_syav_clear_workspace();
