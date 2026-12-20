// SPDX-License-Identifier: Apache-2.0
// Dispatch of the fused FITQ 2.0 encoders of the codes below 2 bits (fitq2_lowbit.cuh).

#include <torch/torch.h>
#include "fitq2_lowbit.cuh"

std::vector<at::Tensor> fitq2_lowbit_encode_tiles(
    at::Tensor X, int64_t mode, int64_t V, int64_t L, int64_t kS, int64_t max_c, int64_t K, double centre, double unit,
    bool exact) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == V && X.size(1) * V == 256,
              "fitq2_lowbit: X must be CUDA fp32 [B, 256 / V, V]");
  X = X.contiguous();
  if (V == 16 && L == 32 && ((mode == 19 && kS == 8 && max_c == 3) || (mode == 17 && kS == 12 && max_c == 2)))
    return fitq2_v16_encode_tiles(X, mode, L, kS, max_c, K, centre, unit, exact);
  if (V == 8 && L == 32 && ((mode == 16 && kS == 8 && max_c == 15) || (mode == 1 && (kS == 10 || kS == 12) && max_c == 30)))
    return fitq2_v8_encode_tiles(X, mode, L, kS, max_c, K, centre, unit, exact);
  if (V == 4 && mode == 1 && L == 32 && kS == 7 && max_c == 30)
    return fitq2_v4_encode_tiles(X, mode, L, kS, max_c, K, centre, unit, exact);
  TORCH_CHECK(false, "fitq2_lowbit: no encoder for mode ", mode, ", V ", V, ", L ", L, ", kS ", kS, ", max_c ", max_c);
}
