// SPDX-License-Identifier: Apache-2.0
// FITQ plain8 lazy block: the column loop of fitq.ldlq_plain8 for all rows in one launch.
//
// The Python loop issues ~10 small launches per input column (2048 columns per projection: ~20k launches),
// which on a launch-bound host costs seconds per matrix. Rows are independent inside a lazy block (the block
// update reads only the row's own values and U), so one warp runs one row's whole block. Every arithmetic
// step is the IEEE single-precision operation PyTorch performs for the same expression, with explicit
// round-to-nearest intrinsics so nothing is contracted into an FMA:
//   torch.round(w / s) + 128      -> __fadd_rn(rintf(__fdiv_rn(w, s)), 128)
//   torch.clamp(., 1, 255)        -> NaN passes through, else fminf(fmaxf(., 1), 255)
//   s * (u - 128)                 -> __fmul_rn(s, __fsub_rn(u, 128))
//   (w - q) / U[j, j]             -> __fdiv_rn(__fsub_rn(w, q), U[j, j])
//   W1[:, j+1:] -= e @ U[j, j+1:] -> a k = 1 product is one rounded multiply: __fsub_rn(w, __fmul_rn(e, u))
// The only possible difference from the cuBLAS rank-1 product is the sign of an exact zero, which never
// reaches a code, a dequantized value or a nonzero weight (tests/test_exl3_fitq_plain8.py checks the bytes).
#include <torch/torch.h>
#include "fitq_plain8.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int PLAIN8_ROWS = 4;        // rows per CTA, one warp each
constexpr int PLAIN8_MAX_BLOCK = 128; // widest lazy block

template<bool Full>
__global__ void fitq_plain8_block_kernel(
    const float* __restrict__ W, const float* __restrict__ s, const float* __restrict__ U,
    int64_t u_row, int64_t u_col, uint8_t* __restrict__ u8, float* __restrict__ Q, float* __restrict__ E,
    int rows, int cols, int i1, int width, bool has_u)
{
    constexpr int parts = PLAIN8_MAX_BLOCK / 32;
    const int lane = threadIdx.x % 32;
    const int r = blockIdx.x * PLAIN8_ROWS + threadIdx.x / 32;
    if (r >= rows) return;
    const int64_t row = (int64_t) r * cols + i1;
    const float sr = s[r];
    // Keep four columns per lane live. Broadcast the next pivot to the row,
    // then apply exactly one rounded rank-one update to every later column.
    float w[parts];
    #pragma unroll
    for (int p = 0; p < parts; ++p) {
        const int c = 32 * p + lane;
        w[p] = Full || c < width ? W[row + c] : 0.0f;
    }
    #pragma unroll
    for (int p = 0; p < parts; ++p) {
        float out_u = 0, out_q = 0, out_e = 0;
        #pragma unroll 1
        for (int l = 0; l < 32 && (Full || 32 * p + l < width); ++l) {
            const int j = 32 * p + l;
            const float wb = __shfl_sync(0xffffffff, w[p], l);
            float u = __fadd_rn(rintf(__fdiv_rn(wb, sr)), 128.0f);
            if (!isnan(u)) u = fminf(fmaxf(u, 1.0f), 255.0f);
            const float qb = __fmul_rn(sr, __fsub_rn(u, 128.0f));
            if (lane == l) {
                out_u = u;
                out_q = qb;
            }
            if (has_u) {
                const float* urow = U + (int64_t) (i1 + j) * u_row + (int64_t) i1 * u_col;
                const float e = __fdiv_rn(__fsub_rn(wb, qb), urow[j * u_col]);
                if (lane == l) out_e = e;
                #pragma unroll
                for (int k = p; k < parts; ++k) {
                    const int c = 32 * k + lane;
                    if (c > j && (Full || c < width))
                        w[k] = __fsub_rn(w[k], __fmul_rn(e, urow[c * u_col]));
                }
            }
        }
        const int c = 32 * p + lane;
        if (Full || c < width) {
            u8[row + c] = (uint8_t) out_u;
            Q[row + c] = out_q;
            if (has_u) E[(int64_t) r * width + c] = out_e;
        }
    }
}

}  // namespace

void fitq_plain8_block(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u)
{
    TORCH_CHECK(W.is_cuda() && W.dim() == 2 && W.scalar_type() == at::kFloat && W.is_contiguous(),
                "fitq_plain8_block: W must be a contiguous CUDA fp32 matrix");
    const int64_t rows = W.size(0), cols = W.size(1), width = i2 - i1;
    TORCH_CHECK(0 <= i1 && i1 < i2 && i2 <= cols && width <= PLAIN8_MAX_BLOCK,
                "fitq_plain8_block: block columns out of range");
    TORCH_CHECK(rows < (int64_t) 1 << 31 && cols < (int64_t) 1 << 31, "fitq_plain8_block: matrix too large");
    auto same = [&](const at::Tensor& x, at::ScalarType type, int64_t r, int64_t c, const char* name,
                    bool strided = false) {
        TORCH_CHECK(x.device() == W.device() && x.scalar_type() == type && (strided || x.is_contiguous())
                    && x.dim() == 2 && x.size(0) == r && x.size(1) == c, "fitq_plain8_block: bad ", name);
    };
    same(s, at::kFloat, rows, 1, "s");
    same(u8, at::kByte, rows, cols, "u8");
    same(Q, at::kFloat, rows, cols, "Q");
    if (has_u)
    {
        same(U, at::kFloat, cols, cols, "U", true);   // any layout: the solve's factor may be column-major
        same(E, at::kFloat, rows, width, "E");
    }
    if (rows == 0) return;
    const at::cuda::OptionalCUDAGuard guard(W.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int) ((rows + PLAIN8_ROWS - 1) / PLAIN8_ROWS);
    auto kernel = width == PLAIN8_MAX_BLOCK ? fitq_plain8_block_kernel<true> : fitq_plain8_block_kernel<false>;
    kernel<<<grid, PLAIN8_ROWS * 32, 0, stream>>>(
        W.data_ptr<float>(), s.data_ptr<float>(), has_u ? U.data_ptr<float>() : nullptr,
        has_u ? U.stride(0) : 0, has_u ? U.stride(1) : 0, u8.data_ptr<uint8_t>(), Q.data_ptr<float>(), has_u ? E.data_ptr<float>() : nullptr,
        (int) rows, (int) cols, (int) i1, (int) width, has_u);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
