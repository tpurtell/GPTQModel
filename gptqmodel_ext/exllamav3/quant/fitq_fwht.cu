// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Fused bit-exact CUDA helpers for EXL3/FITQ FP64 Hessian congruence:
//   1. fitq_hessian_scale_diag_f64: fused FP32->FP64 cast, D_u scaling, and diagonal
//      regularization using explicit IEEE-754 __dmul_rn / __dadd_rn (no FMA contraction).
//   2. fitq_hessian_sym_cast_f32: fused 32x32-tiled FP64 symmetrization, exact max
//      symmetry-correction reduction (propagating NaN/+Inf), and FP32 cast.

#include "fitq_fwht.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr unsigned FW_FULL = 0xFFFFFFFFu;
constexpr uint64_t FW_QNAN_BITS = 0x7FF8000000000000ULL;

__device__ __forceinline__ uint64_t fw_ordered_nonneg_bits(double v) {
  if (isnan(v)) return FW_QNAN_BITS;
  // v is non-negative (fabs output); clear sign bit in case of -0.0
  return static_cast<uint64_t>(__double_as_longlong(v)) & 0x7FFFFFFFFFFFFFFFULL;
}

__device__ __forceinline__ uint64_t fw_warp_max_u64(uint64_t v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint64_t o = __shfl_xor_sync(FW_FULL, v, off);
    if (o > v) v = o;
  }
  return v;
}

// 2D grid over [k, k]: block (32, 8), each thread processes 4 rows -> 32x32 tile.
__global__ void fitq_hessian_scale_diag_f64_kern(
    const float* __restrict__ H,
    const float* __restrict__ su,
    double reg_addend,
    int k,
    double* __restrict__ out) {
  __shared__ double s_su_c[32];
  __shared__ double s_su_r[32];

  const int c0 = blockIdx.x * 32;
  const int r0 = blockIdx.y * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  if (ty == 0) {
    const int c = c0 + tx;
    s_su_c[tx] = (c < k) ? static_cast<double>(su[c]) : 0.0;
  } else if (ty == 1) {
    const int r = r0 + tx;
    s_su_r[tx] = (r < k) ? static_cast<double>(su[r]) : 0.0;
  }
  __syncthreads();

  const int c = c0 + tx;
  if (c >= k) return;
  const double sc = s_su_c[tx];

  #pragma unroll
  for (int dr = 0; dr < 32; dr += 8) {
    const int r = r0 + ty + dr;
    if (r < k) {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(c);
      double v = __dmul_rn(static_cast<double>(H[idx]), sc);
      v = __dmul_rn(v, s_su_r[ty + dr]);
      if (r == c) {
        v = __dadd_rn(v, reg_addend);
      }
      out[idx] = v;
    }
  }
}

// Upper-triangle 32x32 tiled symmetrization + max correction + FP32 cast.
// Grid: 1D over upper-triangular tile pairs (tr <= tc), nt = (k + 31) / 32.
// Block: (32, 8) -> 256 threads.
__global__ void fitq_hessian_sym_cast_f32_kern(
    const double* __restrict__ in_f64,
    int k,
    int nt,
    float* __restrict__ H_f32_out,
    unsigned long long* __restrict__ max_bits_out) {
  __shared__ double tileA[32][33];
  __shared__ double tileB[32][33];
  __shared__ uint64_t wmax[8];

  // Map 1D upper-triangle blockIdx.x -> (tr, tc) with 0 <= tr <= tc < nt.
  const int bid = blockIdx.x;
  // Exact inverse of tr*nt - tr*(tr-1)/2 + (tc - tr):
  const double ntd = static_cast<double>(nt);
  const double disc = (2.0 * ntd + 1.0) * (2.0 * ntd + 1.0) - 8.0 * static_cast<double>(bid);
  int tr = static_cast<int>(floor(0.5 * ((2.0 * ntd + 1.0) - sqrt(fmax(0.0, disc)))));
  auto tri_off = [nt](int r) -> int { return r * nt - (r * (r - 1)) / 2; };
  while (tr + 1 < nt && tri_off(tr + 1) <= bid) tr++;
  while (tr > 0 && tri_off(tr) > bid) tr--;
  const int tc = tr + (bid - tri_off(tr));

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int r0 = tr * 32;
  const int c0 = tc * 32;
  const size_t ks = static_cast<size_t>(k);

  uint64_t lmax = 0ULL;

  if (tr == tc) {
    #pragma unroll
    for (int dr = 0; dr < 32; dr += 8) {
      const int ly = ty + dr;
      const int r = r0 + ly;
      const int c = c0 + tx;
      tileA[ly][tx] = (r < k && c < k) ? in_f64[static_cast<size_t>(r) * ks + static_cast<size_t>(c)] : 0.0;
    }
    __syncthreads();

    #pragma unroll
    for (int dr = 0; dr < 32; dr += 8) {
      const int ly = ty + dr;
      const int r = r0 + ly;
      const int c = c0 + tx;
      if (r < k && c < k) {
        const double a = tileA[ly][tx];
        const double b = tileA[tx][ly];
        const double sym = __dmul_rn(__dadd_rn(a, b), 0.5);
        H_f32_out[static_cast<size_t>(r) * ks + static_cast<size_t>(c)] = static_cast<float>(sym);
        const uint64_t cb = fw_ordered_nonneg_bits(fabs(__dsub_rn(a, sym)));
        if (cb > lmax) lmax = cb;
      }
    }
  } else {
    #pragma unroll
    for (int dr = 0; dr < 32; dr += 8) {
      const int ly = ty + dr;
      const int rA = r0 + ly;
      const int cA = c0 + tx;
      tileA[ly][tx] = (rA < k && cA < k) ? in_f64[static_cast<size_t>(rA) * ks + static_cast<size_t>(cA)] : 0.0;
      const int rB = c0 + ly;
      const int cB = r0 + tx;
      tileB[ly][tx] = (rB < k && cB < k) ? in_f64[static_cast<size_t>(rB) * ks + static_cast<size_t>(cB)] : 0.0;
    }
    __syncthreads();

    #pragma unroll
    for (int dr = 0; dr < 32; dr += 8) {
      const int ly = ty + dr;
      const int rA = r0 + ly;
      const int cA = c0 + tx;
      if (rA < k && cA < k) {
        const double a1 = tileA[ly][tx];
        const double b1 = tileB[tx][ly];
        const double sym1 = __dmul_rn(__dadd_rn(a1, b1), 0.5);
        H_f32_out[static_cast<size_t>(rA) * ks + static_cast<size_t>(cA)] = static_cast<float>(sym1);
        const uint64_t cb1 = fw_ordered_nonneg_bits(fabs(__dsub_rn(a1, sym1)));
        if (cb1 > lmax) lmax = cb1;
      }
      const int rB = c0 + ly;
      const int cB = r0 + tx;
      if (rB < k && cB < k) {
        const double a2 = tileB[ly][tx];
        const double b2 = tileA[tx][ly];
        const double sym2 = __dmul_rn(__dadd_rn(a2, b2), 0.5);
        H_f32_out[static_cast<size_t>(rB) * ks + static_cast<size_t>(cB)] = static_cast<float>(sym2);
        const uint64_t cb2 = fw_ordered_nonneg_bits(fabs(__dsub_rn(a2, sym2)));
        if (cb2 > lmax) lmax = cb2;
      }
    }
  }

  lmax = fw_warp_max_u64(lmax);
  if (tx == 0) wmax[ty] = lmax;
  __syncthreads();

  if (ty == 0) {
    uint64_t bm = (tx < 8) ? wmax[tx] : 0ULL;
    bm = fw_warp_max_u64(bm);
    if (tx == 0 && bm > 0ULL) {
      atomicMax(max_bits_out, static_cast<unsigned long long>(bm));
    }
  }
}

}  // namespace

void fitq_hessian_scale_diag_f64(
    at::Tensor H_f32,
    at::Tensor su_f32,
    double reg_addend,
    at::Tensor out_f64) {
  TORCH_CHECK(H_f32.is_cuda() && su_f32.is_cuda() && out_f64.is_cuda(),
              "fitq_hessian_scale_diag_f64: CUDA tensors required");
  TORCH_CHECK(H_f32.dtype() == at::kFloat && su_f32.dtype() == at::kFloat && out_f64.dtype() == at::kDouble,
              "fitq_hessian_scale_diag_f64: expected float32 H/su and float64 out");
  TORCH_CHECK(H_f32.dim() == 2 && H_f32.size(0) == H_f32.size(1),
              "fitq_hessian_scale_diag_f64: H must be square 2D");
  const int64_t k = H_f32.size(0);
  TORCH_CHECK(su_f32.numel() == k && out_f64.sizes() == H_f32.sizes(),
              "fitq_hessian_scale_diag_f64: shape mismatch");
  TORCH_CHECK(H_f32.is_contiguous() && su_f32.is_contiguous() && out_f64.is_contiguous(),
              "fitq_hessian_scale_diag_f64: contiguous tensors required");

  const at::cuda::CUDAGuard guard(H_f32.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const int nt = static_cast<int>((k + 31) / 32);
  dim3 grid(nt, nt);
  dim3 block(32, 8);
  fitq_hessian_scale_diag_f64_kern<<<grid, block, 0, stream>>>(
      H_f32.data_ptr<float>(),
      su_f32.data_ptr<float>(),
      reg_addend,
      static_cast<int>(k),
      out_f64.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor fitq_hessian_sym_cast_f32(
    at::Tensor in_f64,
    at::Tensor H_f32_out) {
  TORCH_CHECK(in_f64.is_cuda() && H_f32_out.is_cuda(),
              "fitq_hessian_sym_cast_f32: CUDA tensors required");
  TORCH_CHECK(in_f64.dtype() == at::kDouble && H_f32_out.dtype() == at::kFloat,
              "fitq_hessian_sym_cast_f32: expected float64 input and float32 output");
  TORCH_CHECK(in_f64.dim() == 2 && in_f64.size(0) == in_f64.size(1) && H_f32_out.sizes() == in_f64.sizes(),
              "fitq_hessian_sym_cast_f32: square shape mismatch");
  TORCH_CHECK(in_f64.is_contiguous() && H_f32_out.is_contiguous(),
              "fitq_hessian_sym_cast_f32: contiguous tensors required");

  const at::cuda::CUDAGuard guard(in_f64.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const int64_t k = in_f64.size(0);
  auto max_out = at::zeros({1}, in_f64.options());
  if (k == 0) return max_out;

  const int nt = static_cast<int>((k + 31) / 32);
  const int n_tiles = nt * (nt + 1) / 2;
  dim3 grid(n_tiles);
  dim3 block(32, 8);
  fitq_hessian_sym_cast_f32_kern<<<grid, block, 0, stream>>>(
      in_f64.data_ptr<double>(),
      static_cast<int>(k),
      nt,
      H_f32_out.data_ptr<float>(),
      reinterpret_cast<unsigned long long*>(max_out.data_ptr<double>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return max_out;
}
