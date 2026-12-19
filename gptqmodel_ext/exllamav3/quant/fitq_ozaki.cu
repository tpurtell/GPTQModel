// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Fused CUDA Base-254 Ozaki INT8 Tensor-Core kernels for Certified FP64-exact
// row-scale refit and plain8 Cholesky-inverse acceleration.

#include "fitq_ozaki.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr unsigned OZ_FULL = 0xFFFFFFFFu;
constexpr double OZ_BASE = 254.0;
constexpr double OZ_INV_BASE = 1.0 / 254.0;

__device__ __forceinline__ double oz_warp_max_f64(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double o = __shfl_xor_sync(OZ_FULL, v, off);
    v = (isnan(v) || isnan(o)) ? NAN : fmax(v, o);
  }
  return v;
}

__device__ __forceinline__ void oz_pow2_scale(double max_abs, double& scale, double& inv_scale) {
  if (!isfinite(max_abs)) {
    scale = NAN;
    inv_scale = 0.0;
  } else if (max_abs > 0.0) {
    int exp = 0;
    frexp(max_abs, &exp);
    // |x| / 2^(exp+1) = |m| / 2 in [0.25, 0.5), so |x * inv_scale * 254| <= 127.
    scale = ldexp(1.0, exp + 1);
    inv_scale = ldexp(1.0, -(exp + 1));
  } else {
    scale = 0.0;
    inv_scale = 0.0;
  }
}

__device__ __forceinline__ int8_t oz_quant_step(double& r) {
  const double rm = r * OZ_BASE;
  const double q = rint(rm);
  r = rm - q;
  int qi = static_cast<int>(q);
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  return static_cast<int8_t>(qi);
}

// 1 CTA per row r of H_fp32 [k, k] -> computes G[r, c] = 0.5*(H[r,c]+H[c,r]) - (r==c ? reg : 0),
// exact power-of-2 row scale, and S base-254 int8 slices [S, k, k].
template <int S>
__global__ void ozaki_slice_sym_g_kern(
    const float* __restrict__ H,
    double reg_addend,
    int k,
    int8_t* __restrict__ G_slices,
    double* __restrict__ G_scale) {
  __shared__ double wmax[8];
  __shared__ double s_inv_scale;

  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const size_t kk = static_cast<size_t>(k) * static_cast<size_t>(k);
  const size_t r_off = static_cast<size_t>(r) * static_cast<size_t>(k);

  double lmax = 0.0;
  for (int c = tid; c < k; c += 256) {
    double v = 0.5 * (static_cast<double>(H[r_off + c]) + static_cast<double>(H[static_cast<size_t>(c) * k + r]));
    if (r == c) v -= reg_addend;
    const double av = fabs(v);
    if (av > lmax || isnan(av)) lmax = av;
  }
  lmax = oz_warp_max_f64(lmax);
  if (lane == 0) wmax[wid] = lmax;
  __syncthreads();

  if (wid == 0) {
    double m = (lane < 8) ? wmax[lane] : 0.0;
    m = oz_warp_max_f64(m);
    if (lane == 0) {
      double sc, isc;
      oz_pow2_scale(m, sc, isc);
      G_scale[r] = sc;
      s_inv_scale = isc;
    }
  }
  __syncthreads();

  const double inv_scale = s_inv_scale;
  for (int c = tid; c < k; c += 256) {
    double v = 0.5 * (static_cast<double>(H[r_off + c]) + static_cast<double>(H[static_cast<size_t>(c) * k + r]));
    if (r == c) v -= reg_addend;
    double rem = v * inv_scale;
    const size_t pos = r_off + c;
    #pragma unroll
    for (int s = 0; s < S; s++) {
      G_slices[static_cast<size_t>(s) * kk + pos] = oz_quant_step(rem);
    }
  }
}

// Column-coalesced batched refit slicer writing transposed [S, 2*MN, k] for native TN cublasGemmEx:
// W_batch, B_batch have shape [M, k, n]. Total columns MN = M * n, total M^T rows = 2 * MN:
//   rows [0 .. MN-1]    hold X^T  = (double(W) - double(B))^T
//   rows [MN .. 2*MN-1] hold Wc^T = double(B)^T
// Block: (32, 8) -> tx selects column j in [0..MN-1], ty strides over rows r = 0..k-1.
template <int S>
__global__ void ozaki_slice_refit_m_kern(
    const float* __restrict__ W_batch,
    const float* __restrict__ B_batch,
    const double* __restrict__ G_scale,
    int M, int k, int n,
    int8_t* __restrict__ M_slices_T,
    double* __restrict__ M_scale,
    double* __restrict__ x_gs,
    double* __restrict__ w_gs) {
  __shared__ double sm_xmax[8][32];
  __shared__ double sm_wmax[8][32];
  __shared__ double sm_xgs[8][32];
  __shared__ double sm_wgs[8][32];
  __shared__ double sm_xinv[32];
  __shared__ double sm_winv[32];
  __shared__ int8_t sm_tx[32][33];
  __shared__ int8_t sm_tw[32][33];

  const int tx = threadIdx.x;  // 0..31
  const int ty = threadIdx.y;  // 0..7
  const int MN = M * n;
  const int N2 = 2 * MN;
  const int j0 = blockIdx.x * 32;
  const int j = j0 + tx;
  const bool valid = (j < MN);
  const int m = valid ? (j / n) : 0;
  const int col = valid ? (j - m * n) : 0;
  const size_t mat_base = static_cast<size_t>(m) * static_cast<size_t>(k) * static_cast<size_t>(n);

  double xmax = 0.0, wmax = 0.0, sx = 0.0, sw = 0.0;
  if (valid) {
    for (int r = ty; r < k; r += 8) {
      const size_t at = mat_base + static_cast<size_t>(r) * n + col;
      const double wc = static_cast<double>(B_batch[at]);
      const double xv = static_cast<double>(W_batch[at]) - wc;
      const double ax = fabs(xv);
      const double aw = fabs(wc);
      const double gs = G_scale[r];
      if (ax > xmax || isnan(ax)) xmax = ax;
      if (aw > wmax || isnan(aw)) wmax = aw;
      sx += ax * gs;
      sw += aw * gs;
    }
  }
  sm_xmax[ty][tx] = xmax;
  sm_wmax[ty][tx] = wmax;
  sm_xgs[ty][tx] = sx;
  sm_wgs[ty][tx] = sw;
  __syncthreads();

  if (ty == 0 && valid) {
    double xm = sm_xmax[0][tx], wm = sm_wmax[0][tx];
    double gx = sm_xgs[0][tx], gw = sm_wgs[0][tx];
    #pragma unroll
    for (int t = 1; t < 8; t++) {
      const double xv = sm_xmax[t][tx], wv = sm_wmax[t][tx];
      if (xv > xm || isnan(xv)) xm = xv;
      if (wv > wm || isnan(wv)) wm = wv;
      gx += sm_xgs[t][tx];
      gw += sm_wgs[t][tx];
    }
    double xsc, xisc, wsc, wisc;
    oz_pow2_scale(xm, xsc, xisc);
    oz_pow2_scale(wm, wsc, wisc);
    M_scale[j] = xsc;
    M_scale[MN + j] = wsc;
    x_gs[j] = gx;
    w_gs[j] = gw;
    sm_xinv[tx] = xisc;
    sm_winv[tx] = wisc;
  }
  __syncthreads();

  const double xinv = valid ? sm_xinv[tx] : 0.0;
  const double winv = valid ? sm_winv[tx] : 0.0;
  const size_t ks = static_cast<size_t>(k);
  const size_t slice_stride = static_cast<size_t>(N2) * ks;

  // Tile 32 rows at a time so both input reads [r, j] and transposed output writes [j, r] are 100% coalesced!
  for (int r0 = 0; r0 < k; r0 += 32) {
    double rx_v[4], rw_v[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) {
      const int r = r0 + ty + q * 8;
      if (valid && r < k) {
        const size_t at = mat_base + static_cast<size_t>(r) * n + col;
        const double wc = static_cast<double>(B_batch[at]);
        const double xv = static_cast<double>(W_batch[at]) - wc;
        rx_v[q] = xv * xinv;
        rw_v[q] = wc * winv;
      } else {
        rx_v[q] = 0.0;
        rw_v[q] = 0.0;
      }
    }
    const int r_out = r0 + tx;
    const bool r_ok = (r_out < k);
    #pragma unroll
    for (int s = 0; s < S; s++) {
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        const int lr = ty + q * 8;
        sm_tx[lr][tx] = oz_quant_step(rx_v[q]);
        sm_tw[lr][tx] = oz_quant_step(rw_v[q]);
      }
      __syncthreads();
      if (r_ok) {
        const size_t base_s = static_cast<size_t>(s) * slice_stride + static_cast<size_t>(r_out);
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          const int lj = ty + q * 8;
          const int j_out = j0 + lj;
          if (j_out < MN) {
            M_slices_T[base_s + static_cast<size_t>(j_out) * ks] = sm_tx[tx][lj];
            M_slices_T[base_s + static_cast<size_t>(MN + j_out) * ks] = sm_tw[tx][lj];
          }
        }
      }
      __syncthreads();
    }
  }
}

// Fused diagonal reconstruction + quadratic reduction for refit_row_scales:
// diag_i32 has shape [ND, k, 2*MN] where ND = P + 1.
// Reconstructs GX[r, j] and GW[r, j] in FP64 registers and reduces e, g, a, e_abs, g_abs, a_abs.
template <int ND>
__global__ void ozaki_refit_reduce_kern(
    const float* __restrict__ W_batch,
    const float* __restrict__ B_batch,
    const int32_t* __restrict__ diag_i32,
    const double* __restrict__ G_scale,
    const double* __restrict__ M_scale,
    int M, int k, int n,
    double* __restrict__ e_out,
    double* __restrict__ g_out,
    double* __restrict__ a_out,
    double* __restrict__ e_abs_out,
    double* __restrict__ g_abs_out,
    double* __restrict__ a_abs_out) {
  __shared__ double sm_e[8][32];
  __shared__ double sm_g[8][32];
  __shared__ double sm_a[8][32];
  __shared__ double sm_ea[8][32];
  __shared__ double sm_ga[8][32];
  __shared__ double sm_aa[8][32];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int MN = M * n;
  const int N2 = 2 * MN;
  const int j = blockIdx.x * 32 + tx;
  const bool valid = (j < MN);

  double se = 0.0, sg = 0.0, sa = 0.0, sea = 0.0, sga = 0.0, saa = 0.0;
  if (valid) {
    const int m = j / n;
    const int col = j - m * n;
    const size_t mat_base = static_cast<size_t>(m) * static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t plane_stride = static_cast<size_t>(k) * static_cast<size_t>(N2);
    const double mx_sc = M_scale[j];
    const double mw_sc = M_scale[MN + j];

    // Precompute exact weights 254^{-(d+2)} in registers
    double w_d[ND];
    w_d[0] = OZ_INV_BASE * OZ_INV_BASE;
    #pragma unroll
    for (int d = 1; d < ND; d++) w_d[d] = w_d[d - 1] * OZ_INV_BASE;

    for (int r = ty; r < k; r += 8) {
      const size_t pos_x = static_cast<size_t>(r) * N2 + j;
      const size_t pos_w = pos_x + MN;
      // Accumulate smallest diagonals first for maximum FP64 precision!
      double acc_x = 0.0, acc_w = 0.0;
      #pragma unroll
      for (int d = ND - 1; d >= 0; d--) {
        const size_t base_d = static_cast<size_t>(d) * plane_stride;
        acc_x += static_cast<double>(diag_i32[base_d + pos_x]) * w_d[d];
        acc_w += static_cast<double>(diag_i32[base_d + pos_w]) * w_d[d];
      }
      const double gs = G_scale[r];
      const double gx = acc_x * gs * mx_sc;
      const double gw = acc_w * gs * mw_sc;

      const size_t at = mat_base + static_cast<size_t>(r) * n + col;
      const double wc = static_cast<double>(B_batch[at]);
      const double xv = static_cast<double>(W_batch[at]) - wc;

      const double pe = xv * gx;
      const double pg = wc * gx;
      const double pa = wc * gw;
      se += pe;
      sg += pg;
      sa += pa;
      sea += fabs(pe);
      sga += fabs(pg);
      saa += fabs(pa);
    }
  }
  sm_e[ty][tx] = se;
  sm_g[ty][tx] = sg;
  sm_a[ty][tx] = sa;
  sm_ea[ty][tx] = sea;
  sm_ga[ty][tx] = sga;
  sm_aa[ty][tx] = saa;
  __syncthreads();

  if (ty == 0 && valid) {
    double te = 0.0, tg = 0.0, ta = 0.0, tea = 0.0, tga = 0.0, taa = 0.0;
    #pragma unroll
    for (int t = 0; t < 8; t++) {
      te += sm_e[t][tx];
      tg += sm_g[t][tx];
      ta += sm_a[t][tx];
      tea += sm_ea[t][tx];
      tga += sm_ga[t][tx];
      taa += sm_aa[t][tx];
    }
    e_out[j] = te;
    g_out[j] = tg;
    a_out[j] = ta;
    e_abs_out[j] = tea;
    g_abs_out[j] = tga;
    a_abs_out[j] = taa;
  }
}

// General FP64 -> int8 base-254 row-scaled slicer (1 CTA per row, 256 threads).
template <int S>
__global__ void ozaki_slice_f64_row_kern(
    const double* __restrict__ X,
    int R, int C,
    int8_t* __restrict__ slices,
    double* __restrict__ scale_out) {
  __shared__ double wmax[8];
  __shared__ double s_inv;
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const size_t rc = static_cast<size_t>(R) * static_cast<size_t>(C);
  const size_t r_off = static_cast<size_t>(r) * static_cast<size_t>(C);

  double lmax = 0.0;
  for (int c = tid; c < C; c += 256) {
    const double av = fabs(X[r_off + c]);
    if (av > lmax || isnan(av)) lmax = av;
  }
  lmax = oz_warp_max_f64(lmax);
  if (lane == 0) wmax[wid] = lmax;
  __syncthreads();
  if (wid == 0) {
    double m = (lane < 8) ? wmax[lane] : 0.0;
    m = oz_warp_max_f64(m);
    if (lane == 0) {
      double sc, isc;
      oz_pow2_scale(m, sc, isc);
      scale_out[r] = sc;
      s_inv = isc;
    }
  }
  __syncthreads();
  const double isc = s_inv;
  for (int c = tid; c < C; c += 256) {
    double rem = X[r_off + c] * isc;
    const size_t pos = r_off + c;
    #pragma unroll
    for (int s = 0; s < S; s++) {
      slices[static_cast<size_t>(s) * rc + pos] = oz_quant_step(rem);
    }
  }
}

// General FP64 -> int8 base-254 col-scaled slicer (Block (32, 8), tx=col, ty=row stride).
template <int S>
__global__ void ozaki_slice_f64_col_kern(
    const double* __restrict__ X,
    int R, int C,
    int8_t* __restrict__ slices,
    double* __restrict__ scale_out) {
  __shared__ double sm_max[8][32];
  __shared__ double sm_inv[32];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int c = blockIdx.x * 32 + tx;
  const bool valid = (c < C);

  double lmax = 0.0;
  if (valid) {
    for (int r = ty; r < R; r += 8) {
      const double av = fabs(X[static_cast<size_t>(r) * C + c]);
      if (av > lmax || isnan(av)) lmax = av;
    }
  }
  sm_max[ty][tx] = lmax;
  __syncthreads();
  if (ty == 0 && valid) {
    double m = sm_max[0][tx];
    #pragma unroll
    for (int t = 1; t < 8; t++) {
      const double v = sm_max[t][tx];
      if (v > m || isnan(v)) m = v;
    }
    double sc, isc;
    oz_pow2_scale(m, sc, isc);
    scale_out[c] = sc;
    sm_inv[tx] = isc;
  }
  __syncthreads();
  if (valid) {
    const double isc = sm_inv[tx];
    const size_t rc = static_cast<size_t>(R) * static_cast<size_t>(C);
    for (int r = ty; r < R; r += 8) {
      const size_t pos = static_cast<size_t>(r) * C + c;
      double rem = X[pos] * isc;
      #pragma unroll
      for (int s = 0; s < S; s++) {
        slices[static_cast<size_t>(s) * rc + pos] = oz_quant_step(rem);
      }
    }
  }
}

// General base-254 diagonal accumulator: out[r, c] (= or -=) recon(diag_i32) * row_scale[r] * col_scale[c].
template <int ND, int SUB_MODE>
__global__ void ozaki_accum_f64_kern(
    const int32_t* __restrict__ diag_i32,
    const double* __restrict__ row_scale,
    const double* __restrict__ col_scale,
    int R, int C,
    double* __restrict__ out_f64) {
  const size_t rc = static_cast<size_t>(R) * static_cast<size_t>(C);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rc) return;
  const int r = static_cast<int>(idx / C);
  const int c = static_cast<int>(idx - static_cast<size_t>(r) * C);

  double w_d[ND];
  w_d[0] = OZ_INV_BASE * OZ_INV_BASE;
  #pragma unroll
  for (int d = 1; d < ND; d++) w_d[d] = w_d[d - 1] * OZ_INV_BASE;

  double acc = 0.0;
  #pragma unroll
  for (int d = ND - 1; d >= 0; d--) {
    acc += static_cast<double>(diag_i32[static_cast<size_t>(d) * rc + idx]) * w_d[d];
  }
  const double val = acc * row_scale[r] * col_scale[c];
  if constexpr (SUB_MODE == 1) out_f64[idx] -= val;
  else out_f64[idx] = val;
}

#define DISPATCH_OZ_S(S, CALL) \
  switch (S) { \
    case 1: CALL(1); break; \
    case 2: CALL(2); break; \
    case 3: CALL(3); break; \
    case 4: CALL(4); break; \
    case 5: CALL(5); break; \
    case 6: CALL(6); break; \
    case 7: CALL(7); break; \
    case 8: CALL(8); break; \
    case 9: CALL(9); break; \
    case 10: CALL(10); break; \
    default: TORCH_CHECK(false, "fitq_ozaki: slices/diagonals must be in 1..10"); \
  }

}  // namespace

std::vector<at::Tensor> fitq_ozaki_slice_sym_g_i8(
    at::Tensor H_fp32,
    double reg_addend,
    int64_t num_slices) {
  TORCH_CHECK(H_fp32.is_cuda() && H_fp32.dtype() == torch::kFloat32 && H_fp32.dim() == 2
              && H_fp32.size(0) == H_fp32.size(1), "fitq_ozaki_slice_sym_g_i8: bad H_fp32");
  const int k = static_cast<int>(H_fp32.size(0));
  c10::cuda::CUDAGuard guard(H_fp32.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(H_fp32.device().index());
  auto H_c = H_fp32.is_contiguous() ? H_fp32 : H_fp32.contiguous();

  auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(H_fp32.device());
  auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(H_fp32.device());
  at::Tensor G_slices = torch::empty({num_slices, k, k}, opts_i8);
  at::Tensor G_scale = torch::empty({k}, opts_f64);
  if (k == 0) return {G_slices, G_scale};

  #define LAUNCH_SYM_G(SV) \
    ozaki_slice_sym_g_kern<SV><<<k, 256, 0, stream>>>( \
        H_c.data_ptr<float>(), reg_addend, k, G_slices.data_ptr<int8_t>(), G_scale.data_ptr<double>())
  DISPATCH_OZ_S(num_slices, LAUNCH_SYM_G);
  #undef LAUNCH_SYM_G
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {G_slices, G_scale};
}

std::vector<at::Tensor> fitq_ozaki_slice_refit_m_i8(
    at::Tensor W_batch_fp32,
    at::Tensor B_batch_fp32,
    at::Tensor G_scale_f64,
    int64_t num_slices) {
  TORCH_CHECK(W_batch_fp32.is_cuda() && W_batch_fp32.dtype() == torch::kFloat32 && W_batch_fp32.dim() == 3,
              "fitq_ozaki_slice_refit_m_i8: W_batch must be CUDA fp32 [M, k, n]");
  const int M = static_cast<int>(W_batch_fp32.size(0));
  const int k = static_cast<int>(W_batch_fp32.size(1));
  const int n = static_cast<int>(W_batch_fp32.size(2));
  TORCH_CHECK(B_batch_fp32.is_cuda() && B_batch_fp32.device() == W_batch_fp32.device()
              && B_batch_fp32.dtype() == torch::kFloat32 && B_batch_fp32.sizes() == W_batch_fp32.sizes(),
              "fitq_ozaki_slice_refit_m_i8: bad B_batch");
  TORCH_CHECK(G_scale_f64.is_cuda() && G_scale_f64.device() == W_batch_fp32.device()
              && G_scale_f64.dtype() == torch::kFloat64 && G_scale_f64.numel() == k,
              "fitq_ozaki_slice_refit_m_i8: bad G_scale");

  c10::cuda::CUDAGuard guard(W_batch_fp32.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(W_batch_fp32.device().index());
  auto W_c = W_batch_fp32.is_contiguous() ? W_batch_fp32 : W_batch_fp32.contiguous();
  auto B_c = B_batch_fp32.is_contiguous() ? B_batch_fp32 : B_batch_fp32.contiguous();
  auto Gs_c = G_scale_f64.is_contiguous() ? G_scale_f64 : G_scale_f64.contiguous();

  const int MN = M * n;
  auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(W_batch_fp32.device());
  auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(W_batch_fp32.device());
  at::Tensor M_slices = torch::empty({num_slices, 2 * MN, k}, opts_i8);
  at::Tensor M_scale = torch::empty({2 * MN}, opts_f64);
  at::Tensor x_gs = torch::empty({MN}, opts_f64);
  at::Tensor w_gs = torch::empty({MN}, opts_f64);
  if (MN == 0 || k == 0) return {M_slices, M_scale, x_gs, w_gs};

  dim3 grid((MN + 31) / 32);
  dim3 block(32, 8);
  #define LAUNCH_REFIT_M(SV) \
    ozaki_slice_refit_m_kern<SV><<<grid, block, 0, stream>>>( \
        W_c.data_ptr<float>(), B_c.data_ptr<float>(), Gs_c.data_ptr<double>(), \
        M, k, n, M_slices.data_ptr<int8_t>(), M_scale.data_ptr<double>(), \
        x_gs.data_ptr<double>(), w_gs.data_ptr<double>())
  DISPATCH_OZ_S(num_slices, LAUNCH_REFIT_M);
  #undef LAUNCH_REFIT_M
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {M_slices, M_scale, x_gs, w_gs};
}

at::Tensor fitq_ozaki_int8_gemm_diags(
    at::Tensor A_slices_i8,
    at::Tensor B_slices_i8,
    int64_t max_diag,
    int64_t trans_b) {
  TORCH_CHECK(A_slices_i8.is_cuda() && A_slices_i8.dtype() == torch::kInt8 && A_slices_i8.dim() == 3,
              "fitq_ozaki_int8_gemm_diags: A_slices must be CUDA int8 [SA, M, K]");
  TORCH_CHECK(B_slices_i8.is_cuda() && B_slices_i8.device() == A_slices_i8.device()
              && B_slices_i8.dtype() == torch::kInt8 && B_slices_i8.dim() == 3,
              "fitq_ozaki_int8_gemm_diags: B_slices must be CUDA int8 3D");
  const int64_t SA = A_slices_i8.size(0);
  const int64_t M = A_slices_i8.size(1);
  const int64_t K = A_slices_i8.size(2);
  const int64_t SB = B_slices_i8.size(0);
  int64_t N = 0;
  if (trans_b != 0) {
    N = B_slices_i8.size(1);
    TORCH_CHECK(B_slices_i8.size(2) == K, "fitq_ozaki_int8_gemm_diags: K mismatch for trans_b=1");
  } else {
    TORCH_CHECK(B_slices_i8.size(1) == K, "fitq_ozaki_int8_gemm_diags: K mismatch for trans_b=0");
    N = B_slices_i8.size(2);
  }
  TORCH_CHECK(max_diag >= 0 && max_diag <= (SA - 1) + (SB - 1),
              "fitq_ozaki_int8_gemm_diags: invalid max_diag");
  TORCH_CHECK((M & 3) == 0 && (N & 3) == 0 && (K & 3) == 0,
              "fitq_ozaki_int8_gemm_diags: M, N, K must be multiples of 4 for CUDA_R_8I");

  c10::cuda::CUDAGuard guard(A_slices_i8.device());
  auto A_c = A_slices_i8.is_contiguous() ? A_slices_i8 : A_slices_i8.contiguous();
  auto B_c = B_slices_i8.is_contiguous() ? B_slices_i8 : B_slices_i8.contiguous();

  const int64_t nd = max_diag + 1;
  auto diag_i32 = torch::empty({nd, M, N}, torch::TensorOptions().dtype(torch::kInt32).device(A_slices_i8.device()));
  if (M == 0 || N == 0 || K == 0) return diag_i32;

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int32_t alpha = 1;
  const int32_t beta0 = 0;
  const int32_t beta1 = 1;
  const cublasOperation_t opA_cb = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opB_cb = CUBLAS_OP_N;
  const int lda_cb = static_cast<int>((trans_b != 0) ? K : N);
  const int ldb_cb = static_cast<int>(K);
  const int ldc_cb = static_cast<int>(N);

  const int8_t* A_base = A_c.data_ptr<int8_t>();
  const int8_t* B_base = B_c.data_ptr<int8_t>();
  int32_t* D_base = diag_i32.data_ptr<int32_t>();
  const size_t strideA = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t strideB = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t strideD = static_cast<size_t>(M) * static_cast<size_t>(N);

  for (int64_t d = 0; d < nd; d++) {
    const int64_t a_lo = (d - (SB - 1) > 0) ? (d - (SB - 1)) : 0;
    const int64_t a_hi = (d < SA - 1) ? d : (SA - 1);
    int32_t* D_d = D_base + static_cast<size_t>(d) * strideD;
    for (int64_t a_i = a_lo; a_i <= a_hi; a_i++) {
      const int64_t b_i = d - a_i;
      const int8_t* A_ptr = A_base + static_cast<size_t>(a_i) * strideA;
      const int8_t* B_ptr = B_base + static_cast<size_t>(b_i) * strideB;
      const int32_t* beta_ptr = (a_i == a_lo) ? &beta0 : &beta1;
      cublasStatus_t st = cublasGemmEx(
          handle,
          opA_cb, opB_cb,
          static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
          &alpha,
          B_ptr, CUDA_R_8I, lda_cb,
          A_ptr, CUDA_R_8I, ldb_cb,
          beta_ptr,
          D_d, CUDA_R_32I, ldc_cb,
          CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
                  "fitq_ozaki_int8_gemm_diags: cublasGemmEx failed with status ", static_cast<int>(st));
    }
  }
  return diag_i32;
}

std::vector<at::Tensor> fitq_ozaki_refit_reduce(
    at::Tensor W_batch_fp32,
    at::Tensor B_batch_fp32,
    at::Tensor diag_i32,
    at::Tensor G_scale_f64,
    at::Tensor M_scale_f64) {
  TORCH_CHECK(W_batch_fp32.is_cuda() && W_batch_fp32.dtype() == torch::kFloat32 && W_batch_fp32.dim() == 3,
              "fitq_ozaki_refit_reduce: bad W_batch");
  const int M = static_cast<int>(W_batch_fp32.size(0));
  const int k = static_cast<int>(W_batch_fp32.size(1));
  const int n = static_cast<int>(W_batch_fp32.size(2));
  const int MN = M * n;
  TORCH_CHECK(diag_i32.is_cuda() && diag_i32.device() == W_batch_fp32.device()
              && diag_i32.dtype() == torch::kInt32 && diag_i32.dim() == 3
              && diag_i32.size(1) == k && diag_i32.size(2) == 2 * MN,
              "fitq_ozaki_refit_reduce: bad diag_i32");
  const int64_t nd = diag_i32.size(0);

  c10::cuda::CUDAGuard guard(W_batch_fp32.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(W_batch_fp32.device().index());
  auto W_c = W_batch_fp32.is_contiguous() ? W_batch_fp32 : W_batch_fp32.contiguous();
  auto B_c = B_batch_fp32.is_contiguous() ? B_batch_fp32 : B_batch_fp32.contiguous();
  auto D_c = diag_i32.is_contiguous() ? diag_i32 : diag_i32.contiguous();
  auto Gs_c = G_scale_f64.is_contiguous() ? G_scale_f64 : G_scale_f64.contiguous();
  auto Ms_c = M_scale_f64.is_contiguous() ? M_scale_f64 : M_scale_f64.contiguous();

  auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(W_batch_fp32.device());
  at::Tensor e_out = torch::empty({MN}, opts_f64);
  at::Tensor g_out = torch::empty({MN}, opts_f64);
  at::Tensor a_out = torch::empty({MN}, opts_f64);
  at::Tensor e_abs = torch::empty({MN}, opts_f64);
  at::Tensor g_abs = torch::empty({MN}, opts_f64);
  at::Tensor a_abs = torch::empty({MN}, opts_f64);
  if (MN == 0 || k == 0) return {e_out, g_out, a_out, e_abs, g_abs, a_abs};

  dim3 grid((MN + 31) / 32);
  dim3 block(32, 8);
  #define LAUNCH_REFIT_RED(NDV) \
    ozaki_refit_reduce_kern<NDV><<<grid, block, 0, stream>>>( \
        W_c.data_ptr<float>(), B_c.data_ptr<float>(), D_c.data_ptr<int32_t>(), \
        Gs_c.data_ptr<double>(), Ms_c.data_ptr<double>(), M, k, n, \
        e_out.data_ptr<double>(), g_out.data_ptr<double>(), a_out.data_ptr<double>(), \
        e_abs.data_ptr<double>(), g_abs.data_ptr<double>(), a_abs.data_ptr<double>())
  DISPATCH_OZ_S(nd, LAUNCH_REFIT_RED);
  #undef LAUNCH_REFIT_RED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {e_out, g_out, a_out, e_abs, g_abs, a_abs};
}

std::vector<at::Tensor> fitq_ozaki_slice_f64_i8(
    at::Tensor X_f64,
    int64_t scale_dim,
    int64_t num_slices) {
  TORCH_CHECK(X_f64.is_cuda() && X_f64.dtype() == torch::kFloat64 && X_f64.dim() == 2,
              "fitq_ozaki_slice_f64_i8: X_f64 must be CUDA fp64 [R, C]");
  TORCH_CHECK(scale_dim == 0 || scale_dim == 1, "fitq_ozaki_slice_f64_i8: scale_dim must be 0 or 1");
  const int R = static_cast<int>(X_f64.size(0));
  const int C = static_cast<int>(X_f64.size(1));
  c10::cuda::CUDAGuard guard(X_f64.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(X_f64.device().index());
  auto X_c = X_f64.is_contiguous() ? X_f64 : X_f64.contiguous();

  auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(X_f64.device());
  auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(X_f64.device());
  at::Tensor slices = torch::empty({num_slices, R, C}, opts_i8);
  at::Tensor scale = torch::empty({scale_dim == 1 ? R : C}, opts_f64);
  if (R == 0 || C == 0) return {slices, scale};

  if (scale_dim == 1) {
    #define LAUNCH_ROW(SV) \
      ozaki_slice_f64_row_kern<SV><<<R, 256, 0, stream>>>( \
          X_c.data_ptr<double>(), R, C, slices.data_ptr<int8_t>(), scale.data_ptr<double>())
    DISPATCH_OZ_S(num_slices, LAUNCH_ROW);
    #undef LAUNCH_ROW
  } else {
    dim3 grid((C + 31) / 32);
    dim3 block(32, 8);
    #define LAUNCH_COL(SV) \
      ozaki_slice_f64_col_kern<SV><<<grid, block, 0, stream>>>( \
          X_c.data_ptr<double>(), R, C, slices.data_ptr<int8_t>(), scale.data_ptr<double>())
    DISPATCH_OZ_S(num_slices, LAUNCH_COL);
    #undef LAUNCH_COL
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {slices, scale};
}

void fitq_ozaki_accum_f64(
    at::Tensor diag_i32,
    at::Tensor row_scale_f64,
    at::Tensor col_scale_f64,
    at::Tensor out_f64,
    int64_t sub_mode) {
  TORCH_CHECK(diag_i32.is_cuda() && diag_i32.dtype() == torch::kInt32 && diag_i32.dim() == 3,
              "fitq_ozaki_accum_f64: bad diag_i32");
  const int64_t nd = diag_i32.size(0);
  const int R = static_cast<int>(diag_i32.size(1));
  const int C = static_cast<int>(diag_i32.size(2));
  TORCH_CHECK(out_f64.is_cuda() && out_f64.device() == diag_i32.device()
              && out_f64.dtype() == torch::kFloat64 && out_f64.is_contiguous()
              && out_f64.size(0) == R && out_f64.size(1) == C,
              "fitq_ozaki_accum_f64: bad out_f64");
  TORCH_CHECK(sub_mode == 0 || sub_mode == 1, "fitq_ozaki_accum_f64: sub_mode must be 0 or 1");

  c10::cuda::CUDAGuard guard(diag_i32.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(diag_i32.device().index());
  auto D_c = diag_i32.is_contiguous() ? diag_i32 : diag_i32.contiguous();
  auto Rs_c = row_scale_f64.is_contiguous() ? row_scale_f64 : row_scale_f64.contiguous();
  auto Cs_c = col_scale_f64.is_contiguous() ? col_scale_f64 : col_scale_f64.contiguous();

  const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(C);
  if (total == 0) return;
  const int grid = static_cast<int>((total + 255) / 256);
  if (sub_mode == 0) {
    #define LAUNCH_ACC0(NDV) \
      ozaki_accum_f64_kern<NDV, 0><<<grid, 256, 0, stream>>>( \
          D_c.data_ptr<int32_t>(), Rs_c.data_ptr<double>(), Cs_c.data_ptr<double>(), \
          R, C, out_f64.data_ptr<double>())
    DISPATCH_OZ_S(nd, LAUNCH_ACC0);
    #undef LAUNCH_ACC0
  } else {
    #define LAUNCH_ACC1(NDV) \
      ozaki_accum_f64_kern<NDV, 1><<<grid, 256, 0, stream>>>( \
          D_c.data_ptr<int32_t>(), Rs_c.data_ptr<double>(), Cs_c.data_ptr<double>(), \
          R, C, out_f64.data_ptr<double>())
    DISPATCH_OZ_S(nd, LAUNCH_ACC1);
    #undef LAUNCH_ACC1
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
