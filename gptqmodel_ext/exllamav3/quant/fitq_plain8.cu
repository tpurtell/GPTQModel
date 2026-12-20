// SPDX-License-Identifier: Apache-2.0
// FITQ plain8 lazy block & finalize kernels: 1-warp-per-row register-resident implementation.
//
// Every arithmetic step is the exact IEEE single-precision operation PyTorch performs for the same
// expression, with explicit round-to-nearest intrinsics so nothing is contracted into an FMA:
//   torch.round(w / s) + 128      -> __fadd_rn(rintf(__fdiv_rn(w, s)), 128)
//   torch.clamp(., 1, 255)        -> NaN passes through, else fminf(fmaxf(., 1), 255)
//   s * (u - 128)                 -> __fmul_rn(s, __fsub_rn(u, 128))
//   (w - q) / U[j, j]             -> __fdiv_rn(__fsub_rn(w, q), U[j, j])
//   W1[:, j+1:] -= e @ U[j, j+1:] -> __fsub_rn(w, __fmul_rn(e, u))
#include <torch/torch.h>
#include "fitq_plain8.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int PLAIN8_MAX_BLOCK = 128;
constexpr int PLAIN8_WARPS_PER_CTA = 8;    // 8 rows/CTA, 256 thr/CTA, 16.1 KiB SMEM -> 100% occupancy & 2x U reuse
constexpr int PLAIN8_THREADS = PLAIN8_WARPS_PER_CTA * 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;

// 1 warp (32 threads) owns 1 row of width <= 128 columns: each lane holds up to 4 columns in registers
// (wr[k] = column 32*k + lane), giving 100% coalesced 128B global loads/stores and 1-cycle shuffle broadcasts.
// For HAS_U, U[i1+seg*32 : i1+(seg+1)*32, i1 : i1+width] is staged once per CTA in 16 KiB SMEM with
// coalesced loads for both column-major (u_row==1) and row-major (u_col==1) layouts.
template <bool HAS_U>
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_plain8_block_warp_kernel(
    const float* __restrict__ W,
    const float* __restrict__ s,
    const float* __restrict__ U_base,
    const int32_t* __restrict__ u_idx,
    int64_t u_batch_stride,
    int64_t u_row,
    int64_t u_col,
    uint8_t* __restrict__ u8,
    float* __restrict__ Q,
    float* __restrict__ E,
    int rows,
    int cols,
    int i1,
    int width) {
  __shared__ float sm_u[32][129];  // +1 pad eliminates 32-way bank conflicts on column-major staging
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x * PLAIN8_WARPS_PER_CTA + wid;
  const bool active = (r < rows);
  const int m = blockIdx.y;

  const int64_t row_off = active ? (((int64_t)m * (int64_t)rows + (int64_t)r) * (int64_t)cols + (int64_t)i1) : 0;
  const float* const W_row = W + row_off;
  const float sr = active ? __ldg(&s[(int64_t)m * (int64_t)rows + (int64_t)r]) : 1.0f;

  const float* U_mat = nullptr;
  if constexpr (HAS_U) {
    const int ui = u_idx ? __ldg(&u_idx[m]) : 0;
    U_mat = U_base + (int64_t)ui * u_batch_stride;
  }

  float wr0 = (active && lane < width) ? __ldg(&W_row[lane]) : 0.0f;
  float wr1 = (active && lane + 32 < width) ? __ldg(&W_row[lane + 32]) : 0.0f;
  float wr2 = (active && lane + 64 < width) ? __ldg(&W_row[lane + 64]) : 0.0f;
  float wr3 = (active && lane + 96 < width) ? __ldg(&W_row[lane + 96]) : 0.0f;

  uint8_t u_out0 = 0, u_out1 = 0, u_out2 = 0, u_out3 = 0;
  float q_out0 = 0.0f, q_out1 = 0.0f, q_out2 = 0.0f, q_out3 = 0.0f;
  float e_out0 = 0.0f, e_out1 = 0.0f, e_out2 = 0.0f, e_out3 = 0.0f;

  const int n_seg = (width + 31) >> 5;
  for (int seg = 0; seg < n_seg; ++seg) {
    const int j0 = seg << 5;
    const int j_end = (j0 + 32 < width) ? (j0 + 32) : width;

    if constexpr (HAS_U) {
      if (seg > 0) __syncthreads();
      if (u_row == 1) {
        // Column-major U (native solve_triangular().flip().float()): coalesce along row (lane)
        const int r_loc = lane;
        const int g_row = i1 + j0 + r_loc;
        if (j0 + r_loc < j_end) {
          for (int c = j0 + wid; c < width; c += PLAIN8_WARPS_PER_CTA) {
            sm_u[r_loc][c] = __ldg(&U_mat[(int64_t)g_row + (int64_t)(i1 + c) * u_col]);
          }
        }
      } else {
        // Row-major or general stride U: coalesce along column (lane)
        for (int r_loc = wid; j0 + r_loc < j_end; r_loc += PLAIN8_WARPS_PER_CTA) {
          const float* const urow = U_mat + (int64_t)(i1 + j0 + r_loc) * u_row + (int64_t)i1 * u_col;
          for (int c0 = j0; c0 < width; c0 += 32) {
            const int c = c0 + lane;
            if (c < width) sm_u[r_loc][c] = __ldg(&urow[(int64_t)c * u_col]);
          }
        }
      }
      __syncthreads();
    }

    if (active) {
      for (int j = j0; j < j_end; ++j) {
        const int j_loc = j - j0;
        const int owner = j & 31;
        float e = 0.0f;
        if (lane == owner) {
          const float wb = (seg == 0) ? wr0 : (seg == 1 ? wr1 : (seg == 2 ? wr2 : wr3));
          float u = __fadd_rn(rintf(__fdiv_rn(wb, sr)), 128.0f);
          if (!isnan(u)) u = fminf(fmaxf(u, 1.0f), 255.0f);
          const float qb = __fmul_rn(sr, __fsub_rn(u, 128.0f));
          if (seg == 0) { u_out0 = (uint8_t)u; q_out0 = qb; }
          else if (seg == 1) { u_out1 = (uint8_t)u; q_out1 = qb; }
          else if (seg == 2) { u_out2 = (uint8_t)u; q_out2 = qb; }
          else { u_out3 = (uint8_t)u; q_out3 = qb; }
          if constexpr (HAS_U) {
            const float ujj = sm_u[j_loc][j];
            e = __fdiv_rn(__fsub_rn(wb, qb), ujj);
            if (seg == 0) e_out0 = e;
            else if (seg == 1) e_out1 = e;
            else if (seg == 2) e_out2 = e;
            else e_out3 = e;
          }
        }
        if constexpr (HAS_U) {
          e = __shfl_sync(FULL_MASK, e, owner);
          if (seg == 0) {
            if (lane > j && lane < width) wr0 = __fsub_rn(wr0, __fmul_rn(e, sm_u[j_loc][lane]));
            if (lane + 32 < width) wr1 = __fsub_rn(wr1, __fmul_rn(e, sm_u[j_loc][lane + 32]));
            if (lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else if (seg == 1) {
            if (lane + 32 > j && lane + 32 < width) wr1 = __fsub_rn(wr1, __fmul_rn(e, sm_u[j_loc][lane + 32]));
            if (lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else if (seg == 2) {
            if (lane + 64 > j && lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else {
            if (lane + 96 > j && lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          }
        }
      }
    }
  }

  if (!active) return;

  uint8_t* const u8_row = u8 + row_off;
  float* const Q_row = (Q != nullptr) ? (Q + row_off) : nullptr;
  float* const E_row = HAS_U ? (E + ((int64_t)m * (int64_t)rows + (int64_t)r) * (int64_t)width) : nullptr;

  if (lane < width) {
    u8_row[lane] = u_out0;
    if (Q_row != nullptr) Q_row[lane] = q_out0;
    if constexpr (HAS_U) E_row[lane] = e_out0;
  }
  if (lane + 32 < width) {
    u8_row[lane + 32] = u_out1;
    if (Q_row != nullptr) Q_row[lane + 32] = q_out1;
    if constexpr (HAS_U) E_row[lane + 32] = e_out1;
  }
  if (lane + 64 < width) {
    u8_row[lane + 64] = u_out2;
    if (Q_row != nullptr) Q_row[lane + 64] = q_out2;
    if constexpr (HAS_U) E_row[lane + 64] = e_out2;
  }
  if (lane + 96 < width) {
    u8_row[lane + 96] = u_out3;
    if (Q_row != nullptr) Q_row[lane + 96] = q_out3;
    if constexpr (HAS_U) E_row[lane + 96] = e_out3;
  }
}

// Certified fused FP64 row-scale refit reduction for FITQ 2.0 plain8 (FP32 row scales):
// 1 warp per row, 0 temporary FP64 global tensors, IEEE directed-rounding interval certification.
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_plain8_refit_reduce_kernel(
    const float* __restrict__ qH,
    const float* __restrict__ W_ref,
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_in,
    float* __restrict__ s_out,
    int32_t* __restrict__ ambig_cnt,
    int32_t* __restrict__ ambig_idx,
    int64_t total_rows,
    int cols) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row_id = (int64_t)blockIdx.x * PLAIN8_WARPS_PER_CTA + wid;
  if (row_id >= total_rows) return;

  const size_t base = (size_t)row_id * (size_t)cols;
  const float* const qH_r = qH + base;
  const float* const W_r = W_ref + base;
  const uint8_t* const u_r = u8 + base;

  double num = 0.0;
  double den = 0.0;
  double num_abs = 0.0;
  double den_abs = 0.0;
  int c = lane;
  for (; c + 96 < cols; c += 128) {
    const double h0 = (double)__ldg(&qH_r[c]);
    const double h1 = (double)__ldg(&qH_r[c + 32]);
    const double h2 = (double)__ldg(&qH_r[c + 64]);
    const double h3 = (double)__ldg(&qH_r[c + 96]);
    const double p0 = __dmul_rn(h0, (double)__ldg(&W_r[c]));
    const double q0 = __dmul_rn(h0, (double)((int)__ldg(&u_r[c]) - 128));
    const double p1 = __dmul_rn(h1, (double)__ldg(&W_r[c + 32]));
    const double q1 = __dmul_rn(h1, (double)((int)__ldg(&u_r[c + 32]) - 128));
    const double p2 = __dmul_rn(h2, (double)__ldg(&W_r[c + 64]));
    const double q2 = __dmul_rn(h2, (double)((int)__ldg(&u_r[c + 64]) - 128));
    const double p3 = __dmul_rn(h3, (double)__ldg(&W_r[c + 96]));
    const double q3 = __dmul_rn(h3, (double)((int)__ldg(&u_r[c + 96]) - 128));
    num = __dadd_rn(num, p0);
    den = __dadd_rn(den, q0);
    num_abs = __dadd_rn(num_abs, fabs(p0));
    den_abs = __dadd_rn(den_abs, fabs(q0));
    num = __dadd_rn(num, p1);
    den = __dadd_rn(den, q1);
    num_abs = __dadd_rn(num_abs, fabs(p1));
    den_abs = __dadd_rn(den_abs, fabs(q1));
    num = __dadd_rn(num, p2);
    den = __dadd_rn(den, q2);
    num_abs = __dadd_rn(num_abs, fabs(p2));
    den_abs = __dadd_rn(den_abs, fabs(q2));
    num = __dadd_rn(num, p3);
    den = __dadd_rn(den, q3);
    num_abs = __dadd_rn(num_abs, fabs(p3));
    den_abs = __dadd_rn(den_abs, fabs(q3));
  }
  for (; c < cols; c += 32) {
    const double h = (double)__ldg(&qH_r[c]);
    const double p = __dmul_rn(h, (double)__ldg(&W_r[c]));
    const double q = __dmul_rn(h, (double)((int)__ldg(&u_r[c]) - 128));
    num = __dadd_rn(num, p);
    den = __dadd_rn(den, q);
    num_abs = __dadd_rn(num_abs, fabs(p));
    den_abs = __dadd_rn(den_abs, fabs(q));
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num = __dadd_rn(num, __shfl_xor_sync(FULL_MASK, num, off));
    den = __dadd_rn(den, __shfl_xor_sync(FULL_MASK, den, off));
    num_abs = __dadd_rn(num_abs, __shfl_xor_sync(FULL_MASK, num_abs, off));
    den_abs = __dadd_rn(den_abs, __shfl_xor_sync(FULL_MASK, den_abs, off));
  }

  if (lane == 0) {
    const float s_old = s_in[row_id];
    auto mark_ambig = [&]() {
      const int32_t pos = atomicAdd(ambig_cnt, 1);
      ambig_idx[pos] = (int32_t)row_id;
      s_out[row_id] = s_old;
    };
    if (!isfinite(num) || !isfinite(den) || !isfinite(num_abs) || !isfinite(den_abs) || !isfinite(s_old)) {
      mark_ambig();
      return;
    }
    const double factor = (double)(cols > 0 ? cols : 1) * 0x1.0p-50;
    const double err_n = __dmul_ru(factor, num_abs);
    const double err_d = __dmul_ru(factor, den_abs);
    const double n_lo = __dsub_rd(num, err_n);
    const double n_hi = __dadd_ru(num, err_n);
    const double d_lo = __dsub_rd(den, err_d);
    const double d_hi = __dadd_ru(den, err_d);

    if (n_hi <= 0.0 || d_hi <= 0.0) {
      s_out[row_id] = s_old;
      return;
    }
    if (!(n_lo > 0.0 && d_lo > 0.0)) {
      mark_ambig();
      return;
    }
    const double dl_c = (d_lo > 1e-30) ? d_lo : 1e-30;
    const double dh_c = (d_hi > 1e-30) ? d_hi : 1e-30;
    const float raw_lo = __double2float_rn(__ddiv_rd(n_lo, dh_c));
    const float raw_hi = __double2float_rn(__ddiv_ru(n_hi, dl_c));
    if (!(raw_lo == raw_hi && isfinite(raw_lo))) {
      mark_ambig();
      return;
    }
    const float s_den = (s_old > 1e-30f) ? s_old : 1e-30f;
    float ratio = __fdiv_rn(raw_lo, s_den);
    if (!isnan(ratio)) ratio = fminf(fmaxf(ratio, 0.8f), 1.25f);
    const float s_cand = (s_old > 0.0f) ? __fmul_rn(s_old, ratio) : s_old;
    if (!isfinite(s_cand) || !(s_cand >= 0x1.0p-126f)) {
      s_out[row_id] = s_old;
      return;
    }
    const double s_old_d = (double)s_old;
    const double s_cand_d = (double)s_cand;
    const double diff_s = s_cand_d - s_old_d;
    if (diff_s == 0.0) {
      s_out[row_id] = s_cand;
      return;
    }
    const double sum_s = s_cand_d + s_old_d;
    const double t1_lo = __dmul_rd(sum_s, d_lo);
    const double t1_hi = __dmul_ru(sum_s, d_hi);
    const double t2_lo = __dmul_rd(2.0, n_lo);
    const double t2_hi = __dmul_ru(2.0, n_hi);
    const double in_lo = __dsub_rd(t1_lo, t2_hi);
    const double in_hi = __dsub_ru(t1_hi, t2_lo);
    if (diff_s > 0.0) {
      if (in_hi <= 0.0) s_out[row_id] = s_cand;
      else if (in_lo > 0.0) s_out[row_id] = s_old;
      else mark_ambig();
    } else {
      if (in_lo >= 0.0) s_out[row_id] = s_cand;
      else if (in_hi < 0.0) s_out[row_id] = s_old;
      else mark_ambig();
    }
  }
}

// 1 CTA = 16x16 tile (256 threads) for matrix m, tile (ti, tj): coalesced read of flipped u8 [M, n_out, n_in],
// coalesced write of FITQ 2.0 raw row-major q_u8_out [M, n_out, n_in] and transposed weight_q_out [M, n_in, n_out].
__global__ void __launch_bounds__(256) fitq_plain8_finalize_tile_kernel(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s,
    float* __restrict__ weight_q_out,
    uint8_t* __restrict__ q_u8_out,
    int tk,
    int tn) {
  __shared__ uint8_t smem_u8[16][17];
  __shared__ float smem_q[16][17];

  const int tid = threadIdx.x;
  const int ty = tid >> 4;  // 0..15
  const int tx = tid & 15;  // 0..15
  const int tile_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int n_in = tk * 16;
  const int n_out = tn * 16;
  const int ti = tile_idx / tn;
  const int tj = tile_idx - ti * tn;
  const int k_base = ti * 16;
  const int n_base = tj * 16;

  // Coalesced load along reversed input column: src_col = (n_in - 16 - k_base) + tx -> dk = 15 - tx.
  const int n_idx = n_base + ty;
  const int src_col = (n_in - 16 - k_base) + tx;
  const uint8_t u_val = __ldg(&u8[((size_t)m * (size_t)n_out + (size_t)n_idx) * (size_t)n_in + (size_t)src_col]);
  const float sr = __ldg(&s[(size_t)m * (size_t)n_out + (size_t)n_idx]);
  const float q_val = __fmul_rn(sr, __fsub_rn((float)u_val, 128.0f));

  const int dk = 15 - tx;
  smem_u8[ty][dk] = u_val;
  smem_q[dk][ty] = q_val;
  __syncthreads();

  q_u8_out[((size_t)m * (size_t)n_out + (size_t)(n_base + ty)) * (size_t)n_in + (size_t)(k_base + tx)] = smem_u8[ty][tx];
  weight_q_out[((size_t)m * (size_t)n_in + (size_t)(k_base + ty)) * (size_t)n_out + (size_t)(n_base + tx)] = smem_q[ty][tx];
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
    bool has_u) {
  TORCH_CHECK(W.is_cuda() && W.dim() == 2 && W.scalar_type() == at::kFloat && W.is_contiguous(),
              "fitq_plain8_block: W must be a contiguous CUDA fp32 matrix");
  const int64_t rows = W.size(0), cols = W.size(1), width = i2 - i1;
  TORCH_CHECK(0 <= i1 && i1 < i2 && i2 <= cols && width <= PLAIN8_MAX_BLOCK,
              "fitq_plain8_block: block columns out of range");
  TORCH_CHECK(rows < (int64_t)1 << 31 && cols < (int64_t)1 << 31, "fitq_plain8_block: matrix too large");
  auto same = [&](const at::Tensor& x, at::ScalarType type, int64_t r, int64_t c, const char* name,
                  bool strided = false) {
    TORCH_CHECK(x.device() == W.device() && x.scalar_type() == type && (strided || x.is_contiguous())
                    && x.dim() == 2 && x.size(0) == r && x.size(1) == c,
                "fitq_plain8_block: bad ", name);
  };
  same(s, at::kFloat, rows, 1, "s");
  same(u8, at::kByte, rows, cols, "u8");
  const bool write_q = Q.numel() > 0;
  if (write_q) {
    same(Q, at::kFloat, rows, cols, "Q");
  }
  if (has_u) {
    same(U, at::kFloat, cols, cols, "U", true);
    same(E, at::kFloat, rows, width, "E");
  }
  if (rows == 0) return;
  const at::cuda::OptionalCUDAGuard guard(W.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)((rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA), 1u, 1u);
  float* const q_ptr = write_q ? Q.data_ptr<float>() : nullptr;
  if (has_u) {
    fitq_plain8_block_warp_kernel<true><<<grid, PLAIN8_THREADS, 0, stream>>>(
        W.data_ptr<float>(), s.data_ptr<float>(), U.data_ptr<float>(), nullptr, 0,
        U.stride(0), U.stride(1), u8.data_ptr<uint8_t>(), q_ptr, E.data_ptr<float>(),
        (int)rows, (int)cols, (int)i1, (int)width);
  } else {
    fitq_plain8_block_warp_kernel<false><<<grid, PLAIN8_THREADS, 0, stream>>>(
        W.data_ptr<float>(), s.data_ptr<float>(), nullptr, nullptr, 0,
        0, 0, u8.data_ptr<uint8_t>(), q_ptr, nullptr,
        (int)rows, (int)cols, (int)i1, (int)width);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq_plain8_block_batch(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U_unique,
    at::Tensor u_idx,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u) {
  TORCH_CHECK(W.is_cuda() && W.dim() == 3 && W.scalar_type() == at::kFloat && W.is_contiguous(),
              "fitq_plain8_block_batch: W must be contiguous CUDA fp32 [M, rows, cols]");
  const int64_t M = W.size(0), rows = W.size(1), cols = W.size(2), width = i2 - i1;
  TORCH_CHECK(M > 0 && rows >= 0 && 0 <= i1 && i1 < i2 && i2 <= cols && width <= PLAIN8_MAX_BLOCK,
              "fitq_plain8_block_batch: shape or block columns out of range");
  TORCH_CHECK(s.device() == W.device() && s.scalar_type() == at::kFloat && s.is_contiguous()
                  && s.dim() == 3 && s.size(0) == M && s.size(1) == rows && s.size(2) == 1,
              "fitq_plain8_block_batch: bad s");
  TORCH_CHECK(u8.device() == W.device() && u8.scalar_type() == at::kByte && u8.is_contiguous()
                  && u8.dim() == 3 && u8.size(0) == M && u8.size(1) == rows && u8.size(2) == cols,
              "fitq_plain8_block_batch: bad u8");
  const bool write_q = Q.numel() > 0;
  if (write_q) {
    TORCH_CHECK(Q.device() == W.device() && Q.scalar_type() == at::kFloat && Q.is_contiguous()
                    && Q.dim() == 3 && Q.size(0) == M && Q.size(1) == rows && Q.size(2) == cols,
                "fitq_plain8_block_batch: bad Q");
  }
  if (has_u) {
    TORCH_CHECK(U_unique.device() == W.device() && U_unique.scalar_type() == at::kFloat
                    && U_unique.dim() == 3 && U_unique.size(1) == cols && U_unique.size(2) == cols,
                "fitq_plain8_block_batch: bad U_unique");
    TORCH_CHECK(u_idx.device() == W.device() && u_idx.scalar_type() == at::kInt && u_idx.is_contiguous()
                    && u_idx.dim() == 1 && u_idx.size(0) == M,
                "fitq_plain8_block_batch: bad u_idx");
    TORCH_CHECK(E.device() == W.device() && E.scalar_type() == at::kFloat && E.is_contiguous()
                    && E.dim() == 3 && E.size(0) == M && E.size(1) == rows && E.size(2) == width,
                "fitq_plain8_block_batch: bad E");
  }
  if (rows == 0) return;
  const at::cuda::OptionalCUDAGuard guard(W.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)((rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA), (unsigned)M, 1u);
  float* const q_ptr = write_q ? Q.data_ptr<float>() : nullptr;
  if (has_u) {
    fitq_plain8_block_warp_kernel<true><<<grid, PLAIN8_THREADS, 0, stream>>>(
        W.data_ptr<float>(), s.data_ptr<float>(), U_unique.data_ptr<float>(), u_idx.data_ptr<int32_t>(),
        U_unique.stride(0), U_unique.stride(1), U_unique.stride(2),
        u8.data_ptr<uint8_t>(), q_ptr, E.data_ptr<float>(),
        (int)rows, (int)cols, (int)i1, (int)width);
  } else {
    fitq_plain8_block_warp_kernel<false><<<grid, PLAIN8_THREADS, 0, stream>>>(
        W.data_ptr<float>(), s.data_ptr<float>(), nullptr, nullptr, 0, 0, 0,
        u8.data_ptr<uint8_t>(), q_ptr, nullptr,
        (int)rows, (int)cols, (int)i1, (int)width);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<at::Tensor> fitq_plain8_refit_reduce(
    at::Tensor qH,
    at::Tensor W_ref,
    at::Tensor u8,
    at::Tensor s) {
  TORCH_CHECK(qH.is_cuda() && qH.scalar_type() == at::kFloat && qH.is_contiguous() && (qH.dim() == 2 || qH.dim() == 3),
              "fitq_plain8_refit_reduce: qH must be contiguous CUDA fp32 2D or 3D");
  TORCH_CHECK(W_ref.device() == qH.device() && W_ref.scalar_type() == at::kFloat && W_ref.is_contiguous()
                  && W_ref.sizes() == qH.sizes(),
              "fitq_plain8_refit_reduce: bad W_ref");
  TORCH_CHECK(u8.device() == qH.device() && u8.scalar_type() == at::kByte && u8.is_contiguous()
                  && u8.sizes() == qH.sizes(),
              "fitq_plain8_refit_reduce: bad u8");
  const int64_t cols = qH.size(qH.dim() - 1);
  const int64_t total_rows = qH.numel() / cols;
  TORCH_CHECK(s.device() == qH.device() && s.scalar_type() == at::kFloat && s.is_contiguous()
                  && s.numel() == total_rows,
              "fitq_plain8_refit_reduce: bad s");
  auto s_out = at::empty_like(s);
  auto opts_i32 = torch::TensorOptions().dtype(at::kInt).device(qH.device());
  auto ambig_cnt = torch::zeros({1}, opts_i32);
  auto ambig_idx = torch::empty({total_rows}, opts_i32);
  if (total_rows == 0) return {s_out, ambig_cnt, ambig_idx};
  const at::cuda::OptionalCUDAGuard guard(qH.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const unsigned grid = (unsigned)((total_rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA);
  fitq_plain8_refit_reduce_kernel<<<grid, PLAIN8_THREADS, 0, stream>>>(
      qH.data_ptr<float>(), W_ref.data_ptr<float>(), u8.data_ptr<uint8_t>(),
      s.data_ptr<float>(), s_out.data_ptr<float>(),
      ambig_cnt.data_ptr<int32_t>(), ambig_idx.data_ptr<int32_t>(),
      total_rows, (int)cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {s_out, ambig_cnt, ambig_idx};
}

void fitq_plain8_finalize_tile(
    at::Tensor u8,
    at::Tensor s,
    at::Tensor weight_q_out,
    at::Tensor q_out) {
  TORCH_CHECK(u8.is_cuda() && u8.scalar_type() == at::kByte && u8.dim() == 3 && u8.is_contiguous(),
              "fitq_plain8_finalize_tile: u8 must be contiguous CUDA uint8 [M, n_out, n_in]");
  const int64_t M = u8.size(0), n_out = u8.size(1), n_in = u8.size(2);
  TORCH_CHECK(M > 0 && n_out > 0 && n_in > 0 && (n_out % 16) == 0 && (n_in % 16) == 0,
              "fitq_plain8_finalize_tile: bad dims");
  TORCH_CHECK(s.device() == u8.device() && s.scalar_type() == at::kFloat && s.is_contiguous()
                  && s.numel() == M * n_out,
              "fitq_plain8_finalize_tile: bad s");
  TORCH_CHECK(weight_q_out.device() == u8.device() && weight_q_out.scalar_type() == at::kFloat
                  && weight_q_out.is_contiguous() && weight_q_out.dim() == 3
                  && weight_q_out.size(0) == M && weight_q_out.size(1) == n_in && weight_q_out.size(2) == n_out,
              "fitq_plain8_finalize_tile: bad weight_q_out");
  TORCH_CHECK(q_out.device() == u8.device() && q_out.scalar_type() == at::kByte
                  && q_out.is_contiguous() && q_out.dim() == 3
                  && q_out.size(0) == M && q_out.size(1) == n_out && q_out.size(2) == n_in,
              "fitq_plain8_finalize_tile: bad q_out");
  const int64_t tk = n_in / 16, tn = n_out / 16;
  const at::cuda::OptionalCUDAGuard guard(u8.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)(tk * tn), (unsigned)M, 1u);
  fitq_plain8_finalize_tile_kernel<<<grid, 256, 0, stream>>>(
      u8.data_ptr<uint8_t>(), s.data_ptr<float>(),
      weight_q_out.data_ptr<float>(),
      q_out.data_ptr<uint8_t>(),
      (int)tk, (int)tn);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
