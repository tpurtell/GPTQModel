// SPDX-License-Identifier: Apache-2.0
// Dispatch, fused 16-row LDLQ block encoder, and CUDA rotated decoder for the FITQ 2.0 codes below 2 bits
// (fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75; see fitq2_lowbit.cuh).

#include <torch/torch.h>
#include <torch/library.h>
#include "fitq2_lowbit.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace {

static __device__ __constant__ uint32_t LB_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t LB_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t lb_lane_val(uint32_t A, uint32_t B, int mode, int V, int v) {
  if (V == 16) {
    const uint32_t w = (mode == 17) ? (A - ((A >> 1) & 0x55555555u)) : A;
    return (w >> (8 * (v & 3) + 2 * (v >> 2))) & 3u;
  }
  if (V == 8) {
    if (mode == 16) {
      return (A >> (8 * (v & 3) + 4 * (v >> 2))) & 15u;
    }
    const uint32_t X = (v < 4) ? A : B;
    const int sh = 8 * (v & 3);
    return ((X >> sh) & 15u) + ((X >> (sh + 4)) & 15u);
  }
  const int sh = 8 * v;
  return ((A >> sh) & 15u) + ((A >> (sh + 4)) & 15u);
}

// Fused coalesced scale + tile transpose: [count, 16, n] -> X_out [count * tn, 256] (p = 16*n_in_tile + k_in_tile)
__global__ void __launch_bounds__(256) fitq2_lowbit_ldlq_prep_kern(
    const float* __restrict__ b_w,
    const float* __restrict__ comp,
    const float* __restrict__ srow,
    float* __restrict__ X_out,
    int tn,
    int n,
    int64_t w_m_stride,
    int64_t w_r_stride,
    int64_t c_m_stride,
    int64_t c_r_stride) {
  __shared__ float tile[16][17];
  const int b = (int)blockIdx.x;
  const int m = b / tn;
  const int tj = b - m * tn;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 4;
  const int c = tid & 15;
  const int col = tj * 16 + c;
  const float wv = __ldg(&b_w[(int64_t)m * w_m_stride + (int64_t)r * w_r_stride + col]);
  const float cv = __ldg(&comp[(int64_t)m * c_m_stride + (int64_t)r * c_r_stride + col]);
  const float sv = __ldg(&srow[(int64_t)m * (int64_t)n + col]);
  tile[c][r] = __fdiv_rn(__fadd_rn(wv, cv), sv);
  __syncthreads();
  const int tc = tid >> 4;
  const int tr = tid & 15;
  X_out[(size_t)b * 256u + (size_t)tid] = tile[tc][tr];
}

// Fused decode + status accumulation + coalesced b_q/diff store + MSB-first coarse stream word packing
__global__ void __launch_bounds__(256) fitq2_lowbit_ldlq_post_kern(
    const int64_t* __restrict__ states_in,
    const int32_t* __restrict__ stat_in,
    const float* __restrict__ b_w,
    const float* __restrict__ srow,
    float* __restrict__ b_q_out,
    float* __restrict__ diff_out,
    uint32_t* __restrict__ tr_out,
    int32_t* __restrict__ status_acc,
    int tn,
    int n,
    int mode,
    int V,
    int kS,
    int steps,
    int W,
    float centre,
    float unit,
    int64_t w_m_stride,
    int64_t w_r_stride,
    int64_t q_m_stride,
    int64_t q_r_stride,
    int64_t d_m_stride,
    int64_t d_r_stride,
    int64_t tr_m_stride) {
  __shared__ float s_q[16][17];
  __shared__ uint32_t s_sym[64];
  __shared__ int s_bad;

  const int b = (int)blockIdx.x;
  const int m = b / tn;
  const int tj = b - m * tn;
  const int tid = (int)threadIdx.x;

  if (tid == 0) {
    const int st = stat_in[b];
    s_bad = (st == -999999) ? 1 : ((st != 0) ? 2 : 0);
  }
  __syncthreads();

  if (tid < steps) {
    const uint32_t x_t = (uint32_t)states_in[(size_t)b * (size_t)steps + (size_t)tid];
    s_sym[tid] = x_t & ((1u << kS) - 1u);
    const int ph = tid & 3;
    const uint32_t A = x_t * LB_K0[ph];
    const uint32_t B = (V == 8 && mode == 1) ? (x_t * LB_K1[ph]) : 0u;
    const int p0 = tid * V;
    const int n_in_tile = p0 >> 4;
    const int k_base = p0 & 15;
    const float sr = __ldg(&srow[(int64_t)m * (int64_t)n + (int64_t)(tj * 16 + n_in_tile)]);
    int local_bad = 0;
    #pragma unroll 1
    for (int v = 0; v < V; ++v) {
      const uint32_t cv = lb_lane_val(A, B, mode, V, v);
      const float val = __fmul_rn(__fsub_rn((float)cv, centre), unit);
      const float qv = __fmul_rn(val, sr);
      if (!isfinite(qv)) local_bad = 4;
      s_q[k_base + v][n_in_tile] = qv;
    }
    if (local_bad) atomicOr(&s_bad, local_bad);
  }
  __syncthreads();

  const int r = tid >> 4;
  const int c = tid & 15;
  const int col = tj * 16 + c;
  const float qv = s_q[r][c];
  b_q_out[(int64_t)m * q_m_stride + (int64_t)r * q_r_stride + col] = qv;
  if (diff_out != nullptr) {
    const float wv = __ldg(&b_w[(int64_t)m * w_m_stride + (int64_t)r * w_r_stride + col]);
    diff_out[(int64_t)m * d_m_stride + (int64_t)r * d_r_stride + col] = __fsub_rn(wv, qv);
  }

  if (tid < W) {
    const int b0 = 32 * tid;
    const int b1 = b0 + 31;
    const int t_lo = b0 / kS;
    const int t_hi = b1 / kS;
    uint32_t acc = 0u;
    for (int t = t_lo; t <= t_hi; ++t) {
      const int s0 = t * kS;
      const int s1 = s0 + kS - 1;
      const int lo = (b0 > s0) ? b0 : s0;
      const int hi = (b1 < s1) ? b1 : s1;
      const int nbits = hi - lo + 1;
      const uint32_t sym = s_sym[t];
      const uint32_t mask = (nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
      const uint32_t chunk = (sym >> (s1 - hi)) & mask;
      acc |= chunk << (b1 - hi);
    }
    tr_out[(int64_t)m * tr_m_stride + (int64_t)tj * (int64_t)W + (int64_t)tid] = acc;
  }

  if (tid == 0 && s_bad) {
    atomicOr(status_acc, s_bad);
  }
}

// Fast coalesced CUDA rotated decoder for all 6 low-bit FITQ 2.0 codes (bit-identical to fitq.reconstruct_rotated)
__global__ void __launch_bounds__(256) fitq2_lowbit_decode_rotated_kern(
    const uint32_t* __restrict__ tiles_u32,
    const float* __restrict__ srow_f32,
    const __half* __restrict__ srow_f16,
    float* __restrict__ out,
    int tk,
    int tn,
    int mode,
    int V,
    int L_bits,
    int kS,
    int sc,
    int steps,
    int W,
    float centre,
    float unit) {
  const int tiles_per_cta = 256 / steps;
  const int local_tile = (int)threadIdx.x / steps;
  const int t = (int)threadIdx.x - local_tile * steps;
  const int tile_idx = (int)blockIdx.x * tiles_per_cta + local_tile;
  const int total_tiles = tk * tn;
  if (tile_idx >= total_tiles) return;

  const int ti = tile_idx / tn;
  const int tj = tile_idx - ti * tn;
  const int out_cols = tn * 16;
  const uint32_t* const tw = tiles_u32 + (size_t)tile_idx * (size_t)W;

  const int end = (t + 1) * kS;
  const int word = (end - 1) >> 5;
  const int prev = (word == 0) ? (W - 1) : (word - 1);
  const uint64_t pair = ((uint64_t)__ldg(&tw[prev]) << 32) | (uint64_t)__ldg(&tw[word]);
  const int shift = 32 * (word + 1) - end;
  const uint32_t maskL = (L_bits >= 32) ? 0xFFFFFFFFu : ((1u << L_bits) - 1u);
  const uint32_t x_t = (uint32_t)(pair >> shift) & maskL;

  const int ph = t & 3;
  const uint32_t A = x_t * LB_K0[ph];
  const uint32_t B = (V == 8 && mode == 1) ? (x_t * LB_K1[ph]) : 0u;

  const int p0 = t * V;
  const int col = tj * 16 + (p0 >> 4);
  const int base_row = ti * 16 + (p0 & 15);
  const float sr = srow_f32 ? __ldg(&srow_f32[col]) : __half2float(__ldg(&srow_f16[col]));

  #pragma unroll 1
  for (int v = 0; v < V; ++v) {
    const uint32_t cv = lb_lane_val(A, B, mode, V, v);
    const float val = __fmul_rn(__fsub_rn((float)(sc * (int)cv), centre), unit);
    out[(size_t)(base_row + v) * (size_t)out_cols + (size_t)col] = __fmul_rn(val, sr);
  }
}

struct LowbitLdlqWs {
  std::mutex enqueue_mu;
  at::Tensor x_buf;
  at::Tensor st_buf;
  at::Tensor stat_buf;
};

std::mutex g_lb_mu;
std::map<std::pair<int, uintptr_t>, LowbitLdlqWs> g_lb_ws;

bool valid_lowbit_spec(int64_t mode, int64_t V, int64_t L, int64_t kS, int64_t max_c) {
  if (L != 32) return false;
  if (V == 16) return (mode == 19 && kS == 8 && max_c == 3) || (mode == 17 && kS == 12 && max_c == 2);
  if (V == 8) return (mode == 16 && kS == 8 && max_c == 15) || (mode == 1 && (kS == 10 || kS == 12) && max_c == 30);
  if (V == 4) return (mode == 1 && kS == 7 && max_c == 30);
  return false;
}

}  // namespace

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

void fitq2_lowbit_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor trellis_u32_out,
    at::Tensor status_acc,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS,
    int64_t max_c,
    int64_t K,
    double centre,
    double unit) {
  TORCH_CHECK(valid_lowbit_spec(mode, V, L, kS, max_c),
              "fitq2_lowbit_encode_ldlq_block: unsupported code spec");
  TORCH_CHECK(K >= 1 && K <= 2048, "fitq2_lowbit_encode_ldlq_block: K must be in 1..2048");
  TORCH_CHECK(b_w.is_cuda() && b_w.dtype() == torch::kFloat32 && (b_w.dim() == 2 || b_w.dim() == 3),
              "fitq2_lowbit_encode_ldlq_block: b_w must be CUDA fp32 [16, n] or [count, 16, n]");

  const bool is_3d = (b_w.dim() == 3);
  const int64_t count = is_3d ? b_w.size(0) : 1;
  const int64_t rows = is_3d ? b_w.size(1) : b_w.size(0);
  const int64_t n = is_3d ? b_w.size(2) : b_w.size(1);
  TORCH_CHECK(count > 0 && rows == 16 && n > 0 && (n % 16) == 0,
              "fitq2_lowbit_encode_ldlq_block: bad b_w shape");
  const int64_t tn = n / 16;
  const int64_t B = count * tn;
  const int64_t steps = 256 / V;
  const int64_t W = (steps * kS) / 32;

  TORCH_CHECK(comp.is_cuda() && comp.device() == b_w.device() && comp.dtype() == torch::kFloat32
                  && comp.sizes() == b_w.sizes(),
              "fitq2_lowbit_encode_ldlq_block: bad comp");
  TORCH_CHECK(srow.is_cuda() && srow.device() == b_w.device() && srow.dtype() == torch::kFloat32
                  && srow.numel() == count * n,
              "fitq2_lowbit_encode_ldlq_block: bad srow");
  TORCH_CHECK(b_q_out.is_cuda() && b_q_out.device() == b_w.device() && b_q_out.dtype() == torch::kFloat32
                  && b_q_out.sizes() == b_w.sizes() && b_q_out.stride(-1) == 1,
              "fitq2_lowbit_encode_ldlq_block: bad b_q_out");
  const bool have_diff = diff_out.numel() > 0;
  if (have_diff) {
    TORCH_CHECK(diff_out.is_cuda() && diff_out.device() == b_w.device() && diff_out.dtype() == torch::kFloat32
                    && diff_out.sizes() == b_w.sizes() && diff_out.stride(-1) == 1,
                "fitq2_lowbit_encode_ldlq_block: bad diff_out");
  }
  if (is_3d) {
    TORCH_CHECK(trellis_u32_out.is_cuda() && trellis_u32_out.device() == b_w.device()
                    && trellis_u32_out.dtype() == torch::kInt32 && trellis_u32_out.dim() == 3
                    && trellis_u32_out.size(0) == count && trellis_u32_out.size(1) == tn
                    && trellis_u32_out.size(2) == W && trellis_u32_out.stride(2) == 1
                    && trellis_u32_out.stride(1) == W,
                "fitq2_lowbit_encode_ldlq_block: bad 3D trellis_u32_out");
  } else {
    TORCH_CHECK(trellis_u32_out.is_cuda() && trellis_u32_out.device() == b_w.device()
                    && trellis_u32_out.dtype() == torch::kInt32 && trellis_u32_out.dim() == 2
                    && trellis_u32_out.size(0) == tn && trellis_u32_out.size(1) == W
                    && trellis_u32_out.stride(1) == 1 && trellis_u32_out.stride(0) == W,
                "fitq2_lowbit_encode_ldlq_block: bad 2D trellis_u32_out");
  }
  TORCH_CHECK(status_acc.is_cuda() && status_acc.device() == b_w.device() && status_acc.dtype() == torch::kInt32
                  && status_acc.is_contiguous() && status_acc.numel() >= 1,
              "fitq2_lowbit_encode_ldlq_block: bad status_acc");

  auto bw_c = (b_w.stride(-1) == 1) ? b_w : b_w.contiguous();
  auto comp_c = (comp.stride(-1) == 1) ? comp : comp.contiguous();
  auto srow_c = srow.is_contiguous() ? srow : srow.contiguous();

  const int64_t w_m_stride = is_3d ? bw_c.stride(0) : 0;
  const int64_t w_r_stride = is_3d ? bw_c.stride(1) : bw_c.stride(0);
  const int64_t c_m_stride = is_3d ? comp_c.stride(0) : 0;
  const int64_t c_r_stride = is_3d ? comp_c.stride(1) : comp_c.stride(0);
  const int64_t q_m_stride = is_3d ? b_q_out.stride(0) : 0;
  const int64_t q_r_stride = is_3d ? b_q_out.stride(1) : b_q_out.stride(0);
  const int64_t d_m_stride = have_diff ? (is_3d ? diff_out.stride(0) : 0) : 0;
  const int64_t d_r_stride = have_diff ? (is_3d ? diff_out.stride(1) : diff_out.stride(0)) : 0;
  const int64_t tr_m_stride = is_3d ? trellis_u32_out.stride(0) : 0;

  c10::cuda::CUDAGuard guard(b_w.device());
  const int dev = b_w.device().index();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

  LowbitLdlqWs& ws = [&]() -> LowbitLdlqWs& {
    std::lock_guard<std::mutex> lk(g_lb_mu);
    return g_lb_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
  }();
  std::lock_guard<std::mutex> enqueue(ws.enqueue_mu);

  auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(b_w.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(b_w.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(b_w.device());
  if (!ws.x_buf.defined() || ws.x_buf.numel() < B * 256) ws.x_buf = torch::empty({B * 256}, opts_f32);
  if (!ws.st_buf.defined() || ws.st_buf.numel() < B * steps) ws.st_buf = torch::empty({B * steps}, opts_i64);
  if (!ws.stat_buf.defined() || ws.stat_buf.numel() < B) ws.stat_buf = torch::empty({B}, opts_i32);

  float* x_ptr = ws.x_buf.data_ptr<float>();
  int64_t* st_ptr = ws.st_buf.data_ptr<int64_t>();
  int32_t* stat_ptr = ws.stat_buf.data_ptr<int32_t>();

  C10_CUDA_CHECK(cudaMemsetAsync(stat_ptr, 0, (size_t)B * sizeof(int32_t), stream));
  fitq2_lowbit_ldlq_prep_kern<<<(int)B, 256, 0, stream>>>(
      bw_c.data_ptr<float>(),
      comp_c.data_ptr<float>(),
      srow_c.data_ptr<float>(),
      x_ptr,
      (int)tn, (int)n,
      w_m_stride, w_r_stride,
      c_m_stride, c_r_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (V == 16) {
    fitq2_v16_encode_tiles_ptr(x_ptr, b_w.device(), B, steps, mode, L, kS, max_c, K, centre, unit, false, st_ptr, stat_ptr);
  } else if (V == 8) {
    fitq2_v8_encode_tiles_ptr(x_ptr, b_w.device(), B, steps, mode, L, kS, max_c, K, centre, unit, false, st_ptr, stat_ptr);
  } else {
    fitq2_v4_encode_tiles_ptr(x_ptr, b_w.device(), B, steps, mode, L, kS, max_c, K, centre, unit, false, st_ptr, stat_ptr);
  }

  fitq2_lowbit_ldlq_post_kern<<<(int)B, 256, 0, stream>>>(
      st_ptr,
      stat_ptr,
      bw_c.data_ptr<float>(),
      srow_c.data_ptr<float>(),
      b_q_out.data_ptr<float>(),
      have_diff ? diff_out.data_ptr<float>() : nullptr,
      reinterpret_cast<uint32_t*>(trellis_u32_out.data_ptr<int32_t>()),
      status_acc.data_ptr<int32_t>(),
      (int)tn, (int)n, (int)mode, (int)V, (int)kS, (int)steps, (int)W,
      (float)centre, (float)unit,
      w_m_stride, w_r_stride,
      q_m_stride, q_r_stride,
      d_m_stride, d_r_stride,
      tr_m_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor fitq2_lowbit_decode_rotated(
    at::Tensor trellis,
    at::Tensor srow,
    int64_t mode,
    int64_t V,
    int64_t L_bits,
    int64_t kS,
    int64_t sc,
    double centre,
    double unit) {
  const auto stype = trellis.scalar_type();
  const bool is_i16 = (stype == at::kShort);
  const bool is_u32 = (stype == at::kInt || stype == at::kUInt32);
  TORCH_CHECK(trellis.is_cuda() && (is_i16 || is_u32) && trellis.dim() == 3,
              "fitq2_lowbit_decode_rotated: trellis must be CUDA int16 [tk, tn, 2*W] or int32/uint32 [tk, tn, W]");
  TORCH_CHECK(V == 4 || V == 8 || V == 16, "fitq2_lowbit_decode_rotated: V must be 4, 8, or 16");
  TORCH_CHECK(L_bits >= 1 && L_bits <= 32 && kS >= 1 && kS <= 12, "fitq2_lowbit_decode_rotated: bad (L, kS)");
  const int steps = 256 / (int)V;
  TORCH_CHECK(((steps * (int)kS) & 31) == 0, "fitq2_lowbit_decode_rotated: steps * kS must be a multiple of 32");
  const int W = (steps * (int)kS) / 32;
  const int64_t tk = trellis.size(0);
  const int64_t tn = trellis.size(1);
  const int64_t last_dim = trellis.size(2);
  TORCH_CHECK(tk > 0 && tn > 0 && (!is_i16 || (last_dim & 1) == 0), "fitq2_lowbit_decode_rotated: invalid trellis shape");
  const int words_per_tile = is_i16 ? (int)(last_dim / 2) : (int)last_dim;
  TORCH_CHECK(words_per_tile == W, "fitq2_lowbit_decode_rotated: tile word count mismatch");
  TORCH_CHECK(srow.is_cuda() && srow.device() == trellis.device() && srow.numel() == tn * 16
                  && (srow.scalar_type() == at::kFloat || srow.scalar_type() == at::kHalf),
              "fitq2_lowbit_decode_rotated: srow must be CUDA fp32 or fp16 [tn*16]");

  const c10::cuda::CUDAGuard guard(trellis.device());
  auto tr_c = trellis.is_contiguous() ? trellis : trellis.contiguous();
  if ((reinterpret_cast<uintptr_t>(tr_c.data_ptr()) & 3u) != 0) {
    tr_c = tr_c.clone();
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(tr_c.data_ptr()) & 3u) == 0,
              "fitq2_lowbit_decode_rotated: trellis data_ptr must be 4-byte aligned");
  auto sr_c = srow.is_contiguous() ? srow : srow.contiguous();
  const uintptr_t sr_align_mask = (sr_c.scalar_type() == at::kFloat) ? 3u : 1u;
  if ((reinterpret_cast<uintptr_t>(sr_c.data_ptr()) & sr_align_mask) != 0) {
    sr_c = sr_c.clone();
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(sr_c.data_ptr()) & sr_align_mask) == 0,
              "fitq2_lowbit_decode_rotated: srow data_ptr is misaligned");
  auto out = torch::empty({tk * 16, tn * 16}, torch::TensorOptions().dtype(torch::kFloat32).device(trellis.device()));

  const int total_tiles = (int)(tk * tn);
  const int tiles_per_cta = 256 / steps;
  const int grid = (total_tiles + tiles_per_cta - 1) / tiles_per_cta;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const float* sr_f32 = (sr_c.scalar_type() == at::kFloat) ? sr_c.data_ptr<float>() : nullptr;
  const __half* sr_f16 = (sr_c.scalar_type() == at::kHalf) ? reinterpret_cast<const __half*>(sr_c.data_ptr<at::Half>()) : nullptr;

  fitq2_lowbit_decode_rotated_kern<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(tr_c.data_ptr()),
      sr_f32, sr_f16, out.data_ptr<float>(),
      (int)tk, (int)tn, (int)mode, (int)V, (int)L_bits, (int)kS, (int)sc, steps, W,
      (float)centre, (float)unit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

TORCH_LIBRARY_FRAGMENT(gptqmodel_exllamav3, m) {
  m.def("fitq2_lowbit_encode_ldlq_block(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) trellis_u32_out, Tensor(d!) status_acc, int mode, int V, int L, int kS, int max_c, int K, float centre, float unit) -> ()");
  m.def("fitq2_lowbit_decode_rotated(Tensor trellis, Tensor srow, int mode, int V, int L_bits, int kS, int sc, float centre, float unit) -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CUDA, m) {
  m.impl("fitq2_lowbit_encode_ldlq_block", &fitq2_lowbit_encode_ldlq_block);
  m.impl("fitq2_lowbit_decode_rotated", &fitq2_lowbit_decode_rotated);
}
