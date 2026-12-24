// SPDX-License-Identifier: Apache-2.0
// Fast 1-kernel CUDA decoder for all FITQ trellis codes (bit-identical to fitq.reconstruct_rotated).

#include <torch/torch.h>
#include "fitq_decode.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

static __device__ __constant__ uint32_t DEC_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t DEC_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t dec_nib(uint32_t a) {
  return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t dec_coarse(uint32_t x, int ph, int qmode) {
  uint32_t c = dec_nib(x * DEC_K0[ph]);
  if (qmode >= 3) {
    const uint32_t b = x * DEC_K1[ph];
    c += (qmode == 3) ? (b & 0x0F0F0F0Fu) : dec_nib(b);
  }
  return c;
}

__device__ __forceinline__ uint32_t dec_unpack_fine_step(const uint32_t* __restrict__ fw, int f_bits, int t) {
  if (f_bits == 0) return 0u;
  if (f_bits == 3) {
    const int grp = t >> 3;
    const int r = t & 7;
    const uint32_t u0 = __ldg(&fw[grp * 3 + 0]);
    const uint32_t u1 = __ldg(&fw[grp * 3 + 1]);
    const uint32_t u2 = __ldg(&fw[grp * 3 + 2]);
    if (r < 6) {
      const uint32_t u = (r < 2) ? u0 : (r < 4 ? u1 : u2);
      return (u >> ((r & 1) ? 3 : 0)) & 0x07070707u;
    } else if (r == 6) {
      return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    } else {
      return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
  }
  const int per = 8 / f_bits;
  const uint32_t mask = ((1u << f_bits) - 1u) * 0x01010101u;
  const uint32_t w = __ldg(&fw[t / per]);
  return (w >> (f_bits * (t % per))) & mask;
}

// 4 tiles per CTA (256 threads: 64 threads per tile = 1 thread per 4-value step)
__global__ void __launch_bounds__(256) fitq_decode_rotated_kernel(
    const uint32_t* __restrict__ tiles_u32,
    const float* __restrict__ srow_f32,
    const __half* __restrict__ srow_f16,
    float* __restrict__ out,
    int tk,
    int tn,
    int words_per_tile,
    int layout,
    int qmode,
    int L_bits,
    int kS,
    int f_bits,
    int sc,
    int delta,
    float centre,
    float unit) {
  const int local_tile = threadIdx.x >> 6;  // 0..3
  const int t = threadIdx.x & 63;           // 0..63
  const int tile_idx = blockIdx.x * 4 + local_tile;
  const int total_tiles = tk * tn;
  if (tile_idx >= total_tiles) return;

  const int ti = tile_idx / tn;
  const int tj = tile_idx - ti * tn;
  const int out_cols = tn * 16;
  const uint32_t* const tw = tiles_u32 + (size_t)tile_idx * (size_t)words_per_tile;

  // layout == 1 (FITQ 2.0 planar stream): 2*kS coarse words followed by 8*f_bits packed fine words.
  const int coarse_words = 2 * kS;
  const int end = (t + 1) * kS;
  const int word = (end - 1) >> 5;
  const int prev = (word == 0) ? (coarse_words - 1) : (word - 1);
  const uint32_t c_cur = __ldg(&tw[word]);
  const uint32_t c_prv = __ldg(&tw[prev]);
  const uint64_t pair = ((uint64_t)c_prv << 32) | (uint64_t)c_cur;
  const int shift = 32 * (word + 1) - end;
  const uint32_t maskL = (L_bits >= 32) ? 0xFFFFFFFFu : ((1u << L_bits) - 1u);
  const uint32_t x_t = (uint32_t)(pair >> shift) & maskL;
  const uint32_t f_bytes = (f_bits > 0) ? dec_unpack_fine_step(tw + coarse_words, f_bits, t) : 0u;

  const uint32_t cw = dec_coarse(x_t, t & 3, qmode);
  // FITQ 2.0 row-major in-tile order: p = 4*t + v = 16*n_in_tile + k_in_tile.
  // Hence n_in_tile = p >> 4 = t >> 2 (shared across v=0..3) and k_in_tile = 4*(t & 3) + v.
  const int base_row = ti * 16 + 4 * (t & 3);
  const int col = tj * 16 + (t >> 2);
  const float sr = srow_f32 ? __ldg(&srow_f32[col]) : __half2float(__ldg(&srow_f16[col]));

  #pragma unroll
  for (int v = 0; v < 4; v++) {
    const int cv = (int)((cw >> (8 * v)) & 0xFFu);
    const int fv = (int)((f_bytes >> (8 * v)) & 0xFFu);
    const int q_int = sc * cv + delta * fv;
    const float val = __fmul_rn(__fsub_rn((float)q_int, centre), unit);
    const int row = base_row + v;
    out[(size_t)row * (size_t)out_cols + (size_t)col] = __fmul_rn(val, sr);
  }
}

}  // namespace

at::Tensor fitq_decode_rotated(
    at::Tensor trellis,
    at::Tensor srow,
    int64_t layout,
    int64_t qmode,
    int64_t L_bits,
    int64_t kS,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    double centre,
    double unit) {
  const auto stype = trellis.scalar_type();
  const bool is_i16 = (stype == at::kShort);
  const bool is_u32 = (stype == at::kInt || stype == at::kUInt32);
  TORCH_CHECK(trellis.is_cuda() && (is_i16 || is_u32) && trellis.dim() == 3,
              "fitq_decode_rotated: trellis must be CUDA int16 [tk, tn, 2*W] or int32/uint32 [tk, tn, W]");
  const int64_t tk = trellis.size(0);
  const int64_t tn = trellis.size(1);
  const int64_t last_dim = trellis.size(2);
  TORCH_CHECK(tk > 0 && tn > 0 && (!is_i16 || (last_dim & 1) == 0), "fitq_decode_rotated: invalid trellis shape");
  const int words_per_tile = is_i16 ? (int)(last_dim / 2) : (int)last_dim;
  TORCH_CHECK(layout == 1 && qmode >= 2 && qmode <= 4,
              "fitq_decode_rotated: expected FITQ 2.0 planar layout=1 and qmode in {2, 3, 4}");
  TORCH_CHECK(words_per_tile == 2 * (int)kS + 8 * (int)f_bits,
              "fitq_decode_rotated: tile word count does not match 2*kS + 8*f_bits");
  TORCH_CHECK(srow.is_cuda() && srow.device() == trellis.device() && srow.numel() == tn * 16
                  && (srow.scalar_type() == at::kFloat || srow.scalar_type() == at::kHalf),
              "fitq_decode_rotated: srow must be CUDA fp32 or fp16 [tn*16]");

  const at::cuda::OptionalCUDAGuard guard(trellis.device());
  auto tr_c = trellis.is_contiguous() ? trellis : trellis.contiguous();
  // A contiguous int16 view can start halfway through a uint32_t word.
  if ((reinterpret_cast<uintptr_t>(tr_c.data_ptr()) & 3u) != 0) {
    tr_c = tr_c.clone();
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(tr_c.data_ptr()) & 3u) == 0,
              "fitq_decode_rotated: trellis data_ptr must be 4-byte aligned");
  auto sr_c = srow.is_contiguous() ? srow : srow.contiguous();
  auto out = torch::empty({tk * 16, tn * 16}, torch::TensorOptions().dtype(torch::kFloat32).device(trellis.device()));

  const int total_tiles = (int)(tk * tn);
  const int grid = (total_tiles + 3) / 4;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const float* sr_f32 = (sr_c.scalar_type() == at::kFloat) ? sr_c.data_ptr<float>() : nullptr;
  const __half* sr_f16 = (sr_c.scalar_type() == at::kHalf) ? reinterpret_cast<const __half*>(sr_c.data_ptr<at::Half>()) : nullptr;

  fitq_decode_rotated_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(tr_c.data_ptr()),
      sr_f32, sr_f16, out.data_ptr<float>(),
      (int)tk, (int)tn, words_per_tile,
      (int)layout, (int)qmode, (int)L_bits, (int)kS, (int)f_bits, (int)sc, (int)delta,
      (float)centre, (float)unit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
