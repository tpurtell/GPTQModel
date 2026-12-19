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

  uint32_t x_t = 0u;
  uint32_t f_bytes = 0u;

  if (layout == 2) {
    // SplitCode interleaved MC2 (f_bits=2, stride 2) or MC4 (f_bits=4, stride 3)
    const int stride = (f_bits == 2) ? 2 : 3;
    const int widx = t >> 2;
    const int prev = (widx == 0) ? 15 : (widx - 1);
    const uint32_t c_cur = __ldg(&tw[widx * stride]);
    const uint32_t c_prv = __ldg(&tw[prev * stride]);
    const uint64_t pair = ((uint64_t)c_prv << 32) | (uint64_t)c_cur;
    const int r = t & 3;
    x_t = (uint32_t)(pair >> (24 - 8 * r));
    if (f_bits == 2) {
      const uint32_t fw = __ldg(&tw[widx * 2 + 1]);
      f_bytes = (fw >> (2 * r)) & 0x03030303u;
    } else {
      const uint32_t fw = __ldg(&tw[widx * 3 + 1 + (r >> 1)]);
      f_bytes = (fw >> (4 * (r & 1))) & 0x0F0F0F0Fu;
    }
  } else if (layout == 0) {
    // QCode (L=32, kS=8): f_bits=0 has T[0..15]=C[0..15]; f_bits=1 has T[3g]=C[2g], T[3g+1]=F[g], T[3g+2]=C[2g+1].
    const int widx = t >> 2;
    const int prev = (widx == 0) ? 15 : (widx - 1);
    const int r = t & 3;
    if (f_bits == 0) {
      const uint32_t c_cur = __ldg(&tw[widx]);
      const uint32_t c_prv = __ldg(&tw[prev]);
      const uint64_t pair = ((uint64_t)c_prv << 32) | (uint64_t)c_cur;
      x_t = (uint32_t)(pair >> (24 - 8 * r));
    } else {
      const int cur_slot = (widx >> 1) * 3 + ((widx & 1) ? 2 : 0);
      const int prv_slot = (prev >> 1) * 3 + ((prev & 1) ? 2 : 0);
      const uint32_t c_cur = __ldg(&tw[cur_slot]);
      const uint32_t c_prv = __ldg(&tw[prv_slot]);
      const uint64_t pair = ((uint64_t)c_prv << 32) | (uint64_t)c_cur;
      x_t = (uint32_t)(pair >> (24 - 8 * r));
      const uint32_t fw = __ldg(&tw[(t >> 3) * 3 + 1]);
      f_bytes = (fw >> (t & 7)) & 0x01010101u;
    }
  } else {
    // layout == 1 (StreamCode): 2*kS coarse words followed by packed fine words.
    const int coarse_words = 2 * kS;
    const int end = (t + 1) * kS;
    const int word = (end - 1) >> 5;
    const int prev = (word == 0) ? (coarse_words - 1) : (word - 1);
    const uint32_t c_cur = __ldg(&tw[word]);
    const uint32_t c_prv = __ldg(&tw[prev]);
    const uint64_t pair = ((uint64_t)c_prv << 32) | (uint64_t)c_cur;
    const int shift = 32 * (word + 1) - end;
    const uint32_t maskL = (L_bits >= 32) ? 0xFFFFFFFFu : ((1u << L_bits) - 1u);
    x_t = (uint32_t)(pair >> shift) & maskL;
    if (f_bits > 0) {
      f_bytes = dec_unpack_fine_step(tw + coarse_words, f_bits, t);
    }
  }

  const uint32_t cw = dec_coarse(x_t, t & 3, qmode);
  const int base_row = ti * 16;
  const int base_col = tj * 16;

  #pragma unroll
  for (int v = 0; v < 4; v++) {
    const int p = 4 * t + v;
    const int cv = (int)((cw >> (8 * v)) & 0xFFu);
    const int fv = (int)((f_bytes >> (8 * v)) & 0xFFu);
    const int q_int = sc * cv + delta * fv;
    const float val = __fmul_rn(__fsub_rn((float)q_int, centre), unit);
    const int row = base_row + ((((p >> 1) & 1) << 3) | (((p >> 3) & 3) << 1) | (p & 1));
    const int col = base_col + ((((p >> 2) & 1) << 3) | (p >> 5));
    const float sr = srow_f32 ? __ldg(&srow_f32[col]) : __half2float(__ldg(&srow_f16[col]));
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
  TORCH_CHECK(trellis.is_cuda() && trellis.scalar_type() == at::kShort && trellis.dim() == 3,
              "fitq_decode_rotated: trellis must be CUDA int16 [tk, tn, tile_width]");
  const int64_t tk = trellis.size(0);
  const int64_t tn = trellis.size(1);
  const int64_t tile_width = trellis.size(2);
  TORCH_CHECK(tk > 0 && tn > 0 && (tile_width & 1) == 0, "fitq_decode_rotated: invalid trellis shape");
  TORCH_CHECK(layout >= 0 && layout <= 2 && qmode >= 2 && qmode <= 4, "fitq_decode_rotated: invalid layout or qmode");
  TORCH_CHECK(srow.is_cuda() && srow.device() == trellis.device() && srow.numel() == tn * 16
                  && (srow.scalar_type() == at::kFloat || srow.scalar_type() == at::kHalf),
              "fitq_decode_rotated: srow must be CUDA fp32 or fp16 [tn*16]");

  const at::cuda::OptionalCUDAGuard guard(trellis.device());
  auto tr_c = trellis.is_contiguous() ? trellis : trellis.contiguous();
  auto sr_c = srow.is_contiguous() ? srow : srow.contiguous();
  auto out = torch::empty({tk * 16, tn * 16}, torch::TensorOptions().dtype(torch::kFloat32).device(trellis.device()));

  const int words_per_tile = (int)(tile_width / 2);
  const int total_tiles = (int)(tk * tn);
  const int grid = (total_tiles + 3) / 4;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const float* sr_f32 = (sr_c.scalar_type() == at::kFloat) ? sr_c.data_ptr<float>() : nullptr;
  const __half* sr_f16 = (sr_c.scalar_type() == at::kHalf) ? reinterpret_cast<const __half*>(sr_c.data_ptr<at::Half>()) : nullptr;

  fitq_decode_rotated_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(tr_c.data_ptr<int16_t>()),
      sr_f32, sr_f16, out.data_ptr<float>(),
      (int)tk, (int)tn, words_per_tile,
      (int)layout, (int)qmode, (int)L_bits, (int)kS, (int)f_bits, (int)sc, (int)delta,
      (float)centre, (float)unit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
