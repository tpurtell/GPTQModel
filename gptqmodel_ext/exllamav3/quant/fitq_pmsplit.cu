// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Fast CUDA beam Viterbi encoder + bit-exact decoder for FITQ 1.0 Option-2 unified zero-dp4a V=4 split-trellis codes
// (t3p5: L=24 kS_c=6 f=2 Q2; t4: L=32 kS_c=8 f=2 Q3; t5: L=32 kS_c=8 f=3 Q3; t6: L=32 kS_c=8 f=4 Q3; zero Q4).
//
// Bit-exact optimized kernel (V8):
//   - Fused single-launch two-pass tail-biting encoder (fitq_encode_tiles) + fused LDLQ 16-row block
//     quantizer (fitq_encode_ldlq_block: direct rows -> untiled b_q & MC interleaved words, zero sync/block):
//     * Eliminates inter-pass wave-tail drain, torch.roll, st1 fine-bit work, overlap kernels, and ~35
//       PyTorch post-encode kernels + H2D constant allocations per 16-row LDLQ block!
//     * spslot-indexed bt_tbl shrinks backtracking table by 5-10x and keeps it hot in L2 across waves.
//   - Phase 3A (single-predecessor slots, ~78%): Transposed 32-slots-per-warp 2x-ILP fast path:
//     * 100% warp-uniform (e0s, ro, sym*K0p, sym*K1p), zero 32/64-sym tail rounding waste
//     * Precomputed warp-ballot i_limit, 1-slot per-lane register hit buffer, direct 32-bit SMEM + STS.64
//   - Phase 3B (multi-predecessor slots, ~22%): Transposed 8-slots x 4-syms with reg-resident m0/m1
//   - NT=384 3-blk/SM (36 warps/SM = 75% occ, 144 blk/wave) for K<=1024 & B>2*SMs; NT=512 2-blk/SM (32 warps/SM)
//     for K=2048 or small grids (B<=2*SMs); compile-time BUF_SMEM specialization + cached bt workspace
//   - Exact fp32 arithmetic & tie-breaking: 100% bit-identical to reference kernel on every finite input.
#include <torch/torch.h>
#include "fitq_pmsplit.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <map>
#include <mutex>
#include <utility>

namespace {

#define QINF __int_as_float(0x7f800000)

constexpr int NBIN = 256;
constexpr int DEFAULT_SPN = 16384;
constexpr int TAB_STRIDE = 48;  // cmax <= 45 < 48

struct SplitArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  uint32_t maskL;
  uint32_t maskG;
  uint32_t maskB;
  int L, kS_c, LG, LB, R, f_bits, is_q2, sc, delta;
  float centre, unit;
  float tmul;
  unsigned long long* spill;
  int* spf;
  int nres;
  int spn;
};

constexpr float DEFAULT_TMUL = 1.85f;

// Compact fixed SMEM header at offset 0 (3264 B, 16-byte aligned).
struct alignas(16) FixedSmem {
  float tab_err[4 * TAB_STRIDE];  //  768 B (offset 0)
  float e0s[256];                 // 1024 B
  uint8_t ro[256];                //  256 B
  int hist[NBIN];                 // 1024 B
  int sci[32];                    //  128 B
  float scf[16];                  //   64 B
};                                // Total: 3264 B

static_assert((sizeof(FixedSmem) & 15) == 0, "FixedSmem must be 16-byte aligned");

struct SplitLay {
  int slotM, sbk, sst, mem, slot_ord, slot_topK, slotA, slotB;
  int ksc6_symK, ksc6_e0lb;
  int buf;
  int total;
  __host__ __device__ static int up(int o) { return (o + 15) & ~15; }
  __host__ __device__ SplitLay(int K, int buf_smem, int is_q2, int kS_c) {
    const int sbk_elem = (kS_c == 8) ? 2 : 4;
    int o = (int)sizeof(FixedSmem);
    slotM    = o; o = up(o + K * 4);
    sbk      = o; o = up(o + K * sbk_elem);
    sst      = o; o = up(o + (K + 1) * 2);
    mem      = o; o = up(o + K * 2);
    slot_ord = o; o = up(o + K * 2);
    if (kS_c == 8) {
      slot_topK = o; o = up(o + K * 2);
      slotA = slotB = ksc6_symK = ksc6_e0lb = o;
    } else {
      slot_topK = o;
      slotA     = o; o = up(o + K * 4);
      slotB     = o; o = up(o + (is_q2 ? 0 : K * 4));
      ksc6_symK = o; o = up(o + 256 * 8);
      ksc6_e0lb = o; o = up(o + 256 * 4);
    }
    if (o < sst + 3072) o = up(sst + 3072);
    buf   = o; o = up(o + buf_smem * 8);
    total = o;
  }
};

// Direct 1-instruction shared memory ops using 32-bit shared offsets (zero generic-to-shared S2R/LEA!).
__device__ __forceinline__ uint32_t smem_ptr_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float ld_smem_f32(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ float2 ld_smem_f32x2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr));
  return v;
}

__device__ __forceinline__ float4 ld_smem_f32x4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint32_t ld_smem_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint16_t ld_smem_u16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint8_t ld_smem_u8(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(addr));
  return (uint8_t)v;
}

__device__ __forceinline__ uint32_t ld_smem_vol_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ void st_smem_u64(uint32_t addr, unsigned long long v) {
  asm volatile("st.shared.u64 [%0], %1;" :: "r"(addr), "l"(v) : "memory");
}

__device__ __forceinline__ int atom_add_smem_u32(uint32_t addr, int val) {
  int old;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(addr), "r"(val));
  return old;
}

__device__ __forceinline__ void red_add_smem_u32(uint32_t addr, int val) {
  asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(addr), "r"(val));
}

__device__ __forceinline__ uint32_t atom_cas_smem_u32(uint32_t addr, uint32_t cmp, uint32_t val) {
  uint32_t old;
  asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(addr), "r"(cmp), "r"(val));
  return old;
}

__device__ __forceinline__ int atom_add_smem(int* ptr, int val) {
  return atom_add_smem_u32(smem_ptr_u32(ptr), val);
}

__device__ __forceinline__ void red_add_smem(int* ptr, int val) {
  red_add_smem_u32(smem_ptr_u32(ptr), val);
}

constexpr uint32_t OFF_TAB1 = (uint32_t)(offsetof(FixedSmem, tab_err) + 1 * TAB_STRIDE * sizeof(float));
constexpr uint32_t OFF_TAB2 = (uint32_t)(offsetof(FixedSmem, tab_err) + 2 * TAB_STRIDE * sizeof(float));
constexpr uint32_t OFF_TAB3 = (uint32_t)(offsetof(FixedSmem, tab_err) + 3 * TAB_STRIDE * sizeof(float));
constexpr uint32_t OFF_E0S  = (uint32_t)offsetof(FixedSmem, e0s);
constexpr uint32_t OFF_RO   = (uint32_t)offsetof(FixedSmem, ro);
constexpr uint32_t OFF_HIST = (uint32_t)offsetof(FixedSmem, hist);
constexpr uint32_t OFF_SCI  = (uint32_t)offsetof(FixedSmem, sci);

__device__ __forceinline__ uint32_t pack_cand_lo(uint32_t s, uint32_t sym, uint32_t best_j) {
  return (s << 20) | (sym << 12) | best_j;
}

__device__ __forceinline__ unsigned long long pack_cand(float cst, uint32_t s, uint32_t sym, uint32_t best_j) {
  return ((unsigned long long)__float_as_uint(cst) << 32) | (unsigned long long)pack_cand_lo(s, sym, best_j);
}

template <bool IS_Q2>
__device__ __forceinline__ uint32_t coarse_word_t(uint32_t A, uint32_t B) {
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if constexpr (!IS_Q2) c += B & 0x0F0F0F0Fu;
  return c;
}

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
}

__device__ __forceinline__ float tab_at_off(const float* __restrict__ tab_lane, uint32_t byte_off) {
  return *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(tab_lane) + byte_off);
}

__device__ __forceinline__ float step_err_exact(uint32_t c, const float* __restrict__ tab_err) {
  const uint32_t c4 = c << 2;
  float e = tab_at_off(tab_err, __byte_perm(c4, 0u, 0x4440u));
  e += tab_at_off(tab_err + TAB_STRIDE, __byte_perm(c4, 0u, 0x4441u));
  e += tab_at_off(tab_err + 2 * TAB_STRIDE, __byte_perm(c4, 0u, 0x4442u));
  e += tab_at_off(tab_err + 3 * TAB_STRIDE, __byte_perm(c4, 0u, 0x4443u));
  return e;
}

__device__ __forceinline__ float step_err_tail3(uint32_t c, float e0_val, const float* __restrict__ tab_err) {
  const uint32_t c4 = c << 2;
  float e = e0_val + tab_at_off(tab_err + TAB_STRIDE, __byte_perm(c4, 0u, 0x4441u));
  e += tab_at_off(tab_err + 2 * TAB_STRIDE, __byte_perm(c4, 0u, 0x4442u));
  e += tab_at_off(tab_err + 3 * TAB_STRIDE, __byte_perm(c4, 0u, 0x4443u));
  return e;
}

__device__ __forceinline__ float bump4_pos(float x) {
  if (!(x < QINF)) return QINF;
  const float xp = fmaxf(x, 0.0f);
  return __uint_as_float(__float_as_uint(xp) + 4u);
}

__device__ __forceinline__ float compute_rem0_fast(float T_work, float m_min, float em123_lo) {
  if (!(T_work < QINF)) return QINF;
  return __fsub_ru(bump4_pos(T_work), __fadd_rd(m_min, em123_lo));
}

__device__ __forceinline__ float compute_rem2_fast(float T_work, float m_min, float em3) {
  if (!(T_work < QINF)) return QINF;
  return __fsub_ru(bump4_pos(T_work), __fadd_rd(m_min, em3));
}

__device__ __forceinline__ void compute_rems_fast(
    float T_work, float m_min, float em123_lo, float em3,
    float& rem0, float& rem2) {
  if (!(T_work < QINF)) {
    rem0 = rem2 = QINF;
    return;
  }
  const float T_up = bump4_pos(T_work);
  rem0 = __fsub_ru(T_up, __fadd_rd(m_min, em123_lo));
  rem2 = __fsub_ru(T_up, __fadd_rd(m_min, em3));
}

__device__ __forceinline__ int hist_shift(uint32_t span) {
  if (span <= 256u) return 0;
  const int bits = 32 - __clz(span - 1u);
  return (bits > 8) ? (bits - 8) : 0;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
  const T other = __shfl_xor_sync(0xFFFFFFFFu, val, j2);
  const bool take_min = (((lane & j2) == 0) == ascending);
  val = take_min ? min(val, other) : max(val, other);
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort32_bounded(T* arr, int cnt, int lane) {
  if (cnt == 2) {
    if (lane == 0) {
      const T a = arr[0], b = arr[1];
      if (a > b) { arr[0] = b; arr[1] = a; }
    }
    return;
  }
  constexpr T MAXV = ~((T)0);
  T v = (lane < cnt) ? arr[lane] : MAXV;
  if (cnt <= 4) {
    warp_bitonic_step(v, lane, 1, (lane & 2) == 0);
    warp_bitonic_step(v, lane, 2, true);
    warp_bitonic_step(v, lane, 1, true);
  } else if (cnt <= 8) {
    #pragma unroll
    for (int k2 = 2; k2 <= 8; k2 <<= 1) {
      const bool asc = (k2 == 8) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  } else if (cnt <= 16) {
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
      const bool asc = (k2 == 16) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  } else {
    #pragma unroll
    for (int k2 = 2; k2 <= 32; k2 <<= 1) {
      const bool asc = (k2 == 32) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  }
  if (lane < cnt) arr[lane] = v;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort64(T& ka, T& kb, int lane) {
  #pragma unroll
  for (int k2 = 2; k2 <= 16; k2 <<= 1) {
    const bool asc = ((lane & k2) == 0);
    #pragma unroll
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(ka, lane, j2, asc);
      warp_bitonic_step(kb, lane, j2, asc);
    }
  }
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, false);
  }
  const T lo = min(ka, kb);
  const T hi = max(ka, kb);
  ka = lo;
  kb = hi;
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, true);
  }
}

template <typename T, int NT>
__device__ __noinline__ void bitonic_fast(T* keys, int m) {
  if (m <= 1) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  constexpr T MAXV = ~((T)0);
  if (m <= 32) {
    if (tid < 32) warp_bitonic_sort32_bounded(keys, m, lane);
    __syncthreads();
    return;
  }

  int P2 = 64;
  while (P2 < m) P2 <<= 1;

  for (int i = tid; i < P2; i += NT) {
    T v = (i < m) ? keys[i] : MAXV;
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
      const bool asc = ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
        warp_bitonic_step(v, lane, j2, asc);
      }
    }
    const bool asc32 = ((i & 32) == 0);
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(v, lane, j2, asc32);
    }
    keys[i] = v;
  }
  __syncthreads();

  for (int k2 = 64; k2 <= P2; k2 <<= 1) {
    for (int j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
      for (int i = tid; i < P2; i += NT) {
        const int ix = i ^ j2;
        if (ix > i) {
          const T A = keys[i], Bv = keys[ix];
          if ((A > Bv) == ((i & k2) == 0)) {
            keys[i] = Bv;
            keys[ix] = A;
          }
        }
      }
      __syncthreads();
    }
    for (int i = tid; i < P2; i += NT) {
      T v = keys[i];
      const bool asc = ((i & k2) == 0);
      #pragma unroll
      for (int j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step(v, lane, j2, asc);
      }
      keys[i] = v;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void scan_hist_edge(FixedSmem* F, int target_k, int init_acc) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int lane = tid;
    int acc = init_acc, eb = NBIN - 1, prev_acc = init_acc;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int hv = F->hist[b0 + lane];
      int inc = hv;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += y;
      }
      const unsigned hb = __ballot_sync(0xFFFFFFFFu, acc + inc >= target_k);
      if (hb) {
        const int lhit = __ffs(hb) - 1;
        eb = b0 + lhit;
        prev_acc = acc + __shfl_sync(0xFFFFFFFFu, inc - hv, lhit);
        break;
      }
      acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    if (lane == 0) {
      F->sci[7] = eb;
      F->sci[8] = prev_acc;
    }
  }
}

// Rare out-of-line L46 histogram scan (called ~3-6x/step only by the single lock-winning warp).
// Works seamlessly even when cnt > BUF (spilling to my_spill) because F->hist counts ALL emitted hits!
__device__ __noinline__ float l46_scan_hist_dev(
    FixedSmem* F, int K, uint32_t u_base_step, uint32_t u_T0, int sh_l46) {
  const int lane = threadIdx.x & 31;
  int acc = 0, eb = NBIN - 1;
  for (int b0 = 0; b0 < NBIN; b0 += 32) {
    int inc = *(volatile int*)&F->hist[b0 + lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += y;
    }
    const unsigned hb = __ballot_sync(0xFFFFFFFFu, acc + inc >= K);
    if (hb) {
      eb = b0 + __ffs(hb) - 1;
      break;
    }
    acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
  }
  if (lane == 0) {
    if (eb < NBIN - 1) {
      const uint32_t u_new = u_base_step + ((uint32_t)(eb + 1) << sh_l46);
      if (u_new > u_base_step && u_new < u_T0) {
        atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
      }
    }
    red_add_smem(&F->sci[12], max(64, K >> 4));
    __threadfence_block();
    atomicExch(&F->sci[13], 0);
  }
  uint32_t uw = 0;
  if (lane == 0) uw = *(volatile uint32_t*)&F->sci[11];
  return __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
}

template <int NT>
__device__ __noinline__ void sort_bkeys32_radix_dev(
    FixedSmem* F, int* scratch, const uint32_t* bG, uint32_t* bkeys32,
    int Kcur, uint32_t maskB, int LB) {
  constexpr int NW = NT / 32;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = scratch;
  int* const bin_off = scratch + 256;
  int* const bin_cur = scratch + 512;
  const int bk_shift = (LB > 8) ? (LB - 8) : 0;

  if (tid < NBIN) bin_cnt[tid] = 0;
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = bG[j] & maskB;
    red_add_smem(&bin_cnt[(int)(bk >> bk_shift)], 1);
  }
  __syncthreads();

  if (wid == 0) {
    int acc = 0, mx = 0;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int c = bin_cnt[b0 + lane];
      mx = max(mx, c);
      int inc = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += y;
      }
      const int off_v = acc + (inc - c);
      bin_off[b0 + lane] = off_v;
      bin_cur[b0 + lane] = off_v;
      acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) F->sci[15] = mx;
  }
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = bG[j] & maskB;
    const int pos = atom_add_smem(&bin_cur[(int)(bk >> bk_shift)], 1);
    bkeys32[pos] = (bk << 12) | (uint32_t)j;
  }
  __syncthreads();

  const int mx = F->sci[15];
  if (mx <= 64) {
    for (int b_idx = wid; b_idx < NBIN; b_idx += NW) {
      const int cnt_b = bin_cnt[b_idx];
      if (cnt_b <= 1) continue;
      uint32_t* const ptr = bkeys32 + bin_off[b_idx];
      if (cnt_b <= 32) {
        warp_bitonic_sort32_bounded<uint32_t>(ptr, cnt_b, lane);
      } else {
        uint32_t ka = ptr[lane];
        uint32_t kb = (lane + 32 < cnt_b) ? ptr[lane + 32] : 0xFFFFFFFFu;
        warp_bitonic_sort64<uint32_t>(ka, kb, lane);
        ptr[lane] = ka;
        if (lane + 32 < cnt_b) ptr[lane + 32] = kb;
      }
    }
    __syncthreads();
  } else {
    bitonic_fast<uint32_t, NT>(bkeys32, Kcur);
  }
}

template <int NT, int MAX_BUF = 4096>
__device__ __noinline__ void topk_and_sort_radix_dev(
    FixedSmem* F, int* scratch, unsigned long long* buf, unsigned long long* my_spill,
    int n_collected, int K, int BUF) {
  constexpr int NW = NT / 32;
  if (n_collected <= 64) {
    bitonic_fast<unsigned long long, NT>(buf, n_collected);
    return;
  }
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = scratch;
  int* const bin_off = scratch + 256;
  int* const bin_cur = scratch + 512;

  constexpr int MAX_REG_K = (MAX_BUF + NT - 1) / NT;
  unsigned long long kr[MAX_REG_K];
  uint32_t l_min = 0x7F800000u, l_max = 0u;
  #pragma unroll
  for (int r = 0; r < MAX_REG_K; r++) {
    const int i = r * NT + tid;
    if (i < n_collected) {
      const unsigned long long kv = buf[i];
      kr[r] = kv;
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < l_min) l_min = uc;
      if (uc > l_max) l_max = uc;
    } else {
      kr[r] = 0ull;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(0xFFFFFFFFu, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(0xFFFFFFFFu, l_max, off));
  }
  if (tid < NBIN) bin_cnt[tid] = 0;
  if (tid == 0) { F->sci[14] = 0x7F800000; F->sci[15] = 0; }
  __syncthreads();
  if (lane == 0) {
    atomicMin(reinterpret_cast<unsigned int*>(&F->sci[14]), l_min);
    atomicMax(reinterpret_cast<unsigned int*>(&F->sci[15]), l_max);
  }
  __syncthreads();
  const uint32_t umin = (uint32_t)F->sci[14];
  const uint32_t umax = (uint32_t)F->sci[15];
  if (umax <= umin) {
    int P2 = 64;
    while (P2 < n_collected) P2 <<= 1;
    if (P2 <= BUF) {
      bitonic_fast<unsigned long long, NT>(buf, n_collected);
    } else {
      for (int i = tid; i < n_collected; i += NT) my_spill[i] = buf[i];
      __syncthreads();
      bitonic_fast<unsigned long long, NT>(my_spill, n_collected);
      const int Kn = min(n_collected, K);
      for (int i = tid; i < Kn; i += NT) buf[i] = my_spill[i];
      __syncthreads();
    }
    return;
  }

  const uint32_t span = umax - umin + 1u;
  const int sh = hist_shift(span);
  #pragma unroll
  for (int r = 0; r < MAX_REG_K; r++) {
    if (r * NT + tid < n_collected) {
      red_add_smem(&bin_cnt[(int)(((uint32_t)(kr[r] >> 32) - umin) >> sh)], 1);
    }
  }
  __syncthreads();

  if (wid == 0) {
    int acc = 0, eb = NBIN - 1, mx = 0;
    bool found = false;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int c = bin_cnt[b0 + lane];
      int inc = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += y;
      }
      const int off_v = acc + (inc - c);
      bin_off[b0 + lane] = off_v;
      bin_cur[b0 + lane] = off_v;
      if (!found) {
        const unsigned hb = __ballot_sync(0xFFFFFFFFu, acc + inc >= K);
        if (hb) {
          const int lhit = __ffs(hb) - 1;
          eb = b0 + lhit;
          found = true;
          mx = max(mx, (lane <= lhit) ? c : 0);
        } else {
          mx = max(mx, c);
        }
      }
      acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) {
      F->sci[7] = eb;
      F->sci[8] = bin_off[eb] + bin_cnt[eb];
      F->sci[15] = mx;
    }
  }
  __syncthreads();

  const int eb = F->sci[7];
  const int cnt_le = F->sci[8];
  const int mx = F->sci[15];

  #pragma unroll
  for (int r = 0; r < MAX_REG_K; r++) {
    if (r * NT + tid < n_collected) {
      const int b = (int)(((uint32_t)(kr[r] >> 32) - umin) >> sh);
      if (b <= eb) {
        const int pos = atom_add_smem(&bin_cur[b], 1);
        buf[pos] = kr[r];
      }
    }
  }
  __syncthreads();

  if (mx <= 64) {
    for (int b_idx = wid; b_idx <= eb; b_idx += NW) {
      const int cnt_b = bin_cnt[b_idx];
      if (cnt_b <= 1) continue;
      unsigned long long* const ptr = buf + bin_off[b_idx];
      if (cnt_b <= 32) {
        warp_bitonic_sort32_bounded<unsigned long long>(ptr, cnt_b, lane);
      } else {
        unsigned long long ka = ptr[lane];
        unsigned long long kb = (lane + 32 < cnt_b) ? ptr[lane + 32] : ~0ull;
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        ptr[lane] = ka;
        if (lane + 32 < cnt_b) ptr[lane + 32] = kb;
      }
    }
    __syncthreads();
  } else {
    int P2 = 64;
    while (P2 < cnt_le) P2 <<= 1;
    if (P2 <= BUF) {
      bitonic_fast<unsigned long long, NT>(buf, cnt_le);
    } else {
      for (int i = tid; i < cnt_le; i += NT) my_spill[i] = buf[i];
      __syncthreads();
      bitonic_fast<unsigned long long, NT>(my_spill, cnt_le);
      const int Kn = min(cnt_le, K);
      for (int i = tid; i < Kn; i += NT) buf[i] = my_spill[i];
      __syncthreads();
    }
  }
}

template <int NT, int MAX_BUF = 4096>
__device__ __noinline__ int gather_stored_dev(
    FixedSmem* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, uint32_t u_cut, int cnt_tot) {
  const int tid = threadIdx.x, lane = tid & 31;
  constexpr int MAX_REG_K = (MAX_BUF + NT - 1) / NT;
  unsigned long long kr[MAX_REG_K];
  unsigned km = 0u;
  const int n_buf = min(cnt_tot, BUF);
  #pragma unroll
  for (int r = 0; r < MAX_REG_K; r++) {
    const int i = r * NT + tid;
    if (i < n_buf) {
      const unsigned long long kv = buf[i];
      kr[r] = kv;
      if ((uint32_t)(kv >> 32) < u_cut) km |= (1u << r);
    } else {
      kr[r] = 0ull;
    }
  }
  __syncthreads();
  if (tid == 0) F->sci[2] = 0;
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < MAX_REG_K; r++) {
    const bool keep = ((km >> r) & 1u) != 0u;
    const unsigned bb = __ballot_sync(0xFFFFFFFFu, keep);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atom_add_smem(&F->sci[2], __popc(bb));
      bw = __shfl_sync(0xFFFFFFFFu, bw, 0);
      if (keep) buf[bw + __popc(bb & ((1u << lane) - 1u))] = kr[r];
    }
  }
  for (int i0 = BUF; i0 < cnt_tot; i0 += NT) {
    const int i = i0 + tid;
    unsigned long long kv = 0ull;
    bool keep = false;
    if (i < cnt_tot) {
      kv = my_spill[i - BUF];
      keep = ((uint32_t)(kv >> 32) < u_cut);
    }
    const unsigned bb = __ballot_sync(0xFFFFFFFFu, keep);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atom_add_smem(&F->sci[2], __popc(bb));
      bw = __shfl_sync(0xFFFFFFFFu, bw, 0);
      if (keep) buf[bw + __popc(bb & ((1u << lane) - 1u))] = kv;
    }
  }
  __syncthreads();
  return F->sci[2];
}

template <int NT, int MAX_BUF = 4096>
__device__ __noinline__ int resolve_spill_dev(
    FixedSmem* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, int K, int cnt, uint32_t u_base_step, uint32_t u_T0, uint32_t u_Tfinal) {
  const int tid = threadIdx.x, lane = tid & 31;
  uint32_t g_lo = (uint32_t)F->sci[5];
  uint32_t g_hi = min((uint32_t)F->sci[6], u_Tfinal);
  if (g_lo > g_hi) g_lo = u_base_step;

  if (u_Tfinal < u_T0) {
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int lc = 0;
    for (int i = tid; i < cnt; i += NT) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      if ((uint32_t)(kv >> 32) < g_hi) lc++;
    }
    lc = __reduce_add_sync(0xFFFFFFFFu, lc);
    if (lane == 0 && lc) red_add_smem(&F->sci[9], lc);
    __syncthreads();
    const int c_sub = F->sci[9];
    if (c_sub >= K && c_sub <= BUF) {
      return gather_stored_dev<NT, MAX_BUF>(F, buf, my_spill, BUF, g_hi, cnt);
    }
  }

  for (int g_it = 0; g_it < 6 && g_lo + 1u < g_hi; g_it++) {
    const uint32_t span_g = g_hi - g_lo;
    const int sh = hist_shift(span_g);
    if (tid < NBIN) F->hist[tid] = 0;
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int nlt_l = 0;
    for (int i = tid; i < cnt; i += NT) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < g_hi) {
        if (uc < g_lo) {
          nlt_l++;
        } else {
          red_add_smem(&F->hist[(int)((uc - g_lo) >> sh)], 1);
        }
      }
    }
    nlt_l = __reduce_add_sync(0xFFFFFFFFu, nlt_l);
    if (lane == 0 && nlt_l) red_add_smem(&F->sci[9], nlt_l);
    __syncthreads();
    scan_hist_edge(F, K, F->sci[9]);
    __syncthreads();
    const int eb = F->sci[7];
    const int c_le = F->sci[8] + F->hist[eb];
    const uint32_t new_lo = g_lo + ((uint32_t)eb << sh);
    uint32_t new_hi = g_lo + ((uint32_t)(eb + 1) << sh);
    if (new_hi <= new_lo) new_hi = new_lo + 1u;
    if (new_hi > g_hi) new_hi = g_hi;
    g_lo = new_lo;
    g_hi = new_hi;
    if (c_le >= K && c_le <= BUF) {
      return gather_stored_dev<NT, MAX_BUF>(F, buf, my_spill, BUF, g_hi, cnt);
    }
  }
  if (tid == 0) {
    F->sci[5] = (int)g_lo;
    F->sci[6] = (int)g_hi;
  }
  __syncthreads();
  return 0;
}

template <bool IS_Q2, int KSC, typename SbkT>
__device__ __noinline__ int tie_fill_dev(
    FixedSmem* F, unsigned long long* buf,
    const SbkT* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint16_t* slot_topK, const uint32_t* slotA, const uint32_t* slotB, const float* slotM,
    int nslots, int K, int BUF, uint32_t K0p, uint32_t K1p,
    uint32_t u_lo, bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int R = 1 << KSC;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float T_cut = __uint_as_float(u_lo);
  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };
  auto eval_full = [&](int m0, int m1, uint32_t bk, uint32_t sK0, uint32_t sK1,
                       float Tcap, uint32_t& best_j_out) __attribute__((always_inline)) -> float {
    float best = Tcap;
    best_j_out = 0u;
    if constexpr (KSC == 8) {
      const uint32_t A_base = (bk << 8) * K0p + sK0;
      const uint32_t B_base = IS_Q2 ? 0u : ((bk << 8) * K1p + sK1);
      for (int m = m0; m < m1; m++) {
        const uint32_t tk = (uint32_t)slot_topK[m];
        const uint32_t A = A_base + ((tk & 0xFFu) << 24);
        const uint32_t B = IS_Q2 ? 0u : (B_base + ((tk >> 8) << 24));
        const float cst = slotM[m] + step_err_exact(coarse_word_t<IS_Q2>(A, B), F->tab_err);
        if (cst < best) { best = cst; best_j_out = (uint32_t)mem[m]; }
      }
    } else {
      for (int m = m0; m < m1; m++) {
        const uint32_t A = slotA[m] + sK0;
        const uint32_t B = IS_Q2 ? 0u : (slotB[m] + sK1);
        const float cst = slotM[m] + step_err_exact(coarse_word_t<IS_Q2>(A, B), F->tab_err);
        if (cst < best) { best = cst; best_j_out = (uint32_t)mem[m]; }
      }
    }
    return best;
  };

  if (tid == 0) { F->sci[2] = 0; F->sci[3] = 0; }
  __syncthreads();
  while (true) {
    int s = 0;
    if (lane == 0) s = atom_add_smem(&F->sci[3], 1);
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
    if (s >= nslots) break;
    const uint32_t bk = (uint32_t)sbk[s];
    const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
    for (int sym0 = 0; sym0 < R; sym0 += 32) {
      const int sym_v = sym0 + lane;
      bool ok = (sym_v < R);
      float cst = QINF;
      uint32_t bj = 0u;
      if (ok) {
        const uint32_t u = (bk << KSC) | (uint32_t)sym_v;
        ok = valid_u(u);
        if (ok) {
          cst = eval_full(m0, m1, bk, (uint32_t)sym_v * K0p, IS_Q2 ? 0u : ((uint32_t)sym_v * K1p), T_cut, bj);
        }
      }
      const bool hit = ok && (cst < T_cut);
      const unsigned mask = __ballot_sync(0xFFFFFFFFu, hit);
      if (mask) {
        int bw = 0;
        if (lane == 0) bw = atom_add_smem(&F->sci[2], __popc(mask));
        bw = __shfl_sync(0xFFFFFFFFu, bw, 0);
        if (hit) {
          const int idx = bw + __popc(mask & ((1u << lane) - 1u));
          if (idx < BUF) buf[idx] = pack_cand(cst, (uint32_t)s, (uint32_t)sym_v, bj);
        }
      }
    }
  }
  __syncthreads();
  const int n_lt = F->sci[2];
  if (n_lt > BUF) return -1;
  if (wid == 0 && n_lt < K) {
    int out_idx = n_lt;
    for (int s = 0; s < nslots && out_idx < K; s++) {
      const uint32_t bk = (uint32_t)sbk[s];
      const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
      for (int sym0 = 0; sym0 < R && out_idx < K; sym0 += 32) {
        const int sym_v = sym0 + lane;
        bool hit = false;
        uint32_t bj = 0u;
        if (sym_v < R) {
          const uint32_t u = (bk << KSC) | (uint32_t)sym_v;
          if (valid_u(u)) {
            const float cst = eval_full(m0, m1, bk, (uint32_t)sym_v * K0p, IS_Q2 ? 0u : ((uint32_t)sym_v * K1p), QINF, bj);
            hit = (__float_as_uint(cst) == u_lo);
          }
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (mask) {
          const int rank = __popc(mask & ((1u << lane) - 1u));
          if (hit && out_idx + rank < K) {
            buf[out_idx + rank] = ((unsigned long long)u_lo << 32) |
                                  (unsigned long long)pack_cand_lo((uint32_t)s, (uint32_t)sym_v, bj);
          }
          out_idx += __popc(mask);
        }
      }
    }
    if (lane == 0) F->sci[2] = min(out_idx, K);
  }
  __syncthreads();
  return F->sci[2];
}

template <bool REF, bool IS_Q2, int KSC, typename SbkT>
__device__ __noinline__ void hist_fallback_dev(
    FixedSmem* F, const SbkT* sbk, const uint16_t* sst,
    const uint16_t* slot_topK, const uint32_t* slotA, const uint32_t* slotB, const float* slotM,
    int nslots, int K, float emin0123, uint32_t K0p, uint32_t K1p,
    uint32_t u_lo, uint32_t u_hi, bool no_end_filter,
    bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int R = 1 << KSC;
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t span_u = u_hi - u_lo;
  const int sh_u = hist_shift(span_u);
  if (tid < NBIN) F->hist[tid] = 0;
  if (tid == 0) { F->sci[3] = 0; F->sci[9] = 0; }
  __syncthreads();
  const float T_hi_f = __uint_as_float(u_hi);
  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };
  while (true) {
    int s0 = 0;
    if (lane == 0) s0 = atom_add_smem(&F->sci[3], 4);
    s0 = __shfl_sync(0xFFFFFFFFu, s0, 0);
    if (s0 >= nslots) break;
    const int s_end = min(s0 + 4, nslots);
    for (int s = s0; s < s_end; s++) {
      const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
      const float m_min = slotM[m0];
      if (!REF && m_min + emin0123 >= T_hi_f) continue;
      const uint32_t bk = (uint32_t)sbk[s];
      const uint32_t sA_bk = (KSC == 8) ? ((bk << 8) * K0p) : 0u;
      const uint32_t sB_bk = (KSC == 8 && !IS_Q2) ? ((bk << 8) * K1p) : 0u;
      for (int sym0 = 0; sym0 < R; sym0 += 32) {
        const int sym_v = sym0 + lane;
        if (sym_v >= R) continue;
        const uint32_t u = (bk << KSC) | (uint32_t)sym_v;
        if (!no_end_filter && !valid_u(u)) continue;
        const uint32_t sK0 = (uint32_t)sym_v * K0p;
        const uint32_t sK1 = IS_Q2 ? 0u : ((uint32_t)sym_v * K1p);
        float best = T_hi_f;
        if constexpr (KSC == 8) {
          const uint32_t A_base = sA_bk + sK0;
          const uint32_t B_base = IS_Q2 ? 0u : (sB_bk + sK1);
          const uint32_t c_base = coarse_word_t<IS_Q2>(A_base, B_base);
          const float e012 = (F->tab_err[c_base & 0xFFu] +
                              F->tab_err[TAB_STRIDE + ((c_base >> 8) & 0xFFu)]) +
                             F->tab_err[2 * TAB_STRIDE + ((c_base >> 16) & 0xFFu)];
          const uint32_t a3_base = A_base >> 24;
          const uint32_t b3_base = IS_Q2 ? 0u : (B_base >> 24);
          for (int m = m0; m < m1; m++) {
            const float M = slotM[m];
            if (!REF && M + (e012 + F->scf[3]) >= best) break;
            const uint32_t tk = (uint32_t)slot_topK[m];
            const uint32_t a3 = (a3_base + (tk & 0xFFu)) & 0xFFu;
            const uint32_t c3 = (a3 & 0xFu) + (a3 >> 4) + (IS_Q2 ? 0u : ((b3_base + (tk >> 8)) & 0xFu));
            const float cst = M + (e012 + F->tab_err[3 * TAB_STRIDE + c3]);
            if (cst < best) best = cst;
          }
        } else {
          for (int m = m0; m < m1; m++) {
            const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + sK0, IS_Q2 ? 0u : (slotB[m] + sK1));
            const float cst = slotM[m] + step_err_exact(c, F->tab_err);
            if (cst < best) best = cst;
          }
        }
        if (best < T_hi_f) {
          const uint32_t uc = __float_as_uint(best);
          if (uc < u_lo) red_add_smem(&F->sci[9], 1);
          else red_add_smem(&F->hist[(int)((uc - u_lo) >> sh_u)], 1);
        }
      }
    }
  }
  __syncthreads();
  scan_hist_edge(F, K, F->sci[9]);
  __syncthreads();
  if (tid == 0) {
    const int bstar = F->sci[7];
    const uint32_t new_lo = u_lo + ((uint32_t)bstar << sh_u);
    uint32_t new_hi = u_lo + ((uint32_t)(bstar + 1) << sh_u);
    if (new_hi <= new_lo) new_hi = new_lo + 1u;
    if (new_hi > u_hi) new_hi = u_hi;
    F->sci[5] = (int)new_lo;
    F->sci[6] = (int)new_hi;
    F->scf[7] = __uint_as_float(new_hi);
  }
  __syncthreads();
}

__device__ __forceinline__ float load_x_val(
    const float* __restrict__ Xb, const float* __restrict__ rows_in,
    int b, int out_dim, int t_phys, int v) {
  if (rows_in == nullptr) {
    return Xb[4 * t_phys + v];
  }
  const int p = 4 * t_phys + v;
  const int b_col = p >> 5;
  const int a_row = (p >> 3) & 3;
  const int qq = (p >> 2) & 1;
  const int nn = (p >> 1) & 1;
  const int m = p & 1;
  const int row16 = (nn << 3) | (a_row << 1) | m;
  const int col16 = (qq << 3) | b_col;
  return rows_in[row16 * out_dim + b * 16 + col16];
}

__device__ __forceinline__ void report_status(int* __restrict__ status_out, bool status_is_acc, int b, int code) {
  if (status_is_acc) {
    if (code != 0) atomicMin(status_out, code);
  } else {
    status_out[b] = code;
  }
}

template <bool REF, bool IS_Q2, int KSC, int NT>
__device__ __noinline__ void finalize_and_reconstruct_dev(
    FixedSmem* F, float* t_err_all, const float* __restrict__ Xb,
    const float* __restrict__ rows_in, const float* __restrict__ srow, int out_dim,
    const uint32_t* bG, const float* bM,
    unsigned long long* buf, const uint32_t* __restrict__ bt_b,
    int b, int n, int K, int par0, int st, int en, bool fused_close,
    const SplitArgs& a, int64_t* __restrict__ states_out,
    float* __restrict__ b_q_out, int64_t* __restrict__ words_out,
    int* __restrict__ status_out, bool status_is_acc) {
  constexpr int NW = NT / 32;
  constexpr int R = 1 << KSC;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  constexpr int cmax = IS_Q2 ? 30 : 45;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;
  uint32_t* const us = reinterpret_cast<uint32_t*>(buf);
  uint8_t* const syms = reinterpret_cast<uint8_t*>(buf) + 1024;
  uint32_t* const x_smem = reinterpret_cast<uint32_t*>(buf) + 512;
  uint32_t* const f_smem = reinterpret_cast<uint32_t*>(buf) + 576;

  if (fused_close) {
    const int t0 = n - 4;
    const int Kcur = F->sci[0];
    const uint32_t g_end = (uint32_t)en & a.maskG;
    const uint32_t sym_fix0 = (g_end >> (2 * KSC)) & SYM_MASK;
    const uint32_t sym_fix1 = (g_end >> KSC) & SYM_MASK;
    const uint32_t sym_fix2 = g_end & SYM_MASK;
    const uint32_t K0_0 = a.K0[(t0 + 0 + par0) & 3], K1_0 = IS_Q2 ? 0u : a.K1[(t0 + 0 + par0) & 3];
    const uint32_t K0_1 = a.K0[(t0 + 1 + par0) & 3], K1_1 = IS_Q2 ? 0u : a.K1[(t0 + 1 + par0) & 3];
    const uint32_t K0_2 = a.K0[(t0 + 2 + par0) & 3], K1_2 = IS_Q2 ? 0u : a.K1[(t0 + 2 + par0) & 3];
    const uint32_t K0_3 = a.K0[(t0 + 3 + par0) & 3], K1_3 = IS_Q2 ? 0u : a.K1[(t0 + 3 + par0) & 3];

    for (int idx = tid; idx < 1024; idx += NT) {
      const int r = idx >> 8;
      const int v = (idx >> 6) & 3;
      const int cv = idx & 63;
      float best_e = QINF;
      if (cv <= cmax) {
        const float xv = load_x_val(Xb, rows_in, b, out_dim, t0 + r, v);
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      if (cv < TAB_STRIDE) t_err_all[r * (4 * TAB_STRIDE) + v * TAB_STRIDE + cv] = best_e;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        best_e = fminf(best_e, __shfl_xor_sync(0xFFFFFFFFu, best_e, off));
      }
      if (lane == 0) F->hist[idx >> 5] = __float_as_int(best_e);
    }
    __syncthreads();
    if (tid < 16) {
      F->scf[tid] = fminf(__int_as_float(F->hist[2 * tid]), __int_as_float(F->hist[2 * tid + 1]));
    }
    __syncthreads();
    const float em_r0 = ((F->scf[0] + F->scf[1]) + F->scf[2]) + F->scf[3];
    const float em_r1 = ((F->scf[4] + F->scf[5]) + F->scf[6]) + F->scf[7];
    const float em_r2 = ((F->scf[8] + F->scf[9]) + F->scf[10]) + F->scf[11];
    const float em_r3 = ((F->scf[12] + F->scf[13]) + F->scf[14]) + F->scf[15];

    float best_cost = QINF;
    uint32_t best_pair = 0xFFFFFFFFu;
    const int total_pairs = Kcur * R;
    for (int idx = tid; idx < total_pairs; idx += NT) {
      const int j = idx >> KSC;
      const uint32_t sym_v = (uint32_t)(idx & (R - 1));
      const float mj = bM[j];
      float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3;
      if (!REF && lb4 > best_cost) break;
      const uint32_t s0 = ((bG[j] << KSC) | sym_v) & a.maskL;
      const uint32_t s1 = ((s0 << KSC) | sym_fix0) & a.maskL;
      const uint32_t s2 = ((s1 << KSC) | sym_fix1) & a.maskL;
      const uint32_t s3 = ((s2 << KSC) | sym_fix2) & a.maskL;
      float tot = mj + step_err_exact(coarse_word_t<IS_Q2>(s0 * K0_0, IS_Q2 ? 0u : (s0 * K1_0)), t_err_all);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s1 * K0_1, IS_Q2 ? 0u : (s1 * K1_1)), t_err_all + 4 * TAB_STRIDE);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s2 * K0_2, IS_Q2 ? 0u : (s2 * K1_2)), t_err_all + 8 * TAB_STRIDE);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s3 * K0_3, IS_Q2 ? 0u : (s3 * K1_3)), t_err_all + 12 * TAB_STRIDE);
      const uint32_t pair = ((uint32_t)j << 8) | sym_v;
      if (tot < best_cost || (tot == best_cost && pair < best_pair)) {
        best_cost = tot;
        best_pair = pair;
      }
    }
    unsigned long long win = ((unsigned long long)__float_as_uint(best_cost) << 32) | (unsigned long long)best_pair;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      win = min(win, __shfl_xor_sync(0xFFFFFFFFu, win, off));
    }
    unsigned long long* const wbuf = reinterpret_cast<unsigned long long*>(F->tab_err);
    if (lane == 0) wbuf[wid] = win;
    __syncthreads();
    if (wid == 0) {
      win = (lane < NW) ? wbuf[lane] : ~0ull;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        win = min(win, __shfl_xor_sync(0xFFFFFFFFu, win, off));
      }
      if (lane == 0) {
        const uint32_t wpair = (uint32_t)(win & 0xFFFFFFFFull);
        const int bj = (int)(wpair >> 8);
        const uint32_t bsym = wpair & 0xFFu;
        if (bj >= Kcur) {
          report_status(status_out, status_is_acc, b, -1 - t0);
          F->sci[4] = 1;
        } else {
          syms[t0 + 0] = (uint8_t)bsym;
          syms[t0 + 1] = (uint8_t)sym_fix0;
          syms[t0 + 2] = (uint8_t)sym_fix1;
          syms[t0 + 3] = (uint8_t)sym_fix2;
          int j = bj;
          for (int t = t0 - 1; t >= 0; t--) {
            const uint32_t entry = bt_b[(size_t)t * (size_t)K + (size_t)j];
            syms[t] = (uint8_t)(entry & 0xFFu);
            j = (int)(entry >> 8);
          }
          uint32_t g = (uint32_t)st & a.maskG;
          for (int t = 0; t < n; t++) {
            g = ((g << KSC) | (uint32_t)syms[t]) & a.maskG;
            us[t] = g;
          }
          report_status(status_out, status_is_acc, b, 0);
          F->sci[4] = 0;
        }
      }
    }
    __syncthreads();
    if (F->sci[4] != 0) return;
  } else {
    if (tid == 0) {
      int j = 0;
      for (int t = n - 1; t >= 0; t--) {
        const uint32_t entry = bt_b[(size_t)t * (size_t)K + (size_t)j];
        syms[t] = (uint8_t)(entry & 0xFFu);
        j = (int)(entry >> 8);
      }
      uint32_t g = (uint32_t)st & a.maskG;
      for (int t = 0; t < n; t++) {
        g = ((g << KSC) | (uint32_t)syms[t]) & a.maskG;
        us[t] = g;
      }
      report_status(status_out, status_is_acc, b, 0);
    }
    __syncthreads();
  }

  const uint32_t g0 = (uint32_t)st & a.maskG;
  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = ((prev_g << KSC) | (us[t] & SYM_MASK)) & a.maskL;
    const int ph = (t + par0) & 3;
    const uint32_t A = x_t * a.K0[ph];
    const uint32_t B = IS_Q2 ? 0u : (x_t * a.K1[ph]);
    const uint32_t c = coarse_word_t<IS_Q2>(A, B);
    uint32_t f_pack = 0u;
    for (int v = 0; v < 4; v++) {
      const int cv = (int)((c >> (8 * v)) & 0xFFu);
      const float xv = load_x_val(Xb, rows_in, b, out_dim, t, v);
      const int base_q = a.sc * cv;
      float best_e = QINF;
      int best_f = 0;
      for (int f = 0; f < nf; f++) {
        const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
        if (e < best_e) {
          best_e = e;
          best_f = f;
        }
      }
      f_pack |= ((uint32_t)best_f << (4 * v));
      if (b_q_out != nullptr) {
        const uint32_t qv = (uint32_t)(base_q + a.delta * best_f) & 0xFFu;
        const int p = 4 * t + v;
        const int b_col = p >> 5;
        const int a_row = (p >> 3) & 3;
        const int qq = (p >> 2) & 1;
        const int nn = (p >> 1) & 1;
        const int m = p & 1;
        const int row16 = (nn << 3) | (a_row << 1) | m;
        const int out_col = b * 16 + ((qq << 3) | b_col);
        const float val_q = __fmul_rn(__fsub_rn((float)qv, a.centre), a.unit);
        b_q_out[row16 * out_dim + out_col] = __fmul_rn(val_q, srow[out_col]);
      }
    }
    if (states_out != nullptr) {
      states_out[(size_t)b * (size_t)n + (size_t)t] =
          (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
    }
    if (words_out != nullptr) {
      if ((t & 3) == 3) x_smem[t >> 2] = x_t;
      f_smem[t] = (f_pack & 0xFu) | ((f_pack & 0xF0u) << 4) |
                  ((f_pack & 0xF00u) << 8) | ((f_pack & 0xF000u) << 12);
    }
  }
  if (words_out != nullptr) {
    __syncthreads();
    if (tid < 16) {
      const int j = tid;
      const uint32_t cj = x_smem[j];
      const uint32_t f0 = f_smem[4 * j + 0];
      const uint32_t f1 = f_smem[4 * j + 1];
      const uint32_t f2 = f_smem[4 * j + 2];
      const uint32_t f3 = f_smem[4 * j + 3];
      if (a.f_bits == 2) {
        const uint32_t fj = f0 | (f1 << 2) | (f2 << 4) | (f3 << 6);
        int64_t* const wp = words_out + (size_t)b * 32u + (size_t)(2 * j);
        wp[0] = (int64_t)(unsigned long long)cj;
        wp[1] = (int64_t)(unsigned long long)fj;
      } else {
        const uint32_t fj0 = f0 | (f1 << 4);
        const uint32_t fj1 = f2 | (f3 << 4);
        int64_t* const wp = words_out + (size_t)b * 48u + (size_t)(3 * j);
        wp[0] = (int64_t)(unsigned long long)cj;
        wp[1] = (int64_t)(unsigned long long)fj0;
        wp[2] = (int64_t)(unsigned long long)fj1;
      }
    }
  }
}

template <bool REF, bool IS_Q2, int KSC, int NT, bool BUF_SMEM, bool TWO_PASS, int MAX_K = 4096, int MAX_BUF = 4096>
__device__ __forceinline__ void pmsplit_fwd_impl(
    const float* __restrict__ X,
    const float* __restrict__ rows_in,
    const float* __restrict__ srow,
    int out_dim,
    const int* __restrict__ cstart,
    const int* __restrict__ cend,
    int B, int n, int K, int BUF, int par0, int use_l46_cfg,
    SplitArgs a,
    uint32_t* __restrict__ bt_tbl,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out,
    float* __restrict__ b_q_out,
    int64_t* __restrict__ words_out,
    int* __restrict__ status_out,
    bool status_is_acc) {
  constexpr int NW = NT / 32;
  constexpr int R = 1 << KSC;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  constexpr int cmax = IS_Q2 ? 30 : 45;
  using SbkT = typename std::conditional<KSC == 8, uint16_t, uint32_t>::type;
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const SplitLay L(K, BUF_SMEM ? BUF : 0, IS_Q2 ? 1 : 0, KSC);
  extern __shared__ __align__(16) unsigned char smem_raw[];

  FixedSmem* const F = reinterpret_cast<FixedSmem*>(smem_raw);
  const uint32_t smem_F = smem_ptr_u32(smem_raw);
  const uint32_t smem_buf = BUF_SMEM ? (smem_F + (uint32_t)L.buf) : 0u;
  float* const slotM = reinterpret_cast<float*>(smem_raw + L.slotM);
  SbkT* const sbk = reinterpret_cast<SbkT*>(smem_raw + L.sbk);
  uint16_t* const sst = reinterpret_cast<uint16_t*>(smem_raw + L.sst);
  int* const scratch = reinterpret_cast<int*>(smem_raw + L.sst);
  uint16_t* const mem = reinterpret_cast<uint16_t*>(smem_raw + L.mem);
  uint16_t* const slot_ord = reinterpret_cast<uint16_t*>(smem_raw + L.slot_ord);
  uint16_t* const slot_topK = (KSC == 8) ? reinterpret_cast<uint16_t*>(smem_raw + L.slot_topK) : nullptr;
  uint32_t* const slotA = (KSC == 8) ? nullptr : reinterpret_cast<uint32_t*>(smem_raw + L.slotA);
  uint32_t* const slotB = (KSC == 8 || IS_Q2) ? nullptr : reinterpret_cast<uint32_t*>(smem_raw + L.slotB);
  uint2* const ksc6_symK = (KSC == 8) ? nullptr : reinterpret_cast<uint2*>(smem_raw + L.ksc6_symK);
  float* const ksc6_e0lb = (KSC == 8) ? nullptr : reinterpret_cast<float*>(smem_raw + L.ksc6_e0lb);
  unsigned long long* const buf = BUF_SMEM
      ? reinterpret_cast<unsigned long long*>(smem_raw + L.buf)
      : (gbuf_all + (size_t)b * (size_t)BUF);
  uint32_t* const bG = reinterpret_cast<uint32_t*>(buf);

  const float* const Xb = (X != nullptr) ? (X + (size_t)b * (size_t)(n * 4)) : nullptr;

  // 0. Non-finite guard (-999999) — checked ONCE for both passes!
  int bad_x = 0;
  for (int i = tid; i < n * 4; i += NT) {
    if (!isfinite(load_x_val(Xb, rows_in, b, out_dim, i >> 2, i & 3))) bad_x = 1;
  }
  if (__syncthreads_or(bad_x)) {
    if (tid == 0) report_status(status_out, status_is_acc, b, -999999);
    return;
  }

  const bool have_spill = (!REF) && (a.spn > 0) && (a.spill != nullptr) && (BUF <= 4096);
  if (tid == 0) {
    if (have_spill) {
      int sp = b % a.nres;
      while (atomicCAS(&a.spf[sp], 0, 1) != 0) sp = (sp + 1 < a.nres) ? (sp + 1) : 0;
      F->sci[10] = sp;
    } else {
      F->sci[10] = 0;
    }
  }
  __syncthreads();

  const int spslot = have_spill ? F->sci[10] : 0;
  unsigned long long* const my_spill = have_spill ? (a.spill + (size_t)spslot * (size_t)a.spn) : nullptr;
  const int SPN = have_spill ? a.spn : 0;
  uint32_t* const bt_b = bt_tbl + (size_t)(have_spill ? spslot : b) * (size_t)n * (size_t)K;

#define RELEASE_SPILL                                      \
  do {                                                     \
    if (have_spill) {                                      \
      __threadfence();                                     \
      __syncthreads();                                     \
      if (tid == 0) atomicExch(&a.spf[spslot], 0);         \
    }                                                      \
  } while (0)

  const int nf = 1 << a.f_bits;
  const int J_close = (a.LG % KSC == 0) ? (a.LG / KSC) : 0;
  constexpr int N_PASSES = TWO_PASS ? 2 : 1;

  for (int pass = 0; pass < N_PASSES; pass++) {
    const int roll_shift = (TWO_PASS && pass == 0) ? (n >> 1) : 0;
    const int st = TWO_PASS ? ((pass == 0) ? 0 : F->sci[15]) : cstart[b];
    const int en = TWO_PASS ? ((pass == 0) ? -1 : F->sci[15]) : (cend ? cend[b] : -1);
    const bool fused_close = (en >= 0) && (J_close == 3) && (n >= 4);
    const int n_loop = fused_close ? (n - 4) : n;

    if (tid == 0) {
      bG[0] = (uint32_t)st & a.maskG;
      slotM[0] = 0.0f;
      F->sci[0] = 1;
      F->scf[6] = 1.0f;
    }
    __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = (t + par0) & 3;
    const uint32_t K0p = a.K0[ph], K1p = IS_Q2 ? 0u : a.K1[ph];
    const int Kcur = F->sci[0];
    const float Mmin = slotM[0];

    // 1. Precompute 4 x (cmax+1) optimal fine-bit error table + warp-parallel emin[0..3]
    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= cmax) {
        int t_phys = t - roll_shift;
        if (t_phys < 0) t_phys += n;
        const float xv = load_x_val(Xb, rows_in, b, out_dim, t_phys, v);
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      if (cv < TAB_STRIDE) F->tab_err[v * TAB_STRIDE + cv] = best_e;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        best_e = fminf(best_e, __shfl_xor_sync(0xFFFFFFFFu, best_e, off));
      }
      if (lane == 0) F->scf[8 + wid] = best_e;
    }
    if (tid < 64) F->hist[tid] = 0;

    // 2. Group current beam + build slots + permute bM->slotM + partition slot_ord into [singles | multis]!
    if (Kcur == 1) {
      __syncthreads();
      if (tid == 0) {
        const uint32_t g0_cur = bG[0];
        sbk[0] = (SbkT)(g0_cur & a.maskB);
        sst[0] = 0;
        sst[1] = 1;
        mem[0] = 0;
        slot_ord[0] = 0;
        if constexpr (KSC == 8) {
          const uint32_t top8 = g0_cur >> 16;
          const uint32_t a3 = (top8 * K0p) & 0xFFu;
          const uint32_t b3 = IS_Q2 ? 0u : ((top8 * K1p) & 0x0Fu);
          slot_topK[0] = (uint16_t)((b3 << 8) | a3);
        } else {
          const uint32_t hi = (g0_cur << KSC) & a.maskL;
          slotA[0] = hi * K0p;
          if constexpr (!IS_Q2) slotB[0] = hi * K1p;
        }
        F->sci[1] = 1;   // nslots
        F->sci[14] = 1;  // n_single
        const float em0 = fminf(F->scf[8], F->scf[9]);
        const float em1 = fminf(F->scf[10], F->scf[11]);
        const float em2 = fminf(F->scf[12], F->scf[13]);
        const float em3 = fminf(F->scf[14], F->scf[15]);
        F->scf[0] = em0; F->scf[1] = em1; F->scf[2] = em2; F->scf[3] = em3;
        float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
        F->scf[4] = e0123;
      }
    } else {
      uint32_t* const bkeys32 = bG + K;
      if (Kcur <= 64) {
        for (int j = tid; j < Kcur; j += NT) {
          bkeys32[j] = ((bG[j] & a.maskB) << 12) | (uint32_t)j;
        }
        __syncthreads();
        bitonic_fast<uint32_t, NT>(bkeys32, Kcur);
      } else {
        sort_bkeys32_radix_dev<NT>(F, scratch, bG, bkeys32, Kcur, a.maskB, a.LB);
      }
      for (int j = tid; j < Kcur; j += NT) slot_ord[j] = (uint16_t)0xFFFFu;
      if (tid == 0) {
        const float em0 = fminf(F->scf[8], F->scf[9]);
        const float em1 = fminf(F->scf[10], F->scf[11]);
        const float em2 = fminf(F->scf[12], F->scf[13]);
        const float em3 = fminf(F->scf[14], F->scf[15]);
        F->scf[0] = em0; F->scf[1] = em1; F->scf[2] = em2; F->scf[3] = em3;
        float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
        F->scf[4] = e0123;
        F->sci[1] = 0;
      }
      __syncthreads();

      int ns_base = 0;
      for (int base = 0; base < Kcur; base += NT) {
        const int i = base + tid;
        bool is_new = false;
        uint32_t bk = 0;
        uint16_t j_val = 0;
        if (i < Kcur) {
          const uint32_t kv = bkeys32[i];
          bk = kv >> 12;
          j_val = (uint16_t)(kv & 0xFFFu);
          mem[i] = j_val;
          const uint32_t g_val = bG[j_val];
          if constexpr (KSC == 8) {
            const uint32_t top8 = g_val >> 16;
            const uint32_t a3 = (top8 * K0p) & 0xFFu;
            const uint32_t b3 = IS_Q2 ? 0u : ((top8 * K1p) & 0x0Fu);
            slot_topK[i] = (uint16_t)((b3 << 8) | a3);
          } else {
            const uint32_t hi = (g_val << KSC) & a.maskL;
            slotA[i] = hi * K0p;
            if constexpr (!IS_Q2) slotB[i] = hi * K1p;
          }
          is_new = (i == 0) || (bk != (bkeys32[i - 1] >> 12));
        }
        const unsigned m = __ballot_sync(0xFFFFFFFFu, is_new);
        const int r_in_warp = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) F->sci[16 + wid] = __popc(m);
        __syncthreads();
        if (wid == 0) {
          int v = (lane < NW) ? F->sci[16 + lane] : 0;
          int incl = v;
          #pragma unroll
          for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += y;
          }
          if (lane < NW) F->sci[16 + lane] = ns_base + (incl - v);
          if (lane == NW - 1) F->sci[1] = ns_base + incl;
        }
        __syncthreads();
        if (is_new) {
          const int s = F->sci[16 + wid] + r_in_warp;
          sbk[s] = (SbkT)bk;
          sst[s] = (uint16_t)i;
          slot_ord[j_val] = (uint16_t)s;
        }
        ns_base = F->sci[1];
        if (base + NT < Kcur) __syncthreads();
      }
      if (tid == 0) sst[ns_base] = (uint16_t)Kcur;
      __syncthreads();

      // Permute bM -> slotM AND partition j_slot into ascending-m_min [singles | multis] in tmpOrd!
      // Pack (multi_cnt << 16) | single_cnt into a single 32-bit scan (zero extra barriers!).
      float* const tmpM = reinterpret_cast<float*>(buf);
      uint16_t* const tmpSingle = reinterpret_cast<uint16_t*>(bG + K);
      uint16_t* const tmpMulti = tmpSingle + K;
      for (int i = tid; i < Kcur; i += NT) tmpM[i] = slotM[mem[i]];
      uint32_t packed_base = 0u;
      for (int base = 0; base < Kcur; base += NT) {
        const int j = base + tid;
        const uint16_t sv = (j < Kcur) ? slot_ord[j] : (uint16_t)0xFFFFu;
        const bool has = (sv != (uint16_t)0xFFFFu);
        const bool is_s = has && (sst[sv + 1] == sst[sv] + 1);
        const bool is_m = has && !is_s;
        const unsigned ms = __ballot_sync(0xFFFFFFFFu, is_s);
        const unsigned mm = __ballot_sync(0xFFFFFFFFu, is_m);
        const int rs = __popc(ms & ((1u << lane) - 1u));
        const int rm = __popc(mm & ((1u << lane) - 1u));
        if (lane == 0) F->sci[16 + wid] = (int)((((uint32_t)__popc(mm)) << 16) | (uint32_t)__popc(ms));
        __syncthreads();
        if (wid == 0) {
          uint32_t v = (lane < NW) ? (uint32_t)F->sci[16 + lane] : 0u;
          uint32_t incl = v;
          #pragma unroll
          for (int off = 1; off < 32; off <<= 1) {
            const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += y;
          }
          if (lane < NW) F->sci[16 + lane] = (int)(packed_base + (incl - v));
          if (lane == NW - 1) F->sci[15] = (int)(packed_base + incl);
        }
        __syncthreads();
        const uint32_t wbase = (uint32_t)F->sci[16 + wid];
        if (is_s) tmpSingle[(wbase & 0xFFFFu) + rs] = sv;
        if (is_m) tmpMulti[(wbase >> 16) + rm] = sv;
        packed_base = (uint32_t)F->sci[15];
        if (base + NT < Kcur) __syncthreads();
      }
      __syncthreads();
      const int n_single = (int)(packed_base & 0xFFFFu);
      const int n_multi = (int)(packed_base >> 16);
      if (tid == 0) F->sci[14] = n_single;
      for (int i = tid; i < Kcur; i += NT) slotM[i] = tmpM[i];
      for (int i = tid; i < n_single; i += NT) slot_ord[i] = tmpSingle[i];
      for (int i = tid; i < n_multi; i += NT) slot_ord[n_single + i] = tmpMulti[i];
    }
    __syncthreads();

    // 2b. Precompute symbol ordering into FixedSmem (F->ro[256] + F->e0s[256])!
    if constexpr (!REF && KSC == 8) {
      uint8_t* const sym_c0_tmp = reinterpret_cast<uint8_t*>(F->hist + 128);
      if (tid < 256) {
        const uint32_t A0 = (uint32_t)tid * K0p;
        const uint32_t B0 = IS_Q2 ? 0u : ((uint32_t)tid * K1p);
        const uint32_t c0 = (A0 & 0x0Fu) + ((A0 >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (B0 & 0x0Fu));
        sym_c0_tmp[tid] = (uint8_t)c0;
        red_add_smem(&F->hist[c0], 1);
      }
      __syncthreads();
      if (wid == 0) {
        const float ea = (lane <= cmax) ? F->tab_err[lane] : QINF;
        const float eb = (lane + 32 <= cmax) ? F->tab_err[lane + 32] : QINF;
        unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
        unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int c0_a = (int)(ka & 63ull);
        const int c0_b = (int)(kb & 63ull);
        const int cnt_a = (lane <= cmax) ? F->hist[c0_a] : 0;
        const int cnt_b = (lane + 32 <= cmax) ? F->hist[c0_b] : 0;
        int inc_a = cnt_a;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
          if (lane >= off) inc_a += y;
        }
        const int off_a = inc_a - cnt_a;
        const int tot_a = __shfl_sync(0xFFFFFFFFu, inc_a, 31);
        int inc_b = cnt_b;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(0xFFFFFFFFu, inc_b, off);
          if (lane >= off) inc_b += y;
        }
        const int off_b = tot_a + (inc_b - cnt_b);
        if (lane <= cmax) F->hist[64 + c0_a] = off_a;
        if (lane + 32 <= cmax) F->hist[64 + c0_b] = off_b;
      }
      __syncthreads();
      if (tid < 256) {
        const int c0 = (int)sym_c0_tmp[tid];
        const int pos = atom_add_smem(&F->hist[64 + c0], 1);
        F->ro[pos] = (uint8_t)tid;
        F->e0s[pos] = F->tab_err[c0];
      }
      __syncthreads();
    } else if constexpr (!REF && KSC == 6) {
      if (wid < 4) {
        const uint32_t q = (uint32_t)wid;
        const uint32_t sym_a = (uint32_t)lane;
        const uint32_t sym_b = (uint32_t)(lane + 32);
        const uint32_t x_a = (q << 6) | sym_a;
        const uint32_t x_b = (q << 6) | sym_b;
        const uint32_t Aa = x_a * K0p, Ba = IS_Q2 ? 0u : (x_a * K1p);
        const uint32_t Ab = x_b * K0p, Bb = IS_Q2 ? 0u : (x_b * K1p);
        const uint32_t c0_a = (Aa & 0x0Fu) + ((Aa >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Ba & 0x0Fu));
        const uint32_t c0_b = (Ab & 0x0Fu) + ((Ab >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Bb & 0x0Fu));
        unsigned long long ka = ((unsigned long long)__float_as_uint(F->tab_err[c0_a]) << 8) | (unsigned long long)sym_a;
        unsigned long long kb = ((unsigned long long)__float_as_uint(F->tab_err[c0_b]) << 8) | (unsigned long long)sym_b;
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int base_q = (int)(q << 6);
        const uint32_t sa = (uint32_t)(ka & 63ull);
        const uint32_t sb = (uint32_t)(kb & 63ull);
        const float e0a = __uint_as_float((uint32_t)(ka >> 8));
        const float e0b = __uint_as_float((uint32_t)(kb >> 8));
        const float em1 = F->scf[1], em2 = F->scf[2], em3 = F->scf[3];
        float lba = e0a + em1; lba += em2; lba += em3;
        float lbb = e0b + em1; lbb += em2; lbb += em3;
        F->ro[base_q + lane] = (uint8_t)sa;
        F->ro[base_q + lane + 32] = (uint8_t)sb;
        ksc6_symK[base_q + lane] = make_uint2(sa * K0p, IS_Q2 ? 0u : (sa * K1p));
        ksc6_symK[base_q + lane + 32] = make_uint2(sb * K0p, IS_Q2 ? 0u : (sb * K1p));
        F->e0s[base_q + lane] = e0a;
        F->e0s[base_q + lane + 32] = e0b;
        ksc6_e0lb[base_q + lane] = lba;
        ksc6_e0lb[base_q + lane + 32] = lbb;
      }
      __syncthreads();
    }

    const int nslots = F->sci[1];
    const int n_single = F->sci[14];
    const int n_multi = nslots - n_single;
    const float em1 = F->scf[1], em2 = F->scf[2], em3 = F->scf[3];
    const float em123_lo = __fadd_rd(__fadd_rd(em1, em2), em3);
    const float emin0123 = F->scf[4];

    const int cdd = n - 1 - t;
    const bool end_exact = (en >= 0) && (t == n - 1);
    const uint32_t end_u = (uint32_t)en & a.maskG;
    const int cbits = (en >= 0 && cdd >= 1 && a.LG - cdd * KSC > 0) ? (a.LG - cdd * KSC) : 0;
    const uint32_t cmask = cbits > 0 ? ((1u << cbits) - 1u) : 0u;
    const uint32_t cval = cbits > 0 ? (((uint32_t)en >> (cdd * KSC)) & cmask) : 0u;
    const bool no_end_filter = (!end_exact) && (cbits == 0);

    auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
      if (end_exact) return u == end_u;
      if (cbits > 0) return (u & cmask) == cval;
      return true;
    };

    // 3. Ascending-M candidate collection
    const float base_f = Mmin + emin0123;
    const uint32_t u_base_step = __float_as_uint(fmaxf(base_f, 0.0f));
    if (tid == 0) {
      const bool small_step = (nslots * R <= BUF) || end_exact;
      if (REF || small_step) {
        F->scf[7] = QINF;
      } else {
        const float sp = fmaxf(F->scf[6] * a.tmul, fmaxf(1e-4f, base_f * 1e-6f));
        float T0 = base_f + sp;
        if (!(T0 > base_f)) T0 = __uint_as_float(min(u_base_step + 1u, 0x7F800000u));
        F->scf[7] = T0;
      }
      F->sci[5] = (int)u_base_step;
      F->sci[6] = 0x7F800000;
    }
    __syncthreads();

    int n_collected = 0;
    bool used_tie_fill = false;

    for (int iter = 0; iter < 32; iter++) {
      const float T = F->scf[7];
      const uint32_t u_T0 = __float_as_uint(T);
      const bool use_l46 = (!REF) && use_l46_cfg && have_spill && (T < QINF) && (u_T0 > u_base_step);
      const int sh_l46 = use_l46 ? hist_shift(u_T0 - u_base_step) : 0;

      if (tid == 0) {
        F->sci[2] = 0;
        F->sci[3] = 0;  // single_slots work counter
        F->sci[4] = 0;  // multi_slots work counter
        F->sci[11] = (int)u_T0;
        F->sci[12] = K;
        F->sci[13] = 0;
      }
      if (use_l46 && tid < NBIN) F->hist[tid] = 0;
      __syncthreads();

      auto store_buf_key = [&](int idx, unsigned long long key) __attribute__((always_inline)) {
        if (idx < BUF) {
          if constexpr (BUF_SMEM) {
            st_smem_u64(smem_buf + (uint32_t)idx * 8u, key);
          } else {
            buf[idx] = key;
          }
        } else if (have_spill && idx < BUF + SPN) {
          my_spill[idx - BUF] = key;
        }
      };

      // Ultra-lean direct warp-ballot hit commit with direct 32-bit SMEM offsets + STS.64 + out-of-line L46!
      auto commit_pair = [&](bool ha, float csta, uint32_t lo_a,
                             bool hb, float cstb, uint32_t lo_b,
                             float& T_work_ref) __attribute__((always_inline)) {
        const unsigned ma = __ballot_sync(0xFFFFFFFFu, ha);
        const unsigned mb = __ballot_sync(0xFFFFFFFFu, hb);
        const int pa = __popc(ma);
        const int ptot = pa + __popc(mb);
        int bw = 0;
        if (lane == 0) bw = atom_add_smem_u32(smem_F + OFF_SCI + 8u, ptot);
        bw = __shfl_sync(0xFFFFFFFFu, bw, 0);
        if (ha) {
          const int idx = bw + __popc(ma & ((1u << lane) - 1u));
          const uint32_t uc = __float_as_uint(csta);
          const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)lo_a;
          store_buf_key(idx, key);
          if (use_l46) {
            const uint32_t d = (uc > u_base_step) ? (uc - u_base_step) : 0u;
            red_add_smem_u32(smem_F + OFF_HIST + (uint32_t)min(NBIN - 1, (int)(d >> sh_l46)) * 4u, 1);
          }
        }
        if (hb) {
          const int idx = bw + pa + __popc(mb & ((1u << lane) - 1u));
          const uint32_t uc = __float_as_uint(cstb);
          const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)lo_b;
          store_buf_key(idx, key);
          if (use_l46) {
            const uint32_t d = (uc > u_base_step) ? (uc - u_base_step) : 0u;
            red_add_smem_u32(smem_F + OFF_HIST + (uint32_t)min(NBIN - 1, (int)(d >> sh_l46)) * 4u, 1);
          }
        }
        if (use_l46) {
          int do_ret = 0;
          if (lane == 0) {
            const int trig = (int)ld_smem_vol_u32(smem_F + OFF_SCI + 48u);
            if (bw + ptot >= trig && atom_cas_smem_u32(smem_F + OFF_SCI + 52u, 0u, 1u) == 0u) do_ret = 1;
          }
          if (__shfl_sync(0xFFFFFFFFu, do_ret, 0)) {
            T_work_ref = l46_scan_hist_dev(F, K, u_base_step, u_T0, sh_l46);
          }
        }
      };

      auto commit_one = [&](bool h, float cst, uint32_t lo_v, float& T_work_ref) __attribute__((always_inline)) {
        const unsigned mh = __ballot_sync(0xFFFFFFFFu, h);
        const int ptot = __popc(mh);
        int bw = 0;
        if (lane == 0) bw = atom_add_smem_u32(smem_F + OFF_SCI + 8u, ptot);
        bw = __shfl_sync(0xFFFFFFFFu, bw, 0);
        if (h) {
          const int idx = bw + __popc(mh & ((1u << lane) - 1u));
          const uint32_t uc = __float_as_uint(cst);
          const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)lo_v;
          store_buf_key(idx, key);
          if (use_l46) {
            const uint32_t d = (uc > u_base_step) ? (uc - u_base_step) : 0u;
            red_add_smem_u32(smem_F + OFF_HIST + (uint32_t)min(NBIN - 1, (int)(d >> sh_l46)) * 4u, 1);
          }
        }
        if (use_l46) {
          int do_ret = 0;
          if (lane == 0) {
            const int trig = (int)ld_smem_vol_u32(smem_F + OFF_SCI + 48u);
            if (bw + ptot >= trig && atom_cas_smem_u32(smem_F + OFF_SCI + 52u, 0u, 1u) == 0u) do_ret = 1;
          }
          if (__shfl_sync(0xFFFFFFFFu, do_ret, 0)) {
            T_work_ref = l46_scan_hist_dev(F, K, u_base_step, u_T0, sh_l46);
          }
        }
      };

      auto find_e0_limit = [&](float rem0_val) __attribute__((always_inline)) -> int {
        if (!(rem0_val < QINF)) return 256;
        int lim = 256;
        #pragma unroll
        for (int c0 = 0; c0 < 256; c0 += 32) {
          const float ev = ld_smem_f32(smem_F + OFF_E0S + (uint32_t)(c0 + lane) * 4u);
          const unsigned m_ge = __ballot_sync(0xFFFFFFFFu, ev >= rem0_val);
          if (m_ge) {
            lim = c0 + __ffs(m_ge) - 1;
            break;
          }
        }
        return lim;
      };

      float T_work = T;
      if constexpr (!REF && KSC == 8) {
        if (no_end_filter) {
          // ------------------------------------------------------------------------------------
          // PHASE 3A: TRANSPOSED 32-SLOTS-PER-WARP 2x-ILP + 1-SLOT HIT BUFFER (compact 1-copy loop)
          // ------------------------------------------------------------------------------------
          while (true) {
            int s_base = 0;
            if (lane == 0) s_base = atom_add_smem_u32(smem_F + OFF_SCI + 12u, 32);
            s_base = __shfl_sync(0xFFFFFFFFu, s_base, 0);
            if (s_base >= n_single) break;
            if (use_l46) {
              uint32_t uw = 0;
              if (lane == 0) uw = ld_smem_vol_u32(smem_F + OFF_SCI + 44u);
              T_work = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
            }
            const int s_pos = s_base + lane;
            const bool v_lane = (s_pos < n_single);
            const int s = v_lane ? (int)slot_ord[s_pos] : 0;
            const int m0 = v_lane ? (int)sst[s] : 0;
            const float m_min = v_lane ? slotM[m0] : QINF;
            const float m_min_0 = __shfl_sync(0xFFFFFFFFu, m_min, 0);
            if (m_min_0 + emin0123 >= T_work) break;

            const uint32_t bk = v_lane ? (uint32_t)sbk[s] : 0u;
            const uint32_t tk0 = v_lane ? (uint32_t)slot_topK[m0] : 0u;
            const uint32_t sA = (bk << 8) * K0p + ((tk0 & 0xFFu) << 24);
            const uint32_t sB = IS_Q2 ? 0u : ((bk << 8) * K1p + ((tk0 >> 8) << 24));
            const uint32_t s_bj_base = ((uint32_t)s << 20) | (v_lane ? (uint32_t)mem[m0] : 0u);
            float rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
            int i_limit = find_e0_limit(rem0_w);

            bool q_has = false;
            float q_cst = QINF;
            uint32_t q_sym = 0u;

            int i = 0;
            while (i < i_limit) {
              if (use_l46 && i > 0) {
                uint32_t uw = 0;
                if (lane == 0) uw = ld_smem_vol_u32(smem_F + OFF_SCI + 44u);
                const float T_new = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
                if (T_new < T_work) {
                  T_work = T_new;
                  rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
                  i_limit = find_e0_limit(rem0_w);
                  if (i >= i_limit) break;
                }
              }
              int chunk_end = min(i + 16, i_limit);
              int pair_end = chunk_end & ~1;
              for (; i < pair_end; i += 2) {
                const float2 e0p = ld_smem_f32x2(smem_F + OFF_E0S + (uint32_t)i * 4u);
                const uint32_t rop = (uint32_t)ld_smem_u16(smem_F + OFF_RO + (uint32_t)i);
                const uint32_t syma = rop & 0xFFu;
                const uint32_t symb = rop >> 8;
                const uint32_t c4a = coarse_word_t<IS_Q2>(sA + syma * K0p, IS_Q2 ? 0u : (sB + syma * K1p)) << 2;
                const uint32_t c4b = coarse_word_t<IS_Q2>(sA + symb * K0p, IS_Q2 ? 0u : (sB + symb * K1p)) << 2;
                const float e1a = ld_smem_f32(smem_F + OFF_TAB1 + __byte_perm(c4a, 0u, 0x4441u));
                const float e1b = ld_smem_f32(smem_F + OFF_TAB1 + __byte_perm(c4b, 0u, 0x4441u));
                const float e2a = ld_smem_f32(smem_F + OFF_TAB2 + __byte_perm(c4a, 0u, 0x4442u));
                const float e2b = ld_smem_f32(smem_F + OFF_TAB2 + __byte_perm(c4b, 0u, 0x4442u));
                const float e3a = ld_smem_f32(smem_F + OFF_TAB3 + __byte_perm(c4a, 0u, 0x4443u));
                const float e3b = ld_smem_f32(smem_F + OFF_TAB3 + __byte_perm(c4b, 0u, 0x4443u));
                const float csta = m_min + (((e0p.x + e1a) + e2a) + e3a);
                const float cstb = m_min + (((e0p.y + e1b) + e2b) + e3b);
                const bool ha = v_lane && (csta < T_work);
                const bool hb = v_lane && (cstb < T_work);
                const bool ovf = (q_has && (ha || hb)) || (ha && hb);
                if (__any_sync(0xFFFFFFFFu, ovf)) {
                  const float T_before = T_work;
                  const bool q_live = q_has && (q_cst < T_work);
                  commit_pair(q_live, q_cst, s_bj_base | (q_sym << 12),
                              ha,     csta,  s_bj_base | (syma << 12), T_work);
                  q_has = hb;
                  if (hb) { q_cst = cstb; q_sym = symb; }
                  if (T_work < T_before) {
                    rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
                    i_limit = find_e0_limit(rem0_w);
                    chunk_end = min(chunk_end, i_limit);
                    pair_end = chunk_end & ~1;
                  }
                } else {
                  if (ha) { q_cst = csta; q_sym = syma; q_has = true; }
                  if (hb) { q_cst = cstb; q_sym = symb; q_has = true; }
                }
              }
              if (i < chunk_end) {
                const float e0a = ld_smem_f32(smem_F + OFF_E0S + (uint32_t)i * 4u);
                const uint32_t syma = (uint32_t)ld_smem_u8(smem_F + OFF_RO + (uint32_t)i);
                const uint32_t c4a = coarse_word_t<IS_Q2>(sA + syma * K0p, IS_Q2 ? 0u : (sB + syma * K1p)) << 2;
                const float e1a = ld_smem_f32(smem_F + OFF_TAB1 + __byte_perm(c4a, 0u, 0x4441u));
                const float e2a = ld_smem_f32(smem_F + OFF_TAB2 + __byte_perm(c4a, 0u, 0x4442u));
                const float e3a = ld_smem_f32(smem_F + OFF_TAB3 + __byte_perm(c4a, 0u, 0x4443u));
                const float csta = m_min + (((e0a + e1a) + e2a) + e3a);
                const bool ha = v_lane && (csta < T_work);
                const bool ovf = q_has && ha;
                if (__any_sync(0xFFFFFFFFu, ovf)) {
                  const bool q_live = q_has && (q_cst < T_work);
                  commit_pair(q_live, q_cst, s_bj_base | (q_sym << 12),
                              ha,     csta,  s_bj_base | (syma << 12), T_work);
                  q_has = false;
                } else if (ha) {
                  q_cst = csta; q_sym = syma; q_has = true;
                }
                i++;
              }
            }
            const bool q_live = q_has && (q_cst < T_work);
            if (__any_sync(0xFFFFFFFFu, q_live)) {
              commit_one(q_live, q_cst, s_bj_base | (q_sym << 12), T_work);
            }
          }

          // ------------------------------------------------------------------------------------
          // PHASE 3B: TRANSPOSED 8-SLOTS x 4-SYMBOLS PER WARP + BYTE-3 DECOMP + REG m0/m1!
          // slot_lane = lane & 7 (8 consecutive multi-slots -> 4x more batches & 4x tighter m_min)
          // sym_lane  = lane >> 3 (4 symbols in parallel per iteration -> zero tail code!)
          // ------------------------------------------------------------------------------------
          while (true) {
            int m_base = 0;
            if (lane == 0) m_base = atom_add_smem_u32(smem_F + OFF_SCI + 16u, 8);
            m_base = __shfl_sync(0xFFFFFFFFu, m_base, 0);
            if (m_base >= n_multi) break;
            if (use_l46) {
              uint32_t uw = 0;
              if (lane == 0) uw = ld_smem_vol_u32(smem_F + OFF_SCI + 44u);
              T_work = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
            }
            const int m_pos = m_base + (lane & 7);
            const bool v_lane = (m_pos < n_multi);
            const int s = v_lane ? (int)slot_ord[n_single + m_pos] : 0;
            const int m0 = v_lane ? (int)sst[s] : 0;
            const int m1 = v_lane ? (int)sst[s + 1] : 0;
            const uint32_t m01 = (uint32_t)m0 | ((uint32_t)m1 << 16);
            const float m_min = v_lane ? slotM[m0] : QINF;
            const float m_min_0 = __shfl_sync(0xFFFFFFFFu, m_min, 0);
            if (m_min_0 + emin0123 >= T_work) break;

            const uint32_t bk = v_lane ? (uint32_t)sbk[s] : 0u;
            const uint32_t sA_bk = (bk << 8) * K0p;
            const uint32_t sB_bk = IS_Q2 ? 0u : ((bk << 8) * K1p);
            const uint32_t tk0 = v_lane ? (uint32_t)slot_topK[m0] : 0u;
            const float m_1 = v_lane ? slotM[m0 + 1] : QINF;
            const uint32_t tk1 = v_lane ? (uint32_t)slot_topK[m0 + 1] : 0u;
            const uint32_t tk01 = tk0 | (tk1 << 16);
            const uint32_t s_shift20 = (uint32_t)s << 20;
            const int sym_lane = lane >> 3;

            float rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
            float rem2_lane = compute_rem2_fast(T_work, m_min, em3);
            int i_limit = find_e0_limit(rem0_w);

            bool q_has = false;
            float q_cst = QINF;
            uint32_t q_lo = 0u;

            int i = 0;
            while (i < i_limit) {
              if (use_l46 && i > 0) {
                uint32_t uw = 0;
                if (lane == 0) uw = ld_smem_vol_u32(smem_F + OFF_SCI + 44u);
                const float T_new = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
                if (T_new < T_work) {
                  T_work = T_new;
                  rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
                  rem2_lane = compute_rem2_fast(T_work, m_min, em3);
                  i_limit = find_e0_limit(rem0_w);
                  if (i >= i_limit) break;
                }
              }
              int chunk_end = min(i + 16, i_limit);
              for (; i < chunk_end; i += 4) {
                const int ii = i + sym_lane;
                const bool v_sym = v_lane && (ii < chunk_end);
                const float e0v = v_sym ? ld_smem_f32(smem_F + OFF_E0S + (uint32_t)ii * 4u) : QINF;
                const uint32_t sym = v_sym ? (uint32_t)ld_smem_u8(smem_F + OFF_RO + (uint32_t)ii) : 0u;
                const uint32_t A_base = sA_bk + sym * K0p;
                const uint32_t B_base = IS_Q2 ? 0u : (sB_bk + sym * K1p);
                const uint32_t c4 = coarse_word_t<IS_Q2>(A_base, B_base) << 2;
                const float e1v = ld_smem_f32(smem_F + OFF_TAB1 + __byte_perm(c4, 0u, 0x4441u));
                const float e2v = ld_smem_f32(smem_F + OFF_TAB2 + __byte_perm(c4, 0u, 0x4442u));
                const float e012v = (e0v + e1v) + e2v;
                const bool ok2 = v_sym && (e012v < rem2_lane);
                if (__any_sync(0xFFFFFFFFu, ok2)) {
                  float best = T_work;
                  const int lm0 = (int)(m01 & 0xFFFFu);
                  int best_m = lm0;
                  const float lb3 = e012v + em3;
                  const uint32_t a3_base = A_base >> 24;
                  const uint32_t b3_base = IS_Q2 ? 0u : (B_base >> 24);
                  if (ok2) {
                    const uint32_t ltk0 = tk01 & 0xFFFFu;
                    const uint32_t a3_0 = (a3_base + (ltk0 & 0xFFu)) & 0xFFu;
                    const uint32_t c3_0 = (a3_0 & 0xFu) + (a3_0 >> 4) + (IS_Q2 ? 0u : ((b3_base + (ltk0 >> 8)) & 0xFu));
                    const float cst0 = m_min + (e012v + ld_smem_f32(smem_F + OFF_TAB3 + (c3_0 << 2)));
                    if (cst0 < best) { best = cst0; best_m = lm0; }
                    if (m_1 + lb3 < best) {
                      const uint32_t ltk1 = tk01 >> 16;
                      const uint32_t a3_1 = (a3_base + (ltk1 & 0xFFu)) & 0xFFu;
                      const uint32_t c3_1 = (a3_1 & 0xFu) + (a3_1 >> 4) + (IS_Q2 ? 0u : ((b3_base + (ltk1 >> 8)) & 0xFu));
                      const float cst1 = m_1 + (e012v + ld_smem_f32(smem_F + OFF_TAB3 + (c3_1 << 2)));
                      if (cst1 < best) { best = cst1; best_m = lm0 + 1; }
                    }
                  }
                  const int lm1 = (int)(m01 >> 16);
                  int m = lm0 + 2;
                  while (true) {
                    const bool in_m = ok2 && (m < lm1);
                    const float M = in_m ? slotM[m] : QINF;
                    const bool act_m = in_m && (M + lb3 < best);
                    if (!__any_sync(0xFFFFFFFFu, act_m)) break;
                    if (act_m) {
                      const uint32_t tk = (uint32_t)slot_topK[m];
                      const uint32_t a3 = (a3_base + (tk & 0xFFu)) & 0xFFu;
                      const uint32_t c3 = (a3 & 0xFu) + (a3 >> 4) + (IS_Q2 ? 0u : ((b3_base + (tk >> 8)) & 0xFu));
                      const float cst = M + (e012v + ld_smem_f32(smem_F + OFF_TAB3 + (c3 << 2)));
                      if (cst < best) { best = cst; best_m = m; }
                    }
                    m++;
                  }
                  const bool hit = ok2 && (best < T_work);
                  const bool ovf = q_has && hit;
                  if (__any_sync(0xFFFFFFFFu, ovf)) {
                    const float T_before = T_work;
                    const bool q_live = q_has && (q_cst < T_work);
                    commit_one(q_live, q_cst, q_lo, T_work);
                    q_has = hit;
                    if (hit) { q_cst = best; q_lo = s_shift20 | (sym << 12) | (uint32_t)mem[best_m]; }
                    if (T_work < T_before) {
                      rem0_w = compute_rem0_fast(T_work, m_min_0, em123_lo);
                      rem2_lane = compute_rem2_fast(T_work, m_min, em3);
                      i_limit = find_e0_limit(rem0_w);
                      chunk_end = min(chunk_end, i_limit);
                    }
                  } else if (hit) {
                    q_cst = best; q_lo = s_shift20 | (sym << 12) | (uint32_t)mem[best_m]; q_has = true;
                  }
                }
              }
            }
            const bool q_live = q_has && (q_cst < T_work);
            if (__any_sync(0xFFFFFFFFu, q_live)) {
              commit_one(q_live, q_cst, q_lo, T_work);
            }
          }
        } else {
          // Rare end-filtered step (never entered when fused_close == true or free-end pass 1)
          while (true) {
            int s_idx = 0;
            if (lane == 0) s_idx = atom_add_smem(&F->sci[3], 1);
            s_idx = __shfl_sync(0xFFFFFFFFu, s_idx, 0);
            if (s_idx >= nslots) break;
            if (use_l46) {
              uint32_t uw = 0;
              if (lane == 0) uw = *(volatile uint32_t*)&F->sci[11];
              T_work = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
            }
            const int s = (int)slot_ord[s_idx];
            const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
            const float m_min = slotM[m0];
            if (m_min + emin0123 >= T_work) continue;
            const uint32_t bk = (uint32_t)sbk[s];
            const uint32_t sA_bk = (bk << 8) * K0p;
            const uint32_t sB_bk = IS_Q2 ? 0u : ((bk << 8) * K1p);
            float rem0, rem2;
            compute_rems_fast(T_work, m_min, em123_lo, em3, rem0, rem2);
            for (int i0 = 0; i0 < 256; i0 += 32) {
              if (F->e0s[i0] >= rem0) break;
              const int i = i0 + lane;
              const float e0v = F->e0s[i];
              const uint32_t sym = (uint32_t)F->ro[i];
              const bool act = (e0v < rem0) && valid_u((bk << 8) | sym);
              if (!__any_sync(0xFFFFFFFFu, act)) continue;
              const uint32_t A_base = sA_bk + sym * K0p;
              const uint32_t B_base = IS_Q2 ? 0u : (sB_bk + sym * K1p);
              const uint32_t c4 = coarse_word_t<IS_Q2>(A_base, B_base) << 2;
              const float e1v = act ? tab_at_off(F->tab_err + TAB_STRIDE, __byte_perm(c4, 0u, 0x4441u)) : QINF;
              const float e2v = act ? tab_at_off(F->tab_err + 2 * TAB_STRIDE, __byte_perm(c4, 0u, 0x4442u)) : QINF;
              const float e012v = (e0v + e1v) + e2v;
              const bool ok2 = act && (e012v < rem2);
              if (!__any_sync(0xFFFFFFFFu, ok2)) continue;
              const float lb3 = e012v + em3;
              const uint32_t a3_base = A_base >> 24;
              const uint32_t b3_base = IS_Q2 ? 0u : (B_base >> 24);
              float best = T_work;
              int best_m = m0;
              for (int m = m0; m < m1; m++) {
                const float M = slotM[m];
                const bool active_m = ok2 && (M + lb3 < best);
                if (!__any_sync(0xFFFFFFFFu, active_m)) break;
                const uint32_t tk = (uint32_t)slot_topK[m];
                if (active_m) {
                  const uint32_t a3 = (a3_base + (tk & 0xFFu)) & 0xFFu;
                  const uint32_t c3 = (a3 & 0xFu) + (a3 >> 4) + (IS_Q2 ? 0u : ((b3_base + (tk >> 8)) & 0xFu));
                  const float cst = M + (e012v + F->tab_err[3 * TAB_STRIDE + c3]);
                  if (cst < best) { best = cst; best_m = m; }
                }
              }
              const bool hit = ok2 && (best < T_work);
              if (__any_sync(0xFFFFFFFFu, hit)) {
                const uint32_t bj = hit ? (uint32_t)mem[best_m] : 0u;
                const float T_before = T_work;
                commit_one(hit, best, pack_cand_lo((uint32_t)s, sym, bj), T_work);
                if (T_work < T_before) compute_rems_fast(T_work, m_min, em123_lo, em3, rem0, rem2);
              }
            }
          }
        }
      } else if constexpr (!REF && KSC == 6) {
        while (true) {
          int s_idx = 0;
          if (lane == 0) s_idx = atom_add_smem(&F->sci[3], 1);
          s_idx = __shfl_sync(0xFFFFFFFFu, s_idx, 0);
          if (s_idx >= nslots) break;
          if (use_l46) {
            uint32_t uw = 0;
            if (lane == 0) uw = *(volatile uint32_t*)&F->sci[11];
            T_work = __uint_as_float(__shfl_sync(0xFFFFFFFFu, uw, 0));
          }
          const int s = (int)slot_ord[s_idx];
          const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
          const float m_min = slotM[m0];
          if (m_min + emin0123 >= T_work) continue;
          const uint32_t bk = (uint32_t)sbk[s];
          const int qoff = (int)(bk & 3u) << 6;
          if (m_min + ksc6_e0lb[qoff] >= T_work) continue;
          for (int i0 = 0; i0 < 64; i0 += 32) {
            if (m_min + ksc6_e0lb[qoff + i0] >= T_work) break;
            const int i = qoff + i0 + lane;
            const uint32_t sym = (uint32_t)F->ro[i];
            const uint32_t u = (bk << 6) | sym;
            bool ok = no_end_filter ? true : valid_u(u);
            float best = T_work;
            int best_m = m0;
            if (ok) {
              const float lbv = ksc6_e0lb[i];
              if (m_min + lbv < T_work) {
                const uint2 sk = ksc6_symK[i];
                const float e0v = F->e0s[i];
                for (int m = m0; m < m1; m++) {
                  const float M = slotM[m];
                  if (M + lbv >= best) break;
                  const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + sk.x, IS_Q2 ? 0u : (slotB[m] + sk.y));
                  const float cst = M + step_err_tail3(c, e0v, F->tab_err);
                  if (cst < best) { best = cst; best_m = m; }
                }
              }
            }
            const bool hit = ok && (best < T_work);
            if (__any_sync(0xFFFFFFFFu, hit)) {
              const uint32_t bj = hit ? (uint32_t)mem[best_m] : 0u;
              commit_one(hit, best, pack_cand_lo((uint32_t)s, sym, bj), T_work);
            }
          }
        }
      } else {
        // REF unpruned exact path
        while (true) {
          int s_idx = 0;
          if (lane == 0) s_idx = atom_add_smem(&F->sci[3], 1);
          s_idx = __shfl_sync(0xFFFFFFFFu, s_idx, 0);
          if (s_idx >= nslots) break;
          const int s = (int)slot_ord[s_idx];
          const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
          const uint32_t bk = (uint32_t)sbk[s];
          const uint32_t sA_bk = (KSC == 8) ? ((bk << 8) * K0p) : 0u;
          const uint32_t sB_bk = (KSC == 8 && !IS_Q2) ? ((bk << 8) * K1p) : 0u;
          for (int i0 = 0; i0 < R; i0 += 32) {
            const int sym = i0 + lane;
            bool ok = (sym < R);
            float best = T;
            int best_m = m0;
            if (ok) {
              const uint32_t u = (bk << KSC) | (uint32_t)sym;
              ok = valid_u(u);
              if (ok) {
                const uint32_t sK0 = (uint32_t)sym * K0p;
                const uint32_t sK1 = IS_Q2 ? 0u : ((uint32_t)sym * K1p);
                if constexpr (KSC == 8) {
                  const uint32_t A_base = sA_bk + sK0;
                  const uint32_t B_base = IS_Q2 ? 0u : (sB_bk + sK1);
                  for (int m = m0; m < m1; m++) {
                    const uint32_t tk = (uint32_t)slot_topK[m];
                    const uint32_t A = A_base + ((tk & 0xFFu) << 24);
                    const uint32_t B = IS_Q2 ? 0u : (B_base + ((tk >> 8) << 24));
                    const float cst = slotM[m] + step_err_exact(coarse_word_t<IS_Q2>(A, B), F->tab_err);
                    if (cst < best) { best = cst; best_m = m; }
                  }
                } else {
                  for (int m = m0; m < m1; m++) {
                    const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + sK0, IS_Q2 ? 0u : (slotB[m] + sK1));
                    const float cst = slotM[m] + step_err_exact(c, F->tab_err);
                    if (cst < best) { best = cst; best_m = m; }
                  }
                }
              }
            }
            const bool hit = ok && (best < T);
            if (__any_sync(0xFFFFFFFFu, hit)) {
              const uint32_t bj = hit ? (uint32_t)mem[best_m] : 0u;
              commit_one(hit, best, pack_cand_lo((uint32_t)s, (uint32_t)sym, bj), T_work);
            }
          }
        }
      }
      __syncthreads();

      const int cnt = F->sci[2];
      const uint32_t u_Tfinal = use_l46 ? (uint32_t)F->sci[11] : u_T0;

      if (cnt <= BUF && (cnt >= K || T == QINF)) {
        n_collected = cnt;
        break;
      }

      if (cnt < K) {
        if (tid == 0) {
          const uint32_t u_hi = (uint32_t)F->sci[6];
          if (u_T0 > (uint32_t)F->sci[5] && u_T0 < u_hi) F->sci[5] = (int)u_T0;
          if (u_hi < 0x7F800000u) {
            const uint32_t u_lo = (uint32_t)F->sci[5];
            F->scf[7] = (u_lo + 1u >= u_hi) ? __uint_as_float(u_hi) : __uint_as_float(u_lo + ((u_hi - u_lo) >> 1));
          } else {
            if (iter >= 8) {
              F->scf[7] = QINF;
            } else {
              const float span = fmaxf(T - base_f, fmaxf(1e-3f, base_f * 1e-5f));
              float next_T = base_f + span * 2.5f;
              if (!(next_T > T)) next_T = __uint_as_float(min(u_T0 + 1u, 0x7F800000u));
              F->scf[7] = next_T;
            }
          }
        }
        __syncthreads();
        continue;
      }

      if (have_spill && cnt <= BUF + SPN) {
        const int resolved = resolve_spill_dev<NT, MAX_BUF>(F, buf, my_spill, BUF, K, cnt, u_base_step, u_T0, u_Tfinal);
        if (resolved > 0) {
          n_collected = resolved;
          break;
        }
      } else {
        if (tid == 0) {
          if (u_Tfinal < (uint32_t)F->sci[6]) F->sci[6] = (int)u_Tfinal;
        }
        __syncthreads();
      }

      if (iter == 31) {
        if (tid == 0) report_status(status_out, status_is_acc, b, -100000 - t);
        RELEASE_SPILL;
        return;
      }

      const uint32_t u_lo = (uint32_t)F->sci[5];
      const uint32_t u_hi = (uint32_t)F->sci[6];

      if (u_lo + 1u >= u_hi) {
        const int got = tie_fill_dev<IS_Q2, KSC, SbkT>(
            F, buf, sbk, sst, mem, slot_topK, slotA, slotB, slotM,
            nslots, K, BUF, K0p, K1p, u_lo,
            end_exact, end_u, cbits, cmask, cval);
        if (got < 0) {
          if (tid == 0) report_status(status_out, status_is_acc, b, -100000 - t);
          RELEASE_SPILL;
          return;
        }
        n_collected = got;
        used_tie_fill = true;
        break;
      }

      hist_fallback_dev<REF, IS_Q2, KSC, SbkT>(
          F, sbk, sst, slot_topK, slotA, slotB, slotM,
          nslots, K, emin0123, K0p, K1p, u_lo, u_hi, no_end_filter,
          end_exact, end_u, cbits, cmask, cval);
    }

    if (n_collected == 0) {
      if (tid == 0) report_status(status_out, status_is_acc, b, -1 - t);
      RELEASE_SPILL;
      return;
    }

    // 4. Bit-exact bucket-radix top-K selection + warp-register sort!
    if (BUF <= 4096) {
      topk_and_sort_radix_dev<NT, MAX_BUF>(F, scratch, buf, my_spill, n_collected, K, BUF);
    } else {
      bitonic_fast<unsigned long long, NT>(buf, n_collected);
    }

    const int Knext = min(n_collected, K);
    const size_t step_off = (size_t)t * (size_t)K;

    // 5. O(1) parent unpack + bt_b store + in-place update of bG (at buf) and slotM (bM)!
    if (Knext <= 4 * NT) {
      uint32_t ng0 = 0, ng1 = 0, ng2 = 0, ng3 = 0;
      auto unpack_r = [&](int r, uint32_t& dst) __attribute__((always_inline)) {
        const int k = r * NT + tid;
        if (k < Knext) {
          const unsigned long long kv = buf[k];
          const uint32_t lo = (uint32_t)(kv & 0xFFFFFFFFull);
          const uint32_t s = lo >> 20;
          const uint32_t sym_v = (lo >> 12) & 0xFFu;
          const uint32_t best_j = lo & 0xFFFu;
          bt_b[step_off + k] = (best_j << 8) | sym_v;
          dst = ((uint32_t)sbk[s] << KSC) | sym_v;
          slotM[k] = __uint_as_float((uint32_t)(kv >> 32));
        }
      };
      unpack_r(0, ng0); unpack_r(1, ng1); unpack_r(2, ng2); unpack_r(3, ng3);
      if (tid == 0) {
        F->sci[0] = Knext;
        if (!used_tie_fill && Knext > 0) {
          const float m0_next = __uint_as_float((uint32_t)(buf[0] >> 32));
          const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
          F->scf[6] = fmaxf(mk_next - m0_next, 1e-4f);
        }
      }
      __syncthreads();
      if (0 * NT + tid < Knext) bG[0 * NT + tid] = ng0;
      if (1 * NT + tid < Knext) bG[1 * NT + tid] = ng1;
      if (2 * NT + tid < Knext) bG[2 * NT + tid] = ng2;
      if (3 * NT + tid < Knext) bG[3 * NT + tid] = ng3;
    } else {
      uint32_t* const tmpG = reinterpret_cast<uint32_t*>(sst);
      for (int k = tid; k < Knext; k += NT) {
        const unsigned long long kv = buf[k];
        const uint32_t lo = (uint32_t)(kv & 0xFFFFFFFFull);
        const uint32_t s = lo >> 20;
        const uint32_t sym_v = (lo >> 12) & 0xFFu;
        const uint32_t best_j = lo & 0xFFFu;
        bt_b[step_off + k] = (best_j << 8) | sym_v;
        tmpG[k] = ((uint32_t)sbk[s] << KSC) | sym_v;
        slotM[k] = __uint_as_float((uint32_t)(kv >> 32));
      }
      if (tid == 0) {
        F->sci[0] = Knext;
        if (!used_tie_fill && Knext > 0) {
          const float m0_next = __uint_as_float((uint32_t)(buf[0] >> 32));
          const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
          F->scf[6] = fmaxf(mk_next - m0_next, 1e-4f);
        }
      }
      __syncthreads();
      for (int k = tid; k < Knext; k += NT) bG[k] = tmpG[k];
    }
    __syncthreads();
  }

    if (TWO_PASS && pass == 0) {
      if (tid == 0) {
        uint8_t* const syms = reinterpret_cast<uint8_t*>(buf);
        int j = 0;
        for (int t = n - 1; t >= 0; t--) {
          const uint32_t entry = bt_b[(size_t)t * (size_t)K + (size_t)j];
          syms[t] = (uint8_t)(entry & 0xFFu);
          j = (int)(entry >> 8);
        }
        uint32_t g = 0u;
        const int h = n >> 1;
        for (int t = 0; t < h; t++) {
          g = ((g << KSC) | (uint32_t)syms[t]) & a.maskG;
        }
        F->sci[15] = (int)g;
      }
      __syncthreads();
    } else {
      finalize_and_reconstruct_dev<REF, IS_Q2, KSC, NT>(
          F, reinterpret_cast<float*>(scratch), Xb, rows_in, srow, out_dim,
          bG, slotM, buf, bt_b, b, n, K, par0, st, en, fused_close, a,
          states_out, b_q_out, words_out, status_out, status_is_acc);
    }
  }
  RELEASE_SPILL;
#undef RELEASE_SPILL
}

template <bool REF, bool IS_Q2, int KSC, bool BUF_SMEM, bool TWO_PASS>
__global__ void __launch_bounds__(512, 2) pmsplit_fwd_512_2b(
    const float* __restrict__ X, const float* __restrict__ rows_in, const float* __restrict__ srow, int out_dim,
    const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ bt_tbl, unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, float* __restrict__ b_q_out, int64_t* __restrict__ words_out,
    int* __restrict__ status_out, int status_is_acc) {
  pmsplit_fwd_impl<REF, IS_Q2, KSC, 512, BUF_SMEM, TWO_PASS, 4096, 4096>(
      X, rows_in, srow, out_dim, cstart, cend, B, n, K, BUF, par0, use_l46_cfg, a,
      bt_tbl, gbuf_all, states_out, b_q_out, words_out, status_out, status_is_acc != 0);
}

template <bool IS_Q2, int KSC, bool TWO_PASS>
__global__ void __launch_bounds__(384, 3) pmsplit_fwd_384_3b(
    const float* __restrict__ X, const float* __restrict__ rows_in, const float* __restrict__ srow, int out_dim,
    const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ bt_tbl, unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, float* __restrict__ b_q_out, int64_t* __restrict__ words_out,
    int* __restrict__ status_out, int status_is_acc) {
  pmsplit_fwd_impl<false, IS_Q2, KSC, 384, true, TWO_PASS, 1024, 2048>(
      X, rows_in, srow, out_dim, cstart, cend, B, n, K, BUF, par0, use_l46_cfg, a,
      bt_tbl, gbuf_all, states_out, b_q_out, words_out, status_out, status_is_acc != 0);
}

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  int max_threads_sm = 0;
  bool valid = false;
};

struct SpillPool {
  torch::Tensor spill;
  torch::Tensor spf;
  int nres = 0;
  int spn = 0;
};

struct BtWorkspace {
  torch::Tensor bt;
  int64_t cap = 0;
};

static std::mutex g_ws_mu;
static std::map<int, DevInfo> g_dev_info;
static std::map<std::pair<int, const void*>, std::pair<int, int>> g_attr_cache;
static std::map<std::pair<int, uintptr_t>, SpillPool> g_spill_pools;
static std::map<std::pair<int, uintptr_t>, BtWorkspace> g_bt_ws;

static DevInfo get_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto it = g_dev_info.find(dev);
  if (it != g_dev_info.end() && it->second.valid) return it->second;
  DevInfo di;
  cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&di.max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static inline cudaError_t check_cuda_clear_split(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err;
}

static void configure_kernel_smem(int dev, const void* kern_ptr, int smem_bytes) {
  int want_carveout = (int)cudaSharedmemCarveoutDefault;
  if (smem_bytes > 49152 || smem_bytes * 3 > 65536) {
    want_carveout = (int)cudaSharedmemCarveoutMaxShared;
  }
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end() && it->second.first >= smem_bytes && it->second.second == want_carveout) {
    return;
  }
  const int set_smem = (it != g_attr_cache.end()) ? max(it->second.first, smem_bytes) : smem_bytes;
  {
    cudaError_t e = check_cuda_clear_split(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, set_smem));
    TORCH_CHECK(e == cudaSuccess, "pmsplit: shared memory request too large: ", set_smem,
                " (", cudaGetErrorString(e), ")");
  }
  {
    cudaError_t e = check_cuda_clear_split(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, want_carveout));
    TORCH_CHECK(e == cudaSuccess, "pmsplit: carveout attribute failed (", cudaGetErrorString(e), ")");
  }
  g_attr_cache[key] = std::make_pair(set_smem, want_carveout);
}

static SpillPool get_spill_pool(int dev, cudaStream_t stream, int nres, int spn, const torch::Device& tdev) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto it = g_spill_pools.find(key);
  if (it != g_spill_pools.end() && it->second.nres >= nres && it->second.spn >= spn) {
    return it->second;
  }
  SpillPool p;
  p.nres = nres;
  p.spn = spn;
  p.spill = torch::empty({(int64_t)nres * (int64_t)spn}, torch::TensorOptions().dtype(torch::kInt64).device(tdev));
  p.spf = torch::zeros({nres}, torch::TensorOptions().dtype(torch::kInt32).device(tdev));
  g_spill_pools[key] = p;
  return p;
}

static torch::Tensor get_bt_workspace(int dev, cudaStream_t stream, int64_t elems, const torch::Device& tdev) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto it = g_bt_ws.find(key);
  if (it != g_bt_ws.end() && it->second.cap >= elems) {
    return it->second.bt;
  }
  BtWorkspace ws;
  ws.cap = elems;
  ws.bt = torch::empty({elems}, torch::TensorOptions().dtype(torch::kInt32).device(tdev));
  g_bt_ws[key] = ws;
  return ws.bt;
}

static void clear_workspace_impl() {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  g_spill_pools.clear();
  g_bt_ws.clear();
}

template <bool REF, bool IS_Q2, int KSC, bool TWO_PASS>
static void launch_spec(
    int dev, cudaStream_t stream, bool use_384_3b,
    const float* Xp, const float* rows_p, const float* srow_p, int out_dim,
    const int* csp, const int* cep,
    int B, int n, int K, int BUF, bool buf_in_smem, int smem_bytes, int par0, int use_l46_cfg,
    const SplitArgs& a, uint32_t* bt_p, unsigned long long* gbuf_p,
    int64_t* states_p, float* bq_p, int64_t* words_p, int* status_p, bool status_is_acc) {
  const int sacc = status_is_acc ? 1 : 0;
  if constexpr (!REF) {
    if (use_384_3b && buf_in_smem) {
      auto kern = pmsplit_fwd_384_3b<IS_Q2, KSC, TWO_PASS>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
      kern<<<B, 384, smem_bytes, stream>>>(
          Xp, rows_p, srow_p, out_dim, csp, cep, B, n, K, BUF, par0, use_l46_cfg, a,
          bt_p, gbuf_p, states_p, bq_p, words_p, status_p, sacc);
      return;
    }
  }
  if (buf_in_smem) {
    auto kern = pmsplit_fwd_512_2b<REF, IS_Q2, KSC, true, TWO_PASS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
    kern<<<B, 512, smem_bytes, stream>>>(
        Xp, rows_p, srow_p, out_dim, csp, cep, B, n, K, BUF, par0, use_l46_cfg, a,
        bt_p, gbuf_p, states_p, bq_p, words_p, status_p, sacc);
  } else {
    auto kern = pmsplit_fwd_512_2b<REF, IS_Q2, KSC, false, TWO_PASS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
    kern<<<B, 512, smem_bytes, stream>>>(
        Xp, rows_p, srow_p, out_dim, csp, cep, B, n, K, BUF, par0, use_l46_cfg, a,
        bt_p, gbuf_p, states_p, bq_p, words_p, status_p, sacc);
  }
}

static void fill_split_args(
    SplitArgs& a, int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    torch::Tensor fv, double centre, double unit) {
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
  }
  a.L = (int)L;
  a.kS_c = (int)kS_c;
  a.LG = (int)(L - kS_c);
  a.LB = a.LG - a.kS_c;
  a.R = 1 << a.kS_c;
  a.maskL = (L >= 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
  a.maskG = (1u << a.LG) - 1u;
  a.maskB = (1u << a.LB) - 1u;
  a.f_bits = (int)f_bits;
  a.is_q2 = (int)is_q2;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = DEFAULT_TMUL;
}

template <bool REF>
static void choose_launch_plan(
    const DevInfo& di, int B, int K, int is_q2, int kS_c,
    int& BUF_out, bool& buf_in_smem_out, int& smem_bytes_out, bool& use_384_3b_out) {
  const int max_smem = di.max_smem;
  const int smem_per_sm = di.smem_per_sm;
  int P2K = 512;
  while (P2K < K) P2K <<= 1;

  int BUF;
  if (REF) {
    BUF = max(2048, P2K);
    if (K > 2048) BUF = 8192;
  } else if (K <= 1024) {
    if (B <= 2 * di.sm_count) {
      BUF = 2048;
    } else {
      const SplitLay lay2k(K, 2048, is_q2, kS_c);
      const SplitLay lay1888(K, 1888, is_q2, kS_c);
      if (lay2k.total <= max_smem && (lay2k.total + 1024) * 3 <= smem_per_sm) {
        BUF = 2048;
      } else if (lay1888.total <= max_smem && (lay1888.total + 1024) * 3 <= smem_per_sm) {
        BUF = 1888;
      } else {
        BUF = 2048;
      }
    }
  } else if (K <= 2048) {
    const SplitLay lay4k(K, 4096, is_q2, kS_c);
    const SplitLay lay2144(K, 2144, is_q2, kS_c);
    if (lay4k.total <= max_smem && (lay4k.total + 1024) * 2 <= smem_per_sm) {
      BUF = 4096;
    } else if (lay2144.total <= max_smem && (lay2144.total + 1024) * 2 <= smem_per_sm) {
      BUF = 2144;
    } else {
      BUF = 2048;
    }
  } else {
    BUF = 8192;
  }
  if (BUF < K) BUF = P2K;

  SplitLay lay_sm(K, BUF, is_q2, kS_c);
  bool buf_in_smem = (lay_sm.total <= max_smem);
  if (!buf_in_smem && BUF > P2K && BUF > 2048) {
    BUF = max(2048, P2K);
    lay_sm = SplitLay(K, BUF, is_q2, kS_c);
    buf_in_smem = (lay_sm.total <= max_smem);
  }
  const int smem_bytes = buf_in_smem ? lay_sm.total : SplitLay(K, 0, is_q2, kS_c).total;
  TORCH_CHECK(smem_bytes <= max_smem, "pmsplit: required SMEM exceeds device opt-in limit");

  BUF_out = BUF;
  buf_in_smem_out = buf_in_smem;
  smem_bytes_out = smem_bytes;
  use_384_3b_out = (!REF) && (K <= 1024) && buf_in_smem && (B > 2 * di.sm_count) &&
                   (di.max_threads_sm >= 3 * 384) && ((smem_bytes + 1024) * 3 <= smem_per_sm);
}

template <bool REF>
static std::vector<torch::Tensor> run_encode(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4,
              "pmsplit: X must be CUDA float32 [B, n, 4]");
  const int B = (int)X.size(0);
  const int n = (int)X.size(1);
  TORCH_CHECK(B > 0 && n > 0 && n <= 256, "pmsplit: bad B / n");
  TORCH_CHECK(cstart.is_cuda() && cstart.dtype() == torch::kInt32 && cstart.numel() == B,
              "pmsplit: cstart must be CUDA int32 [B]");
  TORCH_CHECK(cend.numel() == 0 || (cend.is_cuda() && cend.dtype() == torch::kInt32 && cend.numel() == B),
              "pmsplit: cend must be empty or CUDA int32 [B]");
  TORCH_CHECK(L == 24 || L == 32, "pmsplit: L must be 24 or 32");
  TORCH_CHECK(kS_c == 6 || kS_c == 8, "pmsplit: kS_c must be 6 or 8");
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "pmsplit: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 4096, "pmsplit: K must be in 1..4096");
  TORCH_CHECK(fv.numel() == 8, "pmsplit: fv must hold 8 uint32 constants (K0[0..3], K1[0..3])");

  SplitArgs a{};
  fill_split_args(a, L, kS_c, f_bits, is_q2, sc, delta, fv, centre, unit);

  const int dev = X.get_device();
  const DevInfo di = get_dev_info(dev);
  int BUF = 0, smem_bytes = 0;
  bool buf_in_smem = false, use_384_3b = false;
  choose_launch_plan<REF>(di, B, (int)K, (int)is_q2, (int)kS_c, BUF, buf_in_smem, smem_bytes, use_384_3b);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  const int nt_launch = use_384_3b ? 384 : 512;
  const bool use_spill = (!REF) && (BUF <= 4096);

  SpillPool sp_pool;
  if (use_spill) {
    const int blk_per_sm = max(1, di.max_threads_sm / nt_launch);
    const int nres = max(1, di.sm_count * blk_per_sm);
    sp_pool = get_spill_pool(dev, stream, nres, DEFAULT_SPN, X.device());
    a.spill = reinterpret_cast<unsigned long long*>(sp_pool.spill.data_ptr<int64_t>());
    a.spf = sp_pool.spf.data_ptr<int>();
    a.nres = sp_pool.nres;
    a.spn = sp_pool.spn;
  }

  auto opts_u32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  const int64_t bt_blocks = use_spill ? (int64_t)sp_pool.nres : (int64_t)B;
  auto bt = get_bt_workspace(dev, stream, bt_blocks * (int64_t)n * (int64_t)K, X.device());
  auto states = torch::empty({B, n}, opts_i64);
  auto status = torch::empty({B}, opts_u32);
  auto gbuf = buf_in_smem ? torch::empty({0}, opts_i64) : torch::empty({(int64_t)B * BUF}, opts_i64);

  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto cs = cstart.is_contiguous() ? cstart : cstart.contiguous();
  auto ce = (cend.numel() && !cend.is_contiguous()) ? cend.contiguous() : cend;

  const float* Xp = Xc.data_ptr<float>();
  const int* csp = cs.data_ptr<int>();
  const int* cep = ce.numel() ? ce.data_ptr<int>() : nullptr;
  uint32_t* bt_p = reinterpret_cast<uint32_t*>(bt.data_ptr<int>());
  unsigned long long* gbuf_p = buf_in_smem ? nullptr : reinterpret_cast<unsigned long long*>(gbuf.data_ptr<int64_t>());
  int64_t* states_p = states.data_ptr<int64_t>();
  int* status_p = status.data_ptr<int>();

  if (is_q2) {
    if (kS_c == 6) {
      launch_spec<REF, true, 6, false>(dev, stream, use_384_3b, Xp, nullptr, nullptr, 0, csp, cep, B, n, (int)K, BUF,
                                       buf_in_smem, smem_bytes, (int)par0, 1, a, bt_p, gbuf_p, states_p, nullptr, nullptr, status_p, false);
    } else {
      launch_spec<REF, true, 8, false>(dev, stream, use_384_3b, Xp, nullptr, nullptr, 0, csp, cep, B, n, (int)K, BUF,
                                       buf_in_smem, smem_bytes, (int)par0, 1, a, bt_p, gbuf_p, states_p, nullptr, nullptr, status_p, false);
    }
  } else {
    if (kS_c == 8) {
      launch_spec<REF, false, 8, false>(dev, stream, use_384_3b, Xp, nullptr, nullptr, 0, csp, cep, B, n, (int)K, BUF,
                                        buf_in_smem, smem_bytes, (int)par0, 1, a, bt_p, gbuf_p, states_p, nullptr, nullptr, status_p, false);
    } else {
      launch_spec<REF, false, 6, false>(dev, stream, use_384_3b, Xp, nullptr, nullptr, 0, csp, cep, B, n, (int)K, BUF,
                                        buf_in_smem, smem_bytes, (int)par0, 1, a, bt_p, gbuf_p, states_p, nullptr, nullptr, status_p, false);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {states, status};
}

template <bool REF>
static void run_twopass(
    const torch::Device& tdev, int dev, int B, int n, int out_dim,
    const float* Xp, const float* rows_p, const float* srow_p,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, torch::Tensor fv, double centre, double unit,
    int64_t* states_p, float* bq_p, int64_t* words_p, int* status_p, bool status_is_acc) {
  TORCH_CHECK(L == 32 && kS_c == 8 && is_q2 == 0, "pmsplit_twopass: only Q3 L=32 kS_c=8 supported");
  TORCH_CHECK(B > 0 && n == 64 && f_bits >= 2 && f_bits <= 4 && K >= 1 && K <= 4096, "pmsplit_twopass: bad dims/params");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64, "pmsplit_twopass: bad fv");

  SplitArgs a{};
  fill_split_args(a, L, kS_c, f_bits, is_q2, sc, delta, fv, centre, unit);

  const DevInfo di = get_dev_info(dev);
  int BUF = 0, smem_bytes = 0;
  bool buf_in_smem = false, use_384_3b = false;
  choose_launch_plan<REF>(di, B, (int)K, (int)is_q2, (int)kS_c, BUF, buf_in_smem, smem_bytes, use_384_3b);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  const int nt_launch = use_384_3b ? 384 : 512;
  const bool use_spill = (!REF) && (BUF <= 4096);

  SpillPool sp_pool;
  if (use_spill) {
    const int blk_per_sm = max(1, di.max_threads_sm / nt_launch);
    const int nres = max(1, di.sm_count * blk_per_sm);
    sp_pool = get_spill_pool(dev, stream, nres, DEFAULT_SPN, tdev);
    a.spill = reinterpret_cast<unsigned long long*>(sp_pool.spill.data_ptr<int64_t>());
    a.spf = sp_pool.spf.data_ptr<int>();
    a.nres = sp_pool.nres;
    a.spn = sp_pool.spn;
  }

  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(tdev);
  const int64_t bt_blocks = use_spill ? (int64_t)sp_pool.nres : (int64_t)B;
  auto bt = get_bt_workspace(dev, stream, bt_blocks * (int64_t)n * (int64_t)K, tdev);
  auto gbuf = buf_in_smem ? torch::empty({0}, opts_i64) : torch::empty({(int64_t)B * BUF}, opts_i64);

  uint32_t* bt_p = reinterpret_cast<uint32_t*>(bt.data_ptr<int>());
  unsigned long long* gbuf_p = buf_in_smem ? nullptr : reinterpret_cast<unsigned long long*>(gbuf.data_ptr<int64_t>());

  launch_spec<REF, false, 8, true>(dev, stream, use_384_3b, Xp, rows_p, srow_p, out_dim, nullptr, nullptr, B, n, (int)K,
                                   BUF, buf_in_smem, smem_bytes, 0, 1, a, bt_p, gbuf_p,
                                   states_p, bq_p, words_p, status_p, status_is_acc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> fitq_pmsplit_encode_pass(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit, bool reference) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_encode_pass: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(cstart.is_cuda() && cstart.device() == X.device() && cstart.dtype() == torch::kInt32
                  && cstart.numel() == X.size(0),
              "fitq_encode_pass: cstart must be int32 [B] on the device of X");
  TORCH_CHECK(cend.numel() == 0 || (cend.is_cuda() && cend.device() == X.device()
                                    && cend.dtype() == torch::kInt32 && cend.numel() == X.size(0)),
              "fitq_encode_pass: cend must be empty or int32 [B] on the device of X");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64,
              "fitq_encode_pass: fv must hold 8 int64 constants (K0[0..3], K1[0..3])");
  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  if (reference)
    return run_encode<true>(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit);
  return run_encode<false>(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit);
}

std::vector<torch::Tensor> fitq_pmsplit_encode_tiles(
    torch::Tensor X, int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, torch::Tensor fv, double centre, double unit, bool reference) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(1) == 64 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_encode_tiles: X must be a non-empty CUDA float32 [B, 64, 4]");
  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  const int B = (int)Xc.size(0);
  auto opts_u32 = torch::TensorOptions().dtype(torch::kInt32).device(Xc.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(Xc.device());
  auto states = torch::empty({B, 64}, opts_i64);
  auto status = torch::empty({B}, opts_u32);
  if (reference) {
    run_twopass<true>(Xc.device(), Xc.get_device(), B, 64, 0, Xc.data_ptr<float>(), nullptr, nullptr,
                      L, kS_c, f_bits, is_q2, sc, delta, K, fv, centre, unit,
                      states.data_ptr<int64_t>(), nullptr, nullptr, status.data_ptr<int>(), false);
  } else {
    run_twopass<false>(Xc.device(), Xc.get_device(), B, 64, 0, Xc.data_ptr<float>(), nullptr, nullptr,
                       L, kS_c, f_bits, is_q2, sc, delta, K, fv, centre, unit,
                       states.data_ptr<int64_t>(), nullptr, nullptr, status.data_ptr<int>(), false);
  }
  return {states, status};
}

void fitq_pmsplit_encode_ldlq_block(
    torch::Tensor rows, torch::Tensor srow, torch::Tensor b_q_out, torch::Tensor words_out, torch::Tensor status_acc,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, torch::Tensor fv, double centre, double unit, bool reference) {
  TORCH_CHECK(rows.is_cuda() && rows.dtype() == torch::kFloat32 && rows.dim() == 2 && rows.size(0) == 16 && (rows.size(1) % 16) == 0,
              "fitq_encode_ldlq_block: rows must be CUDA float32 [16, out] with out%16==0");
  const int out_dim = (int)rows.size(1);
  const int B = out_dim / 16;
  TORCH_CHECK(srow.is_cuda() && srow.device() == rows.device() && srow.dtype() == torch::kFloat32 && srow.numel() == out_dim,
              "fitq_encode_ldlq_block: bad srow");
  TORCH_CHECK(b_q_out.is_cuda() && b_q_out.device() == rows.device() && b_q_out.dtype() == torch::kFloat32
                  && b_q_out.is_contiguous() && b_q_out.size(0) == 16 && b_q_out.size(1) == out_dim,
              "fitq_encode_ldlq_block: b_q_out must be contiguous CUDA float32 [16, out]");
  const int expect_words = (f_bits == 2) ? 32 : 48;
  TORCH_CHECK(words_out.is_cuda() && words_out.device() == rows.device() && words_out.dtype() == torch::kInt64
                  && words_out.is_contiguous() && words_out.dim() == 2 && words_out.size(0) == B && words_out.size(1) == expect_words,
              "fitq_encode_ldlq_block: words_out must be contiguous CUDA int64 [out/16, 8*bits]");
  TORCH_CHECK(status_acc.is_cuda() && status_acc.device() == rows.device() && status_acc.dtype() == torch::kInt32 && status_acc.numel() >= 1,
              "fitq_encode_ldlq_block: bad status_acc");

  const at::cuda::OptionalCUDAGuard device_guard(rows.device());
  auto rows_c = rows.is_contiguous() ? rows : rows.contiguous();
  auto srow_c = srow.is_contiguous() ? srow : srow.contiguous();
  if (reference) {
    run_twopass<true>(rows_c.device(), rows_c.get_device(), B, 64, out_dim,
                      nullptr, rows_c.data_ptr<float>(), srow_c.data_ptr<float>(),
                      L, kS_c, f_bits, is_q2, sc, delta, K, fv, centre, unit,
                      nullptr, b_q_out.data_ptr<float>(), words_out.data_ptr<int64_t>(),
                      status_acc.data_ptr<int>(), true);
  } else {
    run_twopass<false>(rows_c.device(), rows_c.get_device(), B, 64, out_dim,
                       nullptr, rows_c.data_ptr<float>(), srow_c.data_ptr<float>(),
                       L, kS_c, f_bits, is_q2, sc, delta, K, fv, centre, unit,
                       nullptr, b_q_out.data_ptr<float>(), words_out.data_ptr<int64_t>(),
                       status_acc.data_ptr<int>(), true);
  }
}

void fitq_pmsplit_clear_workspace() { clear_workspace_impl(); }
