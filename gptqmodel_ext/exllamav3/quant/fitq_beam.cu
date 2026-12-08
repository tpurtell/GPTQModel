// SPDX-License-Identifier: Apache-2.0
//
// Class-list beam encoder for the FITQ Q3 split-trellis codes (t4 / t5 / t6: L = 32, 8 coarse bits per 4-value
// step). It computes the same tail-biting two-pass beam search as the vendored encoder in fitq_pmsplit.cu
// (FITQ, https://github.com/Morrowmake/fitq, Apache-2.0, Copyright 2026 Morrowmake) and returns bit-identical
// states, with a different search organisation. The code arithmetic (coarse word, per-lane error tables, fp32
// summation order) is the one of fitq_pmsplit.cu.
//
// What one beam step has to produce (the rule of the reference kernel pmsplit_fwd<REF>):
//   candidates  u = ((g & 0xFFFF) << 8) | s  for every beam state g (24 bits) and symbol s (8 bits),
//   cost(u)     = min over the beam states that share g & 0xFFFF of  fl(M_g + fl(fl(fl(e0 + e1) + e2) + e3)),
//   new beam    = the K candidates with the smallest (cost bits, u); parent = the state reaching the minimum,
//                 ties to the smaller (M bits, g), which is the reference's "first in sorted beam order".
// Nothing else depends on the order of the beam, so this kernel keeps the beam unsorted.
//
// How a step is organised here:
//   1. Error tables and the symbol order by lane-0 error, as in fitq_pmsplit.cu.
//   2. The lane errors depend on a growing suffix of the state: e0 on s, e1 on (g & 0xFF, s). Beam states are
//      bucketed by class g & 0xFF (one counting sort, no comparison sort).
//   3. A threshold T is predicted from a 64-bin convolution model of the cost distribution (histogram of the
//      beam metrics convolved with the exact two-lane error distributions of this step), aimed at ~1.3 K
//      candidates and corrected by what the previous step measured.
//   4. Each warp takes 16 beam states in class order. For every run of one class it builds the list of symbols
//      whose two-lane bound  Mmin_run + e0 + e1 + min e2 + min e3  is below T, then evaluates only list x run,
//      with the lanes tiled over (state, list entry) so that most lanes do useful work. Costs below T are hits.
//   5. Hits are deduplicated with a hash chain on u (or, when many beam states share a slot, while they are
//      evaluated), then 256-bin histograms of the cost bits and one warp sort of the edge bin select exactly
//      the K smallest (cost, u). Cost ties wider than a warp sort continue the histogram on the bits of u.
//   A step whose threshold model keeps missing [K, buffer] (heavy cost ties) falls back to an exact bisection
//   of the threshold, on the cost bits and then on u, counting distinct candidates in the slot-ring mode.
// Both passes of the tail-biting rule run in one launch, and the grid is the resident block count: blocks take
// tiles in turn, so any number of tiles (a whole layer's experts) is one launch with a fixed backtrack scratch.
// The rows entry reads one LDLQ step's [16, out] rows in tensor-core tile order and writes the decoded values and
// the packed MC words itself, so the quantizer's block loop never syncs with the host.
#include <torch/torch.h>
#include "fitq_beam.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <map>
#include <mutex>
#include <tuple>

// #define FITQ_BEAM_STATS  // block 0 prints per-step work counters (development only)
// #define FITQ_BEAM_PROF   // block 0 prints clock64 cycles per step phase (development only)
namespace {

#ifdef FITQ_BEAM_PROF
#define PROF(i) do { if (threadIdx.x == 0 && blockIdx.x == 0) { const long long tt_ = clock64(); F->prof[i] += tt_ - F->tlast; F->tlast = tt_; } } while (0)
#else
#define PROF(i) do { } while (0)
#endif

#ifdef FITQ_BEAM_STATS
#define STATW(i, v) do { if ((threadIdx.x & 31) == 0 && blockIdx.x == 0) atomicAdd(&F->stat[i], (unsigned long long)(v)); } while (0)
#define STAT(i, v) do { if (threadIdx.x == 0 && blockIdx.x == 0) F->stat[i] += (unsigned long long)(v); } while (0)
#else
#define STATW(i, v) do { } while (0)
#define STAT(i, v) do { } while (0)
#endif

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NBIN = 256;
constexpr int CAP = 128;      // symbols per warp list
constexpr int NPB = 64;       // bins of the threshold model
constexpr int TS = 16;        // beam states per evaluation task
constexpr int NMAX = 64;      // steps per tile
constexpr int CMAX = 45;      // largest coarse byte of a Q3 code
constexpr int ST_RETRY = FITQ_BEAM_RETRY;
constexpr int ST_BAD = FITQ_BEAM_BAD;
constexpr float X_LIMIT = 1e15f;  // larger targets go to the fallback (error tables could reach inf)

struct BeamArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  int f_bits, sc, delta;
  float centre, unit;
  float tmul;
};

struct alignas(16) Fixed {
  float tab_err[256];
  float e0lb[256];
  int hist[NBIN];
  int ccur[NBIN];
  uint8_t ro[256];
  uint16_t n3[48];
  float wmin[16];
  float em[4];
  float pq[NPB];
  float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal, Tc;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, ub, Tu;
  unsigned long long cut;
  unsigned long long wbest[32];
  int besti, o_state, fail, tile;
  int rcp[36];
#ifdef FITQ_BEAM_STATS
  unsigned long long stat[16];
#endif
#ifdef FITQ_BEAM_PROF
  long long prof[8];
  long long tlast;
#endif
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

// Shared memory layout for beams up to KM states and NT threads: every offset is a compile-time constant.
template <int KM, int NT>
struct Lay {
  static constexpr int NW = NT / 32;
  static constexpr int BUF = 2 * KM;                 // hit buffer entries
  static constexpr int HB = (KM == 1024) ? 10 : 11;  // log2 of the slot hash size (KM heads)
  static constexpr int RMAX = BUF / NT;              // hits per thread in the buffer sweeps
  static constexpr int RB = KM / NT;                 // beam states per thread
  static constexpr int up(int o) { return (o + 15) & ~15; }
  static constexpr int xs = (int)sizeof(Fixed);
  static constexpr int bG = up(xs + NMAX * 16);
  static constexpr int bM = up(bG + KM * 4);
  static constexpr int buf = up(bM + KM * 4);
  static constexpr int head = up(buf + BUF * 8);
  static constexpr int ring = up(head + KM * 4);
  static constexpr int perm = up(ring + KM * 2);
  static constexpr int lst_e = up(perm + KM * 2);
  static constexpr int lst_s = lst_e + NW * CAP * 4;
  static constexpr int total = up((lst_s + NW * CAP - lst_e < BUF * 4) ? (lst_e + BUF * 4) : (lst_s + NW * CAP));
  static constexpr int HHB = (KM == 1024) ? 11 : 12;  // log2 of the hit hash size (BUF heads)
  static_assert(RB >= 1 && RMAX >= 1 && RMAX <= 32, "unsupported KM / NT");
  static_assert(NW <= 32, "too many warps");
};

struct Ctx {
  Fixed* F;
  float* xs;
  uint32_t* bG;
  float* bM;
  unsigned long long* buf;
  int* head;        // mate mode: slot hash heads (beam index or -1)
  uint16_t* ring;   // mate mode: next beam state of the same slot (itself when alone)
  int* hhead;       // hit dedup: hash heads (aliases the lists)
  uint16_t* nxt;    // hit dedup: chain links (aliases head)
  uint16_t* perm;
  float* lst_e;
  uint8_t* lst_s;
  int K;
};

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
}

__device__ __forceinline__ uint32_t coarse_word(uint32_t A, uint32_t B) {
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ float step_err_exact(uint32_t c, const float* __restrict__ tab_err) {
  float e = tab_err[c & 0xFFu];
  e += tab_err[64u + ((c >> 8) & 0xFFu)];
  e += tab_err[128u + ((c >> 16) & 0xFFu)];
  e += tab_err[192u + (c >> 24)];
  return e;
}

__device__ __forceinline__ int hist_shift(uint32_t span) {
  if (span <= 256u) return 0;
  const int bits = 32 - __clz(span - 1u);
  return (bits > 8) ? (bits - 8) : 0;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
  const T other = __shfl_xor_sync(FULL, val, j2);
  const bool take_min = (((lane & j2) == 0) == ascending);
  val = take_min ? min(val, other) : max(val, other);
}

// ascending sort of 64 keys held as two per lane: ka = ranks 0..31, kb = ranks 32..63 (from fitq_pmsplit.cu)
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

__device__ __forceinline__ float warp_min(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(FULL, v, off));
  return v;
}

// u of a stored hit: low word = (beam index << 8) | symbol
__device__ __forceinline__ uint32_t hit_u(const uint32_t* bG, uint32_t low) {
  return ((bG[low >> 8] & 0xFFFFu) << 8) | (low & 0xFFu);
}

// Warp 0: the first bin of F->hist where the running count reaches `need` -> F->eb, the count before it
// (F->prev_acc) and its own count (F->m_eb).
// Lane l holds bins 8 l .. 8 l + 7 (two 16-byte loads), so a 256-bin scan is one warp scan.
__device__ __forceinline__ int warp_incl_scan(int v, int lane) {
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(FULL, v, off);
    if (lane >= off) v += y;
  }
  return v;
}

__device__ __forceinline__ void scan_edge(Fixed* F, int need) {
  const int lane = threadIdx.x & 31;
  if ((threadIdx.x >> 5) != 0) return;
  const int4 qa = reinterpret_cast<const int4*>(F->hist)[2 * lane];
  const int4 qb = reinterpret_cast<const int4*>(F->hist)[2 * lane + 1];
  const int v[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
  int sum = 0;
  #pragma unroll
  for (int q = 0; q < 8; q++) sum += v[q];
  const int inc = warp_incl_scan(sum, lane);
  const unsigned hb = __ballot_sync(FULL, inc >= need);
  const int lhit = hb ? (__ffs(hb) - 1) : 0;
  if (lane == lhit) {
    int ebl = NBIN - 1, prev = 0, meb = 0;
    if (hb) {
      int acc = inc - sum;
      #pragma unroll
      for (int q = 0; q < 8; q++) {
        if (acc + v[q] >= need) {
          ebl = 8 * lane + q;
          prev = acc;
          meb = v[q];
          break;
        }
        acc += v[q];
      }
    }
    F->eb = ebl;
    F->prev_acc = prev;
    F->m_eb = meb;
    F->ecur = 0;
  }
}

// Threshold model. Per bin width d = D / 64: h01 / h23 = exact distributions of (e0 - min e0) + (e1 - min e1)
// and of lanes 2, 3 over the 4096^2 nibble patterns, HM = histogram of M - Mmin. The expected number of
// candidates below base + k d is 256 * cumsum(HM * h01 * h23)[k] / 4096^4. Leaves T (and the next D) in F.
// A heuristic only: every T that yields at least K distinct candidates gives the same beam.
template <int NT>
__device__ __forceinline__ void predict_T(const Ctx c, int Kcur, float target) {
  constexpr int PARTS = NT / NPB;
  constexpr int SPAN = NPB / PARTS;
  Fixed* const F = c.F;
  const int tid = threadIdx.x;
  float* const P = reinterpret_cast<float*>(F->hist + 192);
  float* const part = c.lst_e;  // PARTS x NPB partial sums (the eval lists are free here)
  for (int tries = 0; tries < 12; tries++) {
    const float D = F->D;
    const float inv = (float)NPB / D;
    if (tid < 192) F->hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < 2 * 2116; i += NT) {
      const int pr = (i >= 2116) ? 1 : 0;
      const int ii = i - pr * 2116;
      const int c0 = ii / 46, c1 = ii - c0 * 46;
      const int v0 = pr * 2;
      const float e = (F->tab_err[v0 * 64 + c0] - F->em[v0]) + (F->tab_err[v0 * 64 + 64 + c1] - F->em[v0 + 1]);
      const float fa = e * inv;
      if (fa < (float)NPB) {
        atomicAdd(reinterpret_cast<unsigned*>(&F->hist[pr * 64 + (int)fa]), (unsigned)F->n3[c0] * (unsigned)F->n3[c1]);
      }
    }
    const float Mmin = F->Mmin;
    for (int j = tid; j < Kcur; j += NT) {
      const float fa = (c.bM[j] - Mmin) * inv;
      if (fa < (float)NPB) atomicAdd(&F->hist[128 + (int)fa], 1);
    }
    __syncthreads();
    // the two convolutions, each over all threads: thread (part, t) sums SPAN terms, then 64 threads add the parts
    {
      const int t = tid & (NPB - 1), pp = tid / NPB;
      float s = 0.0f;
      #pragma unroll
      for (int q = 0; q < SPAN; q++) {
        const int a = pp * SPAN + q;
        if (a <= t) s += (float)F->hist[128 + a] * (float)(unsigned)F->hist[t - a];
      }
      part[pp * NPB + t] = s;
    }
    __syncthreads();
    if (tid < NPB) {
      float s = 0.0f;
      #pragma unroll
      for (int pp = 0; pp < PARTS; pp++) s += part[pp * NPB + tid];
      P[tid] = s;
    }
    __syncthreads();
    {
      const int t = tid & (NPB - 1), pp = tid / NPB;
      float s = 0.0f;
      #pragma unroll
      for (int q = 0; q < SPAN; q++) {
        const int a = pp * SPAN + q;
        if (a <= t) s += P[a] * (float)(unsigned)F->hist[64 + t - a];
      }
      part[pp * NPB + t] = s;
    }
    __syncthreads();
    if (tid < 32) {
      // Q[2 l], Q[2 l + 1] in lane l; first bin whose running sum reaches the target
      const int lane = tid;
      float q0 = 0.0f, q1 = 0.0f;
      #pragma unroll
      for (int pp = 0; pp < PARTS; pp++) {
        q0 += part[pp * NPB + 2 * lane];
        q1 += part[pp * NPB + 2 * lane + 1];
      }
      const float thr = target * 1099511627776.0f;  // 2^48 / 256
      float inc = q0 + q1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(FULL, inc, off);
        if (lane >= off) inc += y;
      }
      const float ex = inc - (q0 + q1);
      const unsigned hb = __ballot_sync(FULL, inc >= thr);
      const int lh = hb ? (__ffs(hb) - 1) : 0;
      const int kk = hb ? (2 * lh + ((__shfl_sync(FULL, ex + q0, lh) >= thr) ? 0 : 1)) : NPB;
      if (lane == 0) F->flag = kk;
    }
    __syncthreads();
    if (tid == 0) {
      const int k = F->flag;
      const float d = D / (float)NPB;
      if (k >= NPB && tries < 11) {
        F->D = D * 8.0f;
        F->flag = 1;
      } else if (k < 28 && tries < 11) {
        F->D = (k < 2) ? D * 0.125f : (float)(k + 3) * d * 1.25f;
        F->flag = 1;
      } else if (k >= NPB) {
        F->T = QINF;
        F->flag = 0;
      } else {
        const float base = F->base;
        float T = base + ((float)k + 1.5f) * d;
        const float T_lo = F->T_lo, T_hi = F->T_hi;
        if (T_lo >= 0.0f && !(T > T_lo)) {
          T = base + (T_lo - base) * 1.25f;
          if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
        }
        if (!(T < T_hi)) T = (T_lo >= 0.0f) ? 0.5f * (T_lo + T_hi) : base + (T_hi - base) * 0.85f;
        if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) F->fail = 1;
        F->T = T;
        F->D = (float)(k + 3) * d * 1.25f;
        F->flag = 0;
      }
    }
    __syncthreads();
    if (!F->flag) break;
  }
}

// Step 4: list build and evaluation, in tasks of TS beam states in class order. Appends the hits to buf (the
// count in F->cnt keeps running past BUF, the writes stop there). A hit is
// (cost bits << 32) | (beam index << 8) | symbol. The threshold is F->T, except that with F->Tu != 0 a cost
// equal to F->Tc is a hit only when u < F->Tu (F->T is then the float after F->Tc). In mate mode a hit is kept
// only if no other state of its slot reaches the same u cheaper, so every u has at most one hit and F->cnt is
// the exact count of distinct candidates below the threshold; otherwise dedup_hits sorts that out afterwards.
template <int KM, int NT, bool TIE>
__device__ __forceinline__ void eval_hits(const Ctx c, int Kcur, bool mate, uint32_t K0p, uint32_t K1p) {
  constexpr int BUF = Lay<KM, NT>::BUF;
  Fixed* const F = c.F;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* const my_e = c.lst_e + wid * CAP;
  uint8_t* const my_s = c.lst_s + wid * CAP;
  const float T = F->T;
  const float Tc = F->Tc;
  const uint32_t Tu = F->Tu;
  const float em2 = F->em[2], em3 = F->em[3];
  const unsigned below = (1u << lane) - 1u;
  int nsup = 0;
#ifdef FITQ_BEAM_STATS
  unsigned n_run = 0, n_chunk = 0, n_list = 0, n_pass = 0, n_pairs = 0, n_ps = 0, n_p2 = 0;
#endif
  while (true) {
    int i0 = 0;
    if (lane == 0) i0 = atomicAdd(&F->next, TS);
    i0 = __shfl_sync(FULL, i0, 0);
    if (i0 >= Kcur) break;
    const int p = i0 + lane;
    const bool pv = (lane < TS) && (p < Kcur);
    uint32_t j = 0, g = 0, rgj = 0;
    float M = QINF;
    if (pv) {
      j = c.perm[p];
      g = c.bG[j];
      M = c.bM[j];
      rgj = mate ? (uint32_t)c.ring[j] : j;
    }
    const uint32_t cl = g & 0xFFu;
    const uint32_t clp = __shfl_up_sync(FULL, cl, 1);
    const bool first = pv && (lane == 0 || cl != clp);
    unsigned rs = __ballot_sync(FULL, first);
    const int nv = __popc(__ballot_sync(FULL, pv));
    while (rs) {
      // one run of nr states of one class: lane = (state bi, column gi), G columns of list entries per pass
      const int r0 = __ffs(rs) - 1;
      rs &= rs - 1u;
      const int r1 = rs ? (__ffs(rs) - 1) : nv;
      const int nr = r1 - r0;
      const int rc = (int)F->rcp[nr];
      const int G = (32 * rc) >> 16;
      const int gq = (lane * rc) >> 16;
      const int bi = lane - gq * nr;
      const int gi = (gq < G) ? gq : 0x10000;
      const int src = r0 + bi;
      const uint32_t hi = __shfl_sync(FULL, g, src) << 8;
      const float Mb = __shfl_sync(FULL, M, src);
      const uint32_t jb = __shfl_sync(FULL, j, src);
      const uint32_t rg = __shfl_sync(FULL, rgj, src);
      const bool run_mates = mate && __any_sync(FULL, rg != jb);
      const uint32_t clr = hi & 0xFF00u;
      const float mm = warp_min((lane >= r0 && lane < r1) ? M : QINF);
#ifdef FITQ_BEAM_STATS
      n_run++;
#endif
      int cch = 0;
      while (cch < 8) {
        int L = 0;
        do {
          if (!(mm + F->e0lb[cch * 32] < T)) {
            cch = 8;
            break;
          }
          const uint32_t s = (uint32_t)F->ro[cch * 32 + lane];
          const uint32_t x = clr | s;
          const uint32_t cw = coarse_word(x * K0p, x * K1p);
          const float e01 = F->tab_err[cw & 0xFFu] + F->tab_err[64u + ((cw >> 8) & 0xFFu)];
          const bool pass = (mm + ((e01 + em2) + em3) < T);
          const unsigned m = __ballot_sync(FULL, pass);
          if (pass) {
            const int o = L + __popc(m & below);
            my_e[o] = e01;
            my_s[o] = (uint8_t)s;
          }
          L += __popc(m);
          cch++;
#ifdef FITQ_BEAM_STATS
          n_chunk++;
#endif
        } while (cch < 8 && L <= CAP - 32);
#ifdef FITQ_BEAM_STATS
        n_list += L;
        n_pairs += L * nr;
#endif
        for (int e0i = 0; e0i < L; e0i += G) {
          const int ei = e0i + gi;
          bool hit = ei < L;
#ifdef FITQ_BEAM_STATS
          n_pass++;
#endif
          const int eic = hit ? ei : 0;
          const uint32_t s = (uint32_t)my_s[eic];
          float e = my_e[eic];
          const uint32_t x = hi | s;
          const uint32_t cw = coarse_word(x * K0p, x * K1p);
          e = e + F->tab_err[128u + ((cw >> 16) & 0xFFu)];
#ifdef FITQ_BEAM_STATS
          if (hit) {
            if (Mb + ((my_e[eic] + em2) + em3) < T) n_ps++;
            if (Mb + (e + em3) < T) n_p2++;
          }
#endif
          const float cost = Mb + (e + F->tab_err[192u + (cw >> 24)]);
          hit = hit && (cost < T);
          if (TIE && hit && cost == Tc) hit = (((hi & 0x00FFFF00u) | s) < Tu);
          if (__any_sync(FULL, hit)) {
            if (run_mates) {
              // a hit stays only if no other state of its slot reaches the same u cheaper (ties: smaller (M, g))
              const unsigned hm0 = __ballot_sync(FULL, hit);
              if (hm0) {
                uint32_t m = rg;
                while (__any_sync(FULL, hit && m != jb)) {
                  if (hit && m != jb) {
                    const uint32_t gm = c.bG[m];
                    const float Mm = c.bM[m];
                    const uint32_t xm = (gm << 8) | s;
                    const uint32_t c3 = (coarse_word(xm * K0p, xm * K1p)) >> 24;
                    const float cm = Mm + (e + F->tab_err[192u + c3]);
                    if (cm < cost || (cm == cost && (__float_as_uint(Mm) < __float_as_uint(Mb) ||
                                                     (__float_as_uint(Mm) == __float_as_uint(Mb) && gm < (hi >> 8))))) {
                      hit = false;
                    }
                    m = (uint32_t)c.ring[m];
                  }
                }
                nsup += __popc(hm0) - __popc(__ballot_sync(FULL, hit));
              }
            }
            if (hit) {
              const int idx = atomicAdd(&F->cnt, 1);
              if (idx < BUF) {
                c.buf[idx] = ((unsigned long long)__float_as_uint(cost) << 32) | (unsigned long long)((jb << 8) | s);
              }
            }
          }
        }
      }
    }
  }
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  STATW(4, n_run); STATW(5, n_chunk); STATW(6, n_list); STATW(7, n_pass); STATW(8, n_pairs);
#ifdef FITQ_BEAM_STATS
  n_ps = __reduce_add_sync(FULL, n_ps); n_p2 = __reduce_add_sync(FULL, n_p2);
  STATW(13, n_ps); STATW(14, n_p2);
#endif
  __syncthreads();
}

// Mate mode: links the beam states that share g & 0xFFFF (they reach the same candidates) into rings, so that
// eval_hits can keep only the best state's hit of every u.
template <int KM, int NT>
__device__ __forceinline__ void build_rings(const Ctx c, int Kcur) {
  constexpr int HB = Lay<KM, NT>::HB;
  constexpr int RB = Lay<KM, NT>::RB;
  const int tid = threadIdx.x;
  __syncthreads();
  for (int hh = tid; hh < KM; hh += NT) c.head[hh] = -1;
  __syncthreads();
  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = c.bG[j] & 0xFFFFu;
    c.ring[j] = (uint16_t)atomicExch(&c.head[(int)((bk * 0x9E3779B1u) >> (32 - HB))], j);
  }
  __syncthreads();
  // next state of the same slot in hash chain order, cyclic
  uint32_t rj[RB];
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    rj[r] = (uint32_t)j;
    if (j < Kcur) {
      const uint32_t bk = c.bG[j] & 0xFFFFu;
      uint32_t pn = (uint32_t)c.ring[j];
      while (pn != 0xFFFFu) {
        if ((c.bG[pn] & 0xFFFFu) == bk) {
          rj[r] = pn;
          break;
        }
        pn = (uint32_t)c.ring[pn];
      }
      if (rj[r] == (uint32_t)j) {
        pn = (uint32_t)c.head[(int)((bk * 0x9E3779B1u) >> (32 - HB))];
        while (pn != (uint32_t)j) {
          if ((c.bG[pn] & 0xFFFFu) == bk) {
            rj[r] = pn;
            break;
          }
          pn = (uint32_t)c.ring[pn];
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    if (j < Kcur) c.ring[j] = (uint16_t)rj[r];
  }
  __syncthreads();
}

// Normal mode: among the hits buf[0 .. cnt), drops every hit whose u has a better hit (smaller cost, then
// smaller (M bits, g)). Dropped hits become ~0; their number is left in F->ndrop.
template <int KM, int NT>
__device__ __forceinline__ void dedup_hits(const Ctx c, int cnt) {
  constexpr int HS = Lay<KM, NT>::BUF;
  constexpr int HB = Lay<KM, NT>::HHB;
  Fixed* const F = c.F;
  const int tid = threadIdx.x;
  for (int h = tid; h < HS; h += NT) c.hhead[h] = -1;
  if (tid == 0) F->ndrop = 0;
  __syncthreads();
  for (int i = tid; i < cnt; i += NT) {
    const uint32_t u = hit_u(c.bG, (uint32_t)c.buf[i]);
    c.nxt[i] = (uint16_t)atomicExch(&c.hhead[(int)((u * 0x9E3779B1u) >> (32 - HB))], i);
  }
  __syncthreads();
  unsigned dropm = 0u;
  int nd = 0;
  for (int i = tid, r = 0; i < cnt; i += NT, r++) {
    const unsigned long long kv = c.buf[i];
    const uint32_t low = (uint32_t)kv, cost = (uint32_t)(kv >> 32);
    const uint32_t g = c.bG[low >> 8];
    const uint32_t u = ((g & 0xFFFFu) << 8) | (low & 0xFFu);
    int p = c.hhead[(int)((u * 0x9E3779B1u) >> (32 - HB))];
    bool drop = false;
    while (p >= 0) {
      if (p != i) {
        const unsigned long long kv2 = c.buf[p];
        const uint32_t low2 = (uint32_t)kv2;
        if (((low2 ^ low) & 0xFFu) == 0u) {
          const uint32_t g2 = c.bG[low2 >> 8];
          if (((g2 ^ g) & 0xFFFFu) == 0u) {
            const uint32_t cost2 = (uint32_t)(kv2 >> 32);
            bool better = cost2 < cost;
            if (cost2 == cost) {
              const uint32_t m1 = __float_as_uint(c.bM[low >> 8]), m2 = __float_as_uint(c.bM[low2 >> 8]);
              better = (m2 < m1) || (m2 == m1 && g2 < g);
            }
            if (better) {
              drop = true;
              break;
            }
          }
        }
      }
      const int pn = (int)c.nxt[p];
      p = (pn == 0xFFFF) ? -1 : pn;
    }
    if (drop) {
      dropm |= 1u << r;
      nd++;
    }
  }
  nd = __reduce_add_sync(FULL, nd);
  if ((tid & 31) == 0 && nd) atomicAdd(&F->ndrop, nd);
  __syncthreads();
  for (int i = tid, r = 0; i < cnt; i += NT, r++) {
    if ((dropm >> r) & 1u) c.buf[i] = ~0ull;
  }
  __syncthreads();
}

// Step 5: keep the K smallest (cost, u) of the nu hits (all of them when nu <= K), write the new beam and
// the backtrack entries. F->hist must be zero and F->umin / F->umax reset on entry.
template <int KM, int NT>
__device__ __forceinline__ bool select_beam(const Ctx c, int cnt, int nu, uint32_t* __restrict__ bt_row) {
  constexpr int RMAX = Lay<KM, NT>::RMAX;
  Fixed* const F = c.F;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int K = c.K;
  const bool all = (nu <= K);
  unsigned long long kk[RMAX];
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    kk[r] = (i < cnt) ? c.buf[i] : ~0ull;
  }
  // selected: cost bits below edge_lo, plus the hits of the edge bin [edge_lo, edge_lo + 2^sh) up to key `cut`
  // (key = cost bits << 32 | u). With uedge, the edge bin is one cost value and its u prefix upre >> ush.
  uint32_t edge_lo = 0u;
  int sh = 0;
  unsigned long long cut = ~0ull;
  bool uedge = false;
  uint32_t upre = 0u;
  int ush = 24;
  if (!all) {
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    #pragma unroll
    for (int r = 0; r < RMAX; r++) {
      if (kk[r] != ~0ull) {
        const uint32_t uc = (uint32_t)(kk[r] >> 32);
        l_min = min(l_min, uc);
        l_max = max(l_max, uc);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
      l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
    }
    if (lane == 0) {
      atomicMin(&F->umin, l_min);
      atomicMax(&F->umax, l_max);
    }
    __syncthreads();
    edge_lo = F->umin;
    const uint32_t umax = F->umax;
    sh = hist_shift(umax - edge_lo + 1u);
    int need = K, m_eb = 0;
    while (true) {
      // 256-bin histogram of the current range (the whole range first, then the edge bin, 8 bits finer each time)
      #pragma unroll
      for (int r = 0; r < RMAX; r++) {
        if (kk[r] != ~0ull) {
          const uint32_t uc = (uint32_t)(kk[r] >> 32);
          if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN) atomicAdd(&F->hist[(int)((uc - edge_lo) >> sh)], 1);
        }
      }
      __syncthreads();
      scan_edge(F, need);
      __syncthreads();
      const uint32_t eb = (uint32_t)F->eb;
      m_eb = F->m_eb;   // not hist[eb]: the bins are cleared for the next level in this same interval
      need -= F->prev_acc;
      edge_lo += eb << sh;
      if (m_eb == need || m_eb <= 64 || sh == 0) break;
      sh = (sh > 8) ? (sh - 8) : 0;
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
    }
    if (m_eb > need && m_eb > 64) {
      // more than 64 hits share the edge cost (sh == 0 here): continue on the bits of u, which are distinct
      uedge = true;
      while (m_eb > 64 && m_eb > need) {
        ush -= 8;
        if (tid < NBIN) F->hist[tid] = 0;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (kk[r] != ~0ull && (uint32_t)(kk[r] >> 32) == edge_lo) {
            const uint32_t u = hit_u(c.bG, (uint32_t)kk[r]);
            if (((u >> ush) >> 8) == ((upre >> ush) >> 8)) atomicAdd(&F->hist[(int)((u >> ush) & 0xFFu)], 1);
          }
        }
        __syncthreads();
        scan_edge(F, need);
        __syncthreads();
        need -= F->prev_acc;
        m_eb = F->m_eb;
        upre |= (uint32_t)F->eb << ush;
      }
      if (m_eb == need) cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(upre | ((1u << ush) - 1u));
    }
    if (m_eb > need) {
      unsigned long long* const edge = reinterpret_cast<unsigned long long*>(c.lst_e);
      #pragma unroll
      for (int r = 0; r < RMAX; r++) {
        if (kk[r] != ~0ull) {
          const uint32_t uc = (uint32_t)(kk[r] >> 32);
          if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
            const uint32_t u = hit_u(c.bG, (uint32_t)kk[r]);
            if (!uedge || (u >> ush) == (upre >> ush)) {
              const int pos = atomicAdd(&F->ecur, 1);
              edge[pos] = (kk[r] & 0xFFFFFFFF00000000ull) | (unsigned long long)u;
            }
          }
        }
      }
      __syncthreads();
      if (wid == 0) {
        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
        unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int ri = need - 1;
        const unsigned long long v = (ri < 32) ? __shfl_sync(FULL, ka, ri) : __shfl_sync(FULL, kb, ri - 32);
        if (lane == 0) F->cut = v;
      }
      __syncthreads();
      cut = F->cut;
    }
  }
  // every read of the old beam happens before the barrier, every write of the new one after it
  uint32_t nu_[RMAX];
  unsigned selm = 0u;
  uint32_t l_min = 0x7F800000u;
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    nu_[r] = 0u;
    if (kk[r] != ~0ull) {
      const uint32_t uc = (uint32_t)(kk[r] >> 32);
      const uint32_t u = hit_u(c.bG, (uint32_t)kk[r]);
      nu_[r] = u;
      bool sel = true;
      if (!all && uc >= edge_lo) {
        sel = (((uc - edge_lo) >> sh) == 0u) && ((((unsigned long long)uc << 32) | (unsigned long long)u) <= cut);
      }
      if (sel) {
        selm |= 1u << r;
        l_min = min(l_min, uc);
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
  if (tid == 0) {
    F->ecur = 0;
    F->umin_sel = 0x7F800000u;
  }
  __syncthreads();
  if (lane == 0) atomicMin(&F->umin_sel, l_min);
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const bool sel = ((selm >> r) & 1u) != 0u;
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & ((1u << lane) - 1u));
        if (k < K) {
          c.bG[k] = nu_[r];
          c.bM[k] = __uint_as_float((uint32_t)(kk[r] >> 32));
          bt_row[k] = (uint32_t)kk[r];
        }
      }
    }
  }
  __syncthreads();
  return F->ecur == (all ? nu : K);
}

// Exact count of the distinct candidates below the threshold (Tp, Tc, Tu) (see eval_hits), mate mode; the hits
// are in buf when the count is at most BUF.
template <int KM, int NT, bool TIE>
__device__ __forceinline__ int probe(const Ctx c, int Kcur, float Tp, float Tc, uint32_t Tu, uint32_t K0p,
                                     uint32_t K1p) {
  Fixed* const F = c.F;
  __syncthreads();
  if (threadIdx.x == 0) {
    F->T = Tp;
    F->Tc = Tc;
    F->Tu = Tu;
    F->cnt = 0;
    F->next = 0;
    F->nsup = 0;
    F->umin = 0x7F800000u;
    F->umax = 0u;
  }
  if (threadIdx.x < NBIN) F->hist[threadIdx.x] = 0;
  __syncthreads();
  eval_hits<KM, NT, TIE>(c, Kcur, true, K0p, K1p);
  return F->cnt;
}

// One pass of the beam search over n_loop steps from state st. Returns false on a step it cannot settle
// (no finite candidate).
template <int KM, int NT>
__device__ __forceinline__ bool beam_steps(const Ctx c, const BeamArgs a, int n, int n_loop, int shift, int st,
                                           uint32_t* __restrict__ bt_tile) {
  constexpr int BUF = Lay<KM, NT>::BUF;
  Fixed* const F = c.F;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int K = c.K;
  const int nf = 1 << a.f_bits;
  if (tid == 0) {
    c.bG[0] = (uint32_t)st & 0xFFFFFFu;
    c.bM[0] = 0.0f;
    F->Kcur = 1;
    F->Mmin = 0.0f;
    F->D = 1.0f;
    F->rho = 1.1f;
    F->cal = 1.0f;
  }
  __syncthreads();
  PROF(7);
  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t K0p = a.K0[ph], K1p = a.K1[ph];
    const int Kcur = F->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = c.xs + 4 * tx;

    // 1. error tables, per-lane minima, symbol order by lane-0 error (as in fitq_pmsplit.cu)
    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= CMAX) {
        const float xv = xt[v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      F->tab_err[tid] = best_e;
      best_e = warp_min(best_e);
      if (lane == 0) F->wmin[wid] = best_e;
    } else if (tid < 320) {
      F->hist[tid - 256] = 0;
    }
    __syncthreads();
    uint8_t* const sym_c0 = reinterpret_cast<uint8_t*>(F->hist + 128);
    if (tid == 0) {
      const float em0 = fminf(F->wmin[0], F->wmin[1]);
      const float em1 = fminf(F->wmin[2], F->wmin[3]);
      const float em2 = fminf(F->wmin[4], F->wmin[5]);
      const float em3 = fminf(F->wmin[6], F->wmin[7]);
      F->em[0] = em0; F->em[1] = em1; F->em[2] = em2; F->em[3] = em3;
      float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
      F->em_sum = e0123;
      F->base = F->Mmin + e0123;
      F->T = QINF;
      F->T_lo = -1.0f;
      F->T_hi = QINF;
      F->fail = 0;
    }
    if (tid < 256) {
      const uint32_t A0 = (uint32_t)tid * K0p, B0 = (uint32_t)tid * K1p;
      const uint32_t c0 = (A0 & 0x0Fu) + ((A0 >> 4) & 0x0Fu) + (B0 & 0x0Fu);
      sym_c0[tid] = (uint8_t)c0;
      atomicAdd(&F->hist[c0], 1);
      F->ccur[tid] = 0;
    }
    __syncthreads();
    if (wid == 0) {
      const float ea = F->tab_err[lane];
      const float eb = (lane + 32 <= CMAX) ? F->tab_err[lane + 32] : QINF;
      unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
      unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
      warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
      const int c0_a = (int)(ka & 63ull);
      const int c0_b = (int)(kb & 63ull);
      const int cnt_a = F->hist[c0_a];
      const int cnt_b = (lane + 32 <= CMAX) ? F->hist[c0_b] : 0;
      int inc_a = cnt_a;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc_a, off);
        if (lane >= off) inc_a += y;
      }
      const int off_a = inc_a - cnt_a;
      const int tot_a = __shfl_sync(FULL, inc_a, 31);
      int inc_b = cnt_b;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc_b, off);
        if (lane >= off) inc_b += y;
      }
      const int off_b = tot_a + (inc_b - cnt_b);
      F->hist[64 + c0_a] = off_a;
      if (lane + 32 <= CMAX) F->hist[64 + c0_b] = off_b;
    }
    // 2. class counts of the beam
    for (int j = tid; j < Kcur; j += NT) atomicAdd(&F->ccur[c.bG[j] & 0xFFu], 1);
    __syncthreads();
    if (tid < 256) {
      const int c0 = (int)sym_c0[tid];
      const int pos = atomicAdd(&F->hist[64 + c0], 1);
      float lb = F->tab_err[c0] + F->em[1]; lb += F->em[2]; lb += F->em[3];
      F->ro[pos] = (uint8_t)tid;
      F->e0lb[pos] = lb;
    }
    if (wid == 0) {
      int4* const cq = reinterpret_cast<int4*>(F->ccur);
      const int4 qa = cq[2 * lane], qb = cq[2 * lane + 1];
      const int sum = ((qa.x + qa.y) + (qa.z + qa.w)) + ((qb.x + qb.y) + (qb.z + qb.w));
      int r = warp_incl_scan(sum, lane) - sum;
      int4 oa, ob;
      oa.x = r; r += qa.x; oa.y = r; r += qa.y; oa.z = r; r += qa.z; oa.w = r; r += qa.w;
      ob.x = r; r += qb.x; ob.y = r; r += qb.y; ob.z = r; r += qb.z; ob.w = r;
      cq[2 * lane] = oa;
      cq[2 * lane + 1] = ob;
    }
    __syncthreads();
    for (int j = tid; j < Kcur; j += NT) {
      const int pos = atomicAdd(&F->ccur[c.bG[j] & 0xFFu], 1);
      c.perm[pos] = (uint16_t)j;
    }
    __syncthreads();
    PROF(0);

    // 3..5. threshold, hits, selection. The step wants `want` distinct candidates. The model of predict_T counts
    // hits (a candidate reached by several beam states has several), and it is only a model, so its target is
    // want * rho / cal with two ratios measured on the last evaluation: rho = hits per distinct candidate,
    // cal = hits found per hit asked for. Normal mode stores every hit and deduplicates afterwards; when that
    // would not fit the buffer, mate mode deduplicates while evaluating. A missed threshold repeats the step;
    // when the model cannot settle it (cost ties), an exact bisection of the threshold does.
    const bool all_fit = (Kcur * 256 <= BUF);
    const float want = (float)K * a.tmul;
    float rho = F->rho, cal = F->cal;
    float ptarget = want * rho / cal;
    int cnt = 0, nu = 0;
    bool done = false, mate = false, rings = false;
    STAT(0, 1);
    for (int attempt = 0; attempt < 8; attempt++) {
      STAT(1, 1);
      if (!all_fit && want * rho > 0.85f * (float)BUF) mate = true;
      if (mate && !rings) {
        build_rings<KM, NT>(c, Kcur);
        rings = true;
      }
      if (!all_fit) predict_T<NT>(c, Kcur, ptarget);
      if (tid == 0) {
        F->Tc = F->T;
        F->Tu = 0u;
        F->cnt = 0;
        F->next = 0;
        F->nsup = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
      }
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
      PROF(1);
      if (F->fail) break;
      eval_hits<KM, NT, false>(c, Kcur, mate, K0p, K1p);
      PROF(2);
      cnt = F->cnt;
      const int raw = mate ? cnt + F->nsup : cnt;
      STAT(9, raw); STAT(10, mate ? 1 : 0);
      if (cnt > BUF) {
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
        if (mate) {
          rho = fminf(fmaxf((float)raw / (float)cnt, 1.0f), 8.0f);
          if (tid == 0) F->T_hi = F->T;
          ptarget = fminf(want * rho / cal, ptarget * 0.9f);
        } else {
          mate = true;
          ptarget = fminf(want * rho / cal, ptarget);
        }
        __syncthreads();
        continue;
      }
      nu = cnt;
      if (!mate) {
        dedup_hits<KM, NT>(c, cnt);
        PROF(3);
        nu = cnt - F->ndrop;
      }
      if (nu > 0) {
        rho = fminf(fmaxf((float)raw / (float)nu, 1.0f), 8.0f);
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
      }
      if (nu >= K || all_fit || F->T == QINF) {
        done = true;
        break;
      }
      if (tid == 0) F->T_lo = F->T;
      ptarget = fminf(fmaxf(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
      __syncthreads();
    }
    if (!done) {
      // Exact bisection: N(T) = distinct candidates with cost < T (mate mode). Invariant N(lo) < K < BUF < N(hi).
      // When lo and hi are adjacent floats, the cost lo itself is shared by more than BUF - K candidates: bisect
      // on u among them (N grows by at most one per u, so a count in [K, BUF] exists).
      if (!rings) {
        build_rings<KM, NT>(c, Kcur);
        rings = true;
      }
      const float T_lo = F->T_lo, T_hi = F->T_hi, base = F->base;
      uint32_t lo = __float_as_uint((T_lo >= 0.0f) ? T_lo : base);
      uint32_t hi = __float_as_uint(T_hi);
      int N = 0;
      if (hi >= 0x7F800000u) {
        STAT(2, 1);
        N = probe<KM, NT, false>(c, Kcur, QINF, QINF, 0u, K0p, K1p);
        if (N <= BUF) done = true;
        hi = 0x7F800000u;
      }
      while (!done && hi - lo > 1u) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        STAT(2, 1);
        N = probe<KM, NT, false>(c, Kcur, __uint_as_float(mid), __uint_as_float(mid), 0u, K0p, K1p);
        if (N < K) lo = mid;
        else if (N > BUF) hi = mid;
        else done = true;
      }
      uint32_t ulo = 0u, uhi = 1u << 24;
      while (!done && uhi - ulo > 1u) {
        const uint32_t mid = ulo + ((uhi - ulo) >> 1);
        STAT(2, 1);
        N = probe<KM, NT, true>(c, Kcur, __uint_as_float(lo + 1u), __uint_as_float(lo), mid, K0p, K1p);
        if (N < K) ulo = mid;
        else if (N > BUF) uhi = mid;
        else done = true;
      }
      cnt = N;
      nu = N;
    }
    STAT(11, nu); STAT(12, all_fit ? 1 : 0);
    if (!done || nu <= 0) return false;
    PROF(5);
    if (!select_beam<KM, NT>(c, cnt, nu, bt_tile + (size_t)t * (size_t)K)) return false;
    PROF(4);
    if (tid == 0) {
      F->Kcur = min(nu, K);
      F->Mmin = __uint_as_float(F->umin_sel);
      F->rho = rho;
      if (!all_fit && F->T != QINF) F->cal = cal;
    }
    __syncthreads();
  }
  return true;
}

// Position of target p = 4 t + v of tile b in the [16, out] rows of one LDLQ step (tensor-core tile order,
// fitq._tile).
__device__ __forceinline__ int row_index(int p, int b, int out_dim) {
  const int b_col = p >> 5;
  const int a_row = (p >> 3) & 3;
  const int qq = (p >> 2) & 1;
  const int nn = (p >> 1) & 1;
  const int m = p & 1;
  const int row16 = (nn << 3) | (a_row << 1) | m;
  return row16 * out_dim + b * 16 + ((qq << 3) | b_col);
}

// Both passes of one tile; returns its status. ROWS: targets from the [16, out] rows, outputs decoded values and
// packed words; else targets X [B, n, 4] and states.
template <int KM, int NT, bool ROWS>
__device__ __forceinline__ int encode_tile(
    const Ctx c, const BeamArgs& a, const float* __restrict__ X, const float* __restrict__ srow, int out_dim,
    int b, int n, uint32_t* __restrict__ bt_tile, int64_t* __restrict__ states_out, float* __restrict__ bq_out,
    int64_t* __restrict__ words_out) {
  constexpr int NW = Lay<KM, NT>::NW;
  Fixed* const F = c.F;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int K = c.K;

  int bad_x = 0;
  for (int i = tid; i < n * 4; i += NT) {
    const float xv = ROWS ? X[row_index(i, b, out_dim)] : X[(size_t)b * (size_t)(n * 4) + i];
    c.xs[i] = xv;
    if (!isfinite(xv)) bad_x |= 1;
    else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
  __syncthreads();
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0 && bad_x) atomicOr(&F->flag, bad_x);
  __syncthreads();
  if (F->flag) return (F->flag & 1) ? ST_BAD : ST_RETRY;

  uint32_t* const us = reinterpret_cast<uint32_t*>(c.buf);
  uint8_t* const syms = reinterpret_cast<uint8_t*>(c.buf) + 1024;
  const int h = n / 2;
  const int nf = 1 << a.f_bits;

  // pass 0: targets rolled by n / 2, start in group 0, free end; only the group entering rolled step h is used.
  // pass 1: start and end in that group; the last four steps are closed in one search (three symbols are fixed).
  for (int pass = 0; pass < 2; pass++) {
    const int st = F->o_state;
    if (!beam_steps<KM, NT>(c, a, n, pass ? n - 4 : n, pass ? 0 : n - h, st, bt_tile)) {
      __syncthreads();
      return ST_RETRY;
    }
    if (pass == 0) {
      const int Kcur = F->Kcur;
      unsigned long long best = ~0ull;
      for (int k = tid; k < Kcur; k += NT) {
        best = min(best, ((unsigned long long)__float_as_uint(c.bM[k]) << 32) | (unsigned long long)c.bG[k]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
      if (lane == 0) F->wbest[wid] = best;
      __syncthreads();
      if (wid == 0) {
        best = (lane < NW) ? F->wbest[lane] : ~0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
        if (lane == 0) F->cut = best;
      }
      __syncthreads();
      const uint32_t gbest = (uint32_t)F->cut;
      for (int k = tid; k < Kcur; k += NT) {
        if (c.bG[k] == gbest) F->besti = k;
      }
      __syncthreads();
      if (tid == 0) {
        int j = F->besti;
        uint32_t o = 0;
        for (int t = n - 1; t >= h - 3; t--) {
          const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
          if (t <= h - 1) o |= (entry & 0xFFu) << (8 * (h - 1 - t));
          j = (int)(entry >> 8);
        }
        F->o_state = (int)o;
      }
      __syncthreads();
    } else {
      const int t0 = n - 4;
      const int Kcur = F->Kcur;
      const uint32_t g_end = (uint32_t)st & 0xFFFFFFu;
      const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;
      float* const terr = reinterpret_cast<float*>(c.buf) + 512;  // 4 x 256 floats behind us / syms
      for (int idx = tid; idx < 1024; idx += NT) {
        const int r = idx >> 8;
        const int v = (idx >> 6) & 3;
        const int cv = idx & 63;
        float best_e = QINF;
        if (cv <= CMAX) {
          const float xv = c.xs[4 * (t0 + r) + v];
          const int base_q = a.sc * cv;
          for (int f = 0; f < nf; f++) {
            const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
            if (e < best_e) best_e = e;
          }
        }
        terr[idx] = best_e;
        best_e = warp_min(best_e);
        if (lane == 0) F->hist[idx >> 5] = __float_as_int(best_e);
      }
      if (tid == 0) {
        F->ub = 0x7F800000u;
        F->next = 0;
      }
      __syncthreads();
      if (tid < 16) F->wmin[tid] = fminf(__int_as_float(F->hist[2 * tid]), __int_as_float(F->hist[2 * tid + 1]));
      __syncthreads();
      const float em_r0 = ((F->wmin[0] + F->wmin[1]) + F->wmin[2]) + F->wmin[3];
      const float em_r1 = ((F->wmin[4] + F->wmin[5]) + F->wmin[6]) + F->wmin[7];
      const float em_r2 = ((F->wmin[8] + F->wmin[9]) + F->wmin[10]) + F->wmin[11];
      const float em_r3 = ((F->wmin[12] + F->wmin[13]) + F->wmin[14]) + F->wmin[15];
      const uint32_t K0_0 = a.K0[(t0 + 0) & 3], K1_0 = a.K1[(t0 + 0) & 3];
      const uint32_t K0_1 = a.K0[(t0 + 1) & 3], K1_1 = a.K1[(t0 + 1) & 3];
      const uint32_t K0_2 = a.K0[(t0 + 2) & 3], K1_2 = a.K1[(t0 + 2) & 3];
      const uint32_t K0_3 = a.K0[(t0 + 3) & 3], K1_3 = a.K1[(t0 + 3) & 3];
      // best (total, M bits, g, symbol); the reference orders ties by (beam rank, symbol) and rank order is (M, g)
      uint32_t best_tot = 0x7F800000u;
      unsigned long long best_key = ~0ull;
      while (true) {
        int j = 0;
        if (lane == 0) j = atomicAdd(&F->next, 1);
        j = __shfl_sync(FULL, j, 0);
        if (j >= Kcur) break;
        const float mj = c.bM[j];
        const uint32_t gj = c.bG[j];
        float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3;
        if (lb4 > __uint_as_float(*reinterpret_cast<volatile unsigned*>(&F->ub))) continue;
        uint32_t wtot = 0x7F800000u;
        for (int s0i = 0; s0i < 256; s0i += 32) {
          const uint32_t sym_v = (uint32_t)(s0i + lane);
          const uint32_t s0 = (gj << 8) | sym_v;
          const uint32_t s1 = (s0 << 8) | sf0;
          const uint32_t s2 = (s1 << 8) | sf1;
          const uint32_t s3 = (s2 << 8) | sf2;
          float tot = mj + step_err_exact(coarse_word(s0 * K0_0, s0 * K1_0), terr);
          tot += step_err_exact(coarse_word(s1 * K0_1, s1 * K1_1), terr + 256);
          tot += step_err_exact(coarse_word(s2 * K0_2, s2 * K1_2), terr + 512);
          tot += step_err_exact(coarse_word(s3 * K0_3, s3 * K1_3), terr + 768);
          const uint32_t ut = __float_as_uint(tot);
          const unsigned long long key = ((unsigned long long)__float_as_uint(mj) << 32) | (unsigned long long)((gj << 8) | sym_v);
          if (ut < best_tot || (ut == best_tot && key < best_key)) {
            best_tot = ut;
            best_key = key;
          }
          wtot = min(wtot, ut);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wtot = min(wtot, __shfl_xor_sync(FULL, wtot, off));
        if (lane == 0) atomicMin(&F->ub, wtot);
      }
      __syncthreads();
      const uint32_t gtot = F->ub;
      unsigned long long win = (best_tot == gtot) ? best_key : ~0ull;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
      if (lane == 0) F->wbest[wid] = win;
      if (tid == 0) F->besti = -1;
      __syncthreads();
      if (wid == 0) {
        win = (lane < NW) ? F->wbest[lane] : ~0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
        if (lane == 0) F->cut = win;
      }
      __syncthreads();
      const unsigned long long wkey = F->cut;
      const uint32_t wg = ((uint32_t)wkey) >> 8;
      for (int k = tid; k < Kcur; k += NT) {
        if (c.bG[k] == wg) F->besti = k;
      }
      __syncthreads();
      if (tid == 0) {
        int j = F->besti;
        if (gtot >= 0x7F800000u || wkey == ~0ull || j < 0) {
          F->flag = 1;
        } else {
          syms[t0 + 0] = (uint8_t)(wkey & 0xFFull);
          syms[t0 + 1] = (uint8_t)sf0;
          syms[t0 + 2] = (uint8_t)sf1;
          syms[t0 + 3] = (uint8_t)sf2;
          for (int t = t0 - 1; t >= 0; t--) {
            const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
            syms[t] = (uint8_t)(entry & 0xFFu);
            j = (int)(entry >> 8);
          }
          uint32_t g = g_end;
          for (int t = 0; t < n; t++) {
            g = ((g << 8) | (uint32_t)syms[t]) & 0xFFFFFFu;
            us[t] = g;
          }
          F->flag = 0;
        }
      }
      __syncthreads();
      if (F->flag) return ST_RETRY;
    }
  }
  const int st = F->o_state;

  // states and fine nibbles (as in fitq_pmsplit.cu); ROWS: decoded values times srow and the MC words
  uint32_t* const x_smem = reinterpret_cast<uint32_t*>(c.buf) + 1600;
  uint32_t* const f_smem = reinterpret_cast<uint32_t*>(c.buf) + 1616;
  const uint32_t g0 = (uint32_t)st & 0xFFFFFFu;
  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
    const int ph = t & 3;
    const uint32_t cw = coarse_word(x_t * a.K0[ph], x_t * a.K1[ph]);
    uint32_t f_pack = 0u;
    for (int v = 0; v < 4; v++) {
      const int cv = (int)((cw >> (8 * v)) & 0xFFu);
      const float xv = c.xs[4 * t + v];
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
      if (ROWS) {
        // fitq.qbytes_to_values, then times the row scale: fl(fl(fl(q) - centre) * unit) * srow
        const int ri = row_index(4 * t + v, b, out_dim);
        const float q = (float)((base_q + a.delta * best_f) & 0xFF);
        const float val = __fmul_rn(__fsub_rn(q, a.centre), a.unit);
        bq_out[ri] = __fmul_rn(val, srow[ri % out_dim]);
      }
    }
    if (states_out != nullptr) {
      states_out[(size_t)b * (size_t)n + (size_t)t] =
          (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
    }
    if (ROWS) {
      if ((t & 3) == 3) x_smem[t >> 2] = x_t;
      f_smem[t] = (f_pack & 0xFu) | ((f_pack & 0xF0u) << 4) | ((f_pack & 0xF00u) << 8) | ((f_pack & 0xF000u) << 12);
    }
  }
  if (ROWS) {
    // fitq.states_to_fitq_words + interleave_words: t4 [C_j, F_j], t6 [C_j, F_2j, F_2j+1]
    __syncthreads();
    if (tid < 16) {
      const int j = tid;
      const uint32_t cj = x_smem[j];
      const uint32_t f0 = f_smem[4 * j + 0], f1 = f_smem[4 * j + 1], f2 = f_smem[4 * j + 2], f3 = f_smem[4 * j + 3];
      if (a.f_bits == 2) {
        int64_t* const wp = words_out + (size_t)b * 32u + (size_t)(2 * j);
        wp[0] = (int64_t)cj;
        wp[1] = (int64_t)(f0 | (f1 << 2) | (f2 << 4) | (f3 << 6));
      } else {
        int64_t* const wp = words_out + (size_t)b * 48u + (size_t)(3 * j);
        wp[0] = (int64_t)cj;
        wp[1] = (int64_t)(f0 | (f1 << 4));
        wp[2] = (int64_t)(f2 | (f3 << 4));
      }
    }
  }
  return 0;
}

// Persistent kernel: block i starts with tile i and then takes tiles from *tile_ctr (or strides by the grid when
// tile_ctr is null); its backtrack rows live at bt_tbl[blockIdx.x].
template <int KM, int NT, bool ROWS>
__global__ void __launch_bounds__(NT, 1024 / NT) fitq_beam_kernel(
    const float* __restrict__ X, const float* __restrict__ srow, int out_dim, int B, int n, int K, BeamArgs a,
    uint32_t* __restrict__ bt_tbl, int* __restrict__ tile_ctr, int64_t* __restrict__ states_out,
    float* __restrict__ bq_out, int64_t* __restrict__ words_out, int* __restrict__ status_out, int status_acc) {
  using LY = Lay<KM, NT>;
  const int tid = threadIdx.x;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Ctx c;
  c.F = reinterpret_cast<Fixed*>(smem_raw);
  c.xs = reinterpret_cast<float*>(smem_raw + LY::xs);
  c.bG = reinterpret_cast<uint32_t*>(smem_raw + LY::bG);
  c.bM = reinterpret_cast<float*>(smem_raw + LY::bM);
  c.buf = reinterpret_cast<unsigned long long*>(smem_raw + LY::buf);
  c.head = reinterpret_cast<int*>(smem_raw + LY::head);
  c.ring = reinterpret_cast<uint16_t*>(smem_raw + LY::ring);
  c.hhead = reinterpret_cast<int*>(smem_raw + LY::lst_e);
  c.nxt = reinterpret_cast<uint16_t*>(smem_raw + LY::head);
  c.perm = reinterpret_cast<uint16_t*>(smem_raw + LY::perm);
  c.lst_e = reinterpret_cast<float*>(smem_raw + LY::lst_e);
  c.lst_s = reinterpret_cast<uint8_t*>(smem_raw + LY::lst_s);
  c.K = K;
  Fixed* const F = c.F;

  if (tid < 48) {
    int cntv = 0;
    for (int p = 0; p < 16; p++) {
      for (int q = 0; q < 16; q++) {
        const int r = tid - p - q;
        if (r >= 0 && r < 16) cntv++;
      }
    }
    F->n3[tid] = (uint16_t)cntv;
  }
  if (tid >= 64 && tid <= 96) F->rcp[tid - 64] = (tid == 64) ? 0 : (65536 + (tid - 64) - 1) / (tid - 64);
#ifdef FITQ_BEAM_STATS
  if (tid < 16) F->stat[tid] = 0;
#endif
#ifdef FITQ_BEAM_PROF
  if (tid < 8) F->prof[tid] = 0;
  if (tid == 0) F->tlast = clock64();
#endif

  uint32_t* const bt_tile = bt_tbl + (size_t)blockIdx.x * (size_t)n * (size_t)K;
  int b = blockIdx.x;
  while (b < B) {
    __syncthreads();
    const int st = encode_tile<KM, NT, ROWS>(c, a, X, srow, out_dim, b, n, bt_tile, states_out, bq_out, words_out);
    if (tid == 0) {
      if (status_acc) {
        if (st != 0) atomicCAS(status_out, 0, st);
      } else {
        status_out[b] = st;
      }
    }
    if (tile_ctr != nullptr) {
      if (tid == 0) F->tile = atomicAdd(tile_ctr, 1) + (int)gridDim.x;
      __syncthreads();
      b = F->tile;
    } else {
      b += (int)gridDim.x;
    }
  }
#ifdef FITQ_BEAM_PROF
  __syncthreads();
  if (tid == 0 && blockIdx.x == 0) {
    long long tot = 0;
    for (int i = 0; i < 8; i++) tot += F->prof[i];
    printf("fitq_beam prof NT=%d K=%d cycles=%lld: tables %.1f%% predict %.1f%% eval %.1f%% dedup %.1f%% select %.1f%% "
           "misc %.1f%% other %.1f%%\n", NT, K, tot, 100.0 * F->prof[0] / tot, 100.0 * F->prof[1] / tot,
           100.0 * F->prof[2] / tot, 100.0 * F->prof[3] / tot, 100.0 * F->prof[4] / tot, 100.0 * F->prof[5] / tot,
           100.0 * F->prof[7] / tot);
  }
#endif
#ifdef FITQ_BEAM_STATS
  __syncthreads();
  if (tid == 0 && blockIdx.x == 0) {
    const double st = (double)F->stat[0];
    printf("fitq_beam stats K=%d steps=%llu attempts/step=%.3f robust=%llu runs/step=%.1f chunks/step=%.1f "
           "list/step=%.1f passes/step=%.1f pairs/step=%.1f raw_hits/step=%.1f mate=%llu nu/step=%.1f allfit=%llu "
           "pairs_state_bound/step=%.1f pairs_lane2/step=%.1f\n",
           K, F->stat[0], F->stat[1] / st, F->stat[2], F->stat[4] / st, F->stat[5] / st, F->stat[6] / st,
           F->stat[7] / st, F->stat[8] / st, F->stat[9] / st, F->stat[10], F->stat[11] / st, F->stat[12],
           F->stat[13] / st, F->stat[14] / st);
  }
#endif
}

std::mutex g_mu;
std::map<std::tuple<int, int, int, int>, int> g_occ;  // (device, KM, NT, ROWS) -> resident blocks per SM
std::map<int, int> g_sms;

int sm_count(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_sms.find(dev);
  if (it != g_sms.end()) return it->second;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  g_sms[dev] = sms;
  return sms;
}

template <int KM, int NT, bool ROWS>
int resident_blocks(int dev) {
  const int smem = Lay<KM, NT>::total;
  std::lock_guard<std::mutex> lk(g_mu);
  const auto key = std::make_tuple(dev, KM, NT, (int)ROWS);
  auto it = g_occ.find(key);
  if (it != g_occ.end()) return it->second;
  int max_smem = 0, sms = 0;
  cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  TORCH_CHECK(smem <= max_smem, "fitq beam encoder: required shared memory exceeds the device limit");
  auto kern = fitq_beam_kernel<KM, NT, ROWS>;
  cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
  int per_sm = 0;
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NT, smem);
  if (e != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "fitq beam encoder: kernel setup failed (", cudaGetErrorString(e), ")");
  const int r = (per_sm < 1 ? 1 : per_sm) * sms;
  g_occ[key] = r;
  return r;
}

template <int KM, int NT, bool ROWS>
void launch(const at::Tensor& like, const float* X, const float* srow, int out_dim, int B, int n, int K,
            const BeamArgs& a, int64_t* states_p, float* bq_p, int64_t* words_p, int* status_p, bool status_acc) {
  const int dev = like.get_device();
  const int grid = std::min(B, resident_blocks<KM, NT, ROWS>(dev));
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(like.device());
  auto bt = torch::empty({grid, n, K}, opts_i32);
  at::Tensor ctr;
  int* ctr_p = nullptr;
  if (grid < B) {
    ctr = torch::zeros({1}, opts_i32);
    ctr_p = ctr.data_ptr<int>();
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  fitq_beam_kernel<KM, NT, ROWS><<<grid, NT, Lay<KM, NT>::total, stream>>>(
      X, srow, out_dim, B, n, K, a, reinterpret_cast<uint32_t*>(bt.data_ptr<int>()), ctr_p, states_p, bq_p,
      words_p, status_p, status_acc ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

BeamArgs make_args(int64_t f_bits, int64_t sc, int64_t delta, int64_t K, const at::Tensor& fv, double centre,
                   double unit) {
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "fitq beam encoder: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "fitq beam encoder: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64,
              "fitq beam encoder: fv must hold 8 int64 constants (K0[0..3], K1[0..3])");
  at::Tensor fv_cpu = fv.device().is_cpu() ? fv.contiguous() : fv.to(torch::kCPU).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  BeamArgs a{};
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
  }
  a.f_bits = (int)f_bits;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = 1.3f;
  if (const char* e = getenv("FITQ_BEAM_TMUL")) a.tmul = (float)atof(e);  // DEV
  return a;
}

// One tile per SM at most (an RTX running one projection's LDLQ step): 1024 threads per tile shorten the step.
// Otherwise 512 threads and two tiles per SM.
template <bool ROWS>
void dispatch(const at::Tensor& like, const float* X, const float* srow, int out_dim, int B, int n, int K,
              const BeamArgs& a, int64_t* states_p, float* bq_p, int64_t* words_p, int* status_p, bool status_acc) {
  bool wide = B <= sm_count(like.get_device());
  if (const char* e = getenv("FITQ_BEAM_NT")) wide = atoi(e) == 1024;  // DEV
  if (K <= 1024) {
    if (wide) launch<1024, 1024, ROWS>(like, X, srow, out_dim, B, n, K, a, states_p, bq_p, words_p, status_p, status_acc);
    else launch<1024, 512, ROWS>(like, X, srow, out_dim, B, n, K, a, states_p, bq_p, words_p, status_p, status_acc);
  } else {
    if (wide) launch<2048, 1024, ROWS>(like, X, srow, out_dim, B, n, K, a, states_p, bq_p, words_p, status_p, status_acc);
    else launch<2048, 512, ROWS>(like, X, srow, out_dim, B, n, K, a, states_p, bq_p, words_p, status_p, status_acc);
  }
}

}  // namespace

std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_encode_tiles: X must be a non-empty CUDA float32 [B, n, 4]");
  const int B = (int)X.size(0);
  const int n = (int)X.size(1);
  TORCH_CHECK(n >= 8 && n <= NMAX && (n & 3) == 0, "fitq_encode_tiles: n must be a multiple of 4 in 8..64");
  const BeamArgs a = make_args(f_bits, sc, delta, K, fv, centre, unit);
  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto states = torch::zeros({B, n}, opts_i64);
  auto status = torch::full({B}, ST_RETRY, opts_i32);
  auto Xc = X.contiguous();
  dispatch<false>(Xc, Xc.data_ptr<float>(), nullptr, 0, B, n, (int)K, a, states.data_ptr<int64_t>(), nullptr,
                  nullptr, status.data_ptr<int>(), false);
  return {states, status};
}

void fitq_beam_encode_rows(
    at::Tensor rows, at::Tensor srow, at::Tensor b_q_out, at::Tensor words_out, at::Tensor status_acc,
    int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit) {
  TORCH_CHECK(rows.is_cuda() && rows.dtype() == torch::kFloat32 && rows.dim() == 2 && rows.size(0) == 16 &&
                  rows.size(1) > 0 && rows.size(1) % 16 == 0 && rows.is_contiguous(),
              "fitq_encode_rows: rows must be contiguous CUDA float32 [16, out] with out % 16 == 0");
  const int out_dim = (int)rows.size(1);
  const int B = out_dim / 16;
  TORCH_CHECK(f_bits == 2 || f_bits == 4, "fitq_encode_rows: f_bits must be 2 (t4) or 4 (t6)");
  const int W = (int)(f_bits == 2 ? 32 : 48);
  TORCH_CHECK(srow.is_cuda() && srow.device() == rows.device() && srow.dtype() == torch::kFloat32 &&
                  srow.numel() == out_dim && srow.is_contiguous(),
              "fitq_encode_rows: srow must be contiguous CUDA float32 [out]");
  TORCH_CHECK(b_q_out.is_cuda() && b_q_out.device() == rows.device() && b_q_out.dtype() == torch::kFloat32 &&
                  b_q_out.is_contiguous() && b_q_out.dim() == 2 && b_q_out.size(0) == 16 && b_q_out.size(1) == out_dim,
              "fitq_encode_rows: b_q_out must be contiguous CUDA float32 [16, out]");
  TORCH_CHECK(words_out.is_cuda() && words_out.device() == rows.device() && words_out.dtype() == torch::kInt64 &&
                  words_out.is_contiguous() && words_out.dim() == 2 && words_out.size(0) == B && words_out.size(1) == W,
              "fitq_encode_rows: words_out must be contiguous CUDA int64 [out / 16, 8 * bits]");
  TORCH_CHECK(status_acc.is_cuda() && status_acc.device() == rows.device() && status_acc.dtype() == torch::kInt32 &&
                  status_acc.numel() >= 1,
              "fitq_encode_rows: status_acc must be a CUDA int32 tensor");
  const BeamArgs a = make_args(f_bits, sc, delta, K, fv, centre, unit);
  const at::cuda::OptionalCUDAGuard device_guard(rows.device());
  dispatch<true>(rows, rows.data_ptr<float>(), srow.data_ptr<float>(), out_dim, B, 64, (int)K, a, nullptr,
                 b_q_out.data_ptr<float>(), words_out.data_ptr<int64_t>(), status_acc.data_ptr<int>(), true);
}
