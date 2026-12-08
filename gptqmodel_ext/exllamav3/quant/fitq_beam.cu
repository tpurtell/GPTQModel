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
//      the K smallest (cost, u). A step whose hit count misses [K, buffer] is repeated with a corrected T.
// Both passes of the tail-biting rule run in one launch. Any step this kernel cannot settle exactly (heavy cost
// ties, a threshold that keeps missing) ends the tile with status FITQ_BEAM_RETRY and the caller encodes that
// tile with fitq_pmsplit.cu.
// #define FITQ_BEAM_DEBUG
#include <torch/torch.h>
#include "fitq_beam.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <map>
#include <mutex>
#include <utility>

namespace {

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NT = 512;
constexpr int NW = NT / 32;
constexpr int NBIN = 256;
constexpr int CAP = 128;      // symbols per warp list
constexpr int NPB = 64;       // bins of the threshold model
constexpr int TS = 16;        // beam states per evaluation task
constexpr int UNR = 1;        // list entries per lane and pass in the evaluation loop (2 and 4 were not faster)
constexpr int NMAX = 64;      // steps per tile
constexpr int CMAX = 45;      // largest coarse byte of a Q3 code
constexpr int ST_RETRY = -777777;
constexpr int ST_BAD = -999999;
constexpr float X_LIMIT = 1e15f;  // larger targets go to the fallback (error tables could reach inf)

// -DFITQ_BEAM_DEBUG: a tile that is left to the fallback reports where it stopped instead of ST_RETRY
#ifdef FITQ_BEAM_DEBUG
#define FITQ_BEAM_STATUS(pass) (-1000000 * (pass) - F->why)
#define STAT(i, v) do { if (threadIdx.x == 0) F->stat[i] += (v); } while (0)
#define STATW(i, v) do { if ((threadIdx.x & 31) == 0) atomicAdd(&F->stat[i], (v)); } while (0)
#define DIAG(i, v) do { if (threadIdx.x == 0) F->diag[i] = (v); } while (0)
#else
#define FITQ_BEAM_STATUS(pass) ST_RETRY
#define STAT(i, v) do { } while (0)
#define STATW(i, v) do { } while (0)
#define DIAG(i, v) do { } while (0)
#endif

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
  float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, ub;
  unsigned long long cut;
  unsigned long long wbest[16];
  int besti, o_state, fail, why;
  int rcp[36];
#ifdef FITQ_BEAM_DEBUG
  int stat[16];
  int diag[48];
#endif
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

// Shared memory layout for beams up to KM states: every offset is a compile-time constant.
template <int KM>
struct Lay {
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

// Threshold model. Per bin width d = D / 64: h01 / h23 = exact distributions of (e0 - min e0) + (e1 - min e1)
// and of lanes 2, 3 over the 4096^2 nibble patterns, HM = histogram of M - Mmin. The expected number of
// candidates below base + k d is 256 * cumsum(HM * h01 * h23)[k] / 4096^4. Leaves T (and the next D) in F.
// A heuristic only: every T that yields at least K distinct candidates gives the same beam.
__device__ __forceinline__ void predict_T(const Ctx c, int Kcur, float target) {
  Fixed* const F = c.F;
  const int tid = threadIdx.x;
  float* const P = reinterpret_cast<float*>(F->hist + 192);
  float* const Q = F->pq;
  for (int tries = 0; tries < 12; tries++) {
    STAT(3, 1);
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
    if (tid < NPB) {
      float s = 0.0f;
      for (int a = 0; a <= tid; a++) s += (float)F->hist[128 + a] * (float)(unsigned)F->hist[tid - a];
      P[tid] = s;
    }
    __syncthreads();
    if (tid < NPB) {
      float s = 0.0f;
      for (int a = 0; a <= tid; a++) s += P[a] * (float)(unsigned)F->hist[64 + tid - a];
      Q[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      const float thr = target * 1099511627776.0f;  // 2^48 / 256
      float cum = 0.0f;
      int k = NPB;
      for (int i = 0; i < NPB; i++) {
        cum += Q[i];
        if (cum >= thr) { k = i; break; }
      }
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
// (cost bits << 32) | (beam index << 8) | symbol. In mate mode a hit is kept only if no other state of its slot
// reaches the same u cheaper, so every u has at most one hit; otherwise dedup_hits sorts that out afterwards.
template <int KM>
__device__ __forceinline__ void eval_hits(const Ctx c, int Kcur, bool mate, uint32_t K0p, uint32_t K1p) {
  constexpr int BUF = Lay<KM>::BUF;
  Fixed* const F = c.F;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* const my_e = c.lst_e + wid * CAP;
  uint8_t* const my_s = c.lst_s + wid * CAP;
  const float T = F->T;
  const float em2 = F->em[2], em3 = F->em[3];
  const unsigned below = (1u << lane) - 1u;
  int nsup = 0;
#ifdef FITQ_BEAM_DEBUG
  int n_build = 0, n_eval = 0, n_emit = 0, n_run = 0;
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
#ifdef FITQ_BEAM_DEBUG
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
#ifdef FITQ_BEAM_DEBUG
          n_build++;
#endif
        } while (cch < 8 && L <= CAP - 32);
        // UNR list entries per lane and pass, stage by stage, so that their load / multiply chains overlap
        for (int e0i = 0; e0i < L; e0i += UNR * G) {
          uint32_t s_[UNR], cw_[UNR];
          float e_[UNR], cost_[UNR];
          bool v_[UNR];
          #pragma unroll
          for (int k = 0; k < UNR; k++) {
            const int ei = e0i + k * G + gi;
            v_[k] = ei < L;
            const int eic = v_[k] ? ei : 0;
            s_[k] = (uint32_t)my_s[eic];
            e_[k] = my_e[eic];
          }
          #pragma unroll
          for (int k = 0; k < UNR; k++) {
            const uint32_t x = hi | s_[k];
            cw_[k] = coarse_word(x * K0p, x * K1p);
          }
          #pragma unroll
          for (int k = 0; k < UNR; k++) e_[k] = e_[k] + F->tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
          #pragma unroll
          for (int k = 0; k < UNR; k++) cost_[k] = Mb + (e_[k] + F->tab_err[192u + (cw_[k] >> 24)]);
          bool anyh = false;
          #pragma unroll
          for (int k = 0; k < UNR; k++) {
            v_[k] = v_[k] && (cost_[k] < T);
            anyh = anyh || v_[k];
          }
#ifdef FITQ_BEAM_DEBUG
          n_eval++;
#endif
          if (__any_sync(FULL, anyh)) {
#ifdef FITQ_BEAM_DEBUG
            n_emit++;
#endif
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              bool hit = v_[k];
              const uint32_t s = s_[k];
              const float cost = cost_[k];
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
                      const float cm = Mm + (e_[k] + F->tab_err[192u + c3]);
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
  }
#ifdef FITQ_BEAM_DEBUG
  STATW(4, n_build); STATW(5, n_eval); STATW(6, n_emit); STATW(7, n_run);
#endif
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  __syncthreads();
}

// Mate mode: links the beam states that share g & 0xFFFF (they reach the same candidates) into rings, so that
// eval_hits can keep only the best state's hit of every u.
template <int KM>
__device__ __forceinline__ void build_rings(const Ctx c, int Kcur) {
  constexpr int HB = Lay<KM>::HB;
  constexpr int RB = Lay<KM>::RB;
  const int tid = threadIdx.x;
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
template <int KM>
__device__ __forceinline__ void dedup_hits(const Ctx c, int cnt) {
  constexpr int HS = Lay<KM>::BUF;
  constexpr int HB = Lay<KM>::HHB;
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
// the backtrack entries. Returns false when the edge of the selection cannot be settled here.
template <int KM>
__device__ __forceinline__ bool select_beam(const Ctx c, int cnt, int nu, uint32_t* __restrict__ bt_row) {
  constexpr int RMAX = Lay<KM>::RMAX;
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
  uint32_t edge_lo = 0u;
  int sh = 0;
  unsigned long long cut = ~0ull;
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
    if (umax <= edge_lo) {
      if (tid == 0) F->why = 10000;
      return false;
    }
    sh = hist_shift(umax - edge_lo + 1u);
    int need = K, m_eb = 0;
    int lvl = 0;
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
      if (wid == 0) {
        int acc = 0, ebl = NBIN - 1, prev = 0, meb = 0;
        for (int b0 = 0; b0 < NBIN; b0 += 32) {
          const int hv = F->hist[b0 + lane];
          int inc = hv;
          #pragma unroll
          for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(FULL, inc, off);
            if (lane >= off) inc += y;
          }
          const unsigned hb = __ballot_sync(FULL, acc + inc >= need);
          if (hb) {
            const int lhit = __ffs(hb) - 1;
            ebl = b0 + lhit;
            prev = acc + __shfl_sync(FULL, inc - hv, lhit);
            meb = __shfl_sync(FULL, hv, lhit);
            break;
          }
          acc += __shfl_sync(FULL, inc, 31);
        }
        if (lane == 0) {
          F->eb = ebl;
          F->prev_acc = prev;
          F->m_eb = meb;
          F->ecur = 0;
        }
      }
      __syncthreads();
      const uint32_t eb = (uint32_t)F->eb;
      m_eb = F->m_eb;   // not hist[eb]: the bins are cleared for the next level in this same interval
      need -= F->prev_acc;
      DIAG(20 + lvl * 5, (int)eb); DIAG(21 + lvl * 5, m_eb); DIAG(22 + lvl * 5, need); DIAG(23 + lvl * 5, F->prev_acc); DIAG(24 + lvl * 5, sh); lvl = (lvl + 1) & 3;
      edge_lo += eb << sh;
      if (m_eb == need || m_eb <= 64 || sh == 0) break;
      sh = (sh > 8) ? (sh - 8) : 0;
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
    }
    if (m_eb > need) {
      if (m_eb > 64) {
        if (tid == 0) F->why = 20000;
        return false;
      }
      unsigned long long* const edge = reinterpret_cast<unsigned long long*>(c.lst_e);
      #pragma unroll
      for (int r = 0; r < RMAX; r++) {
        if (kk[r] != ~0ull) {
          const uint32_t uc = (uint32_t)(kk[r] >> 32);
          if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
            const int pos = atomicAdd(&F->ecur, 1);
            edge[pos] = (kk[r] & 0xFFFFFFFF00000000ull) | (unsigned long long)hit_u(c.bG, (uint32_t)kk[r]);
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
  if (F->ecur != (all ? nu : K)) {
    if (tid == 0) F->why = 30000;
    DIAG(43, F->ecur); DIAG(44, nu); DIAG(45, cnt); DIAG(46, (int)edge_lo); DIAG(47, sh);
    return false;
  }
  return true;
}

// One pass of the beam search over n_loop steps from state st. Returns false on a step it cannot settle.
template <int KM>
__device__ __forceinline__ bool beam_steps(const Ctx c, const BeamArgs a, int n, int n_loop, int shift, int st,
                                           uint32_t* __restrict__ bt_tile) {
  constexpr int BUF = Lay<KM>::BUF;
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
    F->fail = 0;
    F->why = 0;
  }
  __syncthreads();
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
      int acc = 0;
      for (int b0 = 0; b0 < NBIN; b0 += 32) {
        const int cc = F->ccur[b0 + lane];
        int inc = cc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(FULL, inc, off);
          if (lane >= off) inc += y;
        }
        F->ccur[b0 + lane] = acc + (inc - cc);
        acc += __shfl_sync(FULL, inc, 31);
      }
    }
    __syncthreads();
    for (int j = tid; j < Kcur; j += NT) {
      const int pos = atomicAdd(&F->ccur[c.bG[j] & 0xFFu], 1);
      c.perm[pos] = (uint16_t)j;
    }
    __syncthreads();

    // 3..5. threshold, hits, selection. The step wants `want` distinct candidates. The model of predict_T counts
    // hits (a candidate reached by several beam states has several), and it is only a model, so its target is
    // want * rho / cal with two ratios measured on the last evaluation: rho = hits per distinct candidate,
    // cal = hits found per hit asked for. Normal mode stores every hit and deduplicates afterwards; when that
    // would not fit the buffer, mate mode deduplicates while evaluating. A missed threshold repeats the step.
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
        build_rings<KM>(c, Kcur);
        rings = true;
        STAT(2, 1);
      }
      if (!all_fit) predict_T(c, Kcur, ptarget);
      if (tid == 0) {
        F->cnt = 0;
        F->next = 0;
        F->nsup = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
      }
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
      if (F->fail) {
        if (tid == 0) F->why = 1000 + t;
        return false;
      }
      eval_hits<KM>(c, Kcur, mate, K0p, K1p);
      cnt = F->cnt;
      const int raw = mate ? cnt + F->nsup : cnt;
      DIAG(attempt * 3 + 0, cnt); DIAG(attempt * 3 + 1, (int)((F->T - F->base) * 1e6f)); DIAG(attempt * 3 + 2, mate ? 1 : 0); DIAG(40, Kcur);
      if (cnt > BUF) {
        STAT(10, 1);
        if (all_fit) {
          if (tid == 0) F->why = 2000 + t;
          return false;
        }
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
        dedup_hits<KM>(c, cnt);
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
      STAT(11, 1);
      if (tid == 0) F->T_lo = F->T;
      ptarget = fminf(fmaxf(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
      __syncthreads();
    }
    if (!done || nu <= 0) {
      if (tid == 0) F->why = 3000 + t;
      return false;
    }
    STAT(9, nu);
    STAT(8, (int)(rho * (float)nu));
    if (!select_beam<KM>(c, cnt, nu, bt_tile + (size_t)t * (size_t)K)) {
      if (tid == 0) F->why += 4000 + t;
      return false;
    }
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

template <int KM>
__global__ void __launch_bounds__(NT, 2) fitq_beam_kernel(
    const float* __restrict__ X, int B, int n, int K, BeamArgs a,
    uint32_t* __restrict__ bt_tbl,
    int64_t* __restrict__ states_out, int* __restrict__ status_out) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Ctx c;
  c.F = reinterpret_cast<Fixed*>(smem_raw);
  c.xs = reinterpret_cast<float*>(smem_raw + Lay<KM>::xs);
  c.bG = reinterpret_cast<uint32_t*>(smem_raw + Lay<KM>::bG);
  c.bM = reinterpret_cast<float*>(smem_raw + Lay<KM>::bM);
  c.buf = reinterpret_cast<unsigned long long*>(smem_raw + Lay<KM>::buf);
  c.head = reinterpret_cast<int*>(smem_raw + Lay<KM>::head);
  c.ring = reinterpret_cast<uint16_t*>(smem_raw + Lay<KM>::ring);
  c.hhead = reinterpret_cast<int*>(smem_raw + Lay<KM>::lst_e);
  c.nxt = reinterpret_cast<uint16_t*>(smem_raw + Lay<KM>::head);
  c.perm = reinterpret_cast<uint16_t*>(smem_raw + Lay<KM>::perm);
  c.lst_e = reinterpret_cast<float*>(smem_raw + Lay<KM>::lst_e);
  c.lst_s = reinterpret_cast<uint8_t*>(smem_raw + Lay<KM>::lst_s);
  c.K = K;
  Fixed* const F = c.F;

  int bad_x = 0;
  for (int i = tid; i < n * 4; i += NT) {
    const float xv = X[(size_t)b * (size_t)(n * 4) + i];
    c.xs[i] = xv;
    if (!isfinite(xv)) bad_x |= 1;
    else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
  }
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
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
#ifdef FITQ_BEAM_DEBUG
  if (tid < 16) F->stat[tid] = 0;
#endif
  __syncthreads();
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0 && bad_x) atomicOr(&F->flag, bad_x);
  __syncthreads();
  if (F->flag) {
    if (tid == 0) status_out[b] = (F->flag & 1) ? ST_BAD : ST_RETRY;
    return;
  }

  uint32_t* const bt_tile = bt_tbl + (size_t)b * (size_t)n * (size_t)K;
  uint32_t* const us = reinterpret_cast<uint32_t*>(c.buf);
  uint8_t* const syms = reinterpret_cast<uint8_t*>(c.buf) + 1024;
  const int h = n / 2;
  const int nf = 1 << a.f_bits;

  // pass 0: targets rolled by n / 2, start in group 0, free end; only the group entering rolled step h is used.
  // pass 1: start and end in that group; the last four steps are closed in one search (three symbols are fixed).
  for (int pass = 0; pass < 2; pass++) {
    const int st = F->o_state;
    if (!beam_steps<KM>(c, a, n, pass ? n - 4 : n, pass ? 0 : n - h, st, bt_tile)) {
      __syncthreads();
      if (tid == 0) status_out[b] = FITQ_BEAM_STATUS(pass + 1);
#ifdef FITQ_BEAM_DEBUG
      if (tid < 48) bt_tile[(size_t)(n - 1) * K + 16 + tid] = (uint32_t)F->diag[tid];
#endif
      return;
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
    }
    else
    {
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
        STATW(12, 1);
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
      if (F->flag) {
        if (tid == 0) status_out[b] = ST_RETRY;
        return;
      }
    }

  }
  const int st = F->o_state;

  // states and fine nibbles (as in fitq_pmsplit.cu)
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
    }
    states_out[(size_t)b * (size_t)n + (size_t)t] =
        (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
  }
  if (tid == 0) status_out[b] = 0;
#ifdef FITQ_BEAM_DEBUG
  if (tid < 16) bt_tile[(size_t)(n - 1) * K + tid] = (uint32_t)F->stat[tid];
#endif
}

std::mutex g_mu;
std::map<std::pair<int, int>, int> g_smem_set;

template <int KM>
void launch(int dev, cudaStream_t stream, const at::Tensor& X, int B, int n, int K, const BeamArgs& a,
            uint32_t* bt_p, int64_t* states_p, int* status_p) {
  const int smem = Lay<KM>::total;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_smem_set.count({dev, KM})) {
      int max_smem = 0;
      cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      TORCH_CHECK(smem <= max_smem, "fitq_encode_tiles: required shared memory exceeds the device limit");
      cudaError_t e = cudaFuncSetAttribute(fitq_beam_kernel<KM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (e == cudaSuccess) {
        e = cudaFuncSetAttribute(fitq_beam_kernel<KM>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 (int)cudaSharedmemCarveoutMaxShared);
      }
      if (e != cudaSuccess) (void)cudaGetLastError();
      TORCH_CHECK(e == cudaSuccess, "fitq_encode_tiles: shared memory setup failed (", cudaGetErrorString(e), ")");
      g_smem_set[{dev, KM}] = smem;
    }
  }
  fitq_beam_kernel<KM><<<B, NT, smem, stream>>>(X.data_ptr<float>(), B, n, K, a, bt_p, states_p, status_p);
}

}  // namespace

std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre, double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_encode_tiles: X must be a non-empty CUDA float32 [B, n, 4]");
  const int B = (int)X.size(0);
  const int n = (int)X.size(1);
  TORCH_CHECK(n >= 8 && n <= NMAX && (n & 3) == 0, "fitq_encode_tiles: n must be a multiple of 4 in 8..64");
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "fitq_encode_tiles: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "fitq_encode_tiles: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64,
              "fitq_encode_tiles: fv must hold 8 int64 constants (K0[0..3], K1[0..3])");
  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  torch::Tensor fv_cpu = fv.to(torch::kCPU).contiguous();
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

  const int dev = X.get_device();
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto bt = torch::empty({B, n, K}, opts_i32);
  auto states = torch::zeros({B, n}, opts_i64);
  auto status = torch::full({B}, ST_RETRY, opts_i32);
  auto Xc = X.contiguous();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  uint32_t* bt_p = reinterpret_cast<uint32_t*>(bt.data_ptr<int>());
  if (K <= 1024) {
    launch<1024>(dev, stream, Xc, B, n, (int)K, a, bt_p, states.data_ptr<int64_t>(), status.data_ptr<int>());
  } else {
    launch<2048>(dev, stream, Xc, B, n, (int)K, a, bt_p, states.data_ptr<int64_t>(), status.data_ptr<int>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#ifdef FITQ_BEAM_DEBUG
  return {states, status, bt};
#else
  return {states, status};
#endif
}
