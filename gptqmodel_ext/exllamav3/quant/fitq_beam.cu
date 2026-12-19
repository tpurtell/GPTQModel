// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Round-2 fused class-list beam encoder for the FITQ Q3 split-trellis code t4 and the Q4
// one (q4k6): L = 32, kS_c = 8, 4 values/step. Produces bit-identical states and packed LDLQ tensors to the
// vendored fitq_pmsplit.cu kernel across SM120 and SM121. The search is the same for both value functions;
// `Coarse<QM>` holds all that depends on them, and the Q4 tables and constants are derived there from the function.
//
// Credits / provenance of ideas combined and extended here:
//   - FITQ by Morrowmake (Apache-2.0): the value function of the 6-bit Q4 code and the layout of its cost tables
//     (`c_c0_cnt_q4`, `c_sym_c0_q4`, `c_sym_rank_q4`). Changed here: recomputed from the value function, with halved
//     pair weights (`c_n4`), behind `Coarse<QM>` so that the Q3 search of this file runs both.
//   - Entrant A (eeacd5afa): class-bucketing by (g & 0xFF), two-lane bound symbol lists,
//     2-lane convolution threshold prediction, unsorted beam + 256-bin cost-histogram selection,
//     both tail-biting passes in one launch.
//   - Entrant B (9cafd197a): byte-3-only coarse evaluation across shared-slot mates.
//   - Entrant C R1 (bbe64898e): zero-sync fused LDLQ block quantizer (direct rows -> b_q, diff,
//     and MC trellis words), stream-keyed resident backtrack workspace pool, thread-safe caches.
//   - New R2 structural optimizations:
//     * Zero-register compile-time SMEM addressing + `__grid_constant__` BeamArgs/KernelIO
//       (eliminates A's 112-byte local-memory stack frame -> 0 bytes stack, 0 bytes spill).
//     * Adaptive CTA geometry by (K, B, sm_count):
//         - K <= 1024 & B <= sm_count: NT=1024 (1 block/SM, 2x active warps/tile on maxq B=128!)
//         - K <= 1024 & B >  sm_count: NT=512  (2 blocks/SM, 1024 threads/SM, hides barriers)
//         - K >  1024 (e.g. K=2048):   NT=1024 (1 block/SM, 2x occupancy vs 512 -> ~1.4x speedup)
//     * Persistent-CTA dynamic tile queue + bounded stream-keyed resident `bt` pool for B > nres
//       (eliminates 18 GiB batch allocation and wave-tail imbalance across 73,728-tile layers).
//     * TS=32 warp tasking with 6-instruction in-warp dead-state compaction (M + em_sum < T via
//       `__ballot_sync`/`__fns`/`__shfl_sync`), optimal `16 / 8 / rem` sub-run tiling (~98% lane
//       utilization), UNR=2 pipelined inner loop (0 spills), coalesced `e0s` + `c1`-only list build.
//     * Read-only L1 (`__ldg`) compile-time `c_c0_cnt`/`c_sym_c0`/`c_sym_rank`/`c_n3` tables
//       (zero `__constant__` divergence serialization, eliminates 512 SMEM atomics + 1 sync/step).
//     * Division-free 2-lane `predict_T` with 4-thread-per-bin parallel `P` + single-warp `Q` scan.
//     * Singleton-bucket skip + fused min/max in `dedup_and_minmax`, exact Phase-2 24-bit `u`
//       histogram in `select_beam` (resolves heavy cost ties in-kernel with zero fallback tiles).
//     * Precomputed step-63 `e3_sym[256]` + tight `em_r3` + two-tier `M` pass in pass-2 close.
//     * Folded `isfinite(b_q)` status into `status_acc` in fused LDLQ (1 single sync per projection).

#include <torch/torch.h>
#include "fitq_beam.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace {

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NBIN = 256;
constexpr int NPB = 64;
constexpr int NMAX = 64;
constexpr float X_LIMIT = 1e15f;

// Uniform warp-broadcast reciprocals in __constant__ memory; divergent per-lane lookup tables in
// read-only global memory (__device__ const, loaded via __ldg -> L1 read-only cache, 0 serialization,
// 0 SMEM, 100% GIL=0 multi-thread safe).
static __device__ __constant__ uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};
static __device__ const uint8_t c_n3[48] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136,
    150, 162, 172, 180, 186, 190, 192, 192, 190, 186, 180, 172, 162, 150, 136, 120,
    105, 91, 78, 66, 55, 45, 36, 28, 21, 15, 10, 6, 3, 1, 0, 0
};
static __device__ const uint8_t c_c0_cnt[4][48] = {
    {1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 9, 9, 9, 9, 6, 6, 6, 6, 3, 3, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 5, 5, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 10, 10, 10, 10, 8, 8, 7, 7, 5, 5, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
};
static __device__ const uint8_t c_sym_c0[4][256] = {
    {0, 25, 18, 27, 20, 29, 23, 32, 25, 18, 27, 5, 30, 23, 32, 25, 3, 12, 21, 30, 23, 32, 10, 35, 28, 21, 30, 8, 17, 26, 35, 28, 6, 15, 8, 33, 26, 35, 13, 22, 31, 24, 33, 11, 20, 13, 38, 31, 9, 18, 11, 20, 29, 38, 16, 25, 18, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 23, 16, 41, 19, 28, 21, 14, 39, 17, 26, 19, 28, 21, 15, 24, 17, 26, 19, 28, 22, 31, 24, 17, 26, 4, 29, 22, 31, 24, 2, 27, 20, 29, 22, 31, 9, 34, 27, 20, 29, 7, 16, 25, 34, 27, 5, 14, 23, 32, 25, 34, 12, 21, 30, 23, 32, 10, 19, 12, 37, 30, 8, 17, 10, 35, 28, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 33, 11, 20, 13, 22, 31, 40, 18, 27, 20, 13, 38, 16, 25, 18, 27, 20, 14, 23, 16, 25, 18, 43, 21, 30, 23, 16, 25, 19, 28, 21, 30, 23, 1, 26, 19, 28, 21, 30, 8, 33, 26, 19, 28, 6, 31, 24, 33, 26, 4, 13, 22, 31, 24, 33, 11, 20, 29, 22, 31, 9, 18, 27, 36, 29, 7, 16, 9, 34, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 39, 32, 10, 19, 12, 21, 30, 39, 17, 26, 19, 12, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 17, 42, 20, 29, 22, 15, 24, 18, 27, 20, 29, 22},
    {0, 33, 35, 21, 38, 24, 26, 27, 29, 31, 32, 34, 20, 37, 23, 25, 11, 28, 30, 16, 33, 19, 21, 22, 24, 26, 27, 29, 15, 32, 18, 20, 6, 23, 25, 11, 28, 14, 16, 17, 19, 21, 22, 24, 10, 27, 13, 15, 1, 18, 20, 6, 39, 25, 27, 28, 30, 32, 33, 35, 21, 38, 24, 26, 12, 29, 31, 17, 34, 20, 22, 23, 25, 27, 28, 30, 16, 33, 19, 21, 7, 24, 26, 12, 29, 15, 17, 18, 20, 22, 23, 25, 11, 28, 14, 16, 2, 19, 21, 7, 24, 10, 12, 29, 31, 33, 34, 36, 22, 39, 25, 27, 13, 30, 32, 18, 35, 21, 23, 24, 26, 28, 29, 31, 17, 34, 20, 22, 8, 25, 27, 13, 30, 16, 18, 19, 21, 23, 24, 26, 12, 29, 15, 17, 3, 20, 22, 8, 25, 11, 13, 14, 16, 18, 35, 37, 23, 40, 26, 28, 14, 31, 33, 19, 36, 22, 24, 25, 27, 29, 30, 32, 18, 35, 21, 23, 9, 26, 28, 14, 31, 17, 19, 20, 22, 24, 25, 27, 13, 30, 16, 18, 4, 21, 23, 9, 26, 12, 14, 15, 17, 19, 20, 22, 8, 41, 27, 29, 15, 32, 34, 20, 37, 23, 25, 26, 28, 30, 31, 33, 19, 36, 22, 24, 10, 27, 29, 15, 32, 18, 20, 21, 23, 25, 26, 28, 14, 31, 17, 19, 5, 22, 24, 10, 27, 13, 15, 16, 18, 20, 21, 23, 9, 26, 12, 14},
    {0, 20, 25, 30, 19, 24, 28, 17, 22, 27, 16, 36, 25, 14, 19, 24, 13, 33, 22, 27, 16, 21, 41, 14, 19, 24, 13, 33, 38, 11, 16, 21, 10, 30, 35, 24, 13, 18, 38, 27, 16, 21, 10, 30, 35, 24, 13, 18, 7, 27, 32, 37, 10, 15, 35, 24, 29, 18, 7, 27, 32, 21, 26, 15, 4, 24, 29, 34, 23, 12, 32, 21, 26, 31, 4, 24, 29, 18, 23, 28, 1, 21, 26, 31, 20, 25, 29, 18, 23, 28, 17, 37, 26, 15, 20, 25, 14, 18, 23, 28, 17, 22, 42, 15, 20, 25, 14, 34, 39, 12, 17, 22, 11, 31, 20, 25, 14, 19, 39, 28, 17, 22, 11, 31, 36, 25, 14, 19, 8, 28, 33, 22, 11, 16, 36, 25, 30, 19, 8, 28, 33, 22, 27, 16, 5, 25, 30, 35, 8, 13, 33, 22, 27, 32, 5, 25, 30, 19, 24, 29, 2, 22, 27, 32, 21, 10, 30, 19, 24, 29, 18, 22, 27, 16, 21, 26, 15, 19, 24, 29, 18, 23, 43, 16, 21, 26, 15, 35, 24, 13, 18, 23, 12, 32, 21, 26, 15, 20, 40, 29, 18, 23, 12, 32, 37, 10, 15, 20, 9, 29, 34, 23, 12, 17, 37, 26, 31, 20, 9, 29, 34, 23, 12, 17, 6, 26, 31, 36, 9, 14, 34, 23, 28, 33, 6, 26, 31, 20, 25, 14, 3, 23, 28, 33, 22, 11, 31, 20, 25, 30, 19, 23, 28, 17, 22, 27},
    {0, 12, 24, 20, 32, 28, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 3, 15, 27, 23, 35, 31, 12, 8, 20, 32, 28, 25, 21, 33, 13, 25, 6, 18, 30, 26, 38, 18, 15, 11, 23, 35, 31, 28, 8, 20, 16, 28, 9, 21, 33, 29, 25, 21, 18, 14, 26, 38, 34, 15, 11, 23, 19, 31, 12, 24, 20, 16, 28, 24, 21, 17, 29, 41, 21, 18, 14, 26, 22, 34, 15, 11, 23, 19, 31, 27, 24, 20, 16, 28, 24, 21, 17, 29, 25, 37, 2, 14, 26, 22, 34, 30, 27, 7, 19, 31, 27, 24, 20, 32, 12, 24, 5, 17, 29, 25, 37, 33, 14, 10, 22, 34, 30, 27, 23, 19, 15, 27, 8, 20, 32, 28, 24, 20, 17, 13, 25, 37, 33, 14, 10, 22, 18, 30, 11, 23, 35, 15, 27, 23, 20, 16, 28, 40, 20, 17, 13, 25, 21, 33, 14, 10, 22, 18, 30, 26, 23, 19, 31, 27, 23, 20, 16, 28, 24, 36, 1, 13, 25, 21, 33, 29, 26, 6, 18, 30, 26, 23, 19, 31, 27, 23, 4, 16, 28, 24, 36, 32, 13, 9, 21, 33, 29, 26, 22, 18, 14, 26, 7, 19, 31, 27, 39, 19, 16, 12, 24, 36, 32, 29, 9, 21, 17, 29, 10, 22, 34, 14, 26, 22, 19, 15, 27, 39, 35, 16, 12, 24, 20, 32, 13, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 19, 15, 27, 23, 35},
};
static __device__ const uint8_t c_sym_rank[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 0, 1, 2, 2, 0, 0, 0, 1, 2, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 1, 0, 3, 3, 2, 0, 0, 3, 1, 4, 0, 1, 2, 1, 4, 2, 0, 0, 2, 3, 2, 0, 1, 2, 1, 3, 4, 1, 1, 2, 3, 2, 4, 1, 2, 2, 3, 4, 0, 2, 2, 3, 3, 0, 3, 3, 3, 3, 4, 1, 1, 4, 4, 4, 0, 3, 5, 2, 5, 1, 3, 5, 3, 6, 3, 2, 5, 3, 6, 4, 1, 3, 3, 0, 4, 2, 4, 2, 3, 5, 1, 2, 4, 5, 5, 4, 2, 4, 3, 5, 2, 2, 5, 3, 5, 5, 0, 4, 6, 6, 4, 2, 4, 7, 5, 7, 7, 4, 7, 5, 8, 6, 0, 6, 5, 8, 6, 9, 4, 6, 7, 6, 9, 0, 6, 5, 7, 8, 7, 3, 3, 7, 6, 8, 1, 6, 6, 4, 8, 1, 5, 6, 7, 7, 5, 3, 8, 5, 7, 8, 2, 7, 8, 1, 6, 1, 7, 3, 4, 9, 2, 5, 10, 8, 10, 5, 4, 9, 6, 1, 5, 3, 7, 5, 10, 8, 2, 6, 9, 8, 6, 2, 4, 8, 7, 10, 5, 6, 8, 5, 9, 8, 0, 9, 7, 9, 6, 10, 8, 10, 10, 8, 10},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 1, 2, 1, 0, 2, 3, 2, 1, 2, 2, 1, 3, 1, 3, 2, 0, 2, 1, 1, 1, 3, 2, 2, 3, 4, 3, 2, 2, 3, 2, 4, 0, 4, 3, 1, 3, 2, 2, 2, 4, 3, 3, 4, 2, 4, 1, 3, 0, 3, 5, 1, 5, 1, 2, 4, 2, 4, 2, 0, 4, 1, 5, 5, 1, 3, 3, 3, 2, 6, 4, 6, 4, 5, 5, 3, 3, 3, 5, 5, 0, 6, 6, 2, 4, 4, 4, 4, 7, 5, 7, 5, 3, 6, 3, 4, 0, 6, 6, 1, 7, 3, 3, 2, 5, 5, 3, 1, 6, 0, 6, 6, 3, 4, 5, 5, 1, 7, 8, 8, 7, 7, 5, 4, 6, 4, 8, 7, 0, 7, 7, 4, 5, 5, 6, 7, 8, 9, 9, 8, 4, 6, 6, 7, 0, 9, 8, 1, 8, 4, 5, 4, 6, 7, 8, 9, 2, 0, 9, 8, 5, 5, 4, 9, 2, 9, 10, 9, 8, 7, 6, 6, 8, 2, 10, 10, 2, 10, 9, 6, 6, 8, 10, 10, 10, 11, 10, 9, 6, 7, 7, 9, 0, 11, 11, 3, 11, 5, 7, 7, 9, 11, 11, 11, 2, 11, 5, 7},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 0, 0, 2, 1, 0, 1, 0, 3, 2, 0, 1, 2, 3, 2, 1, 2, 1, 4, 3, 1, 0, 3, 0, 0, 2, 0, 2, 5, 0, 2, 1, 4, 1, 3, 0, 1, 0, 6, 1, 0, 0, 0, 2, 4, 1, 0, 1, 7, 2, 3, 1, 1, 0, 5, 2, 1, 1, 2, 3, 4, 2, 2, 1, 1, 3, 2, 2, 3, 2, 5, 3, 3, 2, 2, 0, 3, 3, 4, 3, 1, 0, 1, 3, 3, 1, 2, 4, 5, 4, 3, 1, 4, 4, 4, 2, 3, 1, 6, 5, 4, 0, 5, 2, 5, 3, 4, 2, 7, 3, 5, 1, 6, 3, 6, 5, 5, 0, 8, 4, 3, 2, 4, 4, 7, 6, 3, 1, 9, 5, 6, 8, 4, 0, 8, 7, 4, 6, 3, 6, 7, 9, 5, 6, 9, 8, 6, 7, 4, 4, 8, 10, 6, 7, 4, 0, 7, 8, 5, 5, 4, 11, 5, 8, 5, 2, 5, 9, 6, 6, 5, 0, 7, 9, 6, 3, 6, 2, 4, 7, 6, 0, 8, 2, 7, 4, 5, 3, 7, 4, 7, 1, 9, 3, 8, 5, 6, 0, 8, 5, 3, 2, 6, 4, 9, 7, 5, 1, 9, 6, 8, 10, 7, 0, 10, 8, 6, 10, 4, 7, 9, 11, 7, 9, 11, 9, 7, 11, 9},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 1, 0, 0, 3, 0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 1, 2, 1, 2, 0, 3, 0, 2, 1, 1, 4, 3, 3, 0, 2, 1, 0, 2, 1, 2, 0, 2, 2, 1, 3, 1, 4, 2, 4, 1, 2, 0, 5, 4, 1, 3, 2, 1, 3, 2, 3, 1, 3, 1, 3, 4, 2, 5, 4, 6, 2, 3, 5, 0, 0, 2, 4, 3, 2, 2, 2, 0, 2, 4, 3, 5, 5, 2, 3, 6, 0, 3, 4, 6, 1, 2, 3, 0, 4, 3, 3, 4, 4, 3, 4, 5, 2, 6, 3, 6, 7, 7, 4, 1, 7, 2, 3, 4, 1, 5, 5, 4, 3, 5, 2, 5, 6, 6, 8, 3, 7, 0, 9, 5, 2, 8, 7, 4, 5, 2, 6, 6, 5, 5, 7, 4, 5, 7, 8, 10, 4, 8, 8, 0, 0, 3, 9, 8, 5, 5, 6, 1, 7, 6, 7, 9, 5, 6, 8, 10, 0, 5, 9, 9, 1, 4, 4, 1, 9, 6, 6, 8, 7, 8, 6, 9, 1, 6, 7, 9, 0, 7, 6, 4, 10, 2, 5, 7, 2, 10, 6, 8, 3, 8, 4, 7, 10, 9, 8, 6, 10, 1, 3, 7, 5, 11, 11, 6, 5, 10, 11, 7, 9, 11, 10, 9, 7, 11, 11, 9, 7, 11, 11, 4},
};

// The same four tables for Q4 (fitq_q4k6), derived from its value function c = lo(a) + hi(a) + lo(b) + hi(b), where
// a, b are byte v of x * K0[ph] and x * K1[ph] and lo, hi their nibbles; so c is in 0..4*15 = 0..60.
//   - n(c) = the number of nibble quadruples with sum c (total 16^4 = 2^16), the distribution of c over uniform bytes.
//     c_n4 = ceil(n / 2), total 32776: predict_T adds products of two entries into one 32-bit bin, at most
//     32776^2 < 2^31. Only predict_T's guess of the threshold uses it; a wrong guess costs a retry, never a result.
//   - Byte 0 of a product depends only on byte 0 of x. c_sym_c0_q4[ph][s] is c of lane 0 for low state byte s,
//     c_c0_cnt_q4[ph][c] the number of s with that c, c_sym_rank_q4[ph][s] the number of smaller s with the same c
//     (the position of s in a counting sort by c).
static __device__ const uint16_t c_n4[64] = {
    1, 2, 5, 10, 18, 28, 42, 60, 83, 110, 143, 182, 228, 280, 340, 408,
    483, 562, 645, 730, 816, 900, 982, 1060, 1133, 1198, 1255, 1302, 1338, 1360, 1368, 1360,
    1338, 1302, 1255, 1198, 1133, 1060, 982, 900, 816, 730, 645, 562, 483, 408, 340, 280,
    228, 182, 143, 110, 83, 60, 42, 28, 18, 10, 5, 2, 1, 0, 0, 0
};
static __device__ const uint8_t c_c0_cnt_q4[4][64] = {
    {1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 2, 0, 4, 2, 4, 1, 7, 4, 7, 2, 11, 5, 9, 4, 13, 7, 10, 6, 13, 6, 12, 6, 12, 6, 12, 6, 10, 7, 11, 4, 9, 5, 8, 2, 7, 4, 4, 1, 4, 2, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 2, 0, 1, 1, 1, 1, 5, 0, 4, 3, 3, 3, 9, 2, 8, 7, 6, 6, 13, 4, 13, 9, 8, 9, 14, 6, 14, 9, 8, 9, 12, 4, 12, 6, 5, 7, 6, 2, 7, 3, 2, 3, 2, 0, 3, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 2, 1, 3, 3, 4, 3, 3, 4, 6, 5, 5, 6, 8, 8, 9, 9, 10, 10, 9, 9, 10, 10, 10, 9, 8, 10, 10, 9, 8, 8, 6, 6, 4, 5, 4, 4, 2, 3, 2, 3, 2, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 2, 3, 2, 3, 2, 4, 5, 7, 4, 9, 6, 10, 6, 10, 9, 11, 7, 13, 9, 14, 9, 13, 7, 11, 8, 10, 5, 10, 5, 9, 2, 7, 3, 4, 1, 3, 0, 3, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};
static __device__ const uint8_t c_sym_c0_q4[4][256] = {
    {0, 34, 21, 39, 26, 44, 32, 34, 37, 24, 42, 14, 32, 35, 37, 40, 12, 14, 33, 35, 38, 40, 12, 46, 33, 36, 38, 10, 28, 31, 49, 36, 8, 26, 13, 47, 34, 36, 24, 26, 45, 32, 34, 22, 24, 27, 45, 32, 20, 22, 25, 27, 30, 48, 20, 38, 25, 28, 46, 18, 36, 23, 25, 44, 16, 34, 21, 23, 26, 44, 32, 34, 21, 24, 42, 30, 32, 19, 37, 24, 28, 30, 17, 35, 22, 40, 28, 46, 33, 20, 38, 10, 44, 31, 33, 36, 8, 42, 29, 31, 34, 36, 24, 42, 29, 32, 34, 22, 24, 27, 45, 32, 20, 22, 25, 43, 30, 48, 20, 22, 41, 28, 46, 18, 20, 23, 41, 44, 16, 18, 21, 39, 42, 44, 16, 34, 21, 40, 42, 14, 32, 19, 37, 40, 12, 30, 17, 35, 38, 40, 28, 30, 33, 20, 38, 26, 28, 31, 33, 20, 24, 26, 29, 31, 18, 52, 24, 42, 29, 16, 34, 22, 40, 27, 45, 32, 4, 38, 25, 43, 30, 32, 20, 38, 41, 28, 30, 18, 36, 39, 41, 28, 16, 18, 37, 39, 26, 44, 16, 34, 37, 24, 42, 14, 32, 35, 37, 40, 12, 30, 17, 35, 38, 40, 28, 30, 17, 36, 38, 26, 28, 15, 49, 36, 24, 26, 13, 31, 34, 52, 24, 26, 29, 16, 50, 22, 24, 27, 29, 48, 20, 22, 25, 27, 30, 48, 20, 38, 25, 28, 30, 18, 36, 23, 41, 28},
    {0, 47, 47, 32, 47, 32, 32, 32, 32, 32, 32, 48, 33, 48, 33, 33, 18, 33, 33, 18, 33, 34, 34, 34, 34, 34, 34, 34, 19, 34, 19, 35, 20, 35, 35, 20, 35, 20, 20, 20, 20, 36, 36, 36, 21, 36, 21, 21, 6, 21, 21, 6, 53, 38, 38, 38, 38, 38, 38, 38, 23, 38, 39, 39, 24, 39, 39, 24, 39, 24, 24, 24, 40, 40, 40, 40, 25, 40, 25, 25, 10, 25, 41, 26, 41, 26, 26, 26, 26, 26, 26, 26, 11, 42, 27, 27, 12, 27, 27, 12, 27, 12, 12, 44, 44, 44, 44, 44, 29, 44, 29, 29, 14, 45, 45, 30, 45, 30, 30, 30, 30, 30, 30, 46, 31, 46, 31, 31, 16, 31, 31, 16, 31, 16, 32, 32, 32, 32, 32, 32, 17, 32, 17, 17, 18, 33, 33, 18, 33, 18, 18, 18, 18, 18, 50, 50, 35, 50, 35, 35, 20, 35, 35, 20, 51, 36, 36, 36, 36, 36, 36, 36, 21, 36, 21, 37, 22, 37, 37, 22, 37, 22, 22, 22, 22, 38, 38, 38, 23, 38, 23, 23, 8, 23, 23, 24, 39, 24, 24, 24, 24, 24, 24, 24, 9, 56, 41, 41, 26, 41, 41, 26, 41, 26, 26, 26, 42, 42, 42, 42, 27, 42, 27, 27, 12, 27, 43, 28, 43, 28, 28, 28, 28, 28, 28, 28, 29, 44, 29, 29, 14, 29, 29, 14, 29, 14, 30, 30, 30, 30, 30, 30, 15, 30, 15, 15},
    {0, 30, 29, 44, 28, 27, 41, 25, 24, 39, 23, 37, 36, 20, 19, 34, 18, 48, 31, 30, 30, 29, 43, 27, 26, 25, 25, 39, 38, 22, 21, 36, 20, 34, 49, 32, 16, 31, 45, 29, 28, 27, 11, 41, 40, 24, 23, 22, 22, 36, 35, 50, 18, 17, 47, 31, 30, 29, 13, 27, 42, 26, 41, 24, 8, 38, 37, 36, 36, 19, 33, 33, 32, 31, 15, 29, 44, 28, 27, 42, 10, 24, 39, 38, 22, 37, 35, 19, 34, 33, 17, 47, 30, 30, 29, 28, 28, 26, 25, 40, 24, 23, 53, 21, 20, 35, 19, 49, 48, 16, 31, 30, 14, 44, 27, 26, 26, 25, 39, 39, 22, 37, 21, 35, 50, 34, 17, 32, 16, 30, 45, 28, 12, 27, 41, 25, 40, 23, 23, 37, 36, 36, 35, 18, 18, 32, 31, 46, 14, 13, 43, 27, 42, 41, 9, 39, 38, 22, 37, 36, 4, 34, 33, 32, 32, 15, 45, 29, 28, 43, 27, 25, 40, 24, 23, 38, 22, 20, 35, 34, 18, 33, 47, 31, 30, 29, 29, 43, 26, 26, 25, 24, 24, 38, 21, 36, 20, 35, 49, 33, 32, 31, 15, 45, 44, 12, 27, 26, 10, 40, 39, 38, 22, 21, 51, 35, 34, 33, 17, 31, 46, 30, 13, 28, 12, 26, 41, 40, 24, 23, 37, 37, 36, 35, 19, 33, 32, 32, 31, 14, 14, 28, 43, 42, 26, 25, 39, 23, 38, 37, 21, 35, 34, 18, 33, 32},
    {0, 15, 30, 30, 45, 29, 29, 29, 28, 43, 27, 27, 27, 42, 26, 25, 10, 25, 40, 24, 39, 39, 23, 23, 22, 37, 37, 37, 21, 36, 20, 35, 20, 19, 34, 34, 49, 33, 17, 17, 32, 47, 31, 31, 15, 30, 30, 29, 14, 29, 44, 44, 27, 27, 27, 27, 26, 41, 41, 25, 25, 24, 24, 39, 24, 39, 22, 22, 37, 37, 21, 21, 36, 51, 35, 19, 19, 34, 34, 49, 18, 17, 32, 32, 31, 31, 31, 31, 30, 29, 29, 29, 29, 44, 28, 43, 12, 27, 26, 26, 41, 41, 41, 9, 24, 39, 39, 39, 23, 38, 22, 37, 6, 21, 36, 36, 51, 35, 19, 19, 34, 49, 33, 33, 33, 32, 16, 31, 16, 31, 46, 30, 29, 29, 29, 13, 28, 43, 43, 27, 11, 26, 26, 41, 26, 25, 40, 24, 39, 23, 23, 23, 38, 53, 21, 21, 21, 36, 36, 35, 20, 19, 34, 18, 33, 33, 33, 33, 32, 31, 31, 31, 31, 30, 30, 45, 14, 13, 28, 28, 43, 43, 27, 11, 26, 41, 41, 25, 25, 40, 40, 23, 8, 23, 38, 38, 37, 37, 21, 21, 36, 35, 35, 35, 35, 18, 18, 33, 18, 33, 32, 32, 47, 31, 31, 15, 30, 45, 45, 29, 13, 28, 28, 43, 12, 27, 42, 26, 41, 25, 25, 25, 40, 39, 39, 23, 23, 38, 22, 37, 22, 37, 36, 20, 35, 35, 35, 19, 34, 33, 33, 33, 17, 32, 32, 47},
};
static __device__ const uint8_t c_sym_rank_q4[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 1, 2, 0, 2, 3, 0, 2, 0, 1, 3, 0, 1, 0, 1, 0, 0, 1, 2, 1, 1, 1, 0, 3, 0, 2, 1, 0, 4, 1, 1, 3, 2, 4, 5, 2, 3, 1, 1, 5, 0, 2, 4, 2, 2, 0, 2, 2, 2, 3, 2, 2, 2, 3, 1, 3, 1, 3, 4, 1, 2, 0, 2, 6, 5, 5, 3, 1, 6, 7, 3, 6, 2, 2, 7, 3, 4, 3, 0, 3, 1, 4, 5, 0, 4, 3, 1, 5, 2, 1, 4, 1, 2, 3, 1, 4, 5, 2, 8, 4, 3, 5, 2, 8, 1, 3, 4, 2, 4, 1, 3, 4, 5, 5, 5, 4, 6, 5, 4, 6, 3, 5, 7, 7, 5, 2, 4, 3, 0, 8, 6, 3, 3, 9, 6, 6, 3, 3, 9, 0, 6, 4, 1, 6, 10, 8, 7, 2, 7, 7, 4, 6, 2, 3, 8, 4, 5, 4, 3, 6, 6, 5, 10, 5, 9, 7, 3, 11, 4, 6, 7, 3, 8, 2, 5, 8, 8, 9, 9, 3, 7, 9, 7, 10, 0, 1, 8, 10, 8, 1, 5, 11, 1, 11, 9, 4, 6, 0, 7, 12, 4, 5, 2, 9, 8, 5, 5, 10, 3, 10, 10, 6, 11, 11, 6, 9, 3, 4, 12},
    {0, 0, 1, 0, 2, 1, 2, 3, 4, 5, 6, 0, 0, 1, 1, 2, 0, 3, 4, 1, 5, 0, 1, 2, 3, 4, 5, 6, 0, 7, 1, 0, 0, 1, 2, 1, 3, 2, 3, 4, 5, 0, 1, 2, 0, 3, 1, 2, 0, 3, 4, 1, 0, 0, 1, 2, 3, 4, 5, 6, 0, 7, 0, 1, 0, 2, 3, 1, 4, 2, 3, 4, 0, 1, 2, 3, 0, 4, 1, 2, 0, 3, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 1, 0, 2, 3, 1, 4, 2, 3, 0, 1, 2, 3, 4, 0, 5, 1, 2, 0, 0, 1, 0, 2, 1, 2, 3, 4, 5, 6, 0, 0, 1, 1, 2, 0, 3, 4, 1, 5, 2, 7, 8, 9, 10, 11, 12, 0, 13, 1, 2, 2, 6, 7, 3, 8, 4, 5, 6, 7, 8, 0, 1, 4, 2, 5, 6, 6, 7, 8, 7, 0, 4, 5, 6, 7, 8, 9, 10, 5, 11, 6, 0, 0, 1, 2, 1, 3, 2, 3, 4, 5, 8, 9, 10, 1, 11, 2, 3, 0, 4, 5, 5, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 2, 3, 8, 4, 5, 9, 6, 10, 11, 12, 1, 2, 3, 4, 5, 5, 6, 7, 4, 8, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 3, 6, 4, 5, 1, 6, 7, 2, 8, 3, 7, 8, 9, 10, 11, 12, 0, 13, 1, 2},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 1, 0, 1, 2, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 2, 1, 2, 0, 1, 0, 1, 1, 1, 2, 2, 0, 0, 1, 0, 0, 2, 3, 3, 0, 3, 0, 1, 2, 2, 0, 1, 1, 3, 4, 1, 0, 1, 1, 3, 0, 4, 1, 2, 4, 1, 0, 3, 2, 2, 3, 2, 1, 2, 2, 2, 1, 1, 4, 5, 5, 3, 4, 2, 3, 1, 4, 2, 0, 1, 2, 2, 3, 1, 1, 1, 4, 6, 0, 2, 5, 3, 4, 4, 3, 4, 4, 3, 2, 3, 1, 3, 2, 2, 2, 7, 1, 5, 0, 6, 3, 5, 2, 3, 4, 4, 5, 6, 4, 2, 3, 3, 5, 0, 1, 1, 1, 7, 2, 4, 0, 5, 3, 5, 5, 7, 0, 4, 3, 4, 5, 1, 2, 6, 6, 2, 8, 6, 3, 5, 5, 4, 6, 3, 5, 5, 4, 4, 2, 6, 8, 7, 8, 3, 5, 6, 7, 6, 7, 5, 3, 8, 4, 6, 2, 5, 6, 7, 2, 3, 3, 1, 9, 7, 1, 4, 6, 6, 7, 4, 0, 7, 6, 6, 3, 8, 1, 9, 2, 7, 2, 8, 5, 5, 8, 6, 6, 7, 9, 8, 4, 7, 7, 8, 9, 2, 3, 8, 4, 3, 9, 8, 7, 7, 7, 8, 5, 9, 7, 5, 8, 9},
    {0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 2, 3, 3, 0, 4, 0, 1, 3, 4, 5, 6, 1, 0, 1, 2, 3, 1, 2, 2, 3, 3, 1, 2, 3, 4, 1, 2, 1, 0, 1, 1, 2, 2, 3, 1, 0, 2, 1, 2, 2, 3, 4, 5, 4, 5, 6, 7, 8, 2, 1, 1, 0, 7, 2, 3, 2, 3, 4, 0, 4, 4, 5, 6, 2, 0, 3, 5, 0, 3, 2, 3, 1, 2, 3, 4, 4, 2, 1, 2, 3, 3, 0, 6, 1, 7, 0, 5, 9, 10, 11, 0, 2, 2, 3, 8, 0, 4, 5, 5, 6, 4, 1, 5, 7, 3, 4, 5, 1, 0, 4, 5, 6, 4, 5, 3, 2, 5, 5, 1, 4, 5, 6, 7, 4, 8, 9, 10, 11, 6, 7, 1, 1, 1, 3, 4, 4, 5, 9, 1, 7, 6, 7, 5, 6, 2, 3, 6, 0, 7, 2, 3, 6, 7, 7, 8, 6, 4, 5, 6, 7, 2, 3, 8, 4, 9, 5, 6, 1, 12, 13, 2, 8, 2, 3, 12, 2, 5, 6, 6, 1, 10, 1, 8, 8, 7, 8, 9, 4, 8, 9, 8, 9, 4, 4, 8, 5, 9, 7, 3, 8, 9, 10, 6, 6, 10, 11, 12, 3, 7, 8, 2},
};

// The coarse value function of a code: Q3 (t4: 0..45) or Q4 (q4k6: 0..60). tab_err rows hold 64 values.
template <int QM>
struct Coarse;

template <>
struct Coarse<3> {
  static constexpr int CMAX = 45;
  static constexpr uint32_t DIV_M = 1425u, DIV_S = 16u;   // floor(i / 46), i < 46^2
  static constexpr float THR_MUL = 1099511627776.0f;      // 2^48 / 256: c_n3 sums to 2^12 per value
  static __device__ __forceinline__ unsigned n(int c) { return (unsigned)__ldg(&c_n3[c]); }
  static __device__ __forceinline__ int c0_cnt(int ph, int c) { return (int)__ldg(&c_c0_cnt[ph][c]); }
  static __device__ __forceinline__ int sym_c0(int ph, int s) { return (int)__ldg(&c_sym_c0[ph][s]); }
  static __device__ __forceinline__ int sym_rank(int ph, int s) { return (int)__ldg(&c_sym_rank[ph][s]); }
  static __device__ __forceinline__ uint32_t word(uint32_t A, uint32_t B) {
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
  }
  static __device__ __forceinline__ uint32_t byte1(uint32_t A, uint32_t B) {
    return ((A >> 8) & 0x0Fu) + ((A >> 12) & 0x0Fu) + ((B >> 8) & 0x0Fu);
  }
  static __device__ __forceinline__ uint32_t byte3(uint32_t A, uint32_t B) {
    return ((A >> 24) & 0x0Fu) + (A >> 28) + ((B >> 24) & 0x0Fu);
  }
};

template <>
struct Coarse<4> {
  static constexpr int CMAX = 60;
  // floor(i / 61) = (i * M) >> 20 with M = ceil(2^20 / 61): 61 * M = 2^20 + 14, so it is exact while i * 14 < 2^20;
  // here i < 61^2 = 3721.
  static constexpr uint32_t DIV_M = 17190u, DIV_S = 20u;
  static constexpr float THR_MUL = 4503599627370496.0f;   // 2^60 / 256: c_n4 sums to about 2^15 per value, 4 values
  static __device__ __forceinline__ unsigned n(int c) { return (unsigned)__ldg(&c_n4[c]); }
  static __device__ __forceinline__ int c0_cnt(int ph, int c) { return (int)__ldg(&c_c0_cnt_q4[ph][c]); }
  static __device__ __forceinline__ int sym_c0(int ph, int s) { return (int)__ldg(&c_sym_c0_q4[ph][s]); }
  static __device__ __forceinline__ int sym_rank(int ph, int s) { return (int)__ldg(&c_sym_rank_q4[ph][s]); }
  static __device__ __forceinline__ uint32_t word(uint32_t A, uint32_t B) {
    return Coarse<3>::word(A, B) + ((B >> 4) & 0x0F0F0F0Fu);
  }
  static __device__ __forceinline__ uint32_t byte1(uint32_t A, uint32_t B) {
    return Coarse<3>::byte1(A, B) + ((B >> 12) & 0x0Fu);
  }
  static __device__ __forceinline__ uint32_t byte3(uint32_t A, uint32_t B) {
    return Coarse<3>::byte3(A, B) + (B >> 28);
  }
};

struct BeamArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  int f_bits, sc, delta;
  float centre, unit;
  float tmul;
  int is_std_fv;
};

struct KernelIO {
  const float* X;
  const float* b_w;
  const float* comp;
  const float* srow;
  uint32_t* bt_pool;
  int64_t* states_out;
  float* b_q_out;
  float* diff_out;
  int64_t* words_out;
  uint32_t* trellis_u32_out;
  int* tile_ctr;
  int* hdr;
  int* retry_idx;
  const int* retry_list;
  int* retry_cnt;
  int B, n, K, out_dim, persistent;
};

struct alignas(16) Fixed {
  float tab_err[256];             // 1024 B (4 x 64 floats, shift-6 addressing)
  float e0s[256];                 // 1024 B (coalesced lane-0 error sorted by ro[])
  int hist[NBIN];                 // 1024 B
  int ccur[NBIN];                 // 1024 B
  uint8_t ro[256];                // 256 B
  float wmin[16];                 // 64 B
  float em[4];                    // 16 B
  float e0lb8[8];                 // 32 B
  unsigned long long wbest[32];   // 256 B (supports up to NT=1024 -> 32 warps)
  float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, ub;
  unsigned long long cut;
  int besti, o_state, fail, tile_b;
  int pad0, pad1, pad2, pad3;
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

extern __shared__ __align__(16) unsigned char g_smem[];

template <int KM, int NT, int CAP>
struct Lay {
  static constexpr int NW = NT / 32;
  static constexpr int BUF = 2 * KM;
  static constexpr int HB = (KM == 1024) ? 10 : 11;
  static constexpr int HHB = (KM == 1024) ? 11 : 12;
  static constexpr int RMAX = (BUF + NT - 1) / NT;
  static constexpr int RB = (KM + NT - 1) / NT;
  static constexpr int up(int o) { return (o + 15) & ~15; }

  static constexpr int o_xs = (int)sizeof(Fixed);
  static constexpr int o_bG = up(o_xs + NMAX * 16);
  static constexpr int o_bM = up(o_bG + KM * 4);
  static constexpr int o_buf = up(o_bM + KM * 4);
  static constexpr int o_head = up(o_buf + BUF * 8);
  static constexpr int o_ring = up(o_head + KM * 4);
  static constexpr int o_perm = up(o_ring + KM * 2);
  static constexpr int o_lst_e = up(o_perm + KM * 2);
  static constexpr int o_lst_s = o_lst_e + NW * CAP * 4;
  static constexpr int u_eval = up(o_lst_s + NW * CAP);
  static constexpr int u_hhead = up(o_lst_e + BUF * 4);
  static constexpr int total = (u_eval > u_hhead) ? u_eval : u_hhead;

  static __device__ __forceinline__ Fixed* F() { return reinterpret_cast<Fixed*>(g_smem); }
  static __device__ __forceinline__ float* xs() { return reinterpret_cast<float*>(g_smem + o_xs); }
  static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_smem + o_bG); }
  static __device__ __forceinline__ float* bM() { return reinterpret_cast<float*>(g_smem + o_bM); }
  static __device__ __forceinline__ unsigned long long* buf() { return reinterpret_cast<unsigned long long*>(g_smem + o_buf); }
  static __device__ __forceinline__ int* head() { return reinterpret_cast<int*>(g_smem + o_head); }
  static __device__ __forceinline__ uint16_t* ring() { return reinterpret_cast<uint16_t*>(g_smem + o_ring); }
  static __device__ __forceinline__ uint16_t* perm() { return reinterpret_cast<uint16_t*>(g_smem + o_perm); }
  static __device__ __forceinline__ float* lst_e() { return reinterpret_cast<float*>(g_smem + o_lst_e); }
  static __device__ __forceinline__ uint8_t* lst_s() { return reinterpret_cast<uint8_t*>(g_smem + o_lst_s); }
  static __device__ __forceinline__ int* hhead() { return reinterpret_cast<int*>(g_smem + o_lst_e); }
  static __device__ __forceinline__ uint16_t* nxt() { return reinterpret_cast<uint16_t*>(g_smem + o_head); }
  static __device__ __forceinline__ uint32_t hit_u(uint32_t low) {
    return ((bG()[low >> 8] & 0xFFFFu) << 8) | (low & 0xFFu);
  }
};

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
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

__device__ __forceinline__ void scan_hist256(Fixed* const F, int need, int lane) {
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

// Division-free 2-lane convolution threshold model:
// 4-thread-per-bin parallel P[0..63] + single-warp register Q[0..63] & prefix scan (saves 1 sync/try).
template <int QM, int KM, int NT, int CAP>
__device__ __forceinline__ void predict_T(int Kcur, float target) {
  using L = Lay<KM, NT, CAP>;
  using C = Coarse<QM>;
  constexpr int NC = C::CMAX + 1;
  Fixed* const F = L::F();
  const int tid = threadIdx.x;
  float* const P = reinterpret_cast<float*>(F->hist + 192);

  for (int tries = 0; tries < 12; tries++) {
    const float D = F->D;
    const float inv = (float)NPB / D;
    if (tid < 192) F->hist[tid] = 0;
    __syncthreads();

    for (int i = tid; i < 2 * NC * NC; i += NT) {
      const int pr = (i >= NC * NC) ? 1 : 0;
      const int ii = i - pr * (NC * NC);
      const int c0 = (int)(((uint32_t)ii * C::DIV_M) >> C::DIV_S);
      const int c1 = ii - c0 * NC;
      const int v0 = pr * 2;
      const float e = (F->tab_err[v0 * 64 + c0] - F->em[v0]) +
                      (F->tab_err[v0 * 64 + 64 + c1] - F->em[v0 + 1]);
      const float fa = e * inv;
      if (fa < (float)NPB) {
        atomicAdd(reinterpret_cast<unsigned*>(&F->hist[pr * 64 + (int)fa]),
                  C::n(c0) * C::n(c1));
      }
    }
    const float Mmin = F->Mmin;
    for (int j = tid; j < Kcur; j += NT) {
      const float fa = (L::bM()[j] - Mmin) * inv;
      if (fa < (float)NPB) atomicAdd(&F->hist[128 + (int)fa], 1);
    }
    __syncthreads();

    if (tid < 256) {
      const int ko = tid >> 2;
      const int sub = tid & 3;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += (float)F->hist[128 + a] * (float)(unsigned)F->hist[ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) P[ko] = s;
    }
    __syncthreads();

    if (tid < 32) {
      const int lane = tid;
      float qa = 0.0f, qb = 0.0f;
      for (int a = 0; a <= lane; a++) qa += P[a] * (float)(unsigned)F->hist[64 + lane - a];
      for (int a = 0; a <= lane + 32; a++) qb += P[a] * (float)(unsigned)F->hist[64 + lane + 32 - a];
      const float thr = target * C::THR_MUL;
      float ia = qa;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(FULL, ia, off);
        if (lane >= off) ia += y;
      }
      unsigned hb = __ballot_sync(FULL, ia >= thr);
      int k = NPB;
      if (hb) {
        k = __ffs(hb) - 1;
      } else {
        const float ta = __shfl_sync(FULL, ia, 31);
        float ib = qb;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float y = __shfl_up_sync(FULL, ib, off);
          if (lane >= off) ib += y;
        }
        hb = __ballot_sync(FULL, ta + ib >= thr);
        if (hb) k = 32 + __ffs(hb) - 1;
      }
      if (lane == 0) {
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
            if (T_hi < QINF) {
              const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
              T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_lo;
            } else {
              T = base + (T_lo - base) * 1.25f;
              if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
            }
          }
          if (T_hi < QINF && !(T < T_hi)) {
            if (T_lo >= 0.0f) {
              const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
              T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_hi;
            } else {
              T = base + (T_hi - base) * 0.85f;
            }
          }
          if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) F->fail = 1;
          F->T = T;
          F->D = (float)(k + 3) * d * 1.25f;
          F->flag = 0;
        }
      }
    }
    __syncthreads();
    if (!F->flag) break;
  }
}

template <int KM, int NT, int CAP>
__device__ __forceinline__ void build_rings(int Kcur) {
  using L = Lay<KM, NT, CAP>;
  constexpr int HB = L::HB;
  constexpr int RB = L::RB;
  const int tid = threadIdx.x;
  for (int hh = tid; hh < KM; hh += NT) L::head()[hh] = -1;
  __syncthreads();
  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = L::bG()[j] & 0xFFFFu;
    L::ring()[j] = (uint16_t)atomicExch(&L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))], j);
  }
  __syncthreads();
  uint16_t rj[RB];
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    uint32_t out_j = (uint32_t)j;
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & 0xFFFFu;
      uint32_t pn = (uint32_t)L::ring()[j];
      while (pn != 0xFFFFu) {
        if ((L::bG()[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
        pn = (uint32_t)L::ring()[pn];
      }
      if (out_j == (uint32_t)j) {
        pn = (uint32_t)L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))];
        while (pn != (uint32_t)j) {
          if ((L::bG()[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
          pn = (uint32_t)L::ring()[pn];
        }
      }
    }
    rj[r] = (uint16_t)out_j;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    if (j < Kcur) L::ring()[j] = rj[r];
  }
  __syncthreads();
}

// TS=32 warp tasking with in-warp dead-state compaction (M + em_sum < T), coalesced e0s + c1-only
// list build, optimal 16/8/rem sub-run chunking (~98% lane utilization), and UNR-pipelined eval.
template <int QM, int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ void eval_hits(int Kcur, bool mate, uint32_t K0p, uint32_t K1p) {
  using L = Lay<KM, NT, CAP>;
  constexpr int BUF = L::BUF;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* const my_e = L::lst_e() + wid * CAP;
  uint8_t* const my_s = L::lst_s() + wid * CAP;
  const float T = F->T;
  const float em2 = F->em[2], em3 = F->em[3], em_sum = F->em_sum;
  const unsigned below = (1u << lane) - 1u;
  int nsup = 0;

  while (true) {
    int i0 = 0;
    if (lane == 0) i0 = atomicAdd(&F->next, 32);
    i0 = __shfl_sync(FULL, i0, 0);
    if (i0 >= Kcur) break;
    const int p = i0 + lane;
    const bool pv = (p < Kcur);
    uint32_t j = 0u, g = 0u, rgj = 0u;
    float M = QINF;
    if (pv) {
      j = (uint32_t)L::perm()[p];
      M = L::bM()[j];
    }
    const bool alive = pv && (M + em_sum < T);
    const unsigned am = __ballot_sync(FULL, alive);
    const int nv = __popc(am);
    if (nv == 0) continue;
    if (alive) {
      g = L::bG()[j];
      rgj = mate ? (uint32_t)L::ring()[j] : j;
    }
    const int sl = (lane < nv) ? __fns(am, 0, lane + 1) : 0;
    j = __shfl_sync(FULL, j, sl);
    g = __shfl_sync(FULL, g, sl);
    M = __shfl_sync(FULL, M, sl);
    if (mate) rgj = __shfl_sync(FULL, rgj, sl);

    const uint32_t cl = g & 0xFFu;
    const uint32_t clp = __shfl_up_sync(FULL, cl, 1);
    const bool first = (lane < nv) && (lane == 0 || cl != clp);
    unsigned rs = __ballot_sync(FULL, first);

    while (rs) {
      const int r0 = __ffs(rs) - 1;
      rs &= rs - 1u;
      const int r1 = rs ? (__ffs(rs) - 1) : nv;
      const float mm = warp_min((lane >= r0 && lane < r1) ? M : QINF);
      if (!(mm + F->e0lb8[0] < T)) continue;
      const uint32_t clr = (__shfl_sync(FULL, g, r0) & 0xFFu) << 8;

      int cch = 0;
      while (cch < 8) {
        int lst_n = 0;
        do {
          if (!(mm + F->e0lb8[cch] < T)) { cch = 8; break; }
          const int pos = cch * 32 + lane;
          const uint32_t s = (uint32_t)F->ro[pos];
          const uint32_t x = clr | s;
          const uint32_t A = x * K0p, B = x * K1p;
          const uint32_t c1 = Coarse<QM>::byte1(A, B);
          const float e01 = F->e0s[pos] + F->tab_err[64u + c1];
          const bool pass = (mm + ((e01 + em2) + em3) < T);
          const unsigned m = __ballot_sync(FULL, pass);
          if (pass) {
            const int o = lst_n + __popc(m & below);
            my_e[o] = e01;
            my_s[o] = (uint8_t)s;
          }
          lst_n += __popc(m);
          cch++;
        } while (cch < 8 && lst_n <= CAP - 32);
        if (lst_n == 0) continue;
        __syncwarp(FULL);

        int cur = r0;
        while (cur < r1) {
          const int rem = r1 - cur;
          const int nr = (rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem);
          const int rc = (int)c_rcp[nr];
          const int G = (32 * rc) >> 16;
          const int gq = (lane * rc) >> 16;
          const int bi = lane - gq * nr;
          const int gi = (gq < G) ? gq : 0x10000;
          const int src = cur + bi;
          const uint32_t hi = __shfl_sync(FULL, g, src) << 8;
          const float Mb = __shfl_sync(FULL, M, src);
          const uint32_t jb = __shfl_sync(FULL, j, src);
          const uint32_t rg = __shfl_sync(FULL, rgj, src);
          const bool run_mates = mate && __any_sync(FULL, rg != jb);
          cur += nr;

          for (int e0i = 0; e0i < lst_n; e0i += UNR * G) {
            uint32_t s_[UNR], cw_[UNR];
            float e_[UNR], cost_[UNR];
            bool v_[UNR];
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const int ei = e0i + k * G + gi;
              v_[k] = (ei < lst_n);
              const int eic = v_[k] ? ei : 0;
              s_[k] = (uint32_t)my_s[eic];
              e_[k] = my_e[eic];
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const uint32_t x = hi | s_[k];
              cw_[k] = Coarse<QM>::word(x * K0p, x * K1p);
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
            if (__any_sync(FULL, anyh)) {
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                bool hit = v_[k];
                const uint32_t s = s_[k];
                const float cost = cost_[k];
                if (run_mates) {
                  const unsigned hm0 = __ballot_sync(FULL, hit);
                  if (hm0) {
                    uint32_t m = rg;
                    const uint32_t mb_bits = __float_as_uint(Mb);
                    while (__any_sync(FULL, hit && m != jb)) {
                      if (hit && m != jb) {
                        const uint32_t gm = L::bG()[m];
                        const float Mm = L::bM()[m];
                        const uint32_t xm = (gm << 8) | s;
                        const uint32_t Am = xm * K0p, Bm = xm * K1p;
                        const uint32_t c3 = Coarse<QM>::byte3(Am, Bm);
                        const float cm = Mm + (e_[k] + F->tab_err[192u + c3]);
                        if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                                         (__float_as_uint(Mm) == mb_bits && gm < (hi >> 8))))) {
                          hit = false;
                        }
                        m = (uint32_t)L::ring()[m];
                      }
                    }
                    nsup += __popc(hm0) - __popc(__ballot_sync(FULL, hit));
                  }
                }
                if (hit) {
                  const int idx = atomicAdd(&F->cnt, 1);
                  if (idx < BUF) {
                    L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                    (unsigned long long)((jb << 8) | s);
                  }
                }
              }
            }
          }
        }
        __syncwarp(FULL);
      }
    }
  }
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  __syncthreads();
}

// Dedup + fused min/max with singleton-bucket skip.
template <int KM, int NT, int CAP>
__device__ __forceinline__ int dedup_and_minmax(int cnt, bool mate) {
  using L = Lay<KM, NT, CAP>;
  constexpr int HS = L::BUF;
  constexpr int HB = L::HHB;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;

  if (!mate) {
    for (int h = tid; h < HS; h += NT) L::hhead()[h] = -1;
    __syncthreads();
    for (int i = tid; i < cnt; i += NT) {
      const uint32_t u = L::hit_u((uint32_t)L::buf()[i]);
      L::nxt()[i] = (uint16_t)atomicExch(&L::hhead()[(int)((u * 0x9E3779B1u) >> (32 - HB))], i);
    }
    __syncthreads();

    unsigned dropm = 0u;
    int nd = 0;
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid, r = 0; i < cnt; i += NT, r++) {
      const unsigned long long kv = L::buf()[i];
      const uint32_t low = (uint32_t)kv;
      const uint32_t cost = (uint32_t)(kv >> 32);
      const uint32_t j1 = low >> 8;
      const uint32_t g1 = L::bG()[j1];
      const uint32_t uv = ((g1 & 0xFFFFu) << 8) | (low & 0xFFu);
      int p = L::hhead()[(int)((uv * 0x9E3779B1u) >> (32 - HB))];
      bool drop = false;
      if (!(p == i && L::nxt()[i] == 0xFFFFu)) {
        while (p >= 0) {
          if (p != i) {
            const unsigned long long kv2 = L::buf()[p];
            const uint32_t low2 = (uint32_t)kv2;
            if (((low2 ^ low) & 0xFFu) == 0u) {
              const uint32_t j2 = low2 >> 8;
              const uint32_t g2 = L::bG()[j2];
              if (((g2 ^ g1) & 0xFFFFu) == 0u) {
                const uint32_t cost2 = (uint32_t)(kv2 >> 32);
                bool better = cost2 < cost;
                if (cost2 == cost) {
                  const uint32_t m1 = __float_as_uint(L::bM()[j1]);
                  const uint32_t m2 = __float_as_uint(L::bM()[j2]);
                  better = (m2 < m1) || (m2 == m1 && g2 < g1);
                }
                if (better) { drop = true; break; }
              }
            }
          }
          const int pn = (int)L::nxt()[p];
          p = (pn == 0xFFFF) ? -1 : pn;
        }
      }
      if (drop) {
        dropm |= 1u << r;
        nd++;
      } else {
        l_min = min(l_min, cost);
        l_max = max(l_max, cost);
      }
    }
    nd = __reduce_add_sync(FULL, nd);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
      l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
    }
    if (lane == 0) {
      if (nd) atomicAdd(&F->ndrop, nd);
      atomicMin(&F->umin, l_min);
      atomicMax(&F->umax, l_max);
    }
    __syncthreads();
    for (int i = tid, r = 0; i < cnt; i += NT, r++) {
      if ((dropm >> r) & 1u) L::buf()[i] = ~0ull;
    }
    __syncthreads();
    return cnt - F->ndrop;
  }

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  for (int i = tid; i < cnt; i += NT) {
    const uint32_t uc = (uint32_t)(L::buf()[i] >> 32);
    l_min = min(l_min, uc);
    l_max = max(l_max, uc);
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
  return cnt;
}

// Register-held kk[RMAX] select_beam with exact 2-phase (cost + 24-bit `u`) histogram selection.
template <int KM, int NT, int CAP>
__device__ __forceinline__ bool select_beam(int cnt, int nu, int K, uint32_t* __restrict__ bt_row) {
  using L = Lay<KM, NT, CAP>;
  constexpr int RMAX = L::RMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool all = (nu <= K);

  unsigned long long kk[RMAX];
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    kk[r] = (i < cnt) ? L::buf()[i] : ~0ull;
  }

  uint32_t edge_lo = 0u;
  int sh = 0;
  unsigned long long cut = ~0ull;

  if (!all) {
    edge_lo = F->umin;
    const uint32_t umax = F->umax;
    int need = K;
    int m_eb = nu;

    if (umax > edge_lo) {
      sh = hist_shift(umax - edge_lo + 1u);
      while (true) {
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (kk[r] != ~0ull) {
            const uint32_t uc = (uint32_t)(kk[r] >> 32);
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN) {
              atomicAdd(&F->hist[(int)((uc - edge_lo) >> sh)], 1);
            }
          }
        }
        __syncthreads();
        if (wid == 0) scan_hist256(F, need, lane);
        __syncthreads();
        const uint32_t eb = (uint32_t)F->eb;
        m_eb = F->m_eb;
        need -= F->prev_acc;
        edge_lo += eb << sh;
        if (m_eb == need || m_eb <= 64 || sh == 0) break;
        sh = (sh > 8) ? (sh - 8) : 0;
        if (tid < NBIN) F->hist[tid] = 0;
        __syncthreads();
      }
    } else {
      sh = 0;
    }

    if (m_eb > need) {
      unsigned long long* const edge = reinterpret_cast<unsigned long long*>(L::lst_e());
      if (m_eb <= 64) {
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (kk[r] != ~0ull) {
            const uint32_t uc = (uint32_t)(kk[r] >> 32);
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
              const int pos = atomicAdd(&F->ecur, 1);
              edge[pos] = (kk[r] & 0xFFFFFFFF00000000ull) | (unsigned long long)L::hit_u((uint32_t)kk[r]);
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
      } else {
        // Phase 2: sh == 0 and m_eb > 64 -> exact 24-bit `u` histogram (resolves heavy ties in-kernel).
        uint32_t u_lo = 0u;
        int u_sh = 16;
        while (true) {
          if (tid < NBIN) F->hist[tid] = 0;
          __syncthreads();
          #pragma unroll
          for (int r = 0; r < RMAX; r++) {
            if (kk[r] != ~0ull) {
              const uint32_t uc = (uint32_t)(kk[r] >> 32);
              if (uc == edge_lo) {
                const uint32_t uv = L::hit_u((uint32_t)kk[r]);
                if (uv >= u_lo && ((uv - u_lo) >> u_sh) < (uint32_t)NBIN) {
                  atomicAdd(&F->hist[(int)((uv - u_lo) >> u_sh)], 1);
                }
              }
            }
          }
          __syncthreads();
          if (wid == 0) scan_hist256(F, need, lane);
          __syncthreads();
          const uint32_t eb = (uint32_t)F->eb;
          m_eb = F->m_eb;
          need -= F->prev_acc;
          u_lo += eb << u_sh;
          if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
          u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
        }
        if (m_eb == need) {
          cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(u_lo + ((1u << u_sh) - 1u));
        } else {
          #pragma unroll
          for (int r = 0; r < RMAX; r++) {
            if (kk[r] != ~0ull) {
              const uint32_t uc = (uint32_t)(kk[r] >> 32);
              if (uc == edge_lo) {
                const uint32_t uv = L::hit_u((uint32_t)kk[r]);
                if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                  const int pos = atomicAdd(&F->ecur, 1);
                  edge[pos] = ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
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
    }
  }

  uint32_t nu_[RMAX];
  unsigned selm = 0u;
  uint32_t l_min = 0x7F800000u;
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    nu_[r] = 0u;
    if (kk[r] != ~0ull) {
      const uint32_t uc = (uint32_t)(kk[r] >> 32);
      const uint32_t uv = L::hit_u((uint32_t)kk[r]);
      nu_[r] = uv;
      bool sel = true;
      if (!all && uc >= edge_lo) {
        sel = (((uc - edge_lo) >> sh) == 0u) &&
              ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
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
  const unsigned below = (1u << lane) - 1u;
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const bool sel = ((selm >> r) & 1u) != 0u;
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & below);
        if (k < K) {
          L::bG()[k] = nu_[r];
          L::bM()[k] = __uint_as_float((uint32_t)(kk[r] >> 32));
          bt_row[k] = (uint32_t)kk[r];
        }
      }
    }
  }
  __syncthreads();
  return (F->ecur == (all ? nu : K));
}

template <int QM, int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ bool beam_steps(
    const BeamArgs& a, int n, int n_loop, int shift, int st, int K,
    uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT, CAP>;
  using C = Coarse<QM>;
  constexpr int BUF = L::BUF, CMAX = C::CMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;

  if (tid == 0) {
    L::bG()[0] = (uint32_t)st & 0xFFFFFFu;
    L::bM()[0] = 0.0f;
    F->Kcur = 1;
    F->Mmin = 0.0f;
    F->D = 1.0f;
    F->rho = 1.1f;
    F->cal = 1.0f;
    F->fail = 0;
  }
  __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t K0p = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const uint32_t K1p = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
    const int Kcur = F->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = L::xs() + 4 * tx;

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
    } else if (tid < 512) {
      F->ccur[tid - 256] = 0;
    }
    __syncthreads();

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

    if (wid == 0) {
      const float ea = F->tab_err[lane];
      const float eb = (lane + 32 <= CMAX) ? F->tab_err[lane + 32] : QINF;
      unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
      unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
      warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
      const int c0_a = (int)(ka & 63ull);
      const int c0_b = (int)(kb & 63ull);
      const int cnt_a = C::c0_cnt(ph, c0_a);
      const int cnt_b = (lane + 32 <= CMAX) ? C::c0_cnt(ph, c0_b) : 0;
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
    if (Kcur > 1) {
      for (int j = tid; j < Kcur; j += NT) atomicAdd(&F->ccur[L::bG()[j] & 0xFFu], 1);
    }
    __syncthreads();

    if (tid < 256) {
      const int c0 = C::sym_c0(ph, tid);
      const int pos = F->hist[64 + c0] + C::sym_rank(ph, tid);
      const float e0 = F->tab_err[c0];
      F->ro[pos] = (uint8_t)tid;
      F->e0s[pos] = e0;
      if ((pos & 31) == 0) {
        float lb = e0 + F->em[1]; lb += F->em[2]; lb += F->em[3];
        F->e0lb8[pos >> 5] = lb;
      }
    } else if (wid == 8 && Kcur > 1) {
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

    if (Kcur == 1) {
      if (tid == 0) L::perm()[0] = 0;
    } else {
      for (int j = tid; j < Kcur; j += NT) {
        const int pos = atomicAdd(&F->ccur[L::bG()[j] & 0xFFu], 1);
        L::perm()[pos] = (uint16_t)j;
      }
    }
    __syncthreads();

    const bool all_fit = (Kcur * 256 <= BUF);
    const float want = (float)K * a.tmul;
    float rho = F->rho, cal = F->cal;
    float ptarget = want * rho / cal;
    int cnt = 0, nu = 0;
    bool done = false, mate = false, rings = false;

    for (int attempt = 0; attempt < 16; attempt++) {
      if (!all_fit && want * rho > 0.85f * (float)BUF) mate = true;
      if (mate && !rings) {
        build_rings<KM, NT, CAP>(Kcur);
        rings = true;
      }
      if (!all_fit) predict_T<QM, KM, NT, CAP>(Kcur, ptarget);
      if (tid == 0) {
        F->cnt = 0;
        F->next = 0;
        F->nsup = 0;
        F->ndrop = 0;
        F->ecur = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
      }
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
      if (F->fail) return false;

      eval_hits<QM, KM, NT, CAP, UNR>(Kcur, mate, K0p, K1p);
      cnt = F->cnt;
      const int raw = mate ? (cnt + F->nsup) : cnt;
      if (cnt > BUF) {
        if (all_fit) return false;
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

      nu = dedup_and_minmax<KM, NT, CAP>(cnt, mate);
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

    if (!done || nu <= 0) return false;
    if (!select_beam<KM, NT, CAP>(cnt, nu, K, bt_tile + (size_t)t * (size_t)K)) return false;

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

template <int KM, int NT, int CAP>
__device__ __noinline__ int ldlq_load_tile(
    const float* __restrict__ b_w, const float* __restrict__ comp, const float* __restrict__ srow,
    int b, int n, int out_dim) {
  using L = Lay<KM, NT, CAP>;
  int bad_x = 0;
  for (int i = threadIdx.x; i < n * 4; i += NT) {
    const int p = i;
    const int b_col = p >> 5;
    const int a_row = (p >> 3) & 3;
    const int qq = (p >> 2) & 1;
    const int nn = (p >> 1) & 1;
    const int m = p & 1;
    const int row16 = (nn << 3) | (a_row << 1) | m;
    const int out_col = b * 16 + ((qq << 3) | b_col);
    const int idx2d = row16 * out_dim + out_col;
    const float xv = __fdiv_rn(__fadd_rn(b_w[idx2d], comp[idx2d]), srow[out_col]);
    L::xs()[i] = xv;
    if (!isfinite(xv)) bad_x |= 1;
    else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
  }
  return bad_x;
}

template <int QM, int KM, int NT, int CAP>
__device__ __noinline__ void ldlq_finalize_tile(
    const BeamArgs& a, const KernelIO& io, int b, uint32_t g0) {
  using L = Lay<KM, NT, CAP>;
  const int tid = threadIdx.x, lane = tid & 31;
  const int n = io.n, out_dim = io.out_dim, nf = 1 << a.f_bits;
  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint32_t* const x_smem = reinterpret_cast<uint32_t*>(L::buf()) + 256;
  uint32_t* const f_smem = x_smem + 16;
  int bad_q = 0;

  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
    const int ph = t & 3;
    const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
    const uint32_t cw = Coarse<QM>::word(x_t * K0f, x_t * K1f);
    uint32_t f_pack = 0u;
    for (int v = 0; v < 4; v++) {
      const int cv = (int)((cw >> (8 * v)) & 0xFFu);
      const float xv = L::xs()[4 * t + v];
      const int base_q = a.sc * cv;
      float best_e = QINF;
      int best_f = 0;
      for (int f = 0; f < nf; f++) {
        const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
        if (e < best_e) { best_e = e; best_f = f; }
      }
      f_pack |= ((uint32_t)best_f << (4 * v));
      const uint32_t qv = (uint32_t)(base_q + a.delta * best_f) & 0xFFu;
      const int p = 4 * t + v;
      const int b_col = p >> 5;
      const int a_row = (p >> 3) & 3;
      const int qq = (p >> 2) & 1;
      const int nn = (p >> 1) & 1;
      const int m = p & 1;
      const int row16 = (nn << 3) | (a_row << 1) | m;
      const int out_col = b * 16 + ((qq << 3) | b_col);
      const int idx2d = row16 * out_dim + out_col;
      const float val_q = __fmul_rn(__fsub_rn((float)qv, a.centre), a.unit);
      const float bq_val = __fmul_rn(val_q, io.srow[out_col]);
      if (!isfinite(bq_val)) bad_q = 4;
      io.b_q_out[idx2d] = bq_val;
      if (io.diff_out != nullptr) io.diff_out[idx2d] = __fsub_rn(io.b_w[idx2d], bq_val);
    }
    if ((t & 3) == 3) x_smem[t >> 2] = x_t;
    f_smem[t] = (f_pack & 0xFu) | ((f_pack & 0xF0u) << 4) |
                ((f_pack & 0xF00u) << 8) | ((f_pack & 0xF000u) << 12);
  }

  bad_q = __reduce_or_sync(FULL, bad_q);
  if (lane == 0 && bad_q) atomicOr(io.hdr, bad_q);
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
      if (io.trellis_u32_out != nullptr) {
        uint32_t* const tp = io.trellis_u32_out + (size_t)b * 32u + (size_t)(2 * j);
        tp[0] = cj;
        tp[1] = fj;
      }
      if (io.words_out != nullptr) {
        int64_t* const wp = io.words_out + (size_t)b * 32u + (size_t)(2 * j);
        wp[0] = (int64_t)(unsigned long long)cj;
        wp[1] = (int64_t)(unsigned long long)fj;
      }
    } else {
      const uint32_t fj0 = f0 | (f1 << 4);
      const uint32_t fj1 = f2 | (f3 << 4);
      if (io.trellis_u32_out != nullptr) {
        uint32_t* const tp = io.trellis_u32_out + (size_t)b * 48u + (size_t)(3 * j);
        tp[0] = cj;
        tp[1] = fj0;
        tp[2] = fj1;
      }
      if (io.words_out != nullptr) {
        int64_t* const wp = io.words_out + (size_t)b * 48u + (size_t)(3 * j);
        wp[0] = (int64_t)(unsigned long long)cj;
        wp[1] = (int64_t)(unsigned long long)fj0;
        wp[2] = (int64_t)(unsigned long long)fj1;
      }
    }
  }
}

template <int QM, int KM, int NT, int CAP, int UNR, bool LDLQ_MODE>
__device__ __forceinline__ void encode_one_tile(
    const BeamArgs& a, const KernelIO& io, int b, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT, CAP>;
  constexpr int NW = L::NW;
  constexpr int CMAX = Coarse<QM>::CMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K;

  int bad_x = 0;
  if constexpr (LDLQ_MODE) {
    bad_x = ldlq_load_tile<KM, NT, CAP>(io.b_w, io.comp, io.srow, b, n, io.out_dim);
  } else {
    for (int i = tid; i < n * 4; i += NT) {
      const float xv = io.X[(size_t)b * (size_t)(n * 4) + i];
      L::xs()[i] = xv;
      if (!isfinite(xv)) bad_x |= 1;
      else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
    }
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
  __syncthreads();
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0 && bad_x) atomicOr(&F->flag, bad_x);
  __syncthreads();
  if (F->flag) {
    if (tid == 0) {
      if constexpr (LDLQ_MODE) {
        atomicOr(io.hdr, (F->flag & 1) ? 1 : 2);
      } else {
        if (F->flag & 1) atomicOr(&io.hdr[1], 1);
        else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      }
    }
    return;
  }

  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint8_t* const syms = reinterpret_cast<uint8_t*>(L::buf()) + 256;
  const int h = n / 2;
  const int nf = 1 << a.f_bits;

  for (int pass = 0; pass < 2; pass++) {
    const int st = F->o_state;
    if (!beam_steps<QM, KM, NT, CAP, UNR>(a, n, pass ? (n - 4) : n, pass ? 0 : (n - h), st, K, bt_tile)) {
      __syncthreads();
      if (tid == 0) {
        if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
        else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      }
      return;
    }

    if (pass == 0) {
      const int Kcur = F->Kcur;
      unsigned long long best = ~0ull;
      for (int k = tid; k < Kcur; k += NT) {
        best = min(best, ((unsigned long long)__float_as_uint(L::bM()[k]) << 32) | (unsigned long long)L::bG()[k]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
      if (lane == 0) F->wbest[wid] = best;
      if (tid == 0) F->besti = -1;
      __syncthreads();
      if (wid == 0) {
        best = (lane < NW) ? F->wbest[lane] : ~0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
        if (lane == 0) F->cut = best;
      }
      __syncthreads();
      const unsigned long long best_cut = F->cut;
      const uint32_t gbest = (uint32_t)best_cut;
      for (int k = tid; k < Kcur; k += NT) {
        if (L::bG()[k] == gbest) F->besti = k;
      }
      __syncthreads();
      if (tid == 0) {
        if (best_cut >= 0x7F80000000000000ull || F->besti < 0) {
          F->flag = 1;
        } else {
          int j = F->besti;
          uint32_t o = 0u;
          for (int t = n - 1; t >= h - 3; t--) {
            const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
            if (t <= h - 1) o |= (entry & 0xFFu) << (8 * (h - 1 - t));
            j = (int)(entry >> 8);
          }
          F->o_state = (int)o;
          F->flag = 0;
        }
      }
      __syncthreads();
      if (F->flag) {
        if (tid == 0) {
          if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
          else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
        }
        return;
      }
    } else {
      const int t0 = n - 4;  // n is a multiple of 4, so ((t0 + r) & 3) == r
      const int Kcur = F->Kcur;
      const uint32_t g_end = (uint32_t)st & 0xFFFFFFu;
      const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;
      float* const terr = reinterpret_cast<float*>(L::buf()) + 256;
      float* const e3_sym = terr + 1024;

      for (int idx = tid; idx < 1024; idx += NT) {
        const int r = idx >> 8;
        const int v = (idx >> 6) & 3;
        const int cv = idx & 63;
        float best_e = QINF;
        if (cv <= CMAX) {
          const float xv = L::xs()[4 * (t0 + r) + v];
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
      if (tid < 256) {
        const uint32_t s3 = ((uint32_t)tid << 24) | (sf0 << 16) | (sf1 << 8) | sf2;
        const float e3v = step_err_exact(Coarse<QM>::word(s3 * a.K0[3], s3 * a.K1[3]), terr + 768);
        e3_sym[tid] = e3v;
        const float wm = warp_min(e3v);
        if (lane == 0) F->hist[64 + wid] = __float_as_int(wm);
      }
      __syncthreads();

      float em_r3_tight = __int_as_float(F->hist[64]);
      #pragma unroll
      for (int w = 1; w < 8; w++) em_r3_tight = fminf(em_r3_tight, __int_as_float(F->hist[64 + w]));
      const float em_r0 = ((F->wmin[0] + F->wmin[1]) + F->wmin[2]) + F->wmin[3];
      const float em_r1 = ((F->wmin[4] + F->wmin[5]) + F->wmin[6]) + F->wmin[7];
      const float em_r2 = ((F->wmin[8] + F->wmin[9]) + F->wmin[10]) + F->wmin[11];

      const float m_tier = F->Mmin + 0.25f * F->D;
      uint32_t best_tot = 0x7F800000u;
      unsigned long long best_key = ~0ull;

      for (int tier = 0; tier < 2; tier++) {
        for (int j = wid; j < Kcur; j += NW) {
          const float mj = L::bM()[j];
          if ((tier == 0) ? (mj > m_tier) : (mj <= m_tier)) continue;
          float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3_tight;
          if (lb4 > __uint_as_float(*reinterpret_cast<volatile unsigned*>(&F->ub))) continue;
          const uint32_t gj = L::bG()[j];
          uint32_t wtot = 0x7F800000u;
          for (int s0i = 0; s0i < 256; s0i += 32) {
            const uint32_t sym_v = (uint32_t)(s0i + lane);
            const uint32_t s0 = (gj << 8) | sym_v;
            const uint32_t s1 = (s0 << 8) | sf0;
            const uint32_t s2 = (s1 << 8) | sf1;
            float tot = mj + step_err_exact(Coarse<QM>::word(s0 * a.K0[0], s0 * a.K1[0]), terr);
            tot += step_err_exact(Coarse<QM>::word(s1 * a.K0[1], s1 * a.K1[1]), terr + 256);
            tot += step_err_exact(Coarse<QM>::word(s2 * a.K0[2], s2 * a.K1[2]), terr + 512);
            tot += e3_sym[sym_v];
            const uint32_t ut = __float_as_uint(tot);
            const unsigned long long key = ((unsigned long long)__float_as_uint(mj) << 32) |
                                           (unsigned long long)((gj << 8) | sym_v);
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
        if (tier == 0) __syncthreads();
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
        if (L::bG()[k] == wg) F->besti = k;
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
        if (tid == 0) {
          if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
          else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
        }
        return;
      }
    }
  }

  const uint32_t g0 = (uint32_t)F->o_state & 0xFFFFFFu;
  if constexpr (LDLQ_MODE) {
    ldlq_finalize_tile<QM, KM, NT, CAP>(a, io, b, g0);
  } else {
    for (int t = tid; t < n; t += NT) {
      const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
      const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
      const int ph = t & 3;
      const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
      const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
      const uint32_t cw = Coarse<QM>::word(x_t * K0f, x_t * K1f);
      uint32_t f_pack = 0u;
      for (int v = 0; v < 4; v++) {
        const int cv = (int)((cw >> (8 * v)) & 0xFFu);
        const float xv = L::xs()[4 * t + v];
        const int base_q = a.sc * cv;
        float best_e = QINF;
        int best_f = 0;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) { best_e = e; best_f = f; }
        }
        f_pack |= ((uint32_t)best_f << (4 * v));
      }
      io.states_out[(size_t)b * (size_t)n + (size_t)t] =
          (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
    }
  }
}

template <int QM, int KM, int NT, int CAP, int MIN_BLKS, int UNR, bool LDLQ_MODE>
__global__ void __launch_bounds__(NT, MIN_BLKS) fitq_beam_kernel(
    const __grid_constant__ BeamArgs a,
    const __grid_constant__ KernelIO io) {
  using L = Lay<KM, NT, CAP>;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * (size_t)io.n * (size_t)io.K;

  if (io.retry_list != nullptr) {
    if (threadIdx.x == 0) L::F()->cnt = *io.retry_cnt;
    __syncthreads();
    const int n_retry = L::F()->cnt;
    if (n_retry <= 0) return;
    while (true) {
      if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
      __syncthreads();
      const int ridx = L::F()->tile_b;
      if (ridx >= n_retry) break;
      const int b = io.retry_list[ridx];
      encode_one_tile<QM, KM, NT, CAP, UNR, LDLQ_MODE>(a, io, b, bt_tile);
      __syncthreads();
    }
    return;
  }

  if (!io.persistent) {
    const int b = (int)blockIdx.x;
    if (b >= io.B) return;
    encode_one_tile<QM, KM, NT, CAP, UNR, LDLQ_MODE>(a, io, b, bt_tile);
    return;
  }

  while (true) {
    if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
    __syncthreads();
    const int b = L::F()->tile_b;
    if (b >= io.B) break;
    encode_one_tile<QM, KM, NT, CAP, UNR, LDLQ_MODE>(a, io, b, bt_tile);
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- host plumbing

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  bool valid = false;
};

struct BeamWorkspace {
  int dev = -1;
  std::mutex mu;
  torch::Tensor bt;
  int64_t bt_cap = 0;
  torch::Tensor meta;     // [4] int32: [0]=retry_cnt, [1]=bad_flag, [2]=tile_ctr, [3]=pad
  torch::Tensor retry;    // [retry_cap] int32
  int64_t retry_cap = 0;
  int* h_hdr = nullptr;   // pinned host [2] int32

  explicit BeamWorkspace(int device_idx) : dev(device_idx) {}

  ~BeamWorkspace() {
    try {
      if (dev >= 0) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        if (h_hdr) {
          cudaError_t e = cudaFreeHost(h_hdr);
          if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
          h_hdr = nullptr;
        }
        bt.reset();
        meta.reset();
        retry.reset();
      } else if (h_hdr) {
        cudaError_t e = cudaFreeHost(h_hdr);
        if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
        h_hdr = nullptr;
      }
    } catch (...) {
      h_hdr = nullptr;
    }
  }

  BeamWorkspace(const BeamWorkspace&) = delete;
  BeamWorkspace& operator=(const BeamWorkspace&) = delete;

  // Caller must hold `mu` with CUDA device `dev` active on the calling thread.
  void ensure(int64_t bt_elems, int64_t retry_need, bool need_host_hdr, const torch::Device& tdev) {
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(tdev);
    if (need_host_hdr && !h_hdr) {
      int* ptr = nullptr;
      C10_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), 2 * sizeof(int), cudaHostAllocDefault));
      ptr[0] = 0;
      ptr[1] = 0;
      h_hdr = ptr;
    }
    if (!meta.defined()) {
      meta = torch::zeros({4}, opts_i32);
    }
    if (bt_cap < bt_elems) {
      bt = torch::empty({bt_elems}, opts_i32);
      bt_cap = bt_elems;
    }
    if (retry_cap < retry_need) {
      retry = torch::empty({retry_need}, opts_i32);
      retry_cap = retry_need;
    }
  }
};

static std::mutex g_mu;
static std::map<int, DevInfo> g_dev_info;
static std::map<std::pair<int, const void*>, int> g_attr_cache;
static std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> g_ws;

static DevInfo get_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_dev_info.find(dev);
  if (it != g_dev_info.end() && it->second.valid) return it->second;
  DevInfo di;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev));
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static int configure_kernel(int dev, const void* kern_ptr, int smem_bytes, int nt) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end()) return it->second;
  cudaError_t e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (e == cudaSuccess) {
    e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
  }
  if (e != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "fitq_beam: shared memory setup failed (", cudaGetErrorString(e), ")");
  int active_blks = 1;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blks, kern_ptr, nt, smem_bytes);
  if (e != cudaSuccess || active_blks < 1) {
    (void)cudaGetLastError();
    active_blks = 1;
  }
  g_attr_cache[key] = active_blks;
  return active_blks;
}

static std::shared_ptr<BeamWorkspace> get_workspace(int dev, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto& sp = g_ws[key];
  if (!sp) {
    sp = std::make_shared<BeamWorkspace>(dev);
  }
  return sp;
}

static BeamArgs make_args(int64_t f_bits, int64_t sc, int64_t delta, const at::Tensor& fv,
                          double centre, double unit, float tmul) {
  static constexpr uint32_t STD_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static constexpr uint32_t STD_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  BeamArgs a{};
  int std_ok = 1;
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
    if (a.K0[i] != STD_K0[i] || a.K1[i] != STD_K1[i]) std_ok = 0;
  }
  a.f_bits = (int)f_bits;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = tmul;
  a.is_std_fv = std_ok;
  return a;
}

template <int QM, int KM, int NT, int CAP, int MIN_BLKS, int UNR, bool LDLQ_MODE>
static void dispatch_one(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev,
    BeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int n, int K, int out_dim, const BeamArgs& a,
    int64_t* states_p, float* bq_p, float* diff_p, int64_t* words_p, uint32_t* trellis_p,
    int* status_acc_p) {
  constexpr int smem = Lay<KM, NT, CAP>::total;
  auto kern = fitq_beam_kernel<QM, KM, NT, CAP, MIN_BLKS, UNR, LDLQ_MODE>;
  const int active_blks = configure_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;

  ws.ensure((int64_t)grid * (int64_t)n * (int64_t)K,
            LDLQ_MODE ? 0 : (int64_t)B,
            !LDLQ_MODE,
            tdev);
  if constexpr (!LDLQ_MODE) {
    ws.h_hdr[0] = 0;
    ws.h_hdr[1] = 0;
  }

  int* meta_p = ws.meta.data_ptr<int>();
  if (!LDLQ_MODE || persistent) {
    C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 3 * sizeof(int), stream));
  }
  KernelIO io{};
  io.X = Xp;
  io.b_w = bw_p;
  io.comp = comp_p;
  io.srow = srow_p;
  io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.states_out = states_p;
  io.b_q_out = bq_p;
  io.diff_out = diff_p;
  io.words_out = words_p;
  io.trellis_u32_out = trellis_p;
  io.tile_ctr = meta_p + 2;
  io.hdr = LDLQ_MODE ? status_acc_p : meta_p;
  io.retry_idx = LDLQ_MODE ? nullptr : ws.retry.data_ptr<int>();
  io.retry_list = nullptr;
  io.retry_cnt = nullptr;
  io.B = B;
  io.n = n;
  io.K = K;
  io.out_dim = out_dim;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "fitq_supernova.cuh"

template <int SN_QM, int PACK_MODE, int NT, int NSP, int MIN_BLKS, bool LDLQ_MODE>
static void dispatch_sn_one(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev,
    BeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int K, int out_dim, const BeamArgs& a,
    int64_t* states_p, float* bq_p, float* diff_p, int64_t* words_p, uint32_t* trellis_p,
    int* status_acc_p) {
  constexpr int KM = 1024;
  constexpr int HT_N = 1024;
  constexpr int BUF_UNIQ = 7680;
  using L = fitq_sn::LaySN<SN_QM, 8, KM, HT_N, BUF_UNIQ, NT>;
  constexpr int smem = L::total;
  auto kern = fitq_sn::fitq_sn_kern<SN_QM, 8, fitq_sn::SN_SCR_Q8, PACK_MODE, KM, HT_N, BUF_UNIQ, NT, NSP, MIN_BLKS>;
  const int active_blks = configure_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;
  constexpr int FB_QM = (SN_QM == fitq_sn::SN_Q4) ? 4 : 3;
  const int grid_fb = LDLQ_MODE ? min(B, 4) : 0;
  const int64_t sn_words = (int64_t)grid * L::pool_words_per_blk(K);
  const int64_t fb_words = (int64_t)grid_fb * (int64_t)64 * (int64_t)K;

  ws.ensure(max(sn_words, fb_words),
            (int64_t)B,
            !LDLQ_MODE,
            tdev);
  if constexpr (!LDLQ_MODE) {
    ws.h_hdr[0] = 0;
    ws.h_hdr[1] = 0;
  }

  int* meta_p = ws.meta.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 4 * sizeof(int), stream));

  fitq_sn::SnArgs sa{};
  sa.f_bits = a.f_bits;
  sa.sc = a.sc;
  sa.delta = a.delta;
  sa.centre = a.centre;
  sa.unit = a.unit;
  sa.tmul = 1.25f;

  fitq_sn::SnIO io{};
  io.x_in = Xp;
  io.b_w = bw_p;
  io.comp = comp_p;
  io.srow = srow_p;
  io.b_q_out = bq_p;
  io.diff_out = diff_p;
  io.states_out = states_p;
  io.words_out = words_p;
  io.trellis_u32_out = trellis_p;
  io.status_out = nullptr;
  io.status_acc = LDLQ_MODE ? status_acc_p : nullptr;
  io.meta = meta_p;
  io.tile_ctr = meta_p + 2;
  io.retry_items = ws.retry.data_ptr<int>();
  io.pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.B = B;
  io.K = K;
  io.out_dim = out_dim;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(sa, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if constexpr (LDLQ_MODE) {
    constexpr int fb_smem = Lay<1024, 512, 128>::total;
    auto fb_kern = fitq_beam_kernel<FB_QM, 1024, 512, 128, 2, 2, true>;
    (void)configure_kernel(dev, reinterpret_cast<const void*>(fb_kern), fb_smem, 512);
    KernelIO fb_io{};
    fb_io.X = nullptr;
    fb_io.b_w = bw_p;
    fb_io.comp = comp_p;
    fb_io.srow = srow_p;
    fb_io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
    fb_io.states_out = states_p;
    fb_io.b_q_out = bq_p;
    fb_io.diff_out = diff_p;
    fb_io.words_out = words_p;
    fb_io.trellis_u32_out = trellis_p;
    fb_io.tile_ctr = meta_p + 3;
    fb_io.hdr = status_acc_p;
    fb_io.retry_idx = nullptr;
    fb_io.retry_list = ws.retry.data_ptr<int>();
    fb_io.retry_cnt = meta_p;
    fb_io.B = B;
    fb_io.n = 64;
    fb_io.K = K;
    fb_io.out_dim = out_dim;
    fb_io.persistent = 0;
    fb_kern<<<grid_fb, 512, fb_smem, stream>>>(a, fb_io);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <int QM, bool LDLQ_MODE>
static bool launch_best(
    int dev, cudaStream_t stream, const torch::Device& tdev,
    BeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int n, int K, int out_dim, int64_t f_bits, int64_t sc, int64_t delta,
    const at::Tensor& fv, double centre, double unit,
    int64_t* states_p, float* bq_p, float* diff_p, int64_t* words_p, uint32_t* trellis_p,
    int* status_acc_p) {
  BeamArgs a = make_args(f_bits, sc, delta, fv, centre, unit, 1.30f);
  if (!a.is_std_fv) return false;
  const DevInfo di = get_dev_info(dev);
  if (n == 64 && K <= 1024 && ((QM == 3 && f_bits == 2) || (QM == 4 && f_bits == 4))) {
    constexpr int SN_QM = (QM == 4) ? fitq_sn::SN_Q4 : fitq_sn::SN_Q3;
    constexpr int PACK_MODE = LDLQ_MODE
        ? ((QM == 4) ? fitq_sn::SN_PACK_MC4 : fitq_sn::SN_PACK_MC2)
        : fitq_sn::SN_PACK_NONE;
    if (B <= 2 * di.sm_count) {
      dispatch_sn_one<SN_QM, PACK_MODE, 512, 16, 2, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, K, out_dim, a,
          states_p, bq_p, diff_p, words_p, trellis_p, status_acc_p);
    } else {
      dispatch_sn_one<SN_QM, PACK_MODE, 256, 8, 4, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, K, out_dim, a,
          states_p, bq_p, diff_p, words_p, trellis_p, status_acc_p);
    }
    return true;
  }
  if (K <= 1024) {
    if (B <= di.sm_count) {
      // Single-CTA-per-SM regime (e.g., B=128 on 188-SM SM120): NT=1024 doubles warps/tile!
      dispatch_one<QM, 1024, 1024, 96, 1, 2, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
          states_p, bq_p, diff_p, words_p, trellis_p, status_acc_p);
    } else {
      // Multi-CTA-per-SM regime: NT=512 x 2 blocks/SM hides __syncthreads() across independent CTAs!
      dispatch_one<QM, 1024, 512, 128, 2, 2, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
          states_p, bq_p, diff_p, words_p, trellis_p, status_acc_p);
    }
  } else {
    // K in 1025..2048: 1 block/SM SMEM-limited -> NT=1024 doubles SM occupancy (67% vs 33%)!
    dispatch_one<QM, 2048, 1024, 96, 1, 2, LDLQ_MODE>(
        dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
        states_p, bq_p, diff_p, words_p, trellis_p, status_acc_p);
  }
  return true;
}

// launch_best of the code's value function (qmode 3 or 4).
template <bool LDLQ_MODE, typename... Args>
static bool launch_code(int64_t qmode, Args&&... args) {
  return (qmode == 4) ? launch_best<4, LDLQ_MODE>(std::forward<Args>(args)...)
                      : launch_best<3, LDLQ_MODE>(std::forward<Args>(args)...);
}

}  // namespace

std::vector<at::Tensor> fitq_beam_encode_tiles(
    at::Tensor X, int64_t qmode, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, at::Tensor fv, double centre,
    double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_beam_encode_tiles: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(X.size(0) <= std::numeric_limits<int>::max(),
              "fitq_beam_encode_tiles: batch size B exceeds int32 range");
  TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= NMAX && (X.size(1) & 3) == 0,
              "fitq_beam_encode_tiles: n must be a multiple of 4 in 8..64");
  const int B = static_cast<int>(X.size(0));
  const int n = static_cast<int>(X.size(1));
  TORCH_CHECK(qmode == 3 || qmode == 4, "fitq_beam_encode_tiles: qmode must be 3 (Q3) or 4 (Q4)");
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "fitq_beam_encode_tiles: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "fitq_beam_encode_tiles: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64
                  && (fv.is_cpu() || (fv.is_cuda() && fv.device() == X.device())),
              "fitq_beam_encode_tiles: fv must hold 8 int64 constants on CPU or X's device");

  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  const int dev = X.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto states = torch::empty({B, n}, opts_i64);

  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  if (!launch_code<false>(
          qmode, dev, stream, X.device(), *ws, Xc.data_ptr<float>(), nullptr, nullptr, nullptr,
          B, n, static_cast<int>(K), 0, f_bits, sc, delta, fv, centre, unit,
          states.data_ptr<int64_t>(), nullptr, nullptr, nullptr, nullptr, nullptr)) {
    return {states, torch::arange(B, opts_i32)};
  }

  C10_CUDA_CHECK(cudaMemcpyAsync(
      ws->h_hdr, ws->meta.data_ptr<int>(), 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  const int retry_cnt = ws->h_hdr[0];
  const int bad_flag = ws->h_hdr[1];
  TORCH_CHECK(bad_flag == 0, "FITQ encoder: non-finite targets");
  TORCH_CHECK(retry_cnt >= 0 && retry_cnt <= B,
              "FITQ encoder: invalid retry count ", retry_cnt, " for batch size ", B);
  if (retry_cnt == 0) {
    return {states, torch::empty({0}, opts_i32)};
  }
  return {states, ws->retry.narrow(0, 0, retry_cnt).clone()};
}

void fitq_beam_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor words_out,
    at::Tensor trellis_u32_out,
    at::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit) {
  TORCH_CHECK(b_w.is_cuda() && b_w.dtype() == torch::kFloat32 && b_w.dim() == 2
                  && b_w.size(0) == 16 && b_w.size(1) > 0 && (b_w.size(1) % 16) == 0,
              "fitq_beam_encode_ldlq_block: b_w must be non-empty CUDA float32 [16, out] with out%16==0");
  TORCH_CHECK(b_w.size(1) <= std::numeric_limits<int>::max() / 16,
              "fitq_beam_encode_ldlq_block: out_dim exceeds int32 indexing range");
  const int out_dim = static_cast<int>(b_w.size(1));
  const int B = out_dim / 16;
  TORCH_CHECK(comp.is_cuda() && comp.device() == b_w.device() && comp.dtype() == torch::kFloat32
                  && comp.dim() == 2 && comp.size(0) == 16 && comp.size(1) == out_dim,
              "fitq_beam_encode_ldlq_block: bad comp");
  TORCH_CHECK(srow.is_cuda() && srow.device() == b_w.device() && srow.dtype() == torch::kFloat32 && srow.numel() == out_dim,
              "fitq_beam_encode_ldlq_block: bad srow");
  TORCH_CHECK(b_q_out.is_cuda() && b_q_out.device() == b_w.device() && b_q_out.dtype() == torch::kFloat32
                  && b_q_out.is_contiguous() && b_q_out.dim() == 2 && b_q_out.size(0) == 16 && b_q_out.size(1) == out_dim,
              "fitq_beam_encode_ldlq_block: bad b_q_out");
  const bool have_diff = diff_out.numel() > 0;
  if (have_diff) {
    TORCH_CHECK(diff_out.is_cuda() && diff_out.device() == b_w.device() && diff_out.dtype() == torch::kFloat32
                    && diff_out.is_contiguous() && diff_out.dim() == 2 && diff_out.size(0) == 16 && diff_out.size(1) == out_dim,
                "fitq_beam_encode_ldlq_block: bad diff_out");
  }
  const int expect_words = (f_bits == 2) ? 32 : 48;
  const bool have_words = words_out.numel() > 0;
  const bool have_trellis = trellis_u32_out.numel() > 0;
  TORCH_CHECK(have_words || have_trellis, "fitq_beam_encode_ldlq_block: must provide words_out or trellis_u32_out");
  if (have_words) {
    TORCH_CHECK(words_out.is_cuda() && words_out.device() == b_w.device() && words_out.dtype() == torch::kInt64
                    && words_out.is_contiguous() && words_out.dim() == 2 && words_out.size(0) == B && words_out.size(1) == expect_words,
                "fitq_beam_encode_ldlq_block: bad words_out");
  }
  if (have_trellis) {
    TORCH_CHECK(trellis_u32_out.is_cuda() && trellis_u32_out.device() == b_w.device() && trellis_u32_out.dtype() == torch::kInt32
                    && trellis_u32_out.is_contiguous() && trellis_u32_out.dim() == 2 && trellis_u32_out.size(0) == B && trellis_u32_out.size(1) == expect_words,
                "fitq_beam_encode_ldlq_block: bad trellis_u32_out");
  }
  TORCH_CHECK(status_acc.is_cuda() && status_acc.device() == b_w.device() && status_acc.dtype() == torch::kInt32
                  && status_acc.is_contiguous() && status_acc.numel() >= 1,
              "fitq_beam_encode_ldlq_block: bad status_acc");
  TORCH_CHECK(K >= 1 && K <= 2048 && f_bits >= 2 && f_bits <= 4 && (qmode == 3 || qmode == 4),
              "fitq_beam_encode_ldlq_block: bad K, f_bits or qmode");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64
                  && (fv.is_cpu() || (fv.is_cuda() && fv.device() == b_w.device())),
              "fitq_beam_encode_ldlq_block: bad fv");

  const at::cuda::OptionalCUDAGuard device_guard(b_w.device());
  const int dev = b_w.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto bw_c = b_w.is_contiguous() ? b_w : b_w.contiguous();
  auto comp_c = comp.is_contiguous() ? comp : comp.contiguous();
  auto srow_c = srow.is_contiguous() ? srow : srow.contiguous();

  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  if (!launch_code<true>(
          qmode, dev, stream, b_w.device(), *ws, nullptr, bw_c.data_ptr<float>(), comp_c.data_ptr<float>(), srow_c.data_ptr<float>(),
          B, 64, static_cast<int>(K), out_dim, f_bits, sc, delta, fv, centre, unit,
          nullptr, b_q_out.data_ptr<float>(),
          have_diff ? diff_out.data_ptr<float>() : nullptr,
          have_words ? words_out.data_ptr<int64_t>() : nullptr,
          have_trellis ? reinterpret_cast<uint32_t*>(trellis_u32_out.data_ptr<int>()) : nullptr,
          status_acc.data_ptr<int>())) {
    status_acc.bitwise_or_(2);
  }
}

void fitq_beam_clear_workspace() {
  std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> old;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    old.swap(g_ws);
  }
}
