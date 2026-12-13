// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Half-rate (1.5 / 2.5 / 3.5 bpw) persistent-CTA tail-biting Viterbi encoder
// for the MUL1 procedural codebook (MASK = 0xAAAA, L = 256).
//
// Included by quantize.cu inside the same translation unit so it shares the
// device codeword helpers, tile IO adapters, launch-attribute cache, and
// stream-private status flag infrastructure without duplicating host logic.

#pragma once

namespace
{

constexpr int64_t EXL3_FRAC_MASK = 0xAAAA;

__host__ __device__ constexpr int quantize_frac_edges_a(int ka)
{
    return 65536 >> ka;
}

__host__ __device__ constexpr int quantize_frac_edges_b(int ka)
{
    return 65536 >> (ka + 1);
}

// 4-bit nibble-packed choice history per tile:
//   128 even steps x (E_B / 2) bytes + 128 odd steps x (E_A / 2) bytes
//   = 128 * (E_B / 2) + 128 * E_B = 192 * E_B bytes.
__host__ __device__ constexpr size_t quantize_frac_edge_tile_bytes(int ka)
{
    return (size_t) 192 * (size_t) quantize_frac_edges_b(ka);
}

// Dynamic shared memory per persistent CTA:
//   sh_input_tile (512 B) + sh_min (64 B) + sh_idx (128 B) = 704 B header
//   + cost_A (E_A half) + cost_B (E_B half) = 704 + 3 * E_B * sizeof(half).
//   KA=1 (1.5 bpw): 99,008 B (fits >= 100 KiB SM80+/SM120; refused on 64 KiB LDS)
//   KA=2 (2.5 bpw): 49,856 B (> 48 KiB opt-in; fits 64 KiB LDS and all SM75+)
//   KA=3 (3.5 bpw): 25,280 B (<= 48 KiB; skips cudaFuncSetAttribute carveout)
__host__ __device__ constexpr int quantize_frac_shmem_bytes(int ka)
{
    return 704 + 3 * quantize_frac_edges_b(ka) * (int) sizeof(half);
}

struct FracQuantizeLaunchCache
{
    static constexpr int kNumRates = 3;    // KA = 1, 2, 3
    static constexpr int kNumLayouts = 2;  // FlatTileIO, RowsTileIO

    std::mutex mtx;
    std::atomic<bool> attr_set[MAX_DEVICES][kNumRates * kNumLayouts];

    FracQuantizeLaunchCache()
    {
        for (int d = 0; d < MAX_DEVICES; ++d)
        {
            for (int s = 0; s < kNumRates * kNumLayouts; ++s)
                attr_set[d][s].store(false, std::memory_order_relaxed);
        }
    }

    void ensure_dynamic_shmem(int device, int slot, const void* func, int shmem)
    {
        // Only opt in to extended dynamic shared memory when needed (> 48 KiB);
        // setting small dynamic SMEM attributes on SM120 shrinks the carveout.
        if (shmem <= 49152) return;
        const bool cacheable = (device >= 0 && device < MAX_DEVICES && slot >= 0 && slot < kNumRates * kNumLayouts);
        if (cacheable && attr_set[device][slot].load(std::memory_order_acquire))
            return;
        std::lock_guard<std::mutex> lock(mtx);
        if (cacheable && attr_set[device][slot].load(std::memory_order_relaxed))
            return;
        cudaError_t err = cudaFuncSetAttribute(
            func,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem
        );
        if (err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles_frac cudaFuncSetAttribute(MaxDynamicSharedMemorySize=",
                shmem, ") failed on device ", device, ": ", cudaGetErrorString(err)
            );
        }
        if (cacheable)
            attr_set[device][slot].store(true, std::memory_order_release);
    }
};

FracQuantizeLaunchCache& quantize_frac_launch_cache()
{
    static FracQuantizeLaunchCache cache;
    return cache;
}

} // namespace

template <int KA, typename IO>
__global__ __launch_bounds__(NUM_THREADS, 1)
void quantize_tiles_frac_kernel
(
    const IO io,
    uint8_t* __restrict__ temp_edges_ptr,
    size_t tile_edge_stride_bytes,
    int num_tiles,
    int* __restrict__ status_flags
)
{
    static_assert(KA >= 1 && KA <= 3, "Half-rate MUL1 encoder supports KA in {1, 2, 3}");

    extern __shared__ uint8_t shbuf[];
    const int thread = threadIdx.x;

    constexpr int KB = KA + 1;
    constexpr int E_A = quantize_frac_edges_a(KA);
    constexpr int E_B = quantize_frac_edges_b(KA);
    constexpr int Q_A = 1 << KA;
    constexpr int Q_B = 1 << KB;
    constexpr int KR_A = 16 - KA;
    constexpr int KR_B = 16 - KB;
    constexpr int M_B = E_B / NUM_THREADS;      // 16 (KA=1), 8 (KA=2), 4 (KA=3)
    constexpr int PAIRS_B = M_B / 2;            // 8  (KA=1), 4 (KA=2), 2 (KA=3)
    constexpr int EVEN_IN_SHIFT = 16 - KB - KA; // 13 (KA=1), 11 (KA=2), 9 (KA=3)
    constexpr int ODD_IN_SHIFT = 16 - 2 * KB;   // 12 (KA=1), 10 (KA=2), 8 (KA=3)
    constexpr uint32_t MULT = cb_mult<2>();     // MUL1 multiplier 0x83DCD12Du
    constexpr uint32_t STEP_KB = MULT << KR_B;
    constexpr bool FP16_ACC = use_fp16_cost_acc<KA>();
    static_assert(Q_B * PAIRS_B == 32);
    static_assert(E_A == 2 * E_B);

    uint8_t* tile_edges = temp_edges_ptr + (size_t) blockIdx.x * tile_edge_stride_bytes;
    constexpr size_t ODD_EDGES_BASE = (size_t) 64 * (size_t) E_B;
    constexpr size_t EVEN_ROW_BYTES = (size_t) (E_B >> 1);
    constexpr size_t ODD_ROW_BYTES = (size_t) E_B;

    half* sh_input_tile = (half*) shbuf;
    half* sh_min = (half*) (shbuf + 512);
    int* sh_idx = (int*) (shbuf + 576);
    half* cost_A = (half*) (shbuf + 704);
    half* cost_B = cost_A + E_A;

    // Parity-invariant 32-half2 register cache of the 64 MUL1 codewords owned
    // by this thread across BOTH even and odd steps:
    //   encoded = (c << (16 - KB)) | (thread * M_B + m)
    // On even steps, c in [0, Q_B) is the choice and out_e = thread * M_B + m.
    // On odd steps, c = (c_odd << 1) | b where c_odd in [0, Q_A) is the choice
    // and out_e = (b << (16 - KB)) | (thread * M_B + m).
    half2 reg_tab[32];
    {
        uint32_t x_c = (uint32_t) (thread * M_B) * MULT;
        #pragma unroll
        for (int c = 0; c < Q_B; ++c)
        {
            #pragma unroll
            for (int p = 0; p < PAIRS_B; ++p)
            {
                reg_tab[c * PAIRS_B + p] = decode_premul_pair<2>(
                    x_c + (uint32_t) (2 * p) * MULT,
                    x_c + (uint32_t) (2 * p + 1) * MULT
                );
            }
            x_c += STEP_KB;
        }
    }

    const half2 hinf2 = __half2half2(H_INF);

    for (int tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x)
    {
        {
            int nonfinite = 0;
            if (thread < 256)
            {
                const float v = io.load(tile_idx, thread);
                nonfinite = !isfinite(v);
                sh_input_tile[thread] = __float2half_rn(v);
            }
            if (__syncthreads_or(nonfinite))
            {
                if (thread == 0)
                {
                    #pragma unroll 1
                    for (int ri = 0; ri < 256; ++ri)
                        io.store(tile_idx, ri, __int_as_float(0x7fc00000), 0);
                    if (status_flags) atomicOr(status_flags, EXL3_STATUS_NONFINITE);
                    io.flag(tile_idx, EXL3_STATUS_NONFINITE);
                }
                __syncthreads();
                continue;
            }
        }

        // Argmin over cost_A (size E_A) using the exact same warp+block tie order as quantize.cu.
        auto argmin_cost_a = [&]() -> int
        {
            half local_min = H_INF;
            int local_idx = -1;
            uint32_t local_key = 0xffffffffu;

            #pragma unroll
            for (int e = thread; e < E_A; e += NUM_THREADS)
            {
                half v = cost_A[e];
                if (__hlt(v, H_INF))
                {
                    uint32_t key = argmin_tie_key(e);
                    if (__hlt(v, local_min) || (__heq(v, local_min) && key < local_key))
                    {
                        local_min = v;
                        local_idx = e;
                        local_key = key;
                    }
                }
            }

            const int lane_id = thread & 31;
            const int warp_id = thread >> 5;

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                half other_min = __shfl_down_sync(__activemask(), local_min, offset, 32);
                int other_idx = __shfl_down_sync(__activemask(), local_idx, offset, 32);
                uint32_t other_key = __shfl_down_sync(__activemask(), local_key, offset, 32);
                if (__hlt(other_min, local_min) || (__heq(other_min, local_min) && other_key < local_key))
                {
                    local_min = other_min;
                    local_idx = other_idx;
                    local_key = other_key;
                }
            }

            if (lane_id == 0)
            {
                sh_min[warp_id] = local_min;
                sh_idx[warp_id] = local_idx;
            }
            __syncthreads();

            if (warp_id == 0)
            {
                local_min = sh_min[lane_id];
                local_idx = sh_idx[lane_id];
                local_key = (local_idx >= 0) ? argmin_tie_key(local_idx) : 0xffffffffu;

                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                {
                    half other_min = __shfl_down_sync(__activemask(), local_min, offset, 32);
                    int other_idx = __shfl_down_sync(__activemask(), local_idx, offset, 32);
                    uint32_t other_key = __shfl_down_sync(__activemask(), local_key, offset, 32);
                    if (__hlt(other_min, local_min) || (__heq(other_min, local_min) && other_key < local_key))
                    {
                        local_min = other_min;
                        local_idx = other_idx;
                        local_key = other_key;
                    }
                }
            }

            return local_idx;
        };

        auto backward = [&](int roll, bool write, int edge) -> int
        {
            if (thread == 0)
            {
                for (int i = 255; i >= 0; --i)
                {
                    const int ri = (i + roll) & 255;
                    if (ri & 1)
                    {
                        // Odd step: edge in [0, E_A), choice in [0, Q_A), prev_edge in [0, E_B).
                        const uint8_t b = tile_edges[ODD_EDGES_BASE + (size_t) (ri >> 1) * ODD_ROW_BYTES + (size_t) (edge >> 1)];
                        const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                        const int encoded = (k_val << KR_A) | edge;
                        edge = encoded >> KB;
                        if (write)
                            io.store(tile_idx, ri, __half2float(decode_3inst<2>(encoded)), (uint16_t) encoded);
                    }
                    else
                    {
                        // Even step: edge in [0, E_B), choice in [0, Q_B), prev_edge in [0, E_A).
                        const uint8_t b = tile_edges[(size_t) (ri >> 1) * EVEN_ROW_BYTES + (size_t) (edge >> 1)];
                        const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                        const int encoded = (k_val << KR_B) | edge;
                        edge = encoded >> KA;
                        if (write)
                            io.store(tile_idx, ri, __half2float(decode_3inst<2>(encoded)), (uint16_t) encoded);
                        else if (ri == 0) break;
                    }
                }
                sh_idx[0] = edge;
            }
            __syncthreads();
            return sh_idx[0];
        };

        int end_state = -1;
        for (int pass = 0; pass < 2; ++pass)
        {
            const int roll = (pass == 0) ? 128 : 0;
            const int pre_state = (pass == 0) ? -1 : end_state;
            const int store_from = (pass == 0) ? 128 : 0;
            const bool constrain = (pass != 0);

            // Even step (ri even): reads cost_A (E_A), writes cost_B (E_B) and row_edges (E_B / 2 B).
            auto run_even_step = [&](int i, bool is_first_rt, auto is_first_mode)
            {
                constexpr int MODE = decltype(is_first_mode)::value;
                const bool is_first = (MODE == 1) ? true : ((MODE == 0) ? false : is_first_rt);
                const int ri = (i + roll) & 255;
                const bool write_edges = (i >= store_from);

                const half wh = sh_input_tile[ri];
                const float wf = __half2float(wh);
                const half2 wf2 = __half2half2(wh);
                uint8_t* row_edges = tile_edges + (size_t) (ri >> 1) * EVEN_ROW_BYTES;

                constexpr int TILE_M_E = MIN(M_B, Q_A); // 2 (KA=1), 4 (KA=2), 4 (KA=3)
                constexpr int N_GROUPS_E = M_B / TILE_M_E; // 8 (KA=1), 2 (KA=2), 1 (KA=3)
                constexpr int PAIRS_E = TILE_M_E / 2;   // 1 (KA=1), 2 (KA=2), 2 (KA=3)
                const int base_e = thread * M_B;

                [[maybe_unused]] uint32_t nibble_acc = 0u;
                [[maybe_unused]] int nibble_pos = 0;

                #pragma unroll
                for (int g = 0; g < N_GROUPS_E; ++g)
                {
                    const int group_e = base_e + g * TILE_M_E;
                    const int in_low = group_e >> KA;

                    if constexpr (!FP16_ACC)
                    {
                        float min_err[TILE_M_E];
                        int min_k[TILE_M_E];

                        #pragma unroll
                        for (int c = 0; c < Q_B; ++c)
                        {
                            const int in_edge = (c << EVEN_IN_SHIFT) | in_low;
                            const bool invalid = is_first && constrain && (in_edge != pre_state);
                            const float inc = is_first ? 0.0f : __half2float(cost_A[in_edge]);

                            #pragma unroll
                            for (int p = 0; p < PAIRS_E; ++p)
                            {
                                float2 df = exl3_half2_to_float2(reg_tab[c * PAIRS_B + g * PAIRS_E + p]);
                                float d0 = df.x - wf;
                                float d1 = df.y - wf;
                                float e0 = invalid ? H_INF_F : (is_first ? (d0 * d0) : fmaf(d0, d0, inc));
                                float e1 = invalid ? H_INF_F : (is_first ? (d1 * d1) : fmaf(d1, d1, inc));
                                if (c == 0)
                                {
                                    min_err[2 * p] = e0;
                                    min_k[2 * p] = 0;
                                    min_err[2 * p + 1] = e1;
                                    min_k[2 * p + 1] = 0;
                                }
                                else
                                {
                                    if (e0 < min_err[2 * p]) { min_err[2 * p] = e0; min_k[2 * p] = c; }
                                    if (e1 < min_err[2 * p + 1]) { min_err[2 * p + 1] = e1; min_k[2 * p + 1] = c; }
                                }
                            }
                        }

                        #pragma unroll
                        for (int p = 0; p < PAIRS_E; ++p)
                        {
                            ((half2*) (cost_B + group_e))[p] = __halves2half2(
                                __float2half(min_err[2 * p]),
                                __float2half(min_err[2 * p + 1])
                            );
                        }

                        if (write_edges)
                        {
                            if constexpr (KA == 3) // N_GROUPS_E == 1, TILE_M_E == 4
                            {
                                uint16_t pk = (uint16_t) (min_k[0] | (min_k[1] << 4) | (min_k[2] << 8) | (min_k[3] << 12));
                                ((uint16_t*) (row_edges + (group_e >> 1)))[0] = pk;
                            }
                            else
                            {
                                #pragma unroll
                                for (int m = 0; m < TILE_M_E; ++m)
                                {
                                    nibble_acc |= ((uint32_t) min_k[m]) << (nibble_pos * 4);
                                    ++nibble_pos;
                                }
                                if (nibble_pos == 8)
                                {
                                    const int flush_e = group_e + TILE_M_E - 8;
                                    ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                    nibble_acc = 0u;
                                    nibble_pos = 0;
                                }
                            }
                        }
                    }
                    else
                    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
                        half2 me[PAIRS_E];
                        uint32_t mk[PAIRS_E];

                        if (is_first)
                        {
                            #pragma unroll
                            for (int c = 0; c < Q_B; ++c)
                            {
                                const int in_edge = (c << EVEN_IN_SHIFT) | in_low;
                                const bool invalid = constrain && (in_edge != pre_state);
                                const uint32_t cc = (uint32_t) c | ((uint32_t) c << 16);

                                #pragma unroll
                                for (int p = 0; p < PAIRS_E; ++p)
                                {
                                    half2 dh2 = __hsub2(reg_tab[c * PAIRS_B + g * PAIRS_E + p], wf2);
                                    half2 err2 = invalid ? hinf2 : __hmul2(dh2, dh2);
                                    if (c == 0)
                                    {
                                        me[p] = err2;
                                        mk[p] = 0u;
                                    }
                                    else
                                    {
                                        uint32_t mask = __hlt2_mask(err2, me[p]);
                                        me[p] = __hmin2(err2, me[p]);
                                        mk[p] = exl3_lop3_sel(cc, mk[p], mask);
                                    }
                                }
                            }
                        }
                        else
                        {
                            {
                                const half2 inc2 = __half2half2(cost_A[in_low]);
                                #pragma unroll
                                for (int p = 0; p < PAIRS_E; ++p)
                                {
                                    half2 dh2 = __hsub2(reg_tab[g * PAIRS_E + p], wf2);
                                    me[p] = __hfma2(dh2, dh2, inc2);
                                    mk[p] = 0u;
                                }
                            }
                            #pragma unroll
                            for (int c = 1; c < Q_B; ++c)
                            {
                                const half2 inc2 = __half2half2(cost_A[(c << EVEN_IN_SHIFT) | in_low]);
                                const uint32_t cc = (uint32_t) c | ((uint32_t) c << 16);

                                #pragma unroll
                                for (int p = 0; p < PAIRS_E; ++p)
                                {
                                    half2 dh2 = __hsub2(reg_tab[c * PAIRS_B + g * PAIRS_E + p], wf2);
                                    half2 err2 = __hfma2(dh2, dh2, inc2);
                                    uint32_t mask = __hlt2_mask(err2, me[p]);
                                    me[p] = __hmin2(err2, me[p]);
                                    mk[p] = exl3_lop3_sel(cc, mk[p], mask);
                                }
                            }
                        }

                        if constexpr (PAIRS_E == 2)
                        {
                            uint2 v;
                            memcpy(&v, me, 8);
                            ((uint2*) (cost_B + group_e))[0] = v;
                        }
                        else
                        {
                            ((half2*) (cost_B + group_e))[0] = me[0];
                        }

                        if (write_edges)
                        {
                            auto pack2_nib = [](uint32_t k2) -> uint32_t {
                                return (k2 & 0xfu) | ((k2 >> 12) & 0xf0u);
                            };
                            if constexpr (KA == 3) // N_GROUPS_E == 1, PAIRS_E == 2
                            {
                                uint16_t pk = (uint16_t) (pack2_nib(mk[0]) | (pack2_nib(mk[1]) << 8));
                                ((uint16_t*) (row_edges + (group_e >> 1)))[0] = pk;
                            }
                            else
                            {
                                #pragma unroll
                                for (int p = 0; p < PAIRS_E; ++p)
                                {
                                    nibble_acc |= pack2_nib(mk[p]) << (nibble_pos * 4);
                                    nibble_pos += 2;
                                }
                                if (nibble_pos == 8)
                                {
                                    const int flush_e = group_e + TILE_M_E - 8;
                                    ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                    nibble_acc = 0u;
                                    nibble_pos = 0;
                                }
                            }
                        }
#endif
                    }
                }

                __syncthreads();
            };

            // Odd step (ri odd): reads cost_B (E_B), writes cost_A (E_A) and row_edges (E_B B).
            // Never the first step of a pass (roll is even, so i=0 is always even).
            auto run_odd_step = [&](int i)
            {
                const int ri = (i + roll) & 255;
                const bool write_edges = (i >= store_from);

                const half wh = sh_input_tile[ri];
                const float wf = __half2float(wh);
                const half2 wf2 = __half2half2(wh);
                uint8_t* row_edges = tile_edges + ODD_EDGES_BASE + (size_t) (ri >> 1) * ODD_ROW_BYTES;

                constexpr int TILE_M_O = MIN(M_B, Q_B);    // 4 (KA=1), 8 (KA=2), 4 (KA=3)
                constexpr int N_GROUPS_O = M_B / TILE_M_O; // 4 (KA=1), 1 (KA=2), 1 (KA=3)
                constexpr int PAIRS_O = TILE_M_O / 2;      // 2 (KA=1), 4 (KA=2), 2 (KA=3)
                const int base_lo = thread * M_B;

                #pragma unroll
                for (int b = 0; b < 2; ++b)
                {
                    const int half_base = (b << KR_B) | base_lo;

                    [[maybe_unused]] uint32_t nibble_acc = 0u;
                    [[maybe_unused]] int nibble_pos = 0;

                    #pragma unroll
                    for (int g = 0; g < N_GROUPS_O; ++g)
                    {
                        const int group_off = g * TILE_M_O;
                        const int out_group_e = half_base + group_off;
                        const int base_in_low = (base_lo + group_off) >> KB;

                        if constexpr (!FP16_ACC)
                        {
                            float min_err[TILE_M_O];
                            int min_k[TILE_M_O];

                            #pragma unroll
                            for (int c_odd = 0; c_odd < Q_A; ++c_odd)
                            {
                                const int c = (c_odd << 1) | b;
                                const int in_edge = (c << ODD_IN_SHIFT) | base_in_low;
                                const float inc = __half2float(cost_B[in_edge]);

                                #pragma unroll
                                for (int p = 0; p < PAIRS_O; ++p)
                                {
                                    float2 df = exl3_half2_to_float2(reg_tab[c * PAIRS_B + g * PAIRS_O + p]);
                                    float d0 = df.x - wf;
                                    float d1 = df.y - wf;
                                    float e0 = fmaf(d0, d0, inc);
                                    float e1 = fmaf(d1, d1, inc);
                                    if (c_odd == 0)
                                    {
                                        min_err[2 * p] = e0;
                                        min_k[2 * p] = 0;
                                        min_err[2 * p + 1] = e1;
                                        min_k[2 * p + 1] = 0;
                                    }
                                    else
                                    {
                                        if (e0 < min_err[2 * p]) { min_err[2 * p] = e0; min_k[2 * p] = c_odd; }
                                        if (e1 < min_err[2 * p + 1]) { min_err[2 * p + 1] = e1; min_k[2 * p + 1] = c_odd; }
                                    }
                                }
                            }

                            #pragma unroll
                            for (int p = 0; p < PAIRS_O; ++p)
                            {
                                ((half2*) (cost_A + out_group_e))[p] = __halves2half2(
                                    __float2half(min_err[2 * p]),
                                    __float2half(min_err[2 * p + 1])
                                );
                            }

                            if (write_edges)
                            {
                                if constexpr (TILE_M_O == 8) // KA == 2
                                {
                                    uint32_t pk = ((uint32_t) min_k[0])
                                                | ((uint32_t) min_k[1] << 4)
                                                | ((uint32_t) min_k[2] << 8)
                                                | ((uint32_t) min_k[3] << 12)
                                                | ((uint32_t) min_k[4] << 16)
                                                | ((uint32_t) min_k[5] << 20)
                                                | ((uint32_t) min_k[6] << 24)
                                                | ((uint32_t) min_k[7] << 28);
                                    ((uint32_t*) (row_edges + (out_group_e >> 1)))[0] = pk;
                                }
                                else if constexpr (KA == 3) // N_GROUPS_O == 1, TILE_M_O == 4
                                {
                                    uint16_t pk = (uint16_t) (min_k[0] | (min_k[1] << 4) | (min_k[2] << 8) | (min_k[3] << 12));
                                    ((uint16_t*) (row_edges + (out_group_e >> 1)))[0] = pk;
                                }
                                else // KA == 1: N_GROUPS_O == 4, TILE_M_O == 4
                                {
                                    #pragma unroll
                                    for (int m = 0; m < TILE_M_O; ++m)
                                    {
                                        nibble_acc |= ((uint32_t) min_k[m]) << (nibble_pos * 4);
                                        ++nibble_pos;
                                    }
                                    if (nibble_pos == 8)
                                    {
                                        const int flush_e = out_group_e + TILE_M_O - 8;
                                        ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                        nibble_acc = 0u;
                                        nibble_pos = 0;
                                    }
                                }
                            }
                        }
                        else
                        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
                            half2 me[PAIRS_O];
                            uint32_t mk[PAIRS_O];

                            {
                                const int c0 = b;
                                const half2 inc2 = __half2half2(cost_B[(c0 << ODD_IN_SHIFT) | base_in_low]);
                                #pragma unroll
                                for (int p = 0; p < PAIRS_O; ++p)
                                {
                                    half2 dh2 = __hsub2(reg_tab[c0 * PAIRS_B + g * PAIRS_O + p], wf2);
                                    me[p] = __hfma2(dh2, dh2, inc2);
                                    mk[p] = 0u;
                                }
                            }
                            #pragma unroll
                            for (int c_odd = 1; c_odd < Q_A; ++c_odd)
                            {
                                const int c = (c_odd << 1) | b;
                                const half2 inc2 = __half2half2(cost_B[(c << ODD_IN_SHIFT) | base_in_low]);
                                const uint32_t cc = (uint32_t) c_odd | ((uint32_t) c_odd << 16);

                                #pragma unroll
                                for (int p = 0; p < PAIRS_O; ++p)
                                {
                                    half2 dh2 = __hsub2(reg_tab[c * PAIRS_B + g * PAIRS_O + p], wf2);
                                    half2 err2 = __hfma2(dh2, dh2, inc2);
                                    uint32_t mask = __hlt2_mask(err2, me[p]);
                                    me[p] = __hmin2(err2, me[p]);
                                    mk[p] = exl3_lop3_sel(cc, mk[p], mask);
                                }
                            }

                            if constexpr (PAIRS_O == 4)
                            {
                                uint4 v;
                                memcpy(&v, me, 16);
                                ((uint4*) (cost_A + out_group_e))[0] = v;
                            }
                            else
                            {
                                uint2 v;
                                memcpy(&v, me, 8);
                                ((uint2*) (cost_A + out_group_e))[0] = v;
                            }

                            if (write_edges)
                            {
                                auto pack2_nib = [](uint32_t k2) -> uint32_t {
                                    return (k2 & 0xfu) | ((k2 >> 12) & 0xf0u);
                                };
                                if constexpr (PAIRS_O == 4) // KA == 2
                                {
                                    uint32_t pk = pack2_nib(mk[0])
                                                | (pack2_nib(mk[1]) << 8)
                                                | (pack2_nib(mk[2]) << 16)
                                                | (pack2_nib(mk[3]) << 24);
                                    ((uint32_t*) (row_edges + (out_group_e >> 1)))[0] = pk;
                                }
                                else if constexpr (KA == 3) // N_GROUPS_O == 1, PAIRS_O == 2
                                {
                                    uint16_t pk = (uint16_t) (pack2_nib(mk[0]) | (pack2_nib(mk[1]) << 8));
                                    ((uint16_t*) (row_edges + (out_group_e >> 1)))[0] = pk;
                                }
                                else // KA == 1: N_GROUPS_O == 4, PAIRS_O == 2
                                {
                                    #pragma unroll
                                    for (int p = 0; p < PAIRS_O; ++p)
                                    {
                                        nibble_acc |= pack2_nib(mk[p]) << (nibble_pos * 4);
                                        nibble_pos += 2;
                                    }
                                    if (nibble_pos == 8)
                                    {
                                        const int flush_e = out_group_e + TILE_M_O - 8;
                                        ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                        nibble_acc = 0u;
                                        nibble_pos = 0;
                                    }
                                }
                            }
#endif
                        }
                    }
                }

                __syncthreads();
            };

            if constexpr (FP16_ACC)
            {
                run_even_step(0, true, std::integral_constant<int, 1>{});
                run_odd_step(1);
                for (int i = 2; i < 256; i += 2)
                {
                    run_even_step(i, false, std::integral_constant<int, 0>{});
                    run_odd_step(i + 1);
                }
            }
            else
            {
                for (int i = 0; i < 256; i += 2)
                {
                    run_even_step(i, i == 0, std::integral_constant<int, -1>{});
                    run_odd_step(i + 1);
                }
            }

            if (pass == 0)
            {
                end_state = argmin_cost_a();
                if (__syncthreads_or(thread == 0 && end_state < 0))
                {
                    if (thread == 0)
                    {
                        #pragma unroll 1
                        for (int ri = 0; ri < 256; ++ri)
                            io.store(tile_idx, ri, __int_as_float(0x7fc00000), 0);
                        if (status_flags) atomicOr(status_flags, EXL3_STATUS_SATURATED);
                        io.flag(tile_idx, EXL3_STATUS_SATURATED);
                    }
                    __syncthreads();
                    break;
                }
                end_state = backward(128, false, end_state);
            }
            else
            {
                int pass2_bad = 0;
                if (thread == 0)
                    pass2_bad = !__hlt(cost_A[end_state], H_INF);
                bool sat = (__syncthreads_or(pass2_bad) != 0);
                if (!sat)
                {
                    const int closed_state = backward(0, true, end_state);
                    sat = (closed_state != end_state);
                }
                if (sat)
                {
                    if (thread == 0)
                    {
                        #pragma unroll 1
                        for (int ri = 0; ri < 256; ++ri)
                            io.store(tile_idx, ri, __int_as_float(0x7fc00000), 0);
                        if (status_flags) atomicOr(status_flags, EXL3_STATUS_SATURATED);
                        io.flag(tile_idx, EXL3_STATUS_SATURATED);
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// Asynchronous FP64-rescaled bounded fallback for finite half-rate MUL1 tiles
// whose FP16 cumulative DP costs saturated in the fast kernel.
// Uses global temp_costs (E_A + E_B = 3 * E_B half) with zero dynamic SMEM.
template <typename IO>
__global__ __launch_bounds__(NUM_THREADS, 1)
void quantize_tiles_frac_rescaled_kernel
(
    const IO io,
    half* __restrict__ temp_costs_ptr,
    uint8_t* __restrict__ temp_edges_ptr,
    int num_tiles,
    int ka,
    int* __restrict__ status_flags
)
{
    const int flags = *status_flags;
    if (flags == 0) return;
    __syncthreads();

    const int thread = threadIdx.x;
    if ((flags & EXL3_STATUS_SATURATED) == 0)
    {
        if (thread == 0) *status_flags = 0;
        return;
    }

    __shared__ float sh_in[256];
    __shared__ double sh_min[NUM_THREADS];
    __shared__ int sh_idx[NUM_THREADS];

    const int kb = ka + 1;
    const int e_a = quantize_frac_edges_a(ka);
    const int e_b = quantize_frac_edges_b(ka);
    const size_t odd_edges_base = (size_t) 64 * (size_t) e_b;
    const size_t even_row_bytes = (size_t) (e_b >> 1);
    const size_t odd_row_bytes = (size_t) e_b;
    const double d_inf = __longlong_as_double(0x7ff0000000000000LL);

    uint8_t* tile_edges = temp_edges_ptr;
    half* cost_a = temp_costs_ptr;
    half* cost_b = temp_costs_ptr + e_a;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx)
    {
        if (!isnan(io.output0(tile_idx))) continue;

        if ((flags & EXL3_STATUS_NONFINITE) != 0)
        {
            const int bad = (thread < 256) ? (!isfinite(io.load(tile_idx, thread))) : 0;
            if (__syncthreads_or(bad)) continue;
        }

        double m_val = 0.0;
        if (thread < 256)
        {
            const float v = io.load(tile_idx, thread);
            sh_in[thread] = v;
            const double aw = fabs((double) v);
            m_val = (aw <= 4.0) ? ((aw + 4.0) * (aw + 4.0)) : (16.0 * aw);
        }
        sh_min[thread] = m_val;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1)
        {
            if (thread < s) sh_min[thread] += sh_min[thread + s];
            __syncthreads();
        }
        const double m_total = sh_min[0];
        const double inv_scale = (m_total > 16384.0) ? (16384.0 / m_total) : 1.0;
        __syncthreads();

        int end_state = -1;
        bool failed = false;

        for (int pass = 0; pass < 2; ++pass)
        {
            const int roll = (pass == 0) ? 128 : 0;
            const int pre_state = (pass == 0) ? -1 : end_state;
            const int store_from = (pass == 0) ? 128 : 0;
            const bool constrain = (pass != 0);

            for (int i = 0; i < 256; ++i)
            {
                const int ri = (i + roll) & 255;
                const bool write_edges = (i >= store_from);
                const bool odd = (ri & 1) != 0;

                const int k_in = odd ? kb : ka;
                const int k_out = odd ? ka : kb;
                const int kr_out = 16 - k_out;
                const int q_out = 1 << k_out;
                const int e_out = odd ? e_a : e_b;
                const half* tc_in = odd ? cost_b : cost_a;
                half* tc_out = odd ? cost_a : cost_b;
                uint8_t* row_edges = odd
                    ? (tile_edges + odd_edges_base + (size_t) (ri >> 1) * odd_row_bytes)
                    : (tile_edges + (size_t) (ri >> 1) * even_row_bytes);

                const double w = (double) sh_in[ri];
                const double wc = fmax(-4.0, fmin(4.0, w));

                auto eval_edge = [&](int out_e, int& out_best_k) -> half
                {
                    double best_err = d_inf;
                    int best_k = -1;
                    for (int k = 0; k < q_out; ++k)
                    {
                        const int encoded = (k << kr_out) | out_e;
                        const int in_edge = encoded >> k_in;
                        if (i == 0 && constrain && in_edge != pre_state) continue;
                        double inc = 0.0;
                        if (i > 0)
                        {
                            const half h_inc = tc_in[in_edge];
                            if (!__hlt(h_inc, H_INF)) continue;
                            inc = (double) __half2float(h_inc);
                        }
                        const double d = (double) __half2float(decode_3inst<2>((uint32_t) encoded));
                        const double step_err = (d - wc) * (d + wc - 2.0 * w) * inv_scale;
                        const double total_err = inc + step_err;
                        if (total_err < best_err)
                        {
                            best_err = total_err;
                            best_k = k;
                        }
                    }
                    out_best_k = (best_k >= 0) ? best_k : 0;
                    return (best_k >= 0) ? __float2half((float) best_err) : H_INF;
                };

                const int half_edges = e_out >> 1;
                for (int pair_e = thread; pair_e < half_edges; pair_e += NUM_THREADS)
                {
                    int k0 = 0, k1 = 0;
                    const int e0 = pair_e << 1;
                    const int e1 = e0 | 1;
                    tc_out[e0] = eval_edge(e0, k0);
                    tc_out[e1] = eval_edge(e1, k1);
                    if (write_edges)
                        row_edges[pair_e] = (uint8_t) ((k0 & 0x0f) | ((k1 & 0x0f) << 4));
                }
                __syncthreads();
            }

            if (pass == 0)
            {
                double local_min = d_inf;
                int local_idx = -1;
                for (int e = thread; e < e_a; e += NUM_THREADS)
                {
                    const half hv = cost_a[e];
                    if (__hlt(hv, H_INF))
                    {
                        const double v = (double) __half2float(hv);
                        if (v < local_min || (v == local_min && (local_idx < 0 || e < local_idx)))
                        {
                            local_min = v;
                            local_idx = e;
                        }
                    }
                }
                sh_min[thread] = local_min;
                sh_idx[thread] = local_idx;
                __syncthreads();

                for (int stride = NUM_THREADS >> 1; stride > 0; stride >>= 1)
                {
                    if (thread < stride)
                    {
                        double om = sh_min[thread + stride];
                        int oi = sh_idx[thread + stride];
                        double lm = sh_min[thread];
                        int li = sh_idx[thread];
                        if (oi >= 0 && (li < 0 || om < lm || (om == lm && oi < li)))
                        {
                            sh_min[thread] = om;
                            sh_idx[thread] = oi;
                        }
                    }
                    __syncthreads();
                }

                if (thread == 0)
                {
                    int edge = sh_idx[0];
                    if (edge >= 0)
                    {
                        for (int i = 255; i >= 0; --i)
                        {
                            const int ri = (i + 128) & 255;
                            if (ri & 1)
                            {
                                const uint8_t b = tile_edges[odd_edges_base + (size_t) (ri >> 1) * odd_row_bytes + (size_t) (edge >> 1)];
                                const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                                const int encoded = (k_val << (16 - ka)) | edge;
                                edge = encoded >> kb;
                            }
                            else
                            {
                                const uint8_t b = tile_edges[(size_t) (ri >> 1) * even_row_bytes + (size_t) (edge >> 1)];
                                const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                                const int encoded = (k_val << (16 - kb)) | edge;
                                edge = encoded >> ka;
                                if (ri == 0) break;
                            }
                        }
                    }
                    sh_idx[0] = edge;
                }
                __syncthreads();
                end_state = sh_idx[0];
                if (end_state < 0)
                {
                    failed = true;
                    break;
                }
            }
            else
            {
                if (thread == 0)
                {
                    int edge = end_state;
                    bool ok = __hlt(cost_a[end_state], H_INF);
                    if (ok)
                    {
                        for (int i = 255; i >= 0; --i)
                        {
                            const int ri = i;
                            if (ri & 1)
                            {
                                const uint8_t b = tile_edges[odd_edges_base + (size_t) (ri >> 1) * odd_row_bytes + (size_t) (edge >> 1)];
                                const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                                const int encoded = (k_val << (16 - ka)) | edge;
                                edge = encoded >> kb;
                                io.store(tile_idx, ri, __half2float(decode_3inst<2>((uint32_t) encoded)), (uint16_t) encoded);
                            }
                            else
                            {
                                const uint8_t b = tile_edges[(size_t) (ri >> 1) * even_row_bytes + (size_t) (edge >> 1)];
                                const int k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                                const int encoded = (k_val << (16 - kb)) | edge;
                                edge = encoded >> ka;
                                io.store(tile_idx, ri, __half2float(decode_3inst<2>((uint32_t) encoded)), (uint16_t) encoded);
                            }
                        }
                        if (edge != end_state) ok = false;
                    }
                    if (!ok)
                    {
                        for (int ri = 0; ri < 256; ++ri)
                            io.store(tile_idx, ri, __int_as_float(0x7fc00000), 0);
                        io.flag(tile_idx, EXL3_STATUS_FALLBACK_FAILED);
                    }
                }
                __syncthreads();
            }
        }

        if (failed && thread < 256)
        {
            io.store(tile_idx, thread, __int_as_float(0x7fc00000), 0);
            if (thread == 0) io.flag(tile_idx, EXL3_STATUS_FALLBACK_FAILED);
        }
        __syncthreads();
    }

    if (thread == 0) *status_flags = 0;
}

template <typename IO>
using QuantizeFracKernelFn = void (*)(const IO, uint8_t*, size_t, int, int*);

template <typename IO>
QuantizeFracKernelFn<IO> quantize_frac_kernel_for(int ka)
{
    static constexpr QuantizeFracKernelFn<IO> fns[3] =
    {
        quantize_tiles_frac_kernel<1, IO>,
        quantize_tiles_frac_kernel<2, IO>,
        quantize_tiles_frac_kernel<3, IO>,
    };
    return fns[ka - 1];
}

namespace
{

struct QuantizeFracLaunchPlan
{
    int device;
    int ka;
    int shmem;
    int grid;
    int attr_slot;
    size_t tile_edge_stride_bytes;
};

QuantizeFracLaunchPlan plan_quantize_frac_launch
(
    const at::Tensor& temp_costs,
    const at::Tensor& temp_edges,
    int ka,
    int64_t mask,
    int64_t num_tiles
)
{
    TORCH_CHECK(ka >= 1 && ka <= 3, "EXL3 quantize_tiles_frac requires KA in 1..3 (1.5 / 2.5 / 3.5 bpw), got KA=", ka);
    TORCH_CHECK(mask == EXL3_FRAC_MASK, "EXL3 quantize_tiles_frac requires MASK=0xAAAA, got ", mask);

    const int e_b = quantize_frac_edges_b(ka);
    const size_t req_edge_bytes = quantize_frac_edge_tile_bytes(ka);

    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    TORCH_CHECK_DIM(temp_costs, 3);
    TORCH_CHECK_SIZE(temp_costs, 1, 3);
    TORCH_CHECK_SIZE(temp_costs, 2, e_b);
    TORCH_CHECK(temp_costs.is_contiguous(), "temp_costs must be contiguous");

    TORCH_CHECK_DTYPE(temp_edges, kByte);
    TORCH_CHECK_DIM(temp_edges, 3);
    TORCH_CHECK_SIZE(temp_edges, 1, 128);
    TORCH_CHECK_SIZE(temp_edges, 2, 3 * (e_b >> 1));
    TORCH_CHECK(temp_edges.is_contiguous(), "temp_edges must be contiguous");

    QuantizeFracLaunchPlan plan;
    plan.ka = ka;
    plan.tile_edge_stride_bytes = (size_t) temp_edges.stride(0) * (size_t) temp_edges.element_size();
    TORCH_CHECK(plan.tile_edge_stride_bytes == req_edge_bytes, "temp_edges stride mismatch for half-rate encoder");

    int device = -1;
    cudaError_t dev_err = cudaGetDevice(&device);
    if (dev_err != cudaSuccess)
    {
        (void) cudaGetLastError();
        TORCH_CHECK(false, "EXL3 quantize_tiles_frac cudaGetDevice failed: ", cudaGetErrorString(dev_err));
    }
    plan.device = device;
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int scratch_slots = (int) MIN(temp_costs.size(0), temp_edges.size(0));
    TORCH_CHECK(scratch_slots > 0, "temp scratch buffers must have positive batch size");
    plan.grid = (int) MIN(num_tiles, (int64_t) MIN(scratch_slots, num_sms));

    const int max_shmem = quantize_launch_cache().get_max_shmem(device);
    TORCH_CHECK(max_shmem > 0, "EXL3 quantize_tiles_frac could not query the device shared-memory limit.");
    plan.shmem = quantize_frac_shmem_bytes(ka);

    TORCH_CHECK
    (
        plan.shmem <= max_shmem,
        "EXL3 quantize_tiles_frac needs ", plan.shmem, " B of dynamic shared memory "
        "for K=", ka, ".5 (KA=", ka, "), but this device allows at most ", max_shmem,
        " B per block. Use bits >= 2.5 for this codebook on this GPU."
    );
    plan.attr_slot = ka - 1;
    return plan;
}

template <typename IO>
void launch_quantize_frac
(
    const IO& io,
    const QuantizeFracLaunchPlan& plan,
    const at::Tensor& temp_costs,
    const at::Tensor& temp_edges,
    int num_tiles,
    const c10::cuda::CUDAStream& cuda_stream,
    int attr_slot_base,
    const char* what
)
{
    cudaStream_t stream = cuda_stream.stream();
    auto fn = quantize_frac_kernel_for<IO>(plan.ka);
    quantize_frac_launch_cache().ensure_dynamic_shmem(
        plan.device, attr_slot_base + plan.attr_slot, (const void*) fn, plan.shmem
    );

    auto* status_entry = quantize_stream_status_cache().get_entry(plan.device, cuda_stream);
    std::lock_guard<std::mutex> stream_pair_lock(status_entry->launch_mtx);

    fn<<<plan.grid, NUM_THREADS, plan.shmem, stream>>>
    (
        io,
        (uint8_t*) temp_edges.data_ptr(),
        plan.tile_edge_stride_bytes,
        num_tiles,
        status_entry->d_flag
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        (void) cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream);
        (void) cudaGetLastError();
        TORCH_CHECK(false, "EXL3 ", what, " fast kernel launch failed: ", cudaGetErrorString(err));
    }

    quantize_tiles_frac_rescaled_kernel<IO><<<1, NUM_THREADS, 0, stream>>>
    (
        io,
        (half*) temp_costs.data_ptr(),
        (uint8_t*) temp_edges.data_ptr(),
        num_tiles,
        plan.ka,
        status_entry->d_flag
    );
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        (void) cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream);
        (void) cudaGetLastError();
        TORCH_CHECK(false, "EXL3 ", what, " rescaled fallback launch failed: ", cudaGetErrorString(err));
    }
}

} // namespace

void quantize_tiles_frac
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int ka,
    int64_t mask
)
{
    TORCH_CHECK(input_tiles.is_cuda(), "input_tiles must be CUDA/HIP");
    TORCH_CHECK(output_tiles.device() == input_tiles.device(), "output_tiles must be on input_tiles' device");
    TORCH_CHECK(output_indices.device() == input_tiles.device(), "output_indices must be on input_tiles' device");
    TORCH_CHECK(temp_costs.device() == input_tiles.device(), "temp_costs must be on input_tiles' device");
    TORCH_CHECK(temp_edges.device() == input_tiles.device(), "temp_edges must be on input_tiles' device");

    const at::cuda::OptionalCUDAGuard device_guard(input_tiles.device());
    const c10::cuda::CUDAStream cuda_stream = at::cuda::getCurrentCUDAStream();

    TORCH_CHECK_DIM(input_tiles, 2);
    TORCH_CHECK_SIZE(input_tiles, 1, 256);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK(input_tiles.is_contiguous(), "input_tiles must be contiguous");
    TORCH_CHECK(output_tiles.is_contiguous(), "output_tiles must be contiguous");
    TORCH_CHECK(output_indices.is_contiguous(), "output_indices must be contiguous");

    const int64_t num_tiles = input_tiles.size(0);
    if (!num_tiles) return;
    TORCH_CHECK(num_tiles <= (int64_t) INT32_MAX, "quantize_tiles_frac tile count exceeds int32");

    const QuantizeFracLaunchPlan plan = plan_quantize_frac_launch(temp_costs, temp_edges, ka, mask, num_tiles);
    const FlatTileIO io
    {
        (const float*) input_tiles.data_ptr(),
        (float*) output_tiles.data_ptr(),
        (uint16_t*) output_indices.data_ptr()
    };
    launch_quantize_frac(io, plan, temp_costs, temp_edges, (int) num_tiles, cuda_stream, 0, "quantize_tiles_frac");
}

void quantize_tiles_frac_batch
(
    at::Tensor input_rows,
    at::Tensor output_rows,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    at::Tensor status,
    int ka,
    int64_t mask
)
{
    TORCH_CHECK(input_rows.is_cuda(), "input_rows must be CUDA/HIP");
    for (const at::Tensor* t : {&output_rows, &output_indices, &temp_costs, &temp_edges, &status})
        TORCH_CHECK(t->device() == input_rows.device(), "quantize_tiles_frac_batch tensors must share input_rows' device");

    const at::cuda::OptionalCUDAGuard device_guard(input_rows.device());
    const c10::cuda::CUDAStream cuda_stream = at::cuda::getCurrentCUDAStream();

    TORCH_CHECK_DIM(input_rows, 3);
    TORCH_CHECK_DIM(output_rows, 3);
    TORCH_CHECK_DIM(output_indices, 3);
    TORCH_CHECK_DIM(status, 1);
    TORCH_CHECK_DTYPE(input_rows, kFloat);
    TORCH_CHECK_DTYPE(output_rows, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK_DTYPE(status, kInt);

    const int64_t M = input_rows.size(0);
    const int64_t n = input_rows.size(2);
    TORCH_CHECK_SIZE(input_rows, 1, 16);
    TORCH_CHECK(n % 16 == 0, "quantize_tiles_frac_batch width must be a multiple of 16, got ", n);
    TORCH_CHECK(output_rows.size(0) == M && output_rows.size(1) == 16 && output_rows.size(2) == n,
                "output_rows must have input_rows' shape");
    TORCH_CHECK(output_indices.size(0) == M && output_indices.size(1) == n / 16 && output_indices.size(2) == 256,
                "output_indices must be [M, n / 16, 256]");
    TORCH_CHECK(status.size(0) == M && status.is_contiguous(), "status must be a contiguous [M] int32 tensor");

    const int64_t tiles_n = n / 16;
    const int64_t num_tiles = M * tiles_n;
    if (!num_tiles) return;
    TORCH_CHECK(num_tiles <= (int64_t) INT32_MAX, "quantize_tiles_frac_batch tile count exceeds int32");

    for (const at::Tensor* t : {&input_rows, &output_rows})
    {
        TORCH_CHECK(t->stride(2) == 1, "rows need a unit column stride");
        TORCH_CHECK(t->stride(1) >= n, "rows of one projection must not overlap");
        TORCH_CHECK(M == 1 || t->stride(0) >= 16 * t->stride(1), "projections must not overlap");
    }
    TORCH_CHECK(output_indices.stride(2) == 1 && output_indices.stride(1) == 256,
                "output_indices tiles must be contiguous 256-element rows");
    TORCH_CHECK(M == 1 || output_indices.stride(0) >= 256 * tiles_n, "index projections must not overlap");
    TORCH_CHECK(!spans_overlap(input_rows, output_rows), "input_rows must not alias output_rows");
    TORCH_CHECK(!spans_overlap(input_rows, output_indices) && !spans_overlap(output_rows, output_indices)
                && !spans_overlap(status, output_rows) && !spans_overlap(status, output_indices),
                "quantize_tiles_frac_batch outputs must not alias");

    const QuantizeFracLaunchPlan plan = plan_quantize_frac_launch(temp_costs, temp_edges, ka, mask, num_tiles);
    const RowsTileIO io
    {
        (const float*) input_rows.data_ptr(),
        (float*) output_rows.data_ptr(),
        (uint16_t*) output_indices.data_ptr(),
        input_rows.stride(0),
        input_rows.stride(1),
        output_rows.stride(0),
        output_rows.stride(1),
        output_indices.stride(0),
        (int) tiles_n,
        status.data_ptr<int>()
    };
    launch_quantize_frac(
        io, plan, temp_costs, temp_edges, (int) num_tiles, cuda_stream,
        FracQuantizeLaunchCache::kNumRates, "quantize_tiles_frac_batch"
    );
}
