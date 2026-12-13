#include <climits>
#include <cuda_fp16.h>
#include "reconstruct.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../frag.cuh"
#include "exl3_dq.cuh"

// TODO: Benchmark, profile, unit test

template <int K, int cb>
__global__ __launch_bounds__(256)
void reconstruct_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    unsigned int groups_n
)
{
    constexpr int packed_size = 256 * K / 16;  // in uint16s

    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    const size_t k = blockIdx.x / groups_n;
    const size_t n = static_cast<size_t>(blockIdx.x % groups_n) * 8;
    const size_t blocks_n = static_cast<size_t>(groups_n) * 8;

    // Load packed 16*128 tile
    __shared__ uint32_t s_packed[8][packed_size / 2];
    g_packed += (k * blocks_n + n) * packed_size;
    for (int s = t; s < packed_size * 8 / 8; s += 256)
        ((int4*) s_packed)[s] = ((int4*) g_packed)[s];
    __syncthreads();

    // Dequant
    FragB frag[2];
    dq_dispatch<K, cb>(s_packed[warp_id], lane_id * 8, frag[0], frag[1]);

    // Shuffle from tensor core layout to row major tile
//    __shared__ half tile[16 * 8 * 16];
    __shared__ half2 tile[16][8][8];

    // __activemask() is the active-lane set with the right width on both CUDA
    // and HIP (a 32-bit literal fails HIP's 64-bit shuffle-mask static_assert).
    half2 n0 = __shfl_down_sync(__activemask(), frag[0][0], 4, 32);
    half2 n1 = __shfl_down_sync(__activemask(), frag[0][1], 4, 32);
    half2 n2 = __shfl_down_sync(__activemask(), frag[1][0], 4, 32);
    half2 n3 = __shfl_down_sync(__activemask(), frag[1][1], 4, 32);
    __syncwarp();

    if (!(lane_id & 4))
    {
        half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
        half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
        half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
        half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
        half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
        half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
        half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
        half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
        int r0 = (lane_id % 4) * 2;
        int r1 = r0 + 1;
        int r2 = r0 + 8;
        int r3 = r0 + 9;
        int c0 = lane_id / 8;
        int c1 = c0 + 4;
        tile[r0][warp_id][c0] = m0;
        tile[r1][warp_id][c0] = m1;
        tile[r2][warp_id][c0] = m2;
        tile[r3][warp_id][c0] = m3;
        tile[r0][warp_id][c1] = m4;
        tile[r1][warp_id][c1] = m5;
        tile[r2][warp_id][c1] = m6;
        tile[r3][warp_id][c1] = m7;
    }
    __syncthreads();

    // Store unpacked tile
    int r = t / 16;
    int c = t % 16;
    int4* tile_int4 = (reinterpret_cast<int4*> (tile));
    int4* out_int4 = ((int4*) g_unpacked) + (k * 16 + r) * 2 * blocks_n + n * 2 + c;
    *out_int4 = tile_int4[t];
}

#define __(i, cb) reconstruct_kernel<i, cb>
constexpr auto reconstruct_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2)
};
#undef __

/*
Reconstruct encoded+packed tensor
*/
void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    int64_t K,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(K >= 1 && K <= 8, "K must be between 1 and 8");
    TORCH_CHECK(packed.is_cuda() && packed.device() == unpacked.device(), "expected one GPU");
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "expected contiguous tensors");
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DIM(unpacked, 2);
    TORCH_CHECK_DIV(packed, 1, 8);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed.data_ptr()) |
                 reinterpret_cast<uintptr_t>(unpacked.data_ptr())) % 16 == 0, "expected 16-byte alignment");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 1, 16);
    TORCH_CHECK_SIZE(packed, 2, 256 * K / 16);
    TORCH_CHECK_DTYPE(unpacked, kHalf);

    const auto groups = unpacked.numel() / (16 * 128);
    TORCH_CHECK(groups <= INT_MAX, "too many reconstruction groups");
    if (!groups) return;
    dim3 blockDim(256);
    dim3 gridDim(static_cast<unsigned int>(groups));

    int cbi = K - 1;
    if (mcg) cbi += 8;
    else if (mul1) cbi += 16;

    TORCH_CHECK(cbi >= 0 && static_cast<size_t>(cbi) < reconstruct_kernel_instances.size(), "invalid codebook index");

    // See pack.cu: an indexed instantiation is mis-parsed by HIPify, so bind it to
    // a local identifier before the launch.
    auto reconstruct_kernel = reconstruct_kernel_instances[cbi];
    reconstruct_kernel<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        static_cast<unsigned int>(packed.size(1) / 8)
    );
    cuda_check(cudaPeekAtLastError());
}

namespace
{

constexpr int64_t EXL3_RECONSTRUCT_FRAC_MASK = 0xAAAA;

template <int KA>
__global__ __launch_bounds__(128)
void reconstruct_frac_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    size_t rows,
    size_t cols
)
{
    static_assert(KA >= 1 && KA <= 3, "Half-rate reconstruct_frac supports KA in {1, 2, 3}");
    constexpr int BPB = 16 * KA + 8;  // uint16 words per tile: 24 / 40 / 56
    constexpr int NW = BPB / 2;       // uint32 words per tile: 12 / 20 / 28
    constexpr int R = NW * 32;
    constexpr int PAIR_BITS = 2 * KA + 1;

    __shared__ uint32_t s_words[4][NW];
    __shared__ half s_tile[4][16][16];

    const int group_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const size_t total_tiles = rows * cols;
    const size_t tile_batches = (total_tiles + 3u) >> 2;
    const size_t out_stride = cols * (size_t) 16;

    auto extract_window = [&](int i) -> uint32_t
    {
        const int s_end = (i >> 1) * PAIR_BITS + ((i & 1) ? PAIR_BITS : KA);
        int start = s_end - 16;
        if (start < 0) start += R;
        const int wi = start >> 5;
        const int wn = (wi + 1 == NW) ? 0 : (wi + 1);
        const int o = start & 31;
        const uint64_t merged = ((uint64_t) s_words[group_id][wi] << 32)
                              | (uint64_t) s_words[group_id][wn];
        return (uint32_t) ((merged >> (48 - o)) & 0xFFFFu);
    };

    for (size_t tb = (size_t) blockIdx.x; tb < tile_batches; tb += (size_t) gridDim.x)
    {
        const size_t tile = tb * 4u + (size_t) group_id;
        if (tile < total_tiles)
        {
            const uint32_t* src = (const uint32_t*) (g_packed + tile * (size_t) BPB);
            if (lane_id < NW)
                s_words[group_id][lane_id] = src[lane_id];
        }
        __syncthreads();

        if (tile < total_tiles)
        {
            const int base_i = lane_id * 8;
            const half2 d01 = decode_3inst_2<2>(extract_window(base_i + 0), extract_window(base_i + 1));
            const half2 d23 = decode_3inst_2<2>(extract_window(base_i + 2), extract_window(base_i + 3));
            const half2 d45 = decode_3inst_2<2>(extract_window(base_i + 4), extract_window(base_i + 5));
            const half2 d67 = decode_3inst_2<2>(extract_window(base_i + 6), extract_window(base_i + 7));

            const int r0 = (lane_id & 3) * 2;
            const int c0 = lane_id >> 2;
            s_tile[group_id][r0 + 0][c0 + 0] = __low2half(d01);
            s_tile[group_id][r0 + 1][c0 + 0] = __high2half(d01);
            s_tile[group_id][r0 + 8][c0 + 0] = __low2half(d23);
            s_tile[group_id][r0 + 9][c0 + 0] = __high2half(d23);
            s_tile[group_id][r0 + 0][c0 + 8] = __low2half(d45);
            s_tile[group_id][r0 + 1][c0 + 8] = __high2half(d45);
            s_tile[group_id][r0 + 8][c0 + 8] = __low2half(d67);
            s_tile[group_id][r0 + 9][c0 + 8] = __high2half(d67);
        }
        __syncthreads();

        if (tile < total_tiles)
        {
            const size_t tile_r = tile / cols;
            const size_t tile_c = tile - tile_r * cols;
            const int r = lane_id >> 1;
            const int c8 = lane_id & 1;
            const size_t out_row = tile_r * (size_t) 16 + (size_t) r;
            const size_t out_col = tile_c * (size_t) 16 + (size_t) (c8 * 8);
            ((int4*) (g_unpacked + out_row * out_stride + out_col))[0] =
                ((const int4*) (&s_tile[group_id][r][c8 * 8]))[0];
        }
        __syncthreads();
    }
}

using ReconstructFracFn = void (*)(half*, const uint16_t*, size_t, size_t);

constexpr std::array<ReconstructFracFn, 3> reconstruct_frac_instances =
{
    reconstruct_frac_kernel<1>,
    reconstruct_frac_kernel<2>,
    reconstruct_frac_kernel<3>,
};

} // namespace

void reconstruct_frac
(
    at::Tensor unpacked,
    at::Tensor packed,
    int ka,
    int64_t mask,
    bool mcg,
    bool mul1
)
{
    TORCH_CHECK(unpacked.is_cuda() && packed.is_cuda(), "reconstruct_frac tensors must be CUDA/HIP");
    TORCH_CHECK(unpacked.device() == packed.device(), "reconstruct_frac tensors must share a device");
    TORCH_CHECK(ka >= 1 && ka <= 3, "reconstruct_frac requires KA in 1..3 (1.5 / 2.5 / 3.5 bpw), got ", ka);
    TORCH_CHECK(mask == EXL3_RECONSTRUCT_FRAC_MASK, "reconstruct_frac requires MASK=0xAAAA, got ", mask);
    TORCH_CHECK(mul1 && !mcg, "reconstruct_frac supports only the MUL1 codebook");

    TORCH_CHECK_DIM(unpacked, 2);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK(unpacked.is_contiguous() && packed.is_contiguous(), "reconstruct_frac tensors must be contiguous");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 1, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * ka + 8);

    const size_t rows = (size_t) packed.size(0);
    const size_t cols = (size_t) packed.size(1);
    const size_t total_tiles = rows * cols;
    if (!total_tiles) return;

    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t blocks = (total_tiles + 3u) >> 2;
    const unsigned int grid_x = (unsigned int) (blocks < 65535u ? blocks : 65535u);
    auto recon_fn = reconstruct_frac_instances[ka - 1];
    recon_fn<<<dim3(grid_x), dim3(128), 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        rows,
        cols
    );
    cuda_check(cudaPeekAtLastError());
}
