#include <climits>
#include <cuda_fp16.h>
#include "pack.cuh"
#include "quantize.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "codebook.cuh"

template <int K>
__global__ __launch_bounds__(128)
void pack_trellis_kernel
(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked
)
{
    constexpr int packed_size = 256 * K / 16;
    __shared__ uint16_t s_unpacked[256];
    __shared__ uint16_t s_packed[packed_size];

    int t = threadIdx.x;
    g_packed += static_cast<size_t>(blockIdx.x) * packed_size;
    g_unpacked += static_cast<size_t>(blockIdx.x) * 256;

    ((uint32_t*) s_unpacked)[t] = ((uint32_t*) g_unpacked)[t];
    __syncthreads();

    // 16 spans of 16 weights to guarantee alignment for any K
    const int spans = 16;
    const int len = 256 / spans;
    if (t < spans)
    {
        int i = len * t;
        int j = K * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < len; ++n)
        {
            uint32_t v = (uint32_t) s_unpacked[i];
            v &= ((1 << K) - 1);
            k -= K;
            buf |= (v << k);
            if (k <= 16)
            {
                s_packed[j] = (uint16_t) (buf >> 16);
                buf <<= 16;
                k += 16;
                j++;
            }
            i++;
        }
    }
    __syncthreads();

    if (t < packed_size / 2)
        ((uint32_t*) g_packed)[t] = SWAP16(((uint32_t*) s_packed)[t]);;
}

#define __(i) pack_trellis_kernel<i>
constexpr auto pack_trellis_kernel_instances = std::array
{
    __(1), __(2), __(3), __(4), __(5), __(6), __(7), __(8)
};
#undef __

static unsigned int check_trellis(const at::Tensor& packed, const at::Tensor& unpacked, int64_t K)
{
    TORCH_CHECK(K >= 1 && K <= 8, "K must be between 1 and 8");
    TORCH_CHECK(packed.is_cuda() && packed.device() == unpacked.device(), "expected one GPU");
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "expected contiguous tensors");
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DTYPE(unpacked, kShort);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed.data_ptr()) |
                 reinterpret_cast<uintptr_t>(unpacked.data_ptr())) % 4 == 0, "expected 4-byte alignment");
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1);
    TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256);
    TORCH_CHECK_SIZE(packed, 2, 256 * K / 16);

    const auto total_tiles = unpacked.numel() / 256;
    TORCH_CHECK(total_tiles <= INT_MAX, "too many trellis tiles");
    return static_cast<unsigned int>(total_tiles);
}

void pack_trellis
(
    at::Tensor packed,
    at::Tensor unpacked,
    int64_t K
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto total_tiles = check_trellis(packed, unpacked, K);
    if (!total_tiles) return;
    dim3 blockDim(128);
    dim3 gridDim(total_tiles);

    // Bind the selected instantiation to a local before launching. Torch's HIPify
    // rewrites `<<<...>>>` launches by scanning backwards for the kernel name and
    // mis-parses an indexed expression such as `instances[K - 1]`, emitting broken
    // `hipLaunchKernelGGL(...)` code. A plain identifier is rewritten correctly and
    // the CUDA build is unchanged.
    auto pack_trellis_kernel = pack_trellis_kernel_instances[K - 1];
    pack_trellis_kernel<<<gridDim, blockDim, 0, stream>>>
    (
        (uint16_t*) packed.data_ptr(),
        (const uint16_t*) unpacked.data_ptr()
    );
    cuda_check(cudaPeekAtLastError());
}

template <int K>
__global__ __launch_bounds__(128)
void unpack_trellis_kernel
(
    uint16_t* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed
)
{
    constexpr int packed_size = 256 * K / 16;
    __shared__ uint16_t s_packed[packed_size];

    int t = threadIdx.x;
    g_packed += static_cast<size_t>(blockIdx.x) * packed_size;
    g_unpacked += static_cast<size_t>(blockIdx.x) * 256;

    // Read packed tile
    if (t < packed_size / 2)
        ((uint32_t*) s_packed)[t] = ((uint32_t*) g_packed)[t];
    __syncthreads();

    // Index two words
    int b0 = t * 2 * K + K - 16 + 256 * K;          // start of word0
    int b1 = b0 + K;                                // start of word1
    int b2 = b1 + 16;                               // end of word1
    int i0 = b0 / 32;                               // uint32 containing first bit of word0
    int i1 = (b2 - 1) / 32;                         // uint32 containing last bit of word1, may be == i0
    int s1 = (i1 + 1) * 32 - b2;                    // shift to align word1 to 32-bit boundary

    // Load 32-64 bits containing word0 and word1, overlapping by 16-K bits, correct for endianness
    uint32_t a = ((uint32_t*) s_packed)[i0 % (K * 256 / 32)];
    uint32_t b = ((uint32_t*) s_packed)[i1 % (K * 256 / 32)];
//    a = SWAP16(a);
//    b = SWAP16(b);

    // Shift into place
    uint32_t w1 = __funnelshift_r(b, a, s1);
    uint32_t w0 = w1 >> K;
    w0 &= 0xffff;
    w1 &= 0xffff;

    // Store
    uint32_t word01 = (w1 << 16) | w0;
    ((uint32_t*)g_unpacked)[t] = word01;
}

#define __(i) unpack_trellis_kernel<i>
constexpr auto unpack_trellis_kernel_instances = std::array
{
    __(1), __(2), __(3), __(4), __(5), __(6), __(7), __(8)
};
#undef __

void unpack_trellis
(
    at::Tensor unpacked,
    at::Tensor packed,
    int64_t K
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto total_tiles = check_trellis(packed, unpacked, K);
    if (!total_tiles) return;
    dim3 blockDim(128);
    dim3 gridDim(total_tiles);

    // See pack_trellis: an indexed instantiation is mis-parsed by HIPify.
    auto unpack_trellis_kernel = unpack_trellis_kernel_instances[K - 1];
    unpack_trellis_kernel<<<gridDim, blockDim, 0, stream>>>
    (
        (uint16_t*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr()
    );
    cuda_check(cudaPeekAtLastError());
}

__global__ __launch_bounds__(32)
void pack_signs_kernel
(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked,
    size_t cols
)
{
    int t = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * 32 + t;
    if (idx >= cols) return;
    g_unpacked += 16 * idx;
    g_packed += idx;

    // Not efficient but whatever
    uint16_t out = 0;
    for (int i = 0; i < 16; ++i)
    {
        uint16_t v = *g_unpacked++;
        v &= 0x8000;
        out >>= 1;
        out |= v;
    }

    *g_packed = out;
}

void pack_signs
(
    at::Tensor packed,
    at::Tensor unpacked
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(packed, kShort);

    TORCH_CHECK_DIM(packed, 1);
    TORCH_CHECK_DIM(unpacked, 1);
    TORCH_CHECK(packed.is_cuda() && packed.device() == unpacked.device(), "expected one GPU");
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "expected contiguous tensors");
    const size_t cols = packed.size(0);
    TORCH_CHECK(CEIL_DIVIDE(cols, 32) <= INT_MAX, "too many signs");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    if (!cols) return;
    dim3 blockDim(32);
    dim3 gridDim(CEIL_DIVIDE(cols, 32));

    pack_signs_kernel<<<gridDim, blockDim, 0, stream>>>
    (
        (uint16_t*) packed.data_ptr(),
        (const uint16_t*) unpacked.data_ptr(),
        cols
    );
    cuda_check(cudaPeekAtLastError());
}

namespace
{

constexpr int64_t EXL3_PACK_FRAC_MASK = 0xAAAA;

template <int KA>
__global__ __launch_bounds__(128)
void pack_trellis_frac_kernel
(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked,
    size_t num_tiles
)
{
    static_assert(KA >= 1 && KA <= 3, "Half-rate pack_trellis_frac supports KA in {1, 2, 3}");
    constexpr int BPB = 16 * KA + 8;  // uint16 words per tile: 24 / 40 / 56
    constexpr int NW = BPB / 2;       // uint32 words per tile: 12 / 20 / 28

    for (size_t tile = (size_t) blockIdx.x * blockDim.x + (size_t) threadIdx.x;
         tile < num_tiles;
         tile += (size_t) gridDim.x * blockDim.x)
    {
        uint32_t words[NW];
        const uint16_t* idx = g_unpacked + tile * (size_t) 256;

        int w = 0;
        int rem = 32;
        uint32_t buf = 0u;
        for (int i = 0; i < 256; ++i)
        {
            const int d = (i & 1) ? (KA + 1) : KA;
            const uint32_t v = (uint32_t) idx[i] & ((1u << d) - 1u);
            if (d < rem)
            {
                rem -= d;
                buf |= (v << rem);
            }
            else if (d == rem)
            {
                words[w++] = buf | v;
                buf = 0u;
                rem = 32;
            }
            else
            {
                const int spill = d - rem;
                words[w++] = buf | (v >> spill);
                rem = 32 - spill;
                buf = v << rem;
            }
        }

        uint32_t* out = (uint32_t*) (g_packed + tile * (size_t) BPB);
        #pragma unroll
        for (int j = 0; j < NW; ++j)
            out[j] = words[j];
    }
}

template <int KA>
__global__ __launch_bounds__(128)
void unpack_trellis_frac_kernel
(
    uint16_t* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    size_t num_tiles
)
{
    static_assert(KA >= 1 && KA <= 3, "Half-rate unpack_trellis_frac supports KA in {1, 2, 3}");
    constexpr int BPB = 16 * KA + 8;
    constexpr int NW = BPB / 2;
    constexpr int R = NW * 32;
    constexpr int PAIR_BITS = 2 * KA + 1;

    __shared__ uint32_t s_words[4][NW];
    const int group_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const size_t tile_batches = (num_tiles + 3u) >> 2;

    for (size_t tb = (size_t) blockIdx.x; tb < tile_batches; tb += (size_t) gridDim.x)
    {
        const size_t tile = tb * 4u + (size_t) group_id;
        if (tile < num_tiles)
        {
            const uint32_t* src = (const uint32_t*) (g_packed + tile * (size_t) BPB);
            if (lane_id < NW)
                s_words[group_id][lane_id] = src[lane_id];
        }
        __syncthreads();

        if (tile < num_tiles)
        {
            uint16_t* dst = g_unpacked + tile * (size_t) 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int i = lane_id * 8 + j;
                const int s_end = (i >> 1) * PAIR_BITS + ((i & 1) ? PAIR_BITS : KA);
                int start = s_end - 16;
                if (start < 0) start += R;
                const int wi = start >> 5;
                const int wn = (wi + 1 == NW) ? 0 : (wi + 1);
                const int o = start & 31;
                const uint64_t merged = ((uint64_t) s_words[group_id][wi] << 32)
                                      | (uint64_t) s_words[group_id][wn];
                dst[i] = (uint16_t) ((merged >> (48 - o)) & 0xFFFFu);
            }
        }
        __syncthreads();
    }
}

using PackFracFn = void (*)(uint16_t*, const uint16_t*, size_t);
using UnpackFracFn = void (*)(uint16_t*, const uint16_t*, size_t);

constexpr std::array<PackFracFn, 3> pack_trellis_frac_instances =
{
    pack_trellis_frac_kernel<1>,
    pack_trellis_frac_kernel<2>,
    pack_trellis_frac_kernel<3>,
};

constexpr std::array<UnpackFracFn, 3> unpack_trellis_frac_instances =
{
    unpack_trellis_frac_kernel<1>,
    unpack_trellis_frac_kernel<2>,
    unpack_trellis_frac_kernel<3>,
};

} // namespace

void pack_trellis_frac
(
    at::Tensor packed,
    at::Tensor unpacked,
    int ka,
    int64_t mask
)
{
    TORCH_CHECK(packed.is_cuda() && unpacked.is_cuda(), "pack_trellis_frac tensors must be CUDA/HIP");
    TORCH_CHECK(packed.device() == unpacked.device(), "pack_trellis_frac tensors must share a device");
    TORCH_CHECK(ka >= 1 && ka <= 3, "pack_trellis_frac requires KA in 1..3 (1.5 / 2.5 / 3.5 bpw), got ", ka);
    TORCH_CHECK(mask == EXL3_PACK_FRAC_MASK, "pack_trellis_frac requires MASK=0xAAAA, got ", mask);
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DTYPE(unpacked, kShort);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "pack_trellis_frac tensors must be contiguous");

    const int bpb = 16 * ka + 8;
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1);
    TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256);
    TORCH_CHECK_SIZE(packed, 2, bpb);

    const size_t num_tiles = (size_t) packed.size(0) * (size_t) packed.size(1);
    if (!num_tiles) return;

    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t blocks = (num_tiles + 127u) >> 7;
    const unsigned int grid_x = (unsigned int) (blocks < 65535u ? blocks : 65535u);
    auto pack_fn = pack_trellis_frac_instances[ka - 1];
    pack_fn<<<dim3(grid_x), dim3(128), 0, stream>>>
    (
        (uint16_t*) packed.data_ptr(),
        (const uint16_t*) unpacked.data_ptr(),
        num_tiles
    );
    cuda_check(cudaPeekAtLastError());
}

void unpack_trellis_frac
(
    at::Tensor unpacked,
    at::Tensor packed,
    int ka,
    int64_t mask
)
{
    TORCH_CHECK(packed.is_cuda() && unpacked.is_cuda(), "unpack_trellis_frac tensors must be CUDA/HIP");
    TORCH_CHECK(packed.device() == unpacked.device(), "unpack_trellis_frac tensors must share a device");
    TORCH_CHECK(ka >= 1 && ka <= 3, "unpack_trellis_frac requires KA in 1..3 (1.5 / 2.5 / 3.5 bpw), got ", ka);
    TORCH_CHECK(mask == EXL3_PACK_FRAC_MASK, "unpack_trellis_frac requires MASK=0xAAAA, got ", mask);
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DTYPE(unpacked, kShort);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "unpack_trellis_frac tensors must be contiguous");

    const int bpb = 16 * ka + 8;
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1);
    TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256);
    TORCH_CHECK_SIZE(packed, 2, bpb);

    const size_t num_tiles = (size_t) packed.size(0) * (size_t) packed.size(1);
    if (!num_tiles) return;

    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const size_t blocks = (num_tiles + 3u) >> 2;
    const unsigned int grid_x = (unsigned int) (blocks < 65535u ? blocks : 65535u);
    auto unpack_fn = unpack_trellis_frac_instances[ka - 1];
    unpack_fn<<<dim3(grid_x), dim3(128), 0, stream>>>
    (
        (uint16_t*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        num_tiles
    );
    cuda_check(cudaPeekAtLastError());
}

