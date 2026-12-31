// Lossless training targets. Only the current camera batch is expanded.
#include "training/target_rgb.h"
#include <cuda_runtime.h>

namespace instantgs::rgb {
namespace {
constexpr unsigned mask = 0xffffffffu;
constexpr int threads = 256;
constexpr int warps = threads / 32;

// A whole warp owns a block of 32 consecutive pixels. Order of atomic
// reservations is immaterial because each descriptor carries its own offset.
__global__ void packKernel(const uint8_t* __restrict__ input, uint32_t* __restrict__ rows,
                           uint32_t* __restrict__ counts, int pixels, int stride) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;  // pixels is a multiple of 32
    const int frame = blockIdx.y;
    const int lane = threadIdx.x & 31;
    input += (int64_t(frame) * 3 * pixels + pixel);
    const unsigned g = input[pixels];
    const unsigned value[3] = {(input[0] - g + 128u) & 255u, g,
                               (input[2 * pixels] - g + 128u) & 255u};
    __shared__ uint32_t buffer[warps][24];
    uint32_t* scratch = buffer[threadIdx.x >> 5];
    if (lane < 24) scratch[lane] = 0;
    unsigned int base[3], width[3];
    int n = 0;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        base[c] = __reduce_min_sync(mask, value[c]);
        const unsigned int high = __reduce_max_sync(mask, value[c]);
        width[c] = 32 - __clz(high - base[c]);
        n += width[c];
    }
    unsigned offset = lane == 0 ? atomicAdd(counts + frame, unsigned(n)) : 0;
    offset = __shfl_sync(mask, offset, 0);
    auto* row = rows + int64_t(frame) * stride;
    __syncwarp();
    unsigned prefix = 0;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const unsigned w = width[c];
        if (lane == 0)
            row[(pixel >> 5) * 3 + c] = ((offset + prefix) << 12) | (w << 8) | base[c];
        if (w) {
            const unsigned d = value[c] - base[c];
            const unsigned b = lane * w;
            const unsigned j = prefix + (b >> 5);
            const unsigned shift = b & 31;
            atomicOr(scratch + j, d << shift);
            if (shift + w > 32)
                atomicOr(scratch + j + 1, d >> (32 - shift));
        }
        prefix += w;
    }
    __syncwarp();
    if (lane < n) row[3 * (pixels >> 5) + offset + lane] = scratch[lane];
}

__device__ __forceinline__ unsigned channel(const unsigned desc, const unsigned* payload,
                                           int count, unsigned lane) {
    const unsigned w = (desc >> 8) & 15u;
    const unsigned base = desc & 255u;
    if (!w) return base;
    const unsigned off = desc >> 12;
    // The final padding word makes every two-word read safe. Bound even
    // untrusted descriptors before forming the pointer.
    if (w > 8u || off + w >= unsigned(count)) return 0;
    const unsigned b = lane * w;
    const unsigned* words = payload + off + (b >> 5);
    const unsigned bits = __funnelshift_r(words[0], words[1], b & 31u);
    return base + (bits & ((1u << w) - 1u));
}

__global__ void unpackKernel(Source src, int pixels) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;
    const unsigned lane = threadIdx.x & 31;
    const unsigned* row = src.packed + int64_t(blockIdx.y) * src.words;
    const unsigned* header = row + (pixel >> 5) * 3;
    const int prefix = 3 * (pixels >> 5);
    const int count = src.words - prefix;
    const unsigned* payload = row + prefix;
    const unsigned r = channel(header[0], payload, count, lane);
    const unsigned g = channel(header[1], payload, count, lane);
    const unsigned b = channel(header[2], payload, count, lane);
    auto* dst = src.decoded + (int64_t(blockIdx.y) * 3 * pixels + pixel);
    dst[0] = uint8_t(r + g - 128u);
    dst[pixels] = uint8_t(g);
    dst[2 * pixels] = uint8_t(b + g - 128u);
}
}

cudaError_t pack(const uint8_t* input, uint32_t* rows, uint32_t* counts,
                 int frames, int pixels, cudaStream_t stream) {
    packKernel<<<dim3((pixels + threads - 1) / threads, frames), threads, 0, stream>>>(
        input, rows, counts, pixels, maxWords(pixels));
    return cudaGetLastError();
}

cudaError_t unpack(Source src, int frames, int pixels, cudaStream_t stream) {
    if (frames <= 0 || frames > 65535 || !src.packed || !src.decoded ||
        pixels <= 0 || pixels > kMaxPixels || (pixels & 31) ||
        src.words < minWords(pixels) || src.words > maxWords(pixels))
        return cudaErrorInvalidValue;
    unpackKernel<<<dim3((pixels + threads - 1) / threads, frames), threads, 0, stream>>>(src, pixels);
    return cudaGetLastError();
}
}
