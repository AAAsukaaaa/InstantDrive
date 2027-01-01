#pragma once

#include <cstdint>

// Training scratch only. 'last' is the 1-based position of the last accepted
// splat in a tile's sorted list, NOT its Gaussian ID or a count of blends.
// The split pass reserves bit 31 for early termination. The sentinel is a
// hard error in storeTile, never an accepted, truncated ordinal.
constexpr uint32_t kContributorLimit = 0x7fffffffu;
struct alignas(8) ContributorState {
    uint32_t last;
    uint32_t exit_bits;  // Original nonnegative FP16 transmittance, not a float conversion.
};
static_assert(sizeof(ContributorState) == 8 && alignof(ContributorState) == 8);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr inline ContributorState encodeContributor(uint32_t last, uint16_t bits) {
    return {last < kContributorLimit ? last : kContributorLimit, uint32_t(bits) & 0x7fffu};
}

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ ContributorState packContributor(uint32_t last, __half T) {
    return encodeContributor(last, __half_as_ushort(T));
}

__device__ __forceinline__ __half contributorT(const ContributorState state) {
    return __ushort_as_half(static_cast<unsigned short>(state.exit_bits));
}

// Rows are interleaved in pairs. The base of each image is aligned to 16
// bytes even for odd heights, since the row count is padded up to even.
__device__ __forceinline__ void loadLanePixelStates(
    int x, int y_base, int W, int H, const ContributorState* __restrict__ states,
    uint32_t state_base, int (&last)[4], __half (&exit_T)[4]) {
    const uint4* const pairs = reinterpret_cast<const uint4*>(states + state_base);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int y = y_base + 2 * p;
        uint4 words = make_uint4(0u, 0u, 0u, 0u);
        if (x < W && y < H)
            words = pairs[(y >> 1) * W + x];
        last[2*p] = static_cast<int>(words.x);
        last[2*p+1] = y + 1 < H ? static_cast<int>(words.z) : 0;
        exit_T[2*p] = __ushort_as_half(static_cast<unsigned short>(words.y));
        exit_T[2*p+1] = __ushort_as_half(static_cast<unsigned short>(y + 1 < H ? words.w : 0u));
    }
}
#endif
