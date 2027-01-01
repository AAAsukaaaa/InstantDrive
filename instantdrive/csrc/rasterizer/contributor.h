#pragma once

#include <cstdint>

// Training scratch only. 'last' is the 1-based position of the last accepted
// splat in a tile's sorted list, NOT its Gaussian ID or a count of blends.
// The split pass reserves bit 31 for early termination. The sentinel is a
// hard error in storeTile, never an accepted, truncated ordinal.
constexpr uint32_t kContributorLimit = 0x7fffffffu;
// The two fields below travel in registers. Global memory uses the two
// arrays in ContributorBuffer, with six bytes reserved per padded pixel.
struct ContributorState {
    uint32_t last;
    uint32_t exit_bits;  // Original nonnegative FP16 transmittance, not a float conversion.
};
constexpr uint32_t kOrdinalLowMask = 0xffffu;
constexpr uint32_t kOrdinalHasHigh = 1u << 16;
constexpr unsigned kExitShift = 17;

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr inline ContributorState encodeContributor(uint32_t last, uint16_t bits) {
    return {last < kContributorLimit ? last : kContributorLimit, uint32_t(bits) & 0x7fffu};
}

// A common word stores bits 0..15 of the ordinal, bit 16 selects the
// overflow plane, and bits 17..31 hold nonnegative FP16 T. High ordinal
// bits cost an extra load and store only where an actual blend needs them.
// The flag always comes from the current forward pass. Stale high bits are ignored.
struct ContributorBuffer {
    uint32_t* common;
    uint16_t* high;
};

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ ContributorState packContributor(uint32_t last, __half T) {
    return encodeContributor(last, __half_as_ushort(T));
}

__device__ __forceinline__ void storeContributor(ContributorBuffer dst, unsigned i, ContributorState cell) {
    const uint32_t high = cell.last >> 16;
    dst.common[i] = (cell.last & kOrdinalLowMask) | (high ? kOrdinalHasHigh : 0u) | (cell.exit_bits << kExitShift);
    if (high) dst.high[i] = static_cast<uint16_t>(high);
}

__device__ __forceinline__ __half loadTransmittance(ContributorBuffer src, unsigned i) {
    return __ushort_as_half(static_cast<uint16_t>(src.common[i] >> kExitShift));
}

__device__ __forceinline__ unsigned decodeOrdinal(uint32_t word, const uint16_t* high, unsigned i) {
    return (word & kOrdinalLowMask) | ((word & kOrdinalHasHigh) ? (uint32_t(high[i]) << 16) : 0u);
}

__device__ __forceinline__ unsigned loadOrdinal(ContributorBuffer src, unsigned i) {
    return decodeOrdinal(src.common[i], src.high, i);
}

// Pixels in a column are interleaved in pairs. The row count is padded
// to even, so each camera base is aligned to uint2. Ignore the final
// partner at odd heights, including its potentially stale overflow flag.
__device__ __forceinline__ void loadLanePixelStates(
    int x, int y_base, int W, int H, ContributorBuffer states,
    uint32_t state_base, int (&last)[4], __half (&exit_T)[4]) {
    const auto* pairs = reinterpret_cast<const uint2*>(states.common + state_base);
    const uint16_t* high = states.high + state_base;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int y = y_base + 2 * p;
        const int i = (y >> 1) * W + x;
        uint2 v = make_uint2(0u, 0u);
        if (x < W && y < H) v = pairs[i];
        last[2 * p] = static_cast<int>(decodeOrdinal(v.x, high, 2 * i));
        last[2 * p + 1] = y + 1 < H ? static_cast<int>(decodeOrdinal(v.y, high, 2 * i + 1)) : 0;
        exit_T[2 * p] = __ushort_as_half(static_cast<uint16_t>(v.x >> kExitShift));
        exit_T[2 * p + 1] = __ushort_as_half(static_cast<uint16_t>(y + 1 < H ? v.y >> kExitShift : 0u));
    }
}
#endif
