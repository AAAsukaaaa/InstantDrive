#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace at { class Tensor; }

namespace instantgs::rgb {

// A row stores an image as 32-pixel groups. Three words per group
// describe R-G, G and B-G. Each channel has a base byte, 0..8 bits per
// residual and a word offset into the payload. All arithmetic is reversible.
constexpr int kMaxPixels = 1 << 20;
constexpr int maxWords(int pixels) { return 27 * (pixels / 32) + 1; }
constexpr int minWords(int pixels) { return 3 * (pixels / 32) + 1; }

struct Source {
    const uint32_t* packed = nullptr;
    int words = 0;
    uint8_t* decoded = nullptr;
};

cudaError_t pack(const uint8_t* input, uint32_t* rows, uint32_t* counts,
                 int frames, int pixels, cudaStream_t stream);
cudaError_t unpack(Source src, int frames, int pixels, cudaStream_t stream);
at::Tensor decodeStack(const at::Tensor& rows, int height, int width);
}
