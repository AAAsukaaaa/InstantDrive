// Compile as a standalone executable. No scene, Python extension or production graph required.
#include "rasterizer/contributor.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { const auto err=(expr); if (err!=cudaSuccess) { \
    std::fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(err)); std::exit(1); } } while (0)

__device__ inline void expect(bool ok, int* errors) {
    if (!ok) atomicAdd(errors, 1);
}

__global__ void compareOldRange(int* errors) {
    const unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    if (bits >= 65536) return;
    constexpr unsigned samples[] = {0, 1, 2, 31, 32, 4095, 65535, 65536, 131070};
    for (unsigned last : samples) {
        const uint32_t old = last | (bits << 17);
        const auto cell = packContributor(last, __ushort_as_half(static_cast<unsigned short>(bits)));
        expect(cell.last == (old & 0x1ffffu), errors);
        expect(__half_as_ushort(contributorT(cell)) == old >> 17, errors);
    }
}

__global__ void checkBoundaries(int* errors) {
    const unsigned cases[] = {0, 2, 131070, 131071, 131072, 300978, 310990, 314218,
                              900981, 914117, 923160, 16777216, 2147483646u, 2147483647u, 4294967295u};
    for (unsigned ordinal : cases) {
        const auto p = packContributor(ordinal, __float2half(0.375f));
        expect(p.last == (ordinal < 2147483647u ? ordinal : 2147483647u), errors);
        expect(__half2float(contributorT(p)) == 0.375f, errors);
        expect((p.last == kContributorLimit) == (ordinal >= 2147483647u), errors);
    }
    // Two accepted ordinals. The position of the last accepted candidate matters.
    unsigned last = 0, accepted = 0;
    for (unsigned i = 1; i <= 131072; ++i) {
        if (i == 2 || i == 131072) { ++accepted; last = i; }
    }
    expect(accepted == 2 && min(last, 131071u) == 131071u, errors);
    expect(packContributor(last, __float2half(0.25f)).last == 131072u, errors);
}

__global__ void fill(ContributorState* out, int w, int h) {
    const int x=threadIdx.x, y=blockIdx.x, b=blockIdx.y;
    const int i = b*w*((h+1)&~1) + 2*((y/2)*w+x) + (y&1);
    out[i] = encodeContributor(131070u + b*10000u + y*w+x, 0x1000u + b*1024u + y*w+x);
}

__global__ void checkPairs(const ContributorState* cells, int w, int h, int* errors) {
    const int x=threadIdx.x, y=blockIdx.x*4, b=blockIdx.y;
    const unsigned base = unsigned(b*w*((h+1)&~1));
    int last[4];
    __half t[4];
    loadLanePixelStates(x,y,w,h,cells,base,last,t);
    for (int j=0; j<4; ++j) {
        const bool inside = x < w && y+j < h;
        const unsigned offset = (y+j)*w+x;
        expect(last[j] == (inside ? 131070u+b*10000u+offset : 0u), errors);
        expect(__half_as_ushort(t[j]) == (inside ? 0x1000u+b*1024u+offset : 0u), errors);
    }
}

int main() {
    int* errors = nullptr;
    CHECK(cudaMalloc(&errors, sizeof(int)));
    CHECK(cudaMemset(errors,0,sizeof(int)));
    compareOldRange<<<256,256>>>(errors);
    checkBoundaries<<<1,1>>>(errors);
    CHECK(cudaGetLastError());
    for(int b : {1,2}) for(int w : {1,17,31}) for(int h : {1,2,3,4,5,16,17,443,540,640}) {
        ContributorState* cells=nullptr;
        const size_t bytes=b*w*((h+1)&~1)*sizeof(ContributorState);
        CHECK(cudaMalloc(&cells,bytes));
        CHECK(cudaMemset(cells,0xde,bytes)); // Poison padded rows.
        fill<<<dim3(h,b),w>>>(cells,w,h);
        checkPairs<<<dim3((h+3)/4,b),w+1>>>(cells,w,h,errors);
        CHECK(cudaGetLastError());
        CHECK(cudaFree(cells));
    }
    int count=-1;
    CHECK(cudaMemcpy(&count,errors,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(errors));
    std::printf("589824 legacy round trips, 15 boundaries, 60 layouts, errors=%d\n",count);
    return count==0 ? 0 : 1;
}
