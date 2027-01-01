#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "rasterizer/contributor.h"

// One drive scene per process. Pointers are kept alive by the Python state owner.
// Camera input and object transforms are row-major. The rasterizer's views are
// column-major, with normalized principal offsets and a UID in the bottom row.
struct Drive {
    float4* groups;
    int groupMode, boxUntil;
    float fitBox;
    int shPeriod, shCycleStart, actorPeriod;
    int separateUntil, mixEvery;
    float actorLogMax; // Natural log of a per-axis bound in metres, +inf if disabled.
    // A linear spline of bounded RGB residuals on the protected actor prefix.
    int tintKnots,tintCount;
    const int4* tintLayout;
    float tintLR;
    float4* tint;
    uint2 *tintMean, *tintVariance;
    float shGain, filterVariance, transmittanceStop, supportWeight;
    int rigid, frames, cameras, skySize, capacity, rayCount, steps, stride, maxPixels;
    unsigned cameraReciprocal;
    float depthWeight, maskWeight, skyLR, affineLR, cameraLR, objectLR, dynamic, matteWeight;
    float *view, *center, *reference, *refObject, *object, *objectView;
    float *settings, *variables, *moment, *variance, *gradient;
    float4 *sky, *skyMoment, *skyVariance, *skyGrad;
    int *queue, *counter;
    // Signed 32-bit run codes followed by the nibble payload of mixed blocks.
    int maskBytes;
    unsigned char *bits;
    int2 *rays;
    float *depth, *depthGrad;
    unsigned int *raw, *bgDot;
    float *diag;
    // The protected prefix contains rigid objects, warp fields, then SMPL vertices.
    int actors, cars, fields, bodies, carPoints, chunks, knots, axes;
    float fieldLR, jointLR, humanWeight;
    float2* sideCoords;                // frozen normalized x and y for the warp adjoint
    int *owner;
    // Optional body-local, post-skinning offsets. Dense [knot,body,vertex].
    int residualKnots;
    // Training only: [first grid index, grid stride, local count, reserved]
    // and [velocity, acceleration, 0, 0] per SMPL track.
    const float4 *residualPlan;
    const float *jointGain; // training-only [knot,body,vertex], blended by skin weights
    float4 *residual, *residualMean, *residualVariance;
    int4 *ranges;                       // chunks, each entirely within one actor
    float *invHeight, *actorState, *field;
    float4 *live;                       // two active views, local deformed position + coordinate
    float3 *itemGrad;                   // [view,point,force/moment]
    int4 *joints; float4 *bindings;      // four nonzero skinning entries per vertex
    float *bones, *jointState;
    int2 *tree;                         // parent and bitset of descendants
};
extern int driveRigidCount, driveCapacity, drivePixelCapacity;
void driveShadeRender(int, int, const float*, void*, cudaStream_t);
constexpr int kDriveShards=256;
const float* driveProjectedDepth();
void thinCandidates(bool* split, bool* clone, int n, int64_t room, int64_t demand,
                    int iteration, int attempt, cudaStream_t stream);
void bindDrive(Drive);
void setDriveForward(Drive);
void setDriveBackward(Drive);
void setDriveStep(Drive);
#ifdef __CUDACC__
static __constant__ Drive ds;
// For n in {5,6}, floor(uid * ceil(2^34 / n) / 2^34) == uid / n
// for every uint32 UID. Use one multiply-high in the per-Gaussian kernels.
__device__ __forceinline__ int driveFrame(unsigned uid) {
    return int(__umulhi(uid,ds.cameraReciprocal) >> 2);
}
#define DRIVE_SETTER(NAME) \
    void NAME(Drive a) { auto e=cudaMemcpyToSymbol(ds,&a,sizeof(Drive)); \
        if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
// Training stores only the lifetime of a track. Inference accepts the dense
// interchange layout, including coefficients edited outside the trainer.
__device__ __forceinline__ int driveTintIndex(int i,int k,int& stride) {
    if(!ds.tintLayout) {
        stride=ds.rigid;
        return k*stride+i;
    }
    const int4 info=ds.tintLayout[ds.owner[i]];
    stride=info.z;
    const int pos=info.x+i+(k-info.y)*stride;
    if(k>=info.y && k<info.w && unsigned(pos)<unsigned(ds.tintCount)) return pos;
    atomicExch(ds.counter+2,1);
    return -1;
}
__device__ __forceinline__ int driveTintFrame(int frame,float& blend) {
    float t=frame*((ds.tintKnots-1.f)/max(1,ds.frames-1));
    const int slot=min(int(t),ds.tintKnots-2);
    blend=__saturatef(t-slot);
    return slot;
}
#endif

#ifdef DRIVE_LAUNCH
#include "rasterizer/kernels.h"
const __half2* driveRaw();
void driveMotion(int B,const float* xyz,const float* views,CameraImageIndices ids,cudaStream_t,launch_graph::List*);
void driveComposite(int B, int W, int H, const float* views, CameraImageIndices ids, ContributorBuffer states,
    void *color, cudaStream_t stream, launch_graph::List* record);
void driveGradients(int B, int P, int W, int H, const float* views, CameraImageIndices ids, ContributorBuffer states,
    const uint32_t* pixelGrad, const uint2* ranges, const uint32_t* pointList, const Mean2DConicOpacity* splats,
    float* grads, float* opacityGrad, const __half2* raw, PhotometricTarget direct, cudaStream_t stream, launch_graph::List* record);
void driveUpdate(int B, const float* views, CameraImageIndices ids, int P, const unsigned* visible,
                 const unsigned* clamped, const float* gradient, cudaStream_t stream, launch_graph::List* record);
#endif
