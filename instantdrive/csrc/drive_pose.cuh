#pragma once
#include "drive.h"

// Convert a rigid-local mean into world coordinates for the SH basis.
// v contains uid in a bottom-row slot not used by transformPoint4x3.
__device__ __forceinline__ float3 driveWorld(float3 p, int idx, const float* v) {
    if(idx>=ds.rigid) return p;
    // After an edit the new projection may expose directions the model never
    // saw. Keep the trained SH viewing direction for the same frame. Training
    // still differentiates the live pose, and unedited inference is unchanged.
    const float* m=(ds.steps ? ds.object : ds.refObject)+16*((driveFrame(int(v[11])))*ds.actors+ds.owner[idx]);
    return {m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3],
            m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7],
            m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11]};
}

__device__ __forceinline__ const float* actorView(const float* view,int idx) {
    return ds.objectView+16*(int(view[11])*ds.actors+ds.owner[idx]);
}
__device__ __forceinline__ float3 deformPoint(float3 p,int idx,int b) {
    if(idx>=ds.carPoints && idx<ds.rigid) {
        float4 x=ds.live[b*ds.rigid+idx];
        return {x.x,x.y,x.z};
    }
    return p;
}

__device__ __forceinline__ float3 driveCross(float3 a,float3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

__device__ __forceinline__ void driveAccumulate(float* dest,float v) {
    // Active lanes share a camera. Missing lanes must not participate in shuffles.
    const unsigned mask=__activemask();
    int slot=(blockIdx.x*37+threadIdx.x)&(kDriveShards-1);
    dest=ds.gradient+(dest-ds.gradient)*kDriveShards+slot;
    if(mask==0xffffffffu) {
        #pragma unroll
        for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
        if((threadIdx.x&31)==0) atomicAdd(dest,v);
    } else if(v!=0.f) atomicAdd(dest,v);
}

__device__ __forceinline__ void drivePoseGrad(int idx,int b,const float* view,float3 p,float3 g,float3 torque) {
    const int uid=int(view[11]);
    const float3 pc=transformPoint4x3(p,view);
    const float3 gc={-(view[0]*g.x+view[4]*g.y+view[8]*g.z),
                     -(view[1]*g.x+view[5]*g.y+view[9]*g.z),
                     -(view[2]*g.x+view[6]*g.y+view[10]*g.z)};
    float3 wc=driveCross(pc,gc);
    // The camera turns the entire projected ellipsoid, not only its mean.
    wc.x-=view[0]*torque.x+view[4]*torque.y+view[8]*torque.z;
    wc.y-=view[1]*torque.x+view[5]*torque.y+view[9]*torque.z;
    wc.z-=view[2]*torque.x+view[6]*torque.y+view[10]*torque.z;
    float* cam=ds.gradient+uid*24+12;
    driveAccumulate(cam,gc.x); driveAccumulate(cam+1,gc.y); driveAccumulate(cam+2,gc.z);
    driveAccumulate(cam+3,wc.x); driveAccumulate(cam+4,wc.y); driveAccumulate(cam+5,wc.z);
    if(idx<ds.rigid) {
        const float3 wo=driveCross(p,g);
        const float3 spin={wo.x+torque.x,wo.y+torque.y,wo.z+torque.z};
        if(idx<ds.carPoints) {
            // A rigid point has no deformation adjoint. Send its wrench
            // directly to the track instead of clearing, writing and reading
            // a full per-point scratch array on every frame.
            const int id=ds.owner[idx];
            const unsigned mask=__activemask();
            int uniform=0;
            if(mask==0xffffffffu)
                __match_all_sync(0xffffffffu,id,&uniform);
            float* out=ds.actorState+32*((driveFrame(uid))*ds.actors+id)+18;
            float v[6]={g.x,g.y,g.z,spin.x,spin.y,spin.z};
            #pragma unroll
            for(int k=0;k<6;++k) {
                float a=v[k];
                if(uniform) {
                    #pragma unroll
                    for(int j=16;j;j>>=1) a+=__shfl_down_sync(0xffffffffu,a,j);
                }
                if((!uniform || (threadIdx.x&31)==0) && a!=0.f) atomicAdd(out+k,a);
            }
        } else {
            float3* dst=ds.itemGrad+2*(b*ds.rigid+idx);
            dst[0]=g;
            dst[1]=spin;
        }
    }
}
