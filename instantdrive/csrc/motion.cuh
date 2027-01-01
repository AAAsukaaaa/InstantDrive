// Per-batch articulated motion and its adjoint. Every chunk is owned by one
// track. Two views may share a timestamp; their derivatives are summed before
// a single optimizer update. Camera indices are time-major, one complete rig per timestamp.
#pragma once

__device__ __forceinline__ float3 mCross(float3 a,float3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ __forceinline__ float3 mAdd(float3 a,float3 b) {
    return {a.x+b.x,a.y+b.y,a.z+b.z};
}
__device__ __forceinline__ void mAccum(float* p,float3 g) {
    atomicAdd(p,g.x); atomicAdd(p+1,g.y); atomicAdd(p+2,g.z);
}
__device__ __forceinline__ float3 mPoint(const float* r,float4 v) {
    return {r[0]*v.x+r[1]*v.y+r[2]*v.z+r[3]*v.w,
            r[4]*v.x+r[5]*v.y+r[6]*v.z+r[7]*v.w,
            r[8]*v.x+r[9]*v.y+r[10]*v.z+r[11]*v.w};
}
__device__ __forceinline__ bool mActive(int uid,int id) {
    return ds.objectView[(uid*ds.actors+id)*16+15]!=0.f;
}

// Two triangles per (normalized time, local coordinate) cell. The basis is
// relu(1-(|u|+|v|+|u-v|)/2), so a native DS ReLU MLP can represent it exactly.
template<bool REV>
__device__ __forceinline__ float3 warpField(int id,int axis,int frame,float z,float3 p) {
    const float t=frame*((ds.knots-1.f)/max(ds.frames-1,1));
    const int a=int(floorf(t)),b=int(floorf(z));
    const float x=t-a,y=z-b;
    #pragma unroll
    for(int j=0;j<3;j++) {
        int k=a+(j==1 || (j==2 && x>y)), l=b+(j==1 || (j==2 && x<=y));
        float w=j==0 ? 1.f-fmaxf(x,y) : j==1 ? fminf(x,y) : fabsf(x-y);
        if(unsigned(k)>=unsigned(ds.knots) || unsigned(l)>=3u || w<=0.f) continue;
        float* c=ds.field+((((id-ds.cars)*ds.axes+axis)*ds.knots+k)*3+l)*16;
        if constexpr(REV) mAccum(c+9,{w*p.x,w*p.y,w*p.z});
        else p=mAdd(p,{w*c[0],w*c[1],w*c[2]});
    }
    return p;
}

// Weighted bind-space vectors = w * (A0^-1 v - J). Exactly four or
// fewer nonzero influences in the SMPL neutral template used here.
template<bool REV>
__device__ __forceinline__ float3 skinVertex(int frame,int i,float3 g) {
    const int v=i-(ds.rigid-6890*ds.bodies);
    const int slot=(frame*ds.bodies+v/6890)*24;
    int4 set=ds.joints[v];
    int ids[4]={set.x,set.y,set.z,set.w};
    float3 p={};
    #pragma unroll
    for(int j=0;j<4;j++) {
        float4 a=ds.bindings[4*v+j];
        if(a.w==0.f) continue;
        int k=slot+ids[j];
        float3 q=mPoint(ds.bones+k*12,a);
        if constexpr(REV) {
            float* state=ds.jointState+k*32;
            mAccum(state+21,{a.w*g.x,a.w*g.y,a.w*g.z});
            mAccum(state+24,mCross(q,g));
        } else p=mAdd(p,q);
    }
    return p;
}
// Each SMPL vertex can move relative to its skinned centre. The learned
// offset lives in the actor frame, so a rigid scene edit moves both together.
__device__ __forceinline__ int residualSlot(int frame,int body,float& w) {
    float t=frame*((ds.residualKnots-1.f)/(ds.frames-1));
    int n=ds.residualKnots;
    if(ds.residualPlan) {
        const float4 plan=ds.residualPlan[2*body];
        n=min(n,max(2,int(plan.z)));
        t=fmaxf(0.f,(t-plan.x)/fmaxf(plan.y,1.f));
        t=fminf(float(n-1),t);
    }
    const int k=min(int(t),n-2);
    w=__saturatef(t-k);
    return k;
}
__device__ __forceinline__ float3 residualPoint(int frame,int i,float3 p) {
    float w;
    const int stride=6890*ds.bodies;
    const int k=residualSlot(frame,(i-(ds.rigid-stride))/6890,w);
    const int idx=k*stride+i-(ds.rigid-stride);
    const float4 a=ds.residual[idx], b=ds.residual[idx+stride];
    return mAdd(p,{(1.f-w)*a.x+w*b.x,(1.f-w)*a.y+w*b.y,(1.f-w)*a.z+w*b.z});
}
__global__ void prepareMotion(Cameras cams,const float3* xyz) {
    if(pair_overflow::overflowed()) return;
    int4 range=ds.ranges[blockIdx.x];
    int b=blockIdx.y,uid=cams.uid(b),id=range.z,i=range.x+threadIdx.x;
    if(id<ds.cars || i>=range.y || !mActive(uid,id)) return;
    int u=b*ds.rigid+i;
    ds.itemGrad[u*2]={}; ds.itemGrad[u*2+1]={};
    float3 p;
    float z=0.f;
    if(id<ds.cars+ds.fields) {
        p=xyz[i]; z=p.z*ds.invHeight[id]+1.f;
        const float2 xy={p.x*ds.invHeight[id]*1.6f+1.f,p.y*ds.invHeight[id]*2.4f+1.f};
        p=warpField<false>(id,0,driveFrame(uid),z,p);
        if(ds.axes==3) {
            int n=ds.rigid-6890*ds.bodies-ds.carPoints;
            ds.sideCoords[b*n+i-ds.carPoints]=xy;
            p=warpField<false>(id,1,driveFrame(uid),xy.x,p);
            p=warpField<false>(id,2,driveFrame(uid),xy.y,p);
        }
    } else {
        p=skinVertex<false>(driveFrame(uid),i,{});
        if(ds.residualKnots) p=residualPoint(driveFrame(uid),i,p);
    }
    ds.live[u]={p.x,p.y,p.z,z};
}
__global__ void motionAdjoint(Cameras cams) {
    if(pair_overflow::overflowed()) return;
    int4 range=ds.ranges[blockIdx.x];
    int b=blockIdx.y,uid=cams.uid(b),id=range.z,i=range.x+threadIdx.x;
    if(id<ds.cars || !mActive(uid,id)) return;
    int u=b*ds.rigid+i;
    float3 f={},m={};
    if(i<range.y) {
        f=ds.itemGrad[u*2]; m=ds.itemGrad[u*2+1];
        if(id>=ds.cars && (f.x!=0.f || f.y!=0.f || f.z!=0.f)) {
            if(id<ds.cars+ds.fields) {
                warpField<true>(id,0,driveFrame(uid),ds.live[u].w,f);
                if(ds.axes==3) {
                    int n=ds.rigid-6890*ds.bodies-ds.carPoints;
                    float2 xy=ds.sideCoords[b*n+i-ds.carPoints];
                    warpField<true>(id,1,driveFrame(uid),xy.x,f);
                    warpField<true>(id,2,driveFrame(uid),xy.y,f);
                }
            } else skinVertex<true>(driveFrame(uid),i,f);
        }
    }
    // Each chunk belongs to one actor. Do not reduce six zero components
    // for an entire warp if this camera saw no contribution from the chunk.
    if(!__any_sync(FULL, f.x!=0.f || f.y!=0.f || f.z!=0.f ||
                        m.x!=0.f || m.y!=0.f || m.z!=0.f)) return;
    float data[6]={f.x,f.y,f.z,m.x,m.y,m.z};
    float* grad=ds.actorState+32*((driveFrame(uid))*ds.actors+id)+18;
    #pragma unroll
    for(int j=0;j<6;j++) {
        float v=data[j];
        #pragma unroll
        for(int x=16;x;x>>=1) v+=__shfl_down_sync(FULL,v,x);
        if((threadIdx.x&31)==0 && v!=0.f) atomicAdd(grad+j,v);
    }
}

// An independent additive branch has the same local force as the skinned
// centre. One thread owns each vertex. Combine common knots across both
// views before updating either moment, including stereo at one timestamp.
// Decoupled coordinate descent on 1/2 (lambda_v ||D1 p||^2 + lambda_a ||D2 p||^2).
// Use only complete stencils; do not pull the endpoints toward zero.
// One CUDA thread owns ALL temporal slots of a vertex, including both views.
// Subsequent coordinates see the latest neighbours (Gauss-Seidel order).
__device__ __forceinline__ float3 temporalPenalty(int idx,int k,int stride,int body) {
    const float4 plan=ds.residualPlan[2*body], gain=ds.residualPlan[2*body+1];
    const int n=min(ds.residualKnots,max(2,int(plan.z)));
    float3 grad={};
    #pragma unroll
    for(int j=-1;j<=0;++j) {
        if(k+j<0 || k+j+1>=n) continue;
        const float4 a=ds.residual[idx+j*stride], b=ds.residual[idx+(j+1)*stride];
        // Every coordinate of a finite difference must use the same edge weight.
        const float* w=ds.jointGain;
        const float edge=w ? .5f*(w[idx+j*stride]+w[idx+(j+1)*stride]) : 1.f;
        const float r=(j==0 ? gain.x : -gain.x)*edge;
        grad=mAdd(grad,{r*(a.x-b.x),r*(a.y-b.y),r*(a.z-b.z)});
    }
    #pragma unroll
    for(int j=-2;j<=0;++j) {
        if(k+j<0 || k+j+2>=n) continue;
        const float4 a=ds.residual[idx+j*stride], b=ds.residual[idx+(j+1)*stride],
                     c=ds.residual[idx+(j+2)*stride];
        const float* w=ds.jointGain;
        const float triple=w ? (w[idx+j*stride]+w[idx+(j+1)*stride]+w[idx+(j+2)*stride])*(1.f/3.f) : 1.f;
        const float r=(j==-1 ? -2.f*gain.y : gain.y)*triple;
        grad=mAdd(grad,{r*(a.x-2.f*b.x+c.x),r*(a.y-2.f*b.y+c.y),r*(a.z-2.f*b.z+c.z)});
    }
    return grad;
}
__device__ __forceinline__ void residualAdam(int idx,int k,int body,float3 g) {
    if(g.x==0.f && g.y==0.f && g.z==0.f) return;
    float4 p=ds.residual[idx],m=ds.residualMean[idx],v=ds.residualVariance[idx];
    if(ds.residualPlan) {
        const float3 gReg=temporalPenalty(idx,k,6890*ds.bodies,body);
        p.x-=gReg.x; p.y-=gReg.y; p.z-=gReg.z;
    }
    const float lr=ds.fieldLR*decay(),corr=correction(++p.w);
    p.x-=adam(g.x,m.x,v.x,lr,corr,1e-10f);
    p.y-=adam(g.y,m.y,v.y,lr,corr,1e-10f);
    p.z-=adam(g.z,m.z,v.z,lr,corr,1e-10f);
    // Project each knot onto a ball in metres. Linear interpolation respects
    // the same bound and the body cannot detach arbitrarily from its rig.
    const float sq=p.x*p.x+p.y*p.y+p.z*p.z;
    if(sq>.18f*.18f) {
        float s=.18f*rsqrtf(sq);
        p.x*=s; p.y*=s; p.z*=s;
    }
    ds.residual[idx]=p; ds.residualMean[idx]=m; ds.residualVariance[idx]=v;
}
template<int B>
__global__ void residualStep(Cameras cams) {
    if(pair_overflow::overflowed()) return;
    const int v=blockIdx.x*blockDim.x+threadIdx.x, count=ds.bodies*6890;
    if(v>=count) return;
    const int i=ds.rigid-count+v,id=ds.cars+ds.fields+v/6890;
    int slot[B]; float w[B]; float3 g[B];
    #pragma unroll
    for(int b=0;b<B;b++) {
        slot[b]=-1;
        if(!mActive(cams.uid(b),id)) continue;
        g[b]=ds.itemGrad[2*(b*ds.rigid+i)];
        if(g[b].x!=0.f || g[b].y!=0.f || g[b].z!=0.f)
            slot[b]=residualSlot(driveFrame(cams.uid(b)),v/6890,w[b]);
    }
    #pragma unroll
    for(int b=0;b<B;b++) {
        if(slot[b]<0) continue;
        #pragma unroll
        for(int j=0;j<2;j++) {
            const int k=slot[b]+j;
            if(b && slot[0]>=0 && unsigned(k-slot[0])<2u) continue;
            float3 total={};
            #pragma unroll
            for(int r=0;r<B;r++) {
                if(slot[r]<0 || unsigned(k-slot[r])>=2u) continue;
                const float a=k==slot[r] ? 1.f-w[r] : w[r];
                total=mAdd(total,{a*g[r].x,a*g[r].y,a*g[r].z});
            }
            residualAdam(k*count+v,k,v/6890,total);
        }
    }
}

// Right-local gradients through R_prior exp(w). For translations convert
// the local force to the chart of the measured reference pose.
__device__ __forceinline__ float3 rotGrad(const float* w,float3 g,bool rotation) {
    float a=w[0],b=w[1],c=w[2],q=a*a+b*b+c*c;
    float A=1.f-q/6.f+q*q/120.f,B=.5f-q/24.f+q*q/720.f,C=1.f/6.f-q/120.f+q*q/5040.f;
    float f=rotation?B:A,h=rotation?C:B;
    float3 u=mCross({a,b,c},g),v=mCross({a,b,c},u);
    return {g.x+f*u.x+h*v.x,g.y+f*u.y+h*v.y,g.z+f*u.z+h*v.z};
}
__device__ __forceinline__ float updateBounded(float g,float* p,int stride,float lr,float limit,float corr) {
    float x=p[0]-adam(g,p[stride],p[2*stride],lr*decay(),corr,1e-10f);
    return fmaxf(-limit,fminf(limit,x));
}
__global__ void actorStep(Cameras cams) {
    if(pair_overflow::overflowed()) return;
    int id=blockIdx.x,b=blockIdx.y,j=threadIdx.x,uid=cams.uid(b),frame=driveFrame(uid);
    if(!mActive(uid,id) || (b && driveFrame(cams.uid(0))==frame)) return;
    const int n=frame*ds.actors+id;
    float* p=ds.actorState+32*n;
    bool movable=(j<3 || (j<6 && id<ds.cars+ds.fields));
    bool update=__any_sync(FULL,movable && p[18+j]!=0.f);
    if(j<2) {
        float* d=p+18+3*j;
        float3 g=rotGrad(p+3,{d[0],d[1],d[2]},j==1);
        d[0]=g.x; d[1]=g.y; d[2]=g.z;
    }
    __syncwarp();
    if(j<6) {
        if(update && movable) p[j]=updateBounded(p[18+j],p+j,6,j<3?ds.objectLR:ds.objectLR*.35f,
                                                 j<3?.30f:.12f,correction(p[24]+1.f));
        p[18+j]=0.f;
    }
    __syncwarp();
    if(!j && update) {
        p[24]+=1.f;
        makePose(ds.refObject+16*n,p,ds.object+16*n);
    }
    __syncwarp();
    // The camera can have changed even when the actor was out of view.
    if(j<ds.cameras) objectView(frame*ds.cameras+j,id);
}
__global__ void fieldStep() {
    if(pair_overflow::overflowed()) return;
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=ds.fields*ds.axes*ds.knots*3) return;
    float* p=ds.field+n*16;
    if(p[9]==0.f && p[10]==0.f && p[11]==0.f) return;
    float corr=correction(++p[12]);
    #pragma unroll
    for(int j=0;j<3;j++) {
        p[j]=updateBounded(p[9+j],p+j,3,ds.fieldLR,ds.axes==1 ? .22f : .115f,corr);
        p[9+j]=0.f;
    }
}

// One warp per person. Forces and moments already include the blend weights.
// Sum descendant contributions, then recompute forward kinematics with
// pointer doubling. All lanes take part even though only 24 own joints.
__global__ void bodyStep(Cameras cams) {
    if(pair_overflow::overflowed()) return;
    int h=blockIdx.x,b=blockIdx.y,j=threadIdx.x,uid=cams.uid(b),frame=driveFrame(uid);
    if(!mActive(uid,ds.cars+ds.fields+h) || (b && driveFrame(cams.uid(0))==frame)) return;
    const int k=(frame*ds.bodies+h)*24+(j<24 ? j : 0);
    float* state=ds.jointState+32*k;
    float* bone=ds.bones+12*k;
    __shared__ float3 force[24],moment[24];
    bool used=false;
    if(j<24) {
        float3 f={state[21],state[22],state[23]},m={state[24],state[25],state[26]};
        used=f.x!=0.f || f.y!=0.f || f.z!=0.f || m.x!=0.f || m.y!=0.f || m.z!=0.f;
        force[j]=f; moment[j]=m;
        #pragma unroll
        for(int q=21;q<27;q++) state[q]=0.f;
    }
    if(!__any_sync(FULL,used)) return;
    __syncwarp();
    int parent=-1;
    float x[12]={};
    if(j<24) {
        int2 meta=ds.tree[j];
        parent=meta.x;
        float3 f={},m={};
        for(int bits=meta.y;bits;bits&=bits-1) {
            int v=__ffs(bits)-1;
            f=mAdd(f,force[v]); m=mAdd(m,moment[v]);
        }
        float3 a=mAdd(m,mCross(f,{bone[3],bone[7],bone[11]}));
        float3 r={bone[0]*a.x+bone[4]*a.y+bone[8]*a.z,
                  bone[1]*a.x+bone[5]*a.y+bone[9]*a.z,
                  bone[2]*a.x+bone[6]*a.y+bone[10]*a.z};
        r=rotGrad(state+12,r,true);
        if(r.x!=0.f || r.y!=0.f || r.z!=0.f) {
            float corr=correction(++state[27]);
            state[12]=updateBounded(r.x,state+12,3,ds.jointLR,.16f,corr);
            state[13]=updateBounded(r.y,state+13,3,ds.jointLR,.16f,corr);
            state[14]=updateBounded(r.z,state+14,3,ds.jointLR,.16f,corr);
        }
        float w[6]={0.f,0.f,0.f,state[12],state[13],state[14]};
        float prior[12];
        #pragma unroll
        for(int q=0;q<3;q++) {
            #pragma unroll
            for(int c=0;c<3;c++) prior[4*q+c]=state[3*q+c];
            prior[4*q+3]=state[9+q];
        }
        makePose(prior,w,x);
    }
    #pragma unroll
    for(int pass=0;pass<5;pass++) {
        int src=parent<0 ? 0 : parent;
        float p[12];
        #pragma unroll
        for(int q=0;q<12;q++) p[q]=__shfl_sync(FULL,x[q],src);
        int higher=__shfl_sync(FULL,parent,src);
        if(parent>=0) {
            #pragma unroll
            for(int c=0;c<4;c++) {
                float3 v=mPoint(p,{x[c],x[4+c],x[8+c],c==3 ? 1.f : 0.f});
                x[c]=v.x; x[4+c]=v.y; x[8+c]=v.z;
            }
            parent=higher;
        }
    }
    if(j<24) {
        #pragma unroll
        for(int q=0;q<12;q++) bone[q]=x[q];
    }
}
