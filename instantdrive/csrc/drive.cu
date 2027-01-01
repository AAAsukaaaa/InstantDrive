// Joint multi-camera supervision inside InstantGS's recorded train_step.
// Pixel colors retain InstantGS's vertical half2 layout throughout.
#define DRIVE_LAUNCH
#include "drive.h"
#include "common/cuda.cuh"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"
#include <stdexcept>
REGISTER_PAIR_OVERFLOW_TU

int driveRigidCount=0, driveCapacity=0, drivePixelCapacity=0;
static Drive host{};
const float* driveProjectedDepth() { return host.depth; }
namespace { __global__ void refreshViews(); }
void bindDrive(Drive a) {
    driveRigidCount=a.rigid; driveCapacity=a.capacity;
    host=a;
    drivePixelCapacity=a.maxPixels;
    setDriveForward(a); setDriveStep(a); setDriveBackward(a);
    requireCuda(cudaMemcpyToSymbol(ds,&a,sizeof(Drive)),"upload driving scene");
    if (!a.steps) {
        refreshViews<<<(a.frames * a.cameras * a.actors + 127) / 128,128>>>();
        requireCuda(cudaGetLastError(),"refresh object camera matrices");
    }
}
const __half2* driveRaw() {return reinterpret_cast<__half2*>(host.raw);}

namespace {
struct Cameras {
    const float* views;
    CameraImageIndices ids;
    int count;
    __device__ __forceinline__ int uid(int b)const {
        return int(views[(count==1 ? 0 : ids.index[b]*16)+11]);
    }
};

struct Cube {
    int face;
    float u,v;
    __device__ __forceinline__ int texel(int j)const {
        const int s=ds.skySize;
        int x=min(s-1,max(0,__float2int_rd(u)+(j&1)));
        int y=min(s-1,max(0,__float2int_rd(v)+(j>>1)));
        return (face*s+y)*s+x;
    }
    __device__ __forceinline__ float weight(int j)const {
        float fu=u-floorf(u),fv=v-floorf(v);
        return (j&1 ? fu : 1-fu)*(j&2 ? fv : 1-fv);
    }
    __device__ __forceinline__ float3 color()const {
        float3 c={0,0,0};
        #pragma unroll
        for(int j=0;j<4;++j) {
            float4 f=ds.sky[texel(j)];
            float w=weight(j);
            c.x+=w*f.x; c.y+=w*f.y; c.z+=w*f.z;
        }
        return c;
    }
    __device__ __forceinline__ void accumulate(float3 g)const {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int i=texel(j);
            float4* p=ds.skyGrad+i;
            float w=weight(j);
            if(atomicExch(&p->w,1.f)==0.f) ds.queue[atomicAdd(ds.counter,1)]=i;
            atomicAdd(&p->x,w*g.x);
            atomicAdd(&p->y,w*g.y);
            atomicAdd(&p->z,w*g.z);
        }
    }
};

__device__ __forceinline__ Cube lookup(int uid,float px,float py) {
    const float* k=ds.settings+uid*8;
    const float* c=ds.reference+uid*16;
    float lx=(px-k[2])*k[0], ly=(py-k[3])*k[1];
    // Same original camera direction and OpenGL convention as EnvLight.
    float x=c[0]*lx+c[1]*ly+c[2];
    float y=c[8]*lx+c[9]*ly+c[10];
    float z=-(c[4]*lx+c[5]*ly+c[6]);
    float ax=fabsf(x),ay=fabsf(y),az=fabsf(z);
    float u,v,h; int face;
    if(ax>=ay && ax>=az) {
        face=(x>=0?0:1); u=x>=0?-z:z; v=-y; h=ax;
    } else if(ay>=az) {
        face=(y>=0?2:3); u=x; v=y>=0?z:-z; h=ay;
    } else {
        face=(z>=0?4:5); u=z>=0?x:-x; v=-y; h=az;
    }
    float scale=.5f*ds.skySize/h;
    return {face,u*scale+.5f*ds.skySize-.5f,v*scale+.5f*ds.skySize-.5f};
}

// Reduce the 3x4 photometric outer product in FP32. Each group of
// four lanes splits the columns, then eight groups reduce in parallel.
__device__ __forceinline__ void affineGrad(int uid, float3 rgb, float3 grad, float scale) {
    const unsigned all=0xffffffffu;
    const int lane=threadIdx.x&31;
    const int slot=(blockIdx.x*37+(threadIdx.x>>5))&(kDriveShards-1);
    const float lo=(lane&1)?rgb.y:rgb.x, loPeer=(lane&1)?rgb.x:rgb.y;
    const float hi=(lane&1)?1.f:rgb.z, hiPeer=(lane&1)?rgb.z:1.f;
    #pragma unroll
    for(int j=0;j<3;++j) {
        const float g=(j==0?grad.x:j==1?grad.y:grad.z)/scale;
        const float ab=g*lo+__shfl_xor_sync(all,g*loPeer,1);
        const float cd=g*hi+__shfl_xor_sync(all,g*hiPeer,1);
        float v=((lane&2)?cd:ab)+__shfl_xor_sync(all,(lane&2)?ab:cd,2);
        #pragma unroll
        for(int d=16;d>=4;d>>=1) v+=__shfl_down_sync(all,v,d);
        if(lane<4 && v!=0.f) atomicAdd(ds.gradient+(24*uid+4*j+lane)*kDriveShards+slot,v);
    }
}
__device__ __forceinline__ void badGradient() {
    atomicExch(ds.counter+2,1);
}

// Inference has no image targets, moments or per-pixel adjoints.
__global__ void finishImage(int W, int H, const float* view, __half* image) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = W * H;
    if (i >= plane) return;
    const int uid = int(view[11]);
    const float* k = ds.settings + uid * 8;
    const float* a = ds.variables + uid * 24;
    const float T = fminf(1.f, __uint_as_float(ds.raw[i]));
    float3 sky = {0.f, 0.f, 0.f};
    if(T>(ds.transmittanceStop>1.f/8192 ? ds.transmittanceStop : .00008f))
        sky = lookup(uid, (i % W + .5f) * k[4] / W, (i / W + .5f) * k[5] / H).color();
    const float x = __half2float(image[i]) + T * sky.x;
    const float y = __half2float(image[plane+i]) + T * sky.y;
    const float z = __half2float(image[plane*2+i]) + T * sky.z;
    image[i] = __float2half_rn(x + a[0]*x + a[1]*y + a[2]*z + a[3]);
    image[plane+i] = __float2half_rn(y + a[4]*x + a[5]*y + a[6]*z + a[7]);
    image[plane*2+i] = __float2half_rn(z + a[8]*x + a[9]*y + a[10]*z + a[11]);
}

// For adjacent 4x2 luminance windows, differentiate 1 - (2 cov + c)/(vx + vy + c).
// Each lane loads just its own target and predicted RGB. The paired vertical
// layout makes all eight samples contiguous. No image-sized intermediates.
__device__ __forceinline__ float localContrast(float x,float y,unsigned mask) {
    auto avg=[&](float v) {
        #pragma unroll
        for(int d=1;d<8;d*=2) v+=__shfl_xor_sync(mask,v,d,8);
        return v*.125f;
    };
    float u=x-avg(x),v=y-avg(y);
    const float denom=avg(u*u+v*v)+.0009f;
    const float inv=__frcp_rn(denom);
    const float score=(2.f*avg(u*v)+.0009f)*inv;
    return 2.f*inv*(score*u-v);
}

// The rasterizer already accumulated foreground and exit transmittance.
// Light/affine composition precedes the fused L1, L2 and DSSIM kernel.
// Reverse mode transforms the pixel adjoint in place for the tensor-core
// bucket recurrence. Pixels on the last odd row use a padded zero partner.
// Native image shapes fold paired row division and pixel normalization
// into constants. Non-native warm-up levels still sample the full masks.
template<bool REVERSE,bool DIRECT=false,int NATIVE_HEIGHT=0>
__global__ void shade(int width,int height,Cameras cameras,ContributorBuffer states,
                      __half* image,float gradientScale,const __half* foreground,PhotometricTarget loss) {
    const int W=NATIVE_HEIGHT ? 960 : width;
    const int H=NATIVE_HEIGHT ? NATIVE_HEIGHT : height;
    if(pair_overflow::overflowed()) return;
    int b=DIRECT ? 0 : int(blockIdx.y),uid=DIRECT ? int(cameras.views[11]) : cameras.uid(b);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if constexpr(DIRECT) if(i==0 && b==0) ds.counter[3]++;
    int plane=W*((H+1)&~1), pair=i>>1;
    const unsigned row=unsigned(pair)/unsigned(W);
    const int x=pair-int(row)*W,y=int(row)*2+(i&1);
    bool valid=i<plane && y<H;
    unsigned group=0;
    if constexpr(DIRECT) {
        if constexpr (NATIVE_HEIGHT && !(NATIVE_HEIGHT & 1)) group=0xffffffffu;
        else group=__ballot_sync(0xffffffffu,valid);
    }
    int state=b*plane+i, pix=3*b*plane+i;
    const float* a=ds.variables+uid*24;
    const float* k=ds.settings+uid*8;
    float3 sky={0,0,0},color={0,0,0},grad={0,0,0};
    __half* raw=reinterpret_cast<__half*>(ds.raw);
    __half* bg=reinterpret_cast<__half*>(ds.bgDot);
    if(valid) {
        float T=__half2float(loadTransmittance(states,state))*kHalfColorInvScale;
        T=fminf(T,1.f);
        const bool native=NATIVE_HEIGHT && k[4]==float(W) && k[5]==float(H);
        float px=native ? x+.5f : (x+.5f)*k[4]/W;
        float py=native ? y+.5f : (y+.5f)*k[5]/H;
        Cube loc;
        if(T>(ds.transmittanceStop>1.f/8192 ? ds.transmittanceStop : .00008f)) {
            loc=lookup(uid,px,py);
            sky=loc.color();
        }
        const __half* in=DIRECT ? foreground : (REVERSE ? raw : image);
        const __half r=in[pix], g0=in[pix+plane], b0=in[pix+2*plane];
        if constexpr(!REVERSE) {
            raw[pix]=r; raw[pix+plane]=g0; raw[pix+2*plane]=b0;
        }
        color={__half2float(r)+T*sky.x,__half2float(g0)+T*sky.y,__half2float(b0)+T*sky.z};
        if constexpr(!REVERSE) {
            image[pix]=__float2half_rn(color.x+a[0]*color.x+a[1]*color.y+a[2]*color.z+a[3]);
            image[pix+plane]=__float2half_rn(color.y+a[4]*color.x+a[5]*color.y+a[6]*color.z+a[7]);
            image[pix+2*plane]=__float2half_rn(color.z+a[8]*color.x+a[9]*color.y+a[10]*color.z+a[11]);
        } else {
            const int pos=native ? y*W+x : int(py)*int(k[4])+int(px);
            const int header=uid*((ds.maxPixels+63)>>6)+(pos>>6);
            const int code=reinterpret_cast<const int*>(ds.bits)[header];
            int bits=code&15;
            if(code>=0) {
                if(code<=ds.maskBytes-32)
                    bits=(ds.bits[code+((pos&63)>>1)] >> ((pos&1)*4)) & 15;
                else badGradient();
            }
            float weight=(bits&4) ? ds.humanWeight : (bits&2) ? ds.dynamic :
                         (bits&8) ? ds.supportWeight : 1.f;
            if constexpr(DIRECT) {
                // Keep the same FP16 exposure rounding as the spatial loss.
                // Targets use CHW layout, with no padding on odd-height views.
                float Y=0.f, truth=0.f;
                auto residual=[&](int j,float pred,float luma) {
                    const float p=__half2float(__float2half_rn(pred));
                    const float target=byteToNormalized(loss.pixels[j*W*H+y*W+x]);
                    Y+=p*luma; truth+=target*luma;
                    const float d=p-target;
                    return weight*(gradientScale/(3.f*W*H))*
                           (loss.l1*float((d>0.f)-(d<0.f))+2.f*loss.l2*d);
                };
                grad.x=residual(0,color.x+a[0]*color.x+a[1]*color.y+a[2]*color.z+a[3],.299f);
                grad.y=residual(1,color.y+a[4]*color.x+a[5]*color.y+a[6]*color.z+a[7],.587f);
                grad.z=residual(2,color.z+a[8]*color.x+a[9]*color.y+a[10]*color.z+a[11],.114f);
                // Padded rows and arbitrary widths keep the full photometric
                // gradient without reading invalid partners.
                const unsigned window=0xffu << (threadIdx.x&24);
                if(loss.contrast>0.f && !(W&3) && (group&window)==window) {
                    const float s=localContrast(Y,truth,window)*loss.contrast*weight*gradientScale/(W*H);
                    grad.x+=.299f*s; grad.y+=.587f*s; grad.z+=.114f*s;
                }
            } else {
                grad={weight*__half2float(image[pix]),weight*__half2float(image[pix+plane]),
                      weight*__half2float(image[pix+2*plane])};
            }
            float3 g={grad.x+a[0]*grad.x+a[4]*grad.y+a[8]*grad.z,
                      grad.y+a[1]*grad.x+a[5]*grad.y+a[9]*grad.z,
                      grad.z+a[2]*grad.x+a[6]*grad.y+a[10]*grad.z};
            image[pix]=__float2half_rn(g.x);
            image[pix+plane]=__float2half_rn(g.y);
            image[pix+2*plane]=__float2half_rn(g.z);
            float maskGrad=ds.maskWeight*gradientScale/(W*H)*((bits&1) ? -1.f : 1.f);
            bg[state]=__float2half_rn(g.x*sky.x+g.y*sky.y+g.z*sky.z+maskGrad);
            if(T>fmaxf(.001f,ds.transmittanceStop) && (bits&1)) {
                float s=T/gradientScale;
                loc.accumulate({s*g.x,s*g.y,s*g.z});
            }
        }
    } else if(i<plane && REVERSE) {
        bg[state]=__float2half_rn(0.f);
        if constexpr(DIRECT) image[pix]=image[pix+plane]=image[pix+2*plane]=__float2half_rn(0.f);
    }
    if constexpr(REVERSE) {
        affineGrad(uid,color,grad,gradientScale);
    }
}

// Stochastic expected-depth supervision. One warp marches a LiDAR pixel
// through the very same depth-sorted tile list as the RGB renderer.
// For E=sum_i(T_i alpha_i z_i)/(1-T_end) the alpha adjoint is
// (T_i z_i + prefix_z - E) / ((1-alpha_i)*(1-T_end)).
constexpr unsigned FULL=0xffffffffu;
__device__ __forceinline__ float exclusive(float x,bool product) {
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int offset=1;offset<32;offset<<=1) {
        float other=__shfl_up_sync(FULL,x,offset);
        if(lane>=offset) x=product ? x*other : x+other;
    }
    float prev=__shfl_up_sync(FULL,x,1);
    return lane ? prev : (product?1.f:0.f);
}

__global__ void lidarGrad(int P,int W,int H,Cameras cameras,ContributorBuffer states,
                         const uint2* ranges,const uint32_t* ids,const Mean2DConicOpacity* splats,
                         Mean2DConicColorGrad* gradients,float* opacityGrad) {
    if(pair_overflow::overflowed()) return;
    int b=blockIdx.y, uid=cameras.uid(b);
    int r=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    int lane=threadIdx.x&31;
    const float* k=ds.settings+uid*8;
    // Use part of the ray budget for a visible rigid-vs-static matte in
    // annotated images. The remaining warps supervise expected depth.
    int lidar=int(k[6]), masks=ds.matteWeight>0.f ? int(k[7]) : 0;
    int nm=min(ds.rayCount/2,masks), nd=min(ds.rayCount-nm,lidar);
    if(W!=int(k[4]) || H!=int(k[5]) || r>=nd+nm) return;
    bool matte=r>=nd;
    int offset=matte ? lidar : 0;
    int nr=matte ? nm : nd, count=matte ? masks : lidar;
    int start=ds.rays[uid].x;
    if(start<0 || start>ds.stride-lidar-masks) return;
    int2 hit=ds.rays[start+offset+((ds.counter[uid+8]*nr+r-(matte ? nd : 0))%count)];
    int x=hit.x%W, y=hit.x/W;
    float target=__int_as_float(hit.y);
    int tile=(b*((H+7)/8)+y/8)*((W+15)/16)+x/16;
    int s=b*W*((H+1)&~1)+2*((y>>1)*W+x)+(y&1);
    uint2 range=ranges[tile];
    int n=min(int(range.y-range.x),int(loadOrdinal(states,s)));
    if(n<=0) return;
    float E=0.f,g=0.f;
    #pragma unroll 1
    for(int pass=0;pass<2;pass++) {
        float T=1.f,Z=0.f;
        for(int j=0;j<n && T>.0001f;j+=32) {
            bool live=j+lane<n;
            int id=live ? ids[range.x+j+lane] : 0;
            Mean2DConicOpacity m;
            float4 c={0,0,0,0}; float dx=0,dy=0,z=0,alpha=0;
            if(live) {
                m=splats[id]; c=unpackConicOpacity(m);
                dx=x-m.xy.x; dy=y-m.xy.y;
                float p=dx*(c.x*dx+2.f*c.y*dy)+c.z*dy*dy;
                alpha=fminf(.999f,c.w*exp2f(fminf(p,0.f)));
                if(alpha<1.f/256.f) alpha=0.f;
                z=matte ? float((id>=P ? id-P : id)<ds.rigid) : ds.depth[id];
            }
            // If all 32 alphas are zero after thresholding, both prefix
            // scans are identities and no gradient would be written.
            if(!__any_sync(FULL,alpha!=0.f)) continue;
            float Ti=T*exclusive(1.f-alpha,true);
            float Zi=Z+exclusive(Ti*alpha*z,false);
            T=__shfl_sync(FULL,Ti*(1.f-alpha),31);
            Z=__shfl_sync(FULL,Zi+Ti*alpha*z,31);
            if(pass && alpha>0.f) {
                float h=g*alpha*(Ti*z+Zi-E)/(1.f-alpha);
                float gx=h*(c.x*dx+c.y*dy)*(W*.5f/kConicLog2Scale);
                float gy=h*(c.y*dx+c.z*dy)*(H*.5f/kConicLog2Scale);
                atomicAdd(&gradients[id].dL_dmean2D.x,gx);
                atomicAdd(&gradients[id].dL_dmean2D.y,gy);
                atomicAdd(&gradients[id].dL_dconic2D.x,-.5f*h*dx*dx);
                atomicAdd(&gradients[id].dL_dconic2D.y,-.5f*h*dx*dy);
                atomicAdd(&gradients[id].dL_dconic2D.z,-.5f*h*dy*dy);
                atomicAdd(opacityGrad+(id>=P ? id-P : id),h/c.w);
                if(!matte) atomicAdd(ds.depthGrad+id,g*Ti*alpha);
            }
        }
        if(!pass) {
            if(matte) {
                E=Z;
                g=ds.matteWeight*2.f*(Z-target)/nr;
                continue;
            }
            if(T>.95f) return;
            E=Z/(1.f-T);
            float err=E-target;
            g=ds.depthWeight*err*rsqrtf(err*err+.0001f)/((1.f-T)*nr);
            if(lane==0 && (ds.counter[1]&63)==0) {
                atomicAdd(ds.diag,fabsf(err));
                atomicAdd(ds.diag+1,1.f);
            }
        }
    }
}

__device__ __forceinline__ float decay() {
    float t=float(ds.counter[1])/ds.steps;
    return .1f+.9f*(.5f+.5f*__cosf(3.14159265f*t));
}
__device__ __forceinline__ float adam(float g,float& m,float& v,float lr,float corr,float eps) {
    m=.9f*m+.1f*g;
    v=.99f*v+.01f*g*g;
    float delta=g==0.f && m==0.f ? 0.f : lr*corr*m/(sqrtf(v)+eps);
    if(!isfinite(delta)) { badGradient(); return 0.f; }
    return delta;
}
__device__ __forceinline__ float correction(float t) {
    return sqrtf(1.f-__powf(.99f,t))/(1.f-__powf(.9f,t));
}
// Only optimizer state is compact. Each component keeps its sign, all eight
// exponent bits (squared gradients can be tiny) and twelve fraction bits.
// Round to nearest, ties to even. For finite normal results the relative
// error per store is at most 2^-13. RGB, its step count and math stay FP32.
__device__ __forceinline__ uint32_t momentBits(float value) {
    const uint32_t x = __float_as_uint(value);
    const uint32_t b = (x + 1023u + ((x >> 11) & 1u)) & 0xfffff800u;
    if (!isfinite(value) || (b & 0x7f800000u) == 0x7f800000u) {
        badGradient();
        return 0u;
    }
    return b;
}
__device__ __forceinline__ uint2 packMoments(float3 p) {
    const uint32_t x = momentBits(p.x), y = momentBits(p.y), z = momentBits(p.z);
    // Split the 21 live bits of blue into the low 11 and 10 bits of R and G.
    return make_uint2(x | (z >> 21), y | ((z >> 11) & 1023u));
}
__device__ __forceinline__ float3 unpackMoments(uint2 u) {
    return make_float3(__uint_as_float(u.x & 0xfffff800u),
                       __uint_as_float(u.y & 0xfffff800u),
                       __uint_as_float((u.x << 21) | ((u.y & 1023u) << 11)));
}

// Each thread owns an actor Gaussian, including both samples of a stereo
// update. Merge overlapping temporal basis functions before stepping Adam.
__device__ __forceinline__ void tintAdam(int loc,float3 g) {
    if(g.x==0.f && g.y==0.f && g.z==0.f) return;
    float4 a=ds.tint[loc];
    float3 m=unpackMoments(ds.tintMean[loc]), v=unpackMoments(ds.tintVariance[loc]);
    const float lr=ds.tintLR*decay(), corr=correction(++a.w);
    auto next=[&](float x,float grad,float& mean,float& variance) {
        float y=x*(1.f-.05f*lr)-adam(grad,mean,variance,lr,corr,2e-10f);
        return fminf(.65f,fmaxf(-.65f,y));
    };
    a.x=next(a.x,g.x,m.x,v.x);
    a.y=next(a.y,g.y,m.y,v.y);
    a.z=next(a.z,g.z,m.z,v.z);
    ds.tint[loc]=a;
    ds.tintMean[loc]=packMoments(m);
    ds.tintVariance[loc]=packMoments(v);
}
template<int B>
__global__ void tintStep(Cameras cams,int P,const unsigned* visible,const unsigned* clamped,
                         const float* gradients) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=ds.rigid || pair_overflow::overflowed()) return;
    const int words=(P+31)/32;
    const unsigned bit=1u<<(i&31);
    int slot[2]={-1,-1};
    float weight[2]={};
    float3 g[2]={};
    #pragma unroll
    for(int b=0;b<B;b++) {
        int index=b*words+(i>>5);
        if(!(visible[index]&bit)) continue;
        const auto v=reinterpret_cast<const float4*>(gradients)[2*(b*P+i)+1];
        const int stride=B*words;
        g[b]={(clamped[index]&bit)?0.f:v.y,(clamped[index+stride]&bit)?0.f:v.z,
              (clamped[index+2*stride]&bit)?0.f:v.w};
        if(g[b].x!=0.f || g[b].y!=0.f || g[b].z!=0.f)
            slot[b]=driveTintFrame(driveFrame(cams.uid(b)),weight[b]);
    }
    if(slot[0]<0 && slot[1]<0) return;
    #pragma unroll
    for(int b=0;b<B;b++) {
        if(slot[b]<0) continue;
        #pragma unroll
        for(int k=0;k<2;k++) {
            int t=slot[b]+k;
            if(b && slot[0]>=0 && (t==slot[0] || t==slot[0]+1)) continue;
            float3 sum={};
            #pragma unroll
            for(int j=0;j<B;j++) {
                const int x=t-slot[j];
                if(slot[j]>=0 && unsigned(x)<2u) {
                    const float w=x ? weight[j] : 1.f-weight[j];
                    sum.x+=w*g[j].x; sum.y+=w*g[j].y; sum.z+=w*g[j].z;
                }
            }
            int stride;
            const int pos=driveTintIndex(i,t,stride);
            if(pos>=0) tintAdam(pos,sum);
        }
    }
}
__global__ void skyStep() {
    if(pair_overflow::overflowed()) return;
    int count=ds.counter[0];
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=blockDim.x*gridDim.x) {
        int i=ds.queue[j];
        float4 a=ds.sky[i],g=ds.skyGrad[i],m=ds.skyMoment[i],v=ds.skyVariance[i];
        float corr=correction(++a.w);
        float lr=ds.skyLR*decay();
        a.x-=adam(g.x,m.x,v.x,lr,corr,1e-9f);
        a.y-=adam(g.y,m.y,v.y,lr,corr,1e-9f);
        a.z-=adam(g.z,m.z,v.z,lr,corr,1e-9f);
        a.x=fminf(1.05f,fmaxf(0.f,a.x)); a.y=fminf(1.05f,fmaxf(0.f,a.y));
        a.z=fminf(1.05f,fmaxf(0.f,a.z));
        ds.sky[i]=a; ds.skyMoment[i]=m; ds.skyVariance[i]=v;
        ds.skyGrad[i]={0.f,0.f,0.f,0.f};
    }
}

// Retraction about the measured frame. The first three variables are a
// local translation and the final three form a rotation vector.
__device__ void makePose(const float* initial,const float* x,float* p) {
    float a=x[3],b=x[4],c=x[5],s=a*a+b*b+c*c;
    float t=sqrtf(s);
    float sa=s<1e-7f ? 1.f-s*(1.f/6.f) : sinf(t)/t;
    float ca=s<1e-5f ? .5f-s*(1.f/24.f) : (1.f-cosf(t))/s;
    float r[9]={1-ca*(b*b+c*c),ca*a*b-sa*c,ca*a*c+sa*b,
                ca*a*b+sa*c,1-ca*(a*a+c*c),ca*b*c-sa*a,
                ca*a*c-sa*b,ca*b*c+sa*a,1-ca*(a*a+b*b)};
    #pragma unroll
    for(int i=0;i<3;i++) {
        const float* row=initial+4*i;
        #pragma unroll
        for(int j=0;j<3;j++) p[4*i+j]=row[0]*r[j]+row[1]*r[j+3]+row[2]*r[j+6];
        p[4*i+3]=row[3]+row[0]*x[0]+row[1]*x[1]+row[2]*x[2];
    }
}
__device__ void calibrate(int uid) {
    float p[12]; makePose(ds.reference+16*uid,ds.variables+24*uid+12,p);
    float* view=ds.view+16*uid;
    #pragma unroll
    for(int i=0;i<3;i++) {
        ds.center[3*uid+i]=p[4*i+3];
        #pragma unroll
        for(int j=0;j<3;j++) view[4*i+j]=p[4*i+j];
    }
    #pragma unroll
    for(int j=0;j<3;j++) view[12+j]=-(p[j]*p[3]+p[4+j]*p[7]+p[8+j]*p[11]);
}
__device__ void objectView(int uid,int id) {
    const float* view=ds.view+16*uid;
    const float* obj=ds.object+((driveFrame(uid))*ds.actors+id)*16;
    float* target=ds.objectView+16*(uid*ds.actors+id);
    #pragma unroll
    for(int j=0;j<4;j++) {
        #pragma unroll
        for(int i=0;i<3;i++) target[j*4+i]=view[i]*obj[j]+view[i+4]*obj[j+4]+view[i+8]*obj[j+8]
                                     +(j==3 ? view[12+i] : 0.f);
    }
}
// Recreate the exact fused multiply-add order used at training time.
__global__ void refreshViews() {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ds.frames * ds.cameras * ds.actors)
        objectView(i / ds.actors, i % ds.actors);
}
// Fan the high-contention affine and pose adjoints out across 256 bins.
// One block per active parameter reduces and clears them before Adam.
__global__ void reduceCameraGradients(Cameras cameras) {
    if(pair_overflow::overflowed()) return;
    int j=blockIdx.x,b=blockIdx.y;
    int uid=cameras.uid(b);
    float* bins=ds.gradient+(uid*24+j)*kDriveShards;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    float g=bins[threadIdx.x];
    bins[threadIdx.x]=0.f;
    #pragma unroll
    for(int i=16;i;i>>=1) g+=__shfl_down_sync(FULL,g,i);
    __shared__ float totals[kDriveShards/32];
    if(!lane) totals[warp]=g;
    __syncthreads();
    if(warp==0) {
        float a=lane<kDriveShards/32 ? totals[lane] : 0.f;
        #pragma unroll
        for(int i=kDriveShards/64;i;i>>=1) a+=__shfl_down_sync(FULL,a,i);
        if(lane==0) bins[0]=a;
    }
}
// Convert a right-local SE(3) adjoint to the coordinates used by makePose.
// The series is evaluated only inside the bounded rotation trust region.
__device__ void poseCoordinates(int offset) {
    const float* w=ds.variables+offset+3;
    float a=w[0],b=w[1],c=w[2],q=a*a+b*b+c*c;
    float A=1.f-q/6.f+q*q/120.f, B=.5f-q/24.f+q*q/720.f, C=1.f/6.f-q/120.f+q*q/5040.f;
    #pragma unroll
    for(int part=0;part<2;part++) {
        float* p=ds.gradient+(offset+3*part)*kDriveShards;
        float x=p[0],y=p[kDriveShards],z=p[2*kDriveShards];
        float u=b*z-c*y,v=c*x-a*z,s=a*y-b*x;
        float f=part?B:A,h=part?C:B;
        p[0]=x+f*u+h*(b*s-c*v);
        p[kDriveShards]=y+f*v+h*(c*u-a*s);
        p[2*kDriveShards]=z+f*s+h*(a*v-b*u);
    }
}
__global__ void poseStep(Cameras cameras) {
    if(pair_overflow::overflowed()) return;
    int j=threadIdx.x, b=threadIdx.y;
    int uid=cameras.uid(b);
    if(j==0) poseCoordinates(uid*24+12);
    __syncthreads();
    if(j<18) {
        int idx=uid*24+j;
        float lr=j<12 ? ds.affineLR : j<15 ? ds.cameraLR*4.f : ds.cameraLR;
        float limit=j<12 ? .18f : j<15 ? .025f : .008f;
        float x=ds.variables[idx],g=ds.gradient[idx*kDriveShards];
        if(g!=0.f) {
            float corr=correction(1.f+ds.counter[8+uid]);
            x-=adam(g,ds.moment[idx],ds.variance[idx],lr*decay(),corr,1e-8f);
            ds.variables[idx]=fmaxf(-limit,fminf(limit,x));
        }
        ds.gradient[idx*kDriveShards]=0.f;
    }
    __syncthreads();
    if(j==0) {
        calibrate(uid);
        ds.counter[8+uid]++;
    }
    __syncthreads();
    if(b==0 && j==0) {
        ds.counter[0]=0;
        ds.counter[1]++;
    }
}

#include "motion.cuh"
} // namespace

// Reuse the actual motion kernel on a saved state. This probe never runs
// during backward or changes learned values. Read ds.live before advancing.
void driveProbe(int frame,const float* xyz,int n,cudaStream_t stream) {
    if(frame<0 || frame>=host.frames || n<host.rigid)
        throw std::runtime_error("Motion probe out of range");
    prepareMotion<<<host.chunks,128,0,stream>>>(Cameras{host.view+16*host.cameras*frame,{},1},
                                               reinterpret_cast<const float3*>(xyz));
    requireCuda(cudaGetLastError(),"actor motion probe");
}

void driveMotion(int B,const float* xyz,const float* views,CameraImageIndices ids,cudaStream_t stream,
                 launch_graph::List* record) {
    if(B>2 || B<1) throw std::runtime_error("Invalid driving batch");
    if(!host.fields && !host.bodies) return;
    launch_graph::launchOrRecord(stream,record,prepareMotion,dim3(host.chunks,B),dim3(128),0u,
        Cameras{views,ids,B},reinterpret_cast<const float3*>(xyz));
}
// Constant row strides and image size for the three 960px camera shapes.
// Custom resolutions and the half-resolution warm-up use the general kernel.
template<bool REVERSE, bool DIRECT=false>
static auto shadeKernel(int w,int h) {
    if(w==960) {
        if(h==640) return shade<REVERSE,DIRECT,640>;
        if(h==443) return shade<REVERSE,DIRECT,443>;
        if(h==540) return shade<REVERSE,DIRECT,540>;
    }
    return shade<REVERSE,DIRECT>;
}

void driveComposite(int B,int W,int H,const float* views,CameraImageIndices ids,ContributorBuffer states,
                    void* color,cudaStream_t stream,launch_graph::List* record) {
    int padded=W*((H+1)&~1);
    if(padded>host.maxPixels || B>2 || B<1) throw std::runtime_error("Drive image scratch too small");
    launch_graph::launchOrRecord(stream,record,shadeKernel<false>(W,H),dim3((padded+255)/256,B),dim3(256),0u,
        W,H,Cameras{views,ids,B},states,reinterpret_cast<__half*>(color),1.f,
        static_cast<const __half*>(nullptr),PhotometricTarget{});
}
void driveGradients(int B,int P,int W,int H,const float* views,CameraImageIndices ids,ContributorBuffer states,
        const uint32_t* pixelGrad,const uint2* ranges,const uint32_t* pointList,const Mean2DConicOpacity* splats,
        float* grads,float* opacityGrad,const __half2* raw,PhotometricTarget direct,
        cudaStream_t stream,launch_graph::List* record) {
    int padded=W*((H+1)&~1);
    if(padded>host.maxPixels || B>2 || B<1 || (direct.pixels && B!=1))
        throw std::runtime_error("Invalid Drive image scratch or batch");
    const auto kernel = direct.pixels ? shadeKernel<true,true>(W,H) : shadeKernel<true>(W,H);
    launch_graph::launchOrRecord(stream,record,kernel,
        dim3((padded+255)/256,B),dim3(256),0u,W,H,Cameras{views,ids,B},states,
        (__half*)pixelGrad,pixelGradientScale(W*H),reinterpret_cast<const __half*>(raw),direct);
    if(host.depthWeight>0.f || host.matteWeight>0.f)
        launch_graph::launchOrRecord(stream,record,lidarGrad,dim3((host.rayCount+3)/4,B),dim3(128),0u,
           P,W,H,Cameras{views,ids,B},states,ranges,pointList,splats,(Mean2DConicColorGrad*)grads,opacityGrad);
}
void driveUpdate(int B,const float* views,CameraImageIndices ids,int P,const unsigned* visible,
                 const unsigned* clamped,const float* gradients,cudaStream_t stream,launch_graph::List* record) {
    if(host.tintKnots && host.tintLR>0.f)
        launch_graph::launchOrRecord(stream,record,B==1 ? tintStep<1> : tintStep<2>,dim3((host.rigid+127)/128),dim3(128),0u,
                                      Cameras{views,ids,B},P,visible,clamped,gradients);
    launch_graph::launchOrRecord(stream,record,skyStep,dim3(512),dim3(128),0u);
    launch_graph::launchOrRecord(stream,record,reduceCameraGradients,dim3(18,B),dim3(kDriveShards),0u,
                                 Cameras{views,ids,B});
    launch_graph::launchOrRecord(stream,record,poseStep,dim3(1),dim3(32,B),0u,Cameras{views,ids,B});
    const Cameras cam{views,ids,B};
    if(host.fields || host.bodies)
        launch_graph::launchOrRecord(stream,record,motionAdjoint,dim3(host.chunks,B),dim3(128),0u,cam);
    if(host.residualKnots)
        launch_graph::launchOrRecord(stream,record,B==1 ? residualStep<1> : residualStep<2>,
                                     dim3((host.bodies*6890+127)/128),dim3(128),0u,cam);
    launch_graph::launchOrRecord(stream,record,actorStep,dim3(host.actors,B),dim3(32),0u,cam);
    if(host.fields)
        launch_graph::launchOrRecord(stream,record,fieldStep,dim3((3*host.knots*host.axes*host.fields+255)/256),dim3(256),0u);
    if(host.bodies)
        launch_graph::launchOrRecord(stream,record,bodyStep,dim3(host.bodies,B),dim3(32),0u,cam);
}

void driveShadeRender(int w, int h, const float* view, void* pixels, cudaStream_t stream) {
    finishImage<<<(w*h+255)/256,256,0,stream>>>(w,h,view,static_cast<__half*>(pixels));
    requireCuda(cudaGetLastError(),"InstantDrive render");
}

namespace {
// Subsample entire parent proposals before allocation. Avoid truncating
// a split in the middle of a family, or biasing a Morton-ordered region.
__global__ void thinParents(bool* split, bool* clone, unsigned n,
                            unsigned seed, unsigned threshold) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = i ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    if (x >= threshold) {
        split[i] = false;
        if (clone) clone[i] = false;
    }
}
}

void thinCandidates(bool* split, bool* clone, int n, int64_t room, int64_t demand,
                    int iteration, int attempt, cudaStream_t stream) {
    // Called on an uncommitted expansion only. Fall back to prune-only
    // after bounded retries if one parent is larger than the free space.
    const unsigned threshold = room <= 0 || attempt >= 4 ? 0u :
        static_cast<unsigned>(4294967295. * 0.93 * double(room) / double(demand));
    const unsigned seed = 0x9e3779b9u * unsigned(iteration) ^ (unsigned(attempt) * 0x85ebca6bu);
    thinParents<<<(n+255)/256,256,0,stream>>>(split,clone,unsigned(n),seed,threshold);
    requireCuda(cudaGetLastError(),"budgeted parent selection");
}
