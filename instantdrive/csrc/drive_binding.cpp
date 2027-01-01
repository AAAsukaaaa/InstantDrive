#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <c10/cuda/CUDAStream.h>
#include "drive.h"
#include <cmath>
#include <limits>
void driveProbe(int,const float*,int,cudaStream_t);

namespace py = pybind11;
void bindDriveApi(py::module_& m) {
    m.def("probe_actors", [](int frame,const at::Tensor& xyz) {
        TORCH_CHECK(xyz.is_cuda() && xyz.is_contiguous() && xyz.scalar_type()==at::kFloat &&
                    xyz.dim()==2 && xyz.size(1)==3, "Invalid local positions");
        driveProbe(frame,xyz.data_ptr<float>(),int(xyz.size(0)),c10::cuda::getCurrentCUDAStream());
    });
    m.def("bind_actors", [](const std::vector<int>& i, const std::vector<float>& f, const std::vector<at::Tensor>& ts) {
        TORCH_CHECK((i.size()==16 || i.size()==22 || i.size()==23 || i.size()==24 || i.size()==25 || i.size()==26) && (f.size()==11 || f.size()==17 || f.size()==19 || f.size()==20), "Invalid InstantDrive settings");
        Drive a{};
        // Slot 16 is the legacy log cap, with zero meaning disabled. An
        // optional explicit override in metres also supports 1 m and above.
        const float profileLogMax = f.size()>=17 ? f[16] : 0.f;
        TORCH_CHECK(profileLogMax<=0 && profileLogMax>=-8.f, "Invalid covariance schedule");
        a.actorLogMax = profileLogMax < 0.f ? profileLogMax : std::numeric_limits<float>::infinity();
        if (f.size()==20) {
            TORCH_CHECK(f[19]>=.001f && f[19]<=1000.f, "Invalid actor scale limit in metres");
            a.actorLogMax = std::log(f[19]);
        }
        a.separateUntil = i.size()>=22 ? i[20] : 0;
        a.mixEvery = i.size()>=22 ? i[21] : 0;
        TORCH_CHECK(a.separateUntil>=0 && a.mixEvery>=0, "Invalid foreground schedule");
        a.actorPeriod = i.size()>=22 ? i[19] : 1;
        TORCH_CHECK(a.actorPeriod>=1 && a.actorPeriod<=15,"Invalid actor SH cycle");
        a.tintKnots = i.size()>=22 ? i[18] : 0;
        a.tintLR = f.size()>=17 ? f[15] : 0.f;
        TORCH_CHECK((!a.tintKnots || (a.tintKnots>=2 && a.tintKnots<=128)) &&
                    a.tintLR>=0.f && a.tintLR<=.1f, "Invalid actor appearance spline");
        a.shPeriod = i.size()>=22 ? i[16] : 1;
        a.shCycleStart = i.size()>=22 ? i[17] : 0;
        a.shGain = f.size()>=17 ? f[11] : 1.f;
        a.filterVariance = f.size()>=17 ? f[12] : .3f;
        a.transmittanceStop = f.size()>=17 ? f[13] : 1.f/8192;
        a.supportWeight = f.size()>=17 ? f[14] : 1.f;
        TORCH_CHECK(a.filterVariance>=.02f && a.filterVariance<=2.f && a.transmittanceStop>0.f &&
                    a.transmittanceStop<=.02f && a.supportWeight>=0.f &&
                    a.supportWeight<=32.f,"Invalid drive raster settings");
        TORCH_CHECK(a.shPeriod>0 && a.shPeriod<=15 && a.shCycleStart>=0 && a.shGain>0.f && a.shGain<=8.f,
                    "Invalid appearance optimizer schedule");
        int n=0;
        a.rigid=i[n++]; a.frames=i[n++]; a.skySize=i[n++]; a.capacity=i[n++];
        a.rayCount=i[n++]; a.steps=i[n++]; a.stride=i[n++]; a.maxPixels=i[n++];
        a.actors=i[n++]; a.cars=i[n++]; a.fields=i[n++]; a.bodies=i[n++];
        a.carPoints=i[n++]; a.chunks=i[n++]; a.knots=i[n++]; a.axes=i[n++];
        // Keep the existing optimizer slots. Older callers describe five cameras.
        a.cameras=i.size()>=24 ? i[23] : 5;
        a.residualKnots=i.size()>=25 ? i[24] : 0;
        TORCH_CHECK(!a.residualKnots || (a.bodies>0 && a.residualKnots>=2 &&
                    a.residualKnots<=128 && a.residualKnots<=a.frames &&
                    int64_t(a.bodies)*6890*a.residualKnots<=INT32_MAX),
                    "Invalid SMPL residual dimensions");
        TORCH_CHECK(a.cameras==5 || a.cameras==6, "Expected five or six cameras");
        a.cameraReciprocal=static_cast<unsigned>(((1ull<<34)+a.cameras-1)/a.cameras);
        TORCH_CHECK(a.actors>0 && a.actors==a.cars+a.fields+a.bodies && a.cars>=0 && a.bodies>=0 &&
          a.fields>=0 && a.carPoints>=0 && a.carPoints<=a.rigid-a.bodies*6890 &&
          a.chunks>0 && a.knots>1 && a.knots<=256 && (a.axes==1 || a.axes==3),"Invalid actor dimensions");
        TORCH_CHECK(a.frames>0 && a.skySize>0 && a.steps>=0 && a.rayCount>0 && a.stride>0
            && a.maxPixels>0 && a.rigid>=0 && a.capacity>a.rigid, "Bad scene dimensions");
        n=0;
        a.depthWeight=f[n++]; a.maskWeight=f[n++]; a.skyLR=f[n++]; a.affineLR=f[n++];
        a.cameraLR=f[n++]; a.objectLR=f[n++]; a.dynamic=f[n++]; a.matteWeight=f[n++];
        a.fieldLR=f[n++]; a.jointLR=f[n++]; a.humanWeight=f[n++];
        const int64_t aN=a.actors, h=a.bodies;
        const int64_t t=a.frames, v=t*a.cameras, s=int64_t(a.skySize)*a.skySize*6, wh=a.maxPixels;
        n=0;
        int device=-1;
        auto take=[&](int64_t count, at::ScalarType type=at::kFloat) {
            TORCH_CHECK(n<int(ts.size()), "Missing drive tensor ",n);
            const auto& x=ts[n++];
            TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==type && x.numel()>=count,
                        "Invalid drive tensor ", n-1, " size ", x.sizes(), " expected ", count);
            if (device==-1) device=x.get_device();
            TORCH_CHECK(x.get_device()==device, "All tensors must use the same device");
            return x.data_ptr();
        };
        a.view=(float*)take(v*16); a.center=(float*)take(v*3); a.reference=(float*)take(v*16);
        a.refObject=(float*)take(t*aN*16); a.object=(float*)take(t*aN*16); a.objectView=(float*)take(v*aN*16);
        a.settings=(float*)take(v*8); a.variables=(float*)take(v*24); a.moment=(float*)take(v*24);
        a.variance=(float*)take(v*24); a.gradient=(float*)take(v*24*kDriveShards);
        a.sky=(float4*)take(s*4); a.skyMoment=(float4*)take(s*4); a.skyVariance=(float4*)take(s*4);
        a.skyGrad=(float4*)take(s*4); a.queue=(int*)take(s,at::kInt);
        a.counter=(int*)take(8+v,at::kInt);
        // Each block of 64 pixels has a uniform label or an offset into the packed payload.
        TORCH_CHECK(!a.steps || (a.stride>=v && wh<=INT32_MAX-63 && wh*v<INT32_MAX),
                    "Bad packed target dimensions");
        a.bits=(unsigned char*)take(a.steps ? v*((wh+63)/64)*4 : 0,at::kByte);
        TORCH_CHECK(ts[n-1].numel()<=INT32_MAX && (reinterpret_cast<uintptr_t>(a.bits)&3)==0,
                    "Bad label buffer alignment or size");
        a.maskBytes=int(ts[n-1].numel());
        a.rays=(int2*)take(a.steps ? 2LL*a.stride : 2*v,at::kInt);
        a.depth=(float*)take(a.capacity); a.depthGrad=(float*)take(a.capacity);
        a.raw=(unsigned*)take(wh*3,at::kInt); a.bgDot=(unsigned*)take(wh,at::kInt);
        a.diag=(float*)take(16,at::kFloat);
        a.owner=(int*)take(a.rigid,at::kInt);
        a.ranges=(int4*)take(4*a.chunks,at::kInt);
        a.invHeight=(float*)take(aN); a.actorState=(float*)take(t*aN*32);
        a.field=(float*)take(int64_t(a.fields)*a.axes*a.knots*3*16);
        a.live=(float4*)take(8*a.rigid);
        a.itemGrad=(float3*)take(12*a.rigid);
        a.joints=(int4*)take(h*6890*4,at::kInt);
        a.bindings=(float4*)take(h*6890*4*4);
        a.bones=(float*)take(t*h*24*12);
        a.jointState=(float*)take(t*h*24*32);
        a.tree=(int2*)take(24*2,at::kInt);
        a.sideCoords=(float2*)take(4LL*(a.rigid-6890*h-a.carPoints));
        if(a.tintKnots) {
            const int64_t count=int64_t(a.tintKnots)*a.rigid;
            TORCH_CHECK(count<=INT32_MAX,"Too many temporal colors");
            a.tintCount=int(count);
            if(a.steps) {
                a.tintLayout=(const int4*)take(4LL*a.actors,at::kInt);
                TORCH_CHECK(n<int(ts.size()) && ts[n].numel()>0 && ts[n].numel()<=4*count
                            && ts[n].numel()%4==0, "Invalid packed temporal color storage");
                a.tintCount=int(ts[n].numel()/4);
            }
            a.tint=(float4*)take(4LL*a.tintCount);
            if(a.steps) {
                a.tintMean=static_cast<uint2*>(take(2LL*a.tintCount,at::kInt));
                a.tintVariance=static_cast<uint2*>(take(2LL*a.tintCount,at::kInt));
            }
        }
        a.fitBox=f.size()>=19 ? f[17] : 1.f;
        const float ratio=f.size()>=19 ? f[18] : 0.f;
        TORCH_CHECK(a.fitBox>=.25f && a.fitBox<=1.f && ratio>=0.f && ratio<=.95f,
                    "Invalid training footprint");
        a.boxUntil=int(a.steps*ratio);
        a.groupMode = i.size()>=23 ? i[22] : 0;
        TORCH_CHECK(a.groupMode>=0 && a.groupMode<=2,"Invalid static bounds mode");
        if(a.groupMode) {
            TORCH_CHECK(a.steps>0,"Bounds only for training");
            a.groups=static_cast<float4*>(take(((int64_t(a.capacity)+31)/32)*8));
        }
        if(a.residualKnots) {
            const int64_t slots=4LL*a.residualKnots*h*6890;
            a.residual=static_cast<float4*>(take(slots));
            if(a.steps) {
                a.residualMean=static_cast<float4*>(take(slots));
                a.residualVariance=static_cast<float4*>(take(slots));
            }
        }
        if(i.size()==26) {
            TORCH_CHECK((i[25]==1 || i[25]==2) && a.steps>0 && a.residualKnots>=2, "Invalid adaptive training mode");
            a.residualPlan=static_cast<const float4*>(take(8*h));
            if(i[25]==2) a.jointGain=static_cast<const float*>(take(6890LL*a.residualKnots*h));
        }
        TORCH_CHECK(n==int(ts.size()),"Unexpected tensors in drive binding");
        bindDrive(a);
    });
}
