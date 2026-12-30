#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <c10/cuda/CUDAStream.h>
#include "drive.h"
void driveProbe(int,const float*,int,cudaStream_t);

namespace py = pybind11;
void bindDriveApi(py::module_& m) {
    m.def("probe_actors", [](int frame,const at::Tensor& xyz) {
        TORCH_CHECK(xyz.is_cuda() && xyz.is_contiguous() && xyz.scalar_type()==at::kFloat &&
                    xyz.dim()==2 && xyz.size(1)==3, "Invalid local positions");
        driveProbe(frame,xyz.data_ptr<float>(),int(xyz.size(0)),c10::cuda::getCurrentCUDAStream());
    });
    m.def("bind_actors", [](const std::vector<int>& i, const std::vector<float>& f, const std::vector<at::Tensor>& ts) {
        TORCH_CHECK(i.size()==16 && f.size()==11, "Invalid InstantDrive settings");
        Drive a{};
        int n=0;
        a.rigid=i[n++]; a.frames=i[n++]; a.skySize=i[n++]; a.capacity=i[n++];
        a.rayCount=i[n++]; a.steps=i[n++]; a.stride=i[n++]; a.maxPixels=i[n++];
        a.actors=i[n++]; a.cars=i[n++]; a.fields=i[n++]; a.bodies=i[n++];
        a.carPoints=i[n++]; a.chunks=i[n++]; a.knots=i[n++]; a.axes=i[n++];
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
        const int64_t t=a.frames, v=t*5, s=int64_t(a.skySize)*a.skySize*6, wh=a.maxPixels;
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
        TORCH_CHECK(n==int(ts.size()),"Unexpected tensors in drive binding");
        bindDrive(a);
    });
}
