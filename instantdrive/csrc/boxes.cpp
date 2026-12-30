// Assign projected LiDAR samples to a single oriented track box before sampling.
// Transform [column-vector rotation | translation], row-major. Prefer the most
// central return in overlaps. Boxes include all active objects, even occluded ones.
#include <cmath>
#include <cstdint>
static void classify(int m,const float* xyz,int n,const float* bounds,
                         int32_t* owner,float* local) {
    for(int i=0;i<m;++i){
        const float x=xyz[3*i],y=xyz[3*i+1],z=xyz[3*i+2];
        int id=-1;
        float best=4;
        for(int j=0;j<n;++j) {
            const float* p=bounds+18*j;
            float dx=x-p[3],dy=y-p[7];
            if(std::abs(dx)>p[12]||std::abs(dy)>p[13]) continue;
            float dz=z-p[11];
            if(std::abs(dz)>p[14]) continue;
            float u=dx*p[0]+dy*p[4]+dz*p[8],v=dx*p[1]+dy*p[5]+dz*p[9],w=dx*p[2]+dy*p[6]+dz*p[10];
            float a=u*p[15],b=v*p[16],c=w*p[17];
            if(std::abs(a)>=1 || std::abs(b)>=1 || std::abs(c)>=1) continue;
            float score=a*a+b*b+c*c;
            if(score<best){
                id=j; best=score;
                local[3*i]=u; local[3*i+1]=v; local[3*i+2]=w;
            }
        }
        owner[i]=id;
    }
}

#include <pybind11/numpy.h>
namespace py = pybind11;
void bindBoxes(py::module_& m) {
    using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
    m.def("assign_boxes", [](Array xyz, Array bounds) {
        if (xyz.ndim()!=2 || xyz.shape(1)!=3 || bounds.ndim()!=2 || bounds.shape(1)!=18)
            throw py::value_error("Expected [N,3] points and [M,18] oriented boxes");
        py::array_t<int32_t> owner(xyz.shape(0));
        py::array_t<float> local({xyz.shape(0), py::ssize_t(3)});
        {
            py::gil_scoped_release release;
            classify(int(xyz.shape(0)),xyz.data(),int(bounds.shape(0)),bounds.data(),
                     owner.mutable_data(),local.mutable_data());
        }
        return py::make_tuple(owner, local);
    });
}
