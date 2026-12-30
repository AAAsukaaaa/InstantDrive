// Assign projected LiDAR samples to a single oriented track box before sampling.
// Transform [column-vector rotation | translation], row-major. Prefer the most
// central return in overlaps. Boxes include all active objects, even occluded ones.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <algorithm>
#include <limits>
#include <vector>

namespace {
struct ImageHit {
    int point;
    int pixel;
    float depth;
};

// Keep the original NumPy calibration product for bitwise-stable pixels.
// Resolve the depth buffer, then colour only the front layer. One scratch
// list per worker avoids full-scene depth images and repeated index arrays.
void projectCloud(const float* uvz, int count,
                  int width, int height, const uint8_t* image, const uint8_t* labels,
                  uint8_t* rgb, bool* visible, uint8_t* bits, float* nearest) {
    std::fill_n(nearest, width * height, 0.f);
    std::vector<ImageHit> hits;
    hits.reserve(count / 2);
    for (int i = 0; i < count; ++i) {
        const float u=uvz[3*i], v=uvz[3*i+1], d=uvz[3*i+2];
        if (!(d>.2f && u>=0 && u<width*d && v>=0 && v<height*d)) continue;
        const int pixel = std::min(int(v/d),height-1) * width + std::min(int(u/d),width-1);
        if (nearest[pixel] == 0.f || d < nearest[pixel]) nearest[pixel] = d;
        hits.push_back({i, pixel, d});
    }
    for (const auto& hit : hits) {
        const int point = hit.point, pixel = hit.pixel;
        if (hit.depth >= nearest[pixel] + .15f) continue;
        visible[point] = true;
        std::copy_n(image + 3*pixel, 3, rgb + 3*point);
        bits[point] |= labels[pixel];
    }
}
} // namespace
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
    using Bytes = py::array_t<uint8_t, py::array::c_style>;
    using Mask = py::array_t<bool, py::array::c_style>;
    // One code for a homogeneous run of 64 labels, 32 extra bytes for a mixed block.
    // Byte offsets are absolute and aligned with each view's own raster, so side
    // cameras do not need pixel padding to the height of the front cameras.
    m.def("pack_masks", [](py::list images, int max_pixels) {
        if (images.size() != 5 || max_pixels < 1 || max_pixels > INT32_MAX-63)
            throw py::value_error("Expected five camera arrays and a positive pixel capacity");
        std::vector<Bytes> stacks;
        for (auto item : images) {
            auto arr = py::cast<Bytes>(item);
            if (arr.ndim()!=3 || arr.shape(0)<1 || arr.shape(1)<1 || arr.shape(2)<1 ||
                arr.shape(1)*arr.shape(2)>max_pixels ||
                (!stacks.empty() && arr.shape(0)!=stacks[0].shape(0)))
                throw py::value_error("Invalid [frames,height,width] label stack");
            stacks.push_back(arr);
        }
        if (stacks[0].shape(0)>INT32_MAX/5)
            throw py::value_error("Too many camera frames");
        const int frames = int(stacks[0].shape(0));
        const int blocks = (max_pixels + 63) / 64;
        const int64_t entries = int64_t(blocks) * 5 * frames;
        if (entries > INT32_MAX / 36)
            throw py::value_error("Label table exceeds device indexing range");
        std::vector<int32_t> index(entries,-8);
        std::vector<uint8_t> mixed;
        const int base = int(entries)*4;
        {
            py::gil_scoped_release release;
            for (int j=0; j<5; ++j) {
                const auto& arr = stacks[j];
                const int pixels = int(arr.shape(1)*arr.shape(2));
                for (int t=0; t<frames; ++t) {
                    const auto* src=arr.data()+int64_t(t)*pixels;
                    auto* row=index.data()+(t*5+j)*blocks;
                    for (int start=0; start<pixels; start+=64) {
                        const int n=std::min(64,pixels-start);
                        const auto* x=src+start;
                        if (std::memcmp(x,x+1,n-1)==0) {
                            if (x[0]>7) throw std::invalid_argument("Unexpected mask flags");
                            row[start/64]=int(x[0])-8;
                            continue;
                        }
                        row[start/64]=base+int(mixed.size());
                        const size_t off=mixed.size();
                        mixed.resize(off+32);
                        for (int k=0;k<n;k+=2) {
                            const uint8_t a=x[k], b=k+1<n ? x[k+1] : 0;
                            if ((a|b)>7) throw std::invalid_argument("Unexpected mask flags");
                            mixed[off+k/2]=a | (b<<4);
                        }
                    }
                }
            }
        }
        py::array_t<uint8_t> result(base+mixed.size());
        std::memcpy(result.mutable_data(),index.data(),base);
        if (!mixed.empty()) std::memcpy(result.mutable_data()+base,mixed.data(),mixed.size());
        return result;
    });
    m.def("project_cloud", [](Array uvz, Bytes image, Bytes labels,
                              Bytes rgb, Mask visible, Bytes bits) {
        if (uvz.ndim()!=2) throw py::value_error("Expected [N,3] UVZ points");
        const auto n = uvz.shape(0);
        if (uvz.shape(1)!=3 ||
            image.ndim()!=3 || image.shape(2)!=3 || labels.ndim()!=2 ||
            labels.shape(0)!=image.shape(0) || labels.shape(1)!=image.shape(1) ||
            rgb.ndim()!=2 || rgb.shape(0)!=n || rgb.shape(1)!=3 || visible.size()!=n || bits.size()!=n ||
            image.size() > std::numeric_limits<int>::max() || uvz.size() > std::numeric_limits<int>::max() ||
            labels.size()==0)
            throw py::value_error("Bad UVZ points, image, or output dimensions");
        py::array_t<float> depth({labels.shape(0), labels.shape(1)});
        auto* colors = rgb.mutable_data();
        auto* seen = visible.mutable_data();
        auto* masks = bits.mutable_data();
        auto* nearest = depth.mutable_data();
        {
            py::gil_scoped_release release;
            projectCloud(uvz.data(), int(n),
                         int(labels.shape(1)), int(labels.shape(0)), image.data(), labels.data(),
                         colors, seen, masks, nearest);
        }
        return depth;
    }, py::arg("uvz"), py::arg("image").noconvert(),
       py::arg("labels").noconvert(), py::arg("rgb").noconvert(), py::arg("visible").noconvert(),
       py::arg("bits").noconvert());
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
