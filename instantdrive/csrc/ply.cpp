// Expand InstantDrive's block-floating color and structure-of-arrays into
// binary 3DGS PLY rows. The standalone CPU editor keeps its NumPy path.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace py = pybind11;

namespace {
using Floats = py::array_t<float, py::array::c_style>;
using Codes = py::array_t<int8_t, py::array::c_style>;
using Index = py::ssize_t;
constexpr Index kBlock = 32, kTerms = 15, kCodeStride = 47, kRow = 62;
constexpr Index kExponent = kBlock * kTerms * 3;

Floats expandRows(Floats xyz, Floats dc, Floats opacity, Floats scale, Floats rotation,
                  Codes sh, Index start, Index end) {
    const Index n = xyz.ndim() == 2 ? xyz.shape(0) : -1;
    const auto shape = [n](const Floats& a, Index width) {
        return a.ndim() == 2 && a.shape(0) == n && a.shape(1) == width;
    };
    if (start < 0 || end < start || end > n || !shape(xyz, 3) || !shape(dc, 3) ||
        !shape(opacity, 1) || !shape(scale, 3) || !shape(rotation, 4) ||
        sh.ndim() != 2 || sh.shape(1) != kCodeStride ||
        sh.shape(0) % kBlock != 0 || sh.shape(0) < n)
        throw py::value_error("Invalid 3DGS vertex range, component width or packed color length");
    Floats result({end-start, kRow});
    auto* dst = result.mutable_data();
    const auto* p = xyz.data();
    const auto* c = dc.data();
    const auto* a = opacity.data();
    const auto* s = scale.data();
    const auto* q = rotation.data();
    const auto* codes = sh.data();
    {
        py::gil_scoped_release release;
        // Honor unaligned object and chunk boundaries. All 32 codes of a
        // coefficient/channel share an exponent. The fourth byte is padding.
        for (Index g = start/kBlock; start < end && g*kBlock < end; ++g) {
            const auto* base = codes + g*kBlock*kCodeStride;
            const Index lo = std::max(start, g*kBlock);
            const Index hi = std::min(end, (g+1)*kBlock);
            auto* row = dst + kRow*(lo-start);
            for (Index i = lo; i < hi; ++i, row+=kRow) {
                std::memcpy(row,p+3*i,3*sizeof(float));
                row[3] = row[4] = row[5] = 0.f;
                std::memcpy(row+6,c+3*i,3*sizeof(float));
                row[54] = a[i];
                std::memcpy(row+55,s+3*i,3*sizeof(float));
                std::memcpy(row+58,q+4*i,4*sizeof(float));
            }
            for (Index j = 0; j < kTerms; ++j) {
                const auto* term = base + j*kBlock*3;
                const auto* e = base + kExponent + 4*j;
                const float r = std::ldexp(1.f,int(e[0]));
                const float gscale = std::ldexp(1.f,int(e[1]));
                const float b = std::ldexp(1.f,int(e[2]));
                auto* out = dst + kRow*(lo-start) + 9+j;
                for (Index i = lo; i < hi; ++i) {
                    auto* v = out + kRow*(i-lo);
                    const Index lane = i % kBlock;
                    v[0] = r * float(term[2*lane]);
                    v[kTerms] = gscale * float(term[2*lane+1]);
                    v[2*kTerms] = b * float(term[2*kBlock+lane]);
                }
            }
        }
    }
    return result;
}
} // namespace

void bindPly(py::module_& m) {
    m.def("expand_ply", &expandRows,
          py::arg("xyz").noconvert(), py::arg("dc").noconvert(),
          py::arg("opacity").noconvert(), py::arg("scale").noconvert(),
          py::arg("rotation").noconvert(), py::arg("sh").noconvert(),
          py::arg("start"), py::arg("end"));
}
