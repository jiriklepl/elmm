#include "io/vtk.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace elmm {

// The files are big-endian like ELMM's; the byte swap below assumes a little-endian host.
static_assert(std::endian::native == std::endian::little, "VtkFile: only little-endian hosts are supported");

namespace {
std::string fmt_int12(long v) {  // gfortran list-directed default integer: 12 characters
  char b[32];
  std::snprintf(b, sizeof b, "%12ld", v);
  return b;
}
std::string fmt_i5(long v) {
  char b[32];
  std::snprintf(b, sizeof b, "%5ld", v);
  return b;
}
}  // namespace

VtkFile::VtkFile(const std::string& path, const std::vector<float>& x, const std::vector<float>& y,
                 const std::vector<float>& z)
    : f_(path, "wb") {
  f_.write(std::string("# vtk DataFile Version 2.0\nCLMM output file\nBINARY\nDATASET RECTILINEAR_GRID\n"));
  line70("DIMENSIONS " + fmt_int12(long(x.size())) + fmt_int12(long(y.size())) + fmt_int12(long(z.size())));
  const char* names[3] = {"X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"};
  const std::vector<float>* c[3] = {&x, &y, &z};
  for (int a = 0; a < 3; ++a) {
    line70(std::string(names[a]) + " " + fmt_i5(long(c[a]->size())) + "  float");
    floats_be(c[a]->data(), c[a]->size());
    f_.write("\n", 1);
  }
  line70("POINT_DATA " + fmt_int12(long(x.size() * y.size() * z.size())));
}

void VtkFile::line70(std::string s) {
  s.resize(70, ' ');
  s += '\n';
  f_.write(s);
}

// In chunks, so that a large field needs no second full-size buffer.
void VtkFile::floats_be(const float* p, std::size_t n) {
  constexpr std::size_t kChunk = std::size_t(1) << 16;
  buf_.resize(4 * std::min(n, kChunk));
  for (std::size_t b = 0; b < n; b += kChunk) {
    const std::size_t m = std::min(kChunk, n - b);
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint32_t u = __builtin_bswap32(std::bit_cast<std::uint32_t>(p[b + i]));
      std::memcpy(&buf_[4 * i], &u, 4);
    }
    f_.write(buf_.data(), 4 * m);
  }
}

void VtkFile::scalars(const std::string& name, const float* data, std::size_t n) {
  f_.write("SCALARS " + name + " float\nLOOKUP_TABLE default\n");
  floats_be(data, n);
  f_.write("\n", 1);
}

void VtkFile::vectors(const std::string& name, const float* xyz, std::size_t n_points) {
  f_.write("VECTORS " + name + " float\n");
  floats_be(xyz, 3 * n_points);
  f_.write("\n", 1);
}

}  // namespace elmm
