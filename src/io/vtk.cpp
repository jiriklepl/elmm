#include "io/vtk.hpp"

#include <cstring>
#include <stdexcept>

namespace elmm {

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
                 const std::vector<float>& z) {
  f_ = std::fopen(path.c_str(), "wb");
  if (!f_) throw std::runtime_error("cannot open " + path + " for writing");
  const char* h = "# vtk DataFile Version 2.0\nCLMM output file\nBINARY\nDATASET RECTILINEAR_GRID\n";
  raw(h, std::strlen(h));
  line70("DIMENSIONS " + fmt_int12(long(x.size())) + fmt_int12(long(y.size())) + fmt_int12(long(z.size())));
  const char* names[3] = {"X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"};
  const std::vector<float>* c[3] = {&x, &y, &z};
  for (int a = 0; a < 3; ++a) {
    line70(std::string(names[a]) + " " + fmt_i5(long(c[a]->size())) + "  float");
    floats_be(c[a]->data(), c[a]->size());
    raw("\n", 1);
  }
  line70("POINT_DATA " + fmt_int12(long(x.size() * y.size() * z.size())));
}

VtkFile::~VtkFile() {
  if (f_) std::fclose(f_);
}

void VtkFile::raw(const void* p, std::size_t n) {
  if (std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("VTK write failed");
}

void VtkFile::line70(std::string s) {
  s.resize(70, ' ');
  s += '\n';
  raw(s.data(), s.size());
}

void VtkFile::floats_be(const float* p, std::size_t n) {
  buf_.resize(n * 4);
  for (std::size_t i = 0; i < n; ++i) {
    unsigned char b[4];
    std::memcpy(b, &p[i], 4);
    buf_[4 * i + 0] = b[3];
    buf_[4 * i + 1] = b[2];
    buf_[4 * i + 2] = b[1];
    buf_[4 * i + 3] = b[0];
  }
  raw(buf_.data(), buf_.size());
}

void VtkFile::scalars(const std::string& name, const float* data, std::size_t n) {
  const std::string h = "SCALARS " + name + " float\nLOOKUP_TABLE default\n";
  raw(h.data(), h.size());
  floats_be(data, n);
  raw("\n", 1);
}

void VtkFile::vectors(const std::string& name, const float* xyz, std::size_t n_points) {
  const std::string h = "VECTORS " + name + " float\n";
  raw(h.data(), h.size());
  floats_be(xyz, 3 * n_points);
  raw("\n", 1);
}

void append_floats(const std::string& path, const std::vector<float>& v) {
  std::FILE* f = std::fopen(path.c_str(), "ab");
  if (!f) throw std::runtime_error("cannot open " + path);
  if (!v.empty()) std::fwrite(v.data(), sizeof(float), v.size(), f);
  std::fclose(f);
}

}  // namespace elmm
