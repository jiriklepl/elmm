#pragma once

// Legacy-VTK writer producing byte-identical layouts to ELMM's output files:
// RECTILINEAR_GRID, BINARY, big-endian float32, fixed 70-character header lines
// formatted like gfortran's list-directed output.

#include <cstdio>
#include <string>
#include <vector>

namespace elmm {

class VtkFile {
 public:
  VtkFile(const std::string& path, const std::vector<float>& x, const std::vector<float>& y,
          const std::vector<float>& z);
  ~VtkFile();
  VtkFile(const VtkFile&) = delete;
  VtkFile& operator=(const VtkFile&) = delete;

  void scalars(const std::string& name, const float* data, std::size_t n);
  void vectors(const std::string& name, const float* xyz_interleaved, std::size_t n_points);

 private:
  void raw(const void* p, std::size_t n);
  void line70(std::string s);
  void floats_be(const float* p, std::size_t n);
  std::FILE* f_ = nullptr;
  std::vector<unsigned char> buf_;
};

// Time series files (native-endian float32 stream, as written by ELMM).
void append_floats(const std::string& path, const std::vector<float>& v);

}  // namespace elmm
