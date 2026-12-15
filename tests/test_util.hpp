#pragma once

// Helpers shared by the test files.

#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <unistd.h>

namespace elmm::test {

// A path in the temporary directory that no other test process uses: ctest runs every
// test case in its own process, possibly in parallel (ctest -j).
inline std::filesystem::path unique_temp_path(const std::string& name) {
  static const std::string tag = std::to_string(::getpid()) + "_" + std::to_string(std::random_device{}());
  return std::filesystem::temp_directory_path() / ("elmm_test_" + tag + "_" + name);
}

// A fresh directory under unique_temp_path(name), removed when the guard goes out of scope
// (also when a REQUIRE ends the test early).
class TempDir {
 public:
  explicit TempDir(const std::string& name) : path_(unique_temp_path(name)) { std::filesystem::remove_all(path_); }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&&) = delete;
  TempDir& operator=(TempDir&&) = delete;
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// Obstacles from OFF files need CGAL; without it (ELMM_WITH_CGAL=OFF) such tests are skipped:
//   if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
#ifdef ELMM_WITH_CGAL
inline constexpr bool kWithCgal = true;
#else
inline constexpr bool kWithCgal = false;
#endif
inline constexpr const char* kNoCgal = "elmm-gpu was built without CGAL (ELMM_WITH_CGAL=OFF)";

}  // namespace elmm::test
