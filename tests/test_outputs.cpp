// The output files of a short run: every file ELMM would write is there, with the layout
// ELMM's readers expect (legacy VTK, unformatted time series, text profiles).

#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/out_file.hpp"
#include "solver/simulation.hpp"
#include "test_util.hpp"

namespace elmm {
namespace fs = std::filesystem;

namespace {

struct VtkInfo {
  int dims[3] = {0, 0, 0};
  std::vector<std::string> arrays;  // names of the SCALARS and VECTORS blocks, in order
  bool complete = false;            // the blocks end exactly at the end of the file
};

// Walks a legacy-VTK file of ELMM's layout: 4 header lines, DIMENSIONS, three coordinate
// blocks, POINT_DATA, then SCALARS (with LOOKUP_TABLE) and VECTORS blocks of big-endian
// float32, each followed by a newline.
VtkInfo read_vtk(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::size_t pos = 0;
  const auto line = [&] {
    const std::size_t e = data.find('\n', pos);
    if (e == std::string::npos) throw std::runtime_error("truncated header in " + path.string());
    std::string s = data.substr(pos, e - pos);
    pos = e + 1;
    return s;
  };
  VtkInfo v;
  for (int i = 0; i < 4; ++i) line();
  std::istringstream(line().substr(10)) >> v.dims[0] >> v.dims[1] >> v.dims[2];
  for (const int dim : v.dims) {
    line();
    pos += 4 * std::size_t(dim) + 1;
  }
  const std::size_t n = std::size_t(v.dims[0]) * v.dims[1] * v.dims[2];
  line();  // POINT_DATA
  while (pos < data.size()) {
    std::istringstream h(line());
    std::string kind, name;
    h >> kind >> name;
    if (kind == "SCALARS") {
      line();  // LOOKUP_TABLE default
      pos += 4 * n + 1;
    } else if (kind == "VECTORS") {
      pos += 12 * n + 1;
    } else {
      return v;
    }
    v.arrays.push_back(name);
  }
  v.complete = pos == data.size();
  return v;
}

std::size_t count_lines(const fs::path& path) {
  std::ifstream in(path);
  std::size_t n = 0;
  for (std::string s; std::getline(in, s);) ++n;
  return n;
}

}  // namespace

TEST_CASE("a short cbl run writes complete output files", "[outputs]") {
  Config c = Config::load(std::string(ELMM_CASES_DIR) + "/cbl");
  c.timeavg1 = 0;  // average from the start (the example starts at 3000 s)
  RunOptions o;
  o.quiet = true;
  o.batch = 4;
  o.max_steps = 10;
  const fs::path dir = elmm::test::unique_temp_path("outputs");
  o.output_dir = dir.string();
  {
    Simulation sim(c, o);
    sim.initialize();
    sim.run();
    sim.finalize();
    REQUIRE(sim.state().step == 10);

    // time series: one sample per step and the initial one, in working precision
    const std::size_t samples = 11;
    CHECK(fs::file_size(dir / "times.unf") == samples * sizeof(real));
    for (const char* f : {"Retau.unf", "tflux.unf", "mflux.unf"})
      CHECK(fs::file_size(dir / f) == 2 * samples * sizeof(real));
    std::vector<real> times(samples);
    std::ifstream(dir / "times.unf", std::ios::binary)
        .read(reinterpret_cast<char*>(times.data()), std::streamsize(samples * sizeof(real)));
    CHECK(times.back() == real(sim.state().time));
  }
  const GridParams& p = HostGrid::make(c).p;

  // final fields and averages
  for (const char* f : {"out.vtk", "avg.vtk"}) {
    const VtkInfo v = read_vtk(dir / f);
    INFO(f);
    CHECK(v.complete);
    CHECK((v.dims[0] == p.nx && v.dims[1] == p.ny && v.dims[2] == p.nz));
    CHECK(std::ranges::find(v.arrays, "u") != v.arrays.end());
  }
  const int* comp_n[3] = {p.Un, p.Vn, p.Wn};
  const char* const staggered[2][3] = {{"U.vtk", "V.vtk", "W.vtk"}, {"Uavg.vtk", "Vavg.vtk", "Wavg.vtk"}};
  for (const auto& files : staggered)
    for (int a = 0; a < 3; ++a) {
      const VtkInfo v = read_vtk(dir / files[a]);
      INFO(files[a]);
      CHECK(v.complete);
      CHECK((v.dims[0] == comp_n[a][0] && v.dims[1] == comp_n[a][1] && v.dims[2] == comp_n[a][2]));
      CHECK(v.arrays.size() == 1);
    }

  // frames every 15 s: t = 0, 15, 30, 45 within the ten steps
  REQUIRE(c.frames.size() == 2);
  for (const auto& fr : c.frames) {
    for (int n = 0; n < 4; ++n) {
      const fs::path f = dir / ("frame-" + fr.label + "-" + std::to_string(n) + ".vtk");
      INFO(f.string());
      REQUIRE(fs::exists(f));
      const VtkInfo v = read_vtk(f);
      CHECK(v.complete);
      CHECK(v.dims[fr.direction - 1] == 1);
      CHECK(v.arrays == std::vector<std::string>{"p", "temperature", "moisture", "u"});
    }
    CHECK_FALSE(fs::exists(dir / ("frame-" + fr.label + "-4.vtk")));
    CHECK(count_lines(dir / ("frame-" + fr.label + "-times.txt")) == 4);
  }

  // vertical profiles: the instantaneous one at t = 0 and the running averages
  CHECK(count_lines(dir / "instant_profiles" / "profu-1.txt") == std::size_t(p.Un[2]));
  CHECK(count_lines(dir / "instant_profiles" / "proftemp-1.txt") == std::size_t(p.nz));
  CHECK(count_lines(dir / "instant_profiles" / "profother-1.txt") == std::size_t(p.nz) + 1);  // with a header
  CHECK(fs::exists(dir / "average_profiles-1" / "profuw.txt"));

  fs::remove_all(dir);
}

TEST_CASE("a second run into the same directory keeps none of the first run's samples", "[outputs]") {
  // all four combinations of store%tstar and store%mstar, with buoyancy, moisture and the wall model
  Config base = Config::load(std::string(ELMM_CASES_DIR) + "/cbl");
  base.nx = base.ny = 16;  // the files only depend on the number of steps
  base.nz = 16;
  REQUIRE((base.enable_moisture && base.wallmodeltype > 0));
  for (const int tstar : {0, 1}) {
    for (const int mstar : {0, 1}) {
      INFO("tstar " << tstar << ", mstar " << mstar);
      Config c = base;
      c.out.tstar = tstar;
      c.out.mstar = mstar;
      RunOptions o;
      o.quiet = true;
      o.max_steps = 1;
      const fs::path dir = elmm::test::unique_temp_path("series");
      o.output_dir = dir.string();
      for (int run = 0; run < 2; ++run) {
        Simulation sim(c, o);
        sim.initialize();
        sim.run();
        sim.finalize();
      }
      const std::size_t samples = 2;  // the initial one and one step
      CHECK(fs::file_size(dir / "times.unf") == samples * sizeof(real));
      CHECK(fs::exists(dir / "tflux.unf") == (tstar == 1));
      if (tstar) CHECK(fs::file_size(dir / "tflux.unf") == 2 * samples * sizeof(real));
      CHECK(fs::exists(dir / "mflux.unf") == (mstar == 1));
      if (mstar) CHECK(fs::file_size(dir / "mflux.unf") == 2 * samples * sizeof(real));
      fs::remove_all(dir);
    }
  }
}

TEST_CASE("a write that fails when the file is closed is reported", "[outputs]") {
  // /dev/full accepts the buffered writes and fails when they are flushed, on closing
  if (!fs::exists("/dev/full")) SKIP("no /dev/full");
  const auto write = [] {
    OutFile f("/dev/full", "w");
    f.write(std::string(100, 'x'));
  };
  CHECK_THROWS_AS(write(), std::runtime_error);
  // while an exception is already on its way, the failed close is not reported again
  const auto write_then_throw = [] {
    OutFile f("/dev/full", "w");
    f.write(std::string(100, 'x'));
    throw std::logic_error("first");
  };
  CHECK_THROWS_AS(write_then_throw(), std::logic_error);
}

}  // namespace elmm
