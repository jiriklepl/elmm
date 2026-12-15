// The output files of a short run: every file ELMM would write is there, with the layout
// ELMM's readers expect (legacy VTK, unformatted time series, text profiles).

#include <algorithm>
#include <bit>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/out_file.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "physics/step_clock.hpp"
#include "solver/effective_config.hpp"
#include "solver/output_pipeline.hpp"
#include "solver/simulation.hpp"
#include "test_util.hpp"

namespace elmm {
namespace fs = std::filesystem;

namespace {

struct VtkInfo {
  int dims[3] = {0, 0, 0};
  std::vector<std::string> arrays;       // names of the SCALARS and VECTORS blocks, in order
  std::vector<std::vector<float>> data;  // their values (vectors: x, y, z of each point)
  bool complete = false;                 // the blocks end exactly at the end of the file
};

std::vector<float> big_endian_floats(const std::string& data, std::size_t pos, std::size_t n) {
  std::vector<float> v(n);
  for (std::size_t q = 0; q < n; ++q) {
    std::uint32_t bits = 0;
    for (std::size_t b = 0; b < 4; ++b) bits = (bits << 8) | std::uint8_t(data[pos + 4 * q + b]);
    v[q] = std::bit_cast<float>(bits);
  }
  return v;
}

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
      if (pos + 4 * n > data.size()) return v;
      v.data.push_back(big_endian_floats(data, pos, n));
      pos += 4 * n + 1;
    } else if (kind == "VECTORS") {
      if (pos + 12 * n > data.size()) return v;
      v.data.push_back(big_endian_floats(data, pos, 3 * n));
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

// The output pipeline on its own, without time steps: constant fields on a small cbl grid
// (temperature, moisture, the wall model), and the step state on the device.
class PipelineRig {
 public:
  PipelineRig(const EffectiveConfig& e, const RunOptions& o)
      : e_(e), gp_(e_.grid.p), pp_(e_.physics), n_(std::size_t(gp_.L.size)) {
    sf_.n = int(e_.scalar_kind.size());
    sf_.spec = e_.scalar_spec;
    pipeline_ = std::make_unique<OutputPipeline>(e_, o, gp_, pp_, sf_);
    for (auto* b : {&u_, &v_, &w_, &pr_, &nu_, &T_, &Q_}) b->allocate(n_);
    fill(u_, 1);
    fill(v_, 2);
    fill(w_, 3);
    fill(pr_, 5);
    fill(nu_, real(1e-5));
    fill(T_, 300);
    fill(Q_, real(0.01));
    const std::size_t nxy = std::size_t(gp_.nx) * std::size_t(gp_.ny);
    ustar_.allocate(6 * nxy);
    std::vector<real> ones(6 * nxy, real(1));
    ustar_.upload(ones.data(), ones.size());
    state_.allocate(1);
    host_.allocate(1);
  }
  // the outputs of the initial state, with steps of length dt
  void start(real dt) {
    StepState s{};
    s.time = e_.ts.start_time;
    s.end_time = e_.ts.end_time;
    s.dt = s.dt_max = s.dt_min = dt;
    s.CFL = e_.ts.CFL;
    s.max_steps = e_.ts.max_steps;
    s.active = 1;
    pipeline_->schedule(s);
    step_clock::start(s, 1);
    pipeline_->start(s);
    state_.upload(&s, 1);
    pipeline_->enqueue_end_of_step(solution(), true, state_.get(), stream_.get());
  }
  void step() { pipeline_->enqueue_end_of_step(solution(), false, state_.get(), stream_.get()); }
  void drain() { pipeline_->drain(state_.get(), host_.get(), false, stream_.get()); }
  void finish() { pipeline_->finish(solution(), host_[0]); }

 private:
  void fill(DeviceBuffer<real>& b, real x) const {
    const std::vector<real> h(n_, x);
    b.upload(h.data(), n_);
  }
  [[nodiscard]] StepSolution solution() const {
    StepSolution s{.u = CVel(u_.get(), v_.get(), w_.get()), .pr = pr_.get(), .nu = nu_.get(), .scalars = sf_};
    s.scalars.in = {T_.get(), Q_.get()};
    s.wm = WallModel{.ustar = ustar_.get(), .nxy = gp_.nx * gp_.ny};
    return s;
  }
  const EffectiveConfig& e_;
  GridParams gp_;
  PhysicsParams pp_;
  std::size_t n_;
  ScalarFields sf_;
  Stream stream_;
  DeviceBuffer<real> u_, v_, w_, pr_, nu_, T_, Q_, ustar_;
  DeviceBuffer<StepState> state_;
  PinnedBuffer<StepState> host_;
  std::unique_ptr<OutputPipeline> pipeline_;
};

// cbl on 8^3 cells without profiles, with one frame domain of three frames over [0, 1]
Config small_cbl() {
  Config c = Config::load(std::string(ELMM_CASES_DIR) + "/cbl");
  c.nx = c.ny = c.nz = 8;
  c.profiles.enabled = false;
  c.frames.resize(1);
  c.frames[0].start = 0;
  c.frames[0].end = 1;
  c.frames[0].nframes = 3;
  c.frames[0].direction = 3;
  c.frames[0].position = c.z0 + c.lz / 2;
  return c;
}

}  // namespace

TEST_CASE("the output pipeline writes every frame plane where the writer reads it", "[outputs]") {
  RunOptions o;
  o.batch = 1;
  const fs::path dir = elmm::test::unique_temp_path("frame_planes");
  o.output_dir = dir.string();
  const Config c = small_cbl();
  REQUIRE((c.enable_buoyancy && c.enable_moisture));
  const EffectiveConfig e = EffectiveConfig::derive(c, o);
  {
    PipelineRig rig(e, o);
    rig.start(real(0.5));
    rig.drain();
    rig.finish();
  }
  const fs::path f = dir / ("frame-" + c.frames[0].label + "-0.vtk");
  REQUIRE(fs::exists(f));
  const VtkInfo v = read_vtk(f);
  REQUIRE(v.complete);
  REQUIRE(v.arrays == std::vector<std::string>{"p", "temperature", "moisture", "u"});
  const auto all = [](const std::vector<float>& x, float a) {
    return std::ranges::all_of(x, [&](float y) { return y == a; });
  };
  CHECK(all(v.data[0], 0));  // pressure relative to the mean over the top layer
  CHECK(all(v.data[1], 300));
  CHECK(all(v.data[2], float(real(0.01))));
  for (std::size_t q = 0; q < v.data[3].size(); ++q) CHECK(v.data[3][q] == float(1 + q % 3));
  fs::remove_all(dir);
}

TEST_CASE("an overflowing frame ring is reported when it is drained", "[outputs]") {
  RunOptions o;
  o.batch = 1;
  o.write_outputs = false;
  EffectiveConfig e = EffectiveConfig::derive(small_cbl(), o);
  for (const int capacity : {1, 2}) {
    INFO("capacity " << capacity);
    e.frame_capacity[0] = capacity;
    PipelineRig rig(e, o);
    rig.start(real(0.5));  // frame 0 at t = 0
    rig.step();            // frame 1 at t = 0.5
    if (capacity == 1) CHECK_THROWS_AS(rig.drain(), std::logic_error);
    else CHECK_NOTHROW(rig.drain());
  }
}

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
  const Config base = small_cbl();
  REQUIRE((base.enable_moisture && base.wallmodeltype > 0));
  for (const int tstar : {0, 1}) {
    for (const int mstar : {0, 1}) {
      INFO("tstar " << tstar << ", mstar " << mstar);
      Config c = base;
      c.out.tstar = tstar;
      c.out.mstar = mstar;
      RunOptions o;
      const fs::path dir = elmm::test::unique_temp_path("series");
      o.output_dir = dir.string();
      const EffectiveConfig e = EffectiveConfig::derive(c, o);
      for (int run = 0; run < 2; ++run) {
        PipelineRig rig(e, o);
        rig.start(real(0.5));
        rig.drain();
        rig.finish();
      }
      const std::size_t samples = 1;  // the initial one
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
