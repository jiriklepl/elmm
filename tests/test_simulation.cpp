// End-to-end regression against the Fortran ELMM reference (single precision,
// OMP_NUM_THREADS=1 so that its random initial conditions are reproducible).

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/outputs.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"
#include "solver/simulation.hpp"
#include "test_util.hpp"

namespace elmm {
using Catch::Approx;

namespace {
std::string variant(const char* name) { return std::string(ELMM_CASES_DIR) + "/../tests/cases/" + name; }

RunOptions test_options() {
  RunOptions o;
  o.write_outputs = false;
  o.quiet = true;
  o.batch = 4;
  o.output_dir = elmm::test::unique_temp_path("output").string();  // not written: write_outputs is off
  return o;
}
}  // namespace

TEST_CASE("channel: initial conditions and first steps match ELMM", "[simulation]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  RunOptions o = test_options();
  o.max_steps = 10;
  Simulation sim(c, o);
  sim.initialize();

  // t = 0: wall-model friction velocity of the turbulent initial field
  REQUIRE(sim.series().size() == 1);
  CHECK(double(sim.series()[0].ustar) == Approx(6.941250e-02).epsilon(2e-5));
  // mean streamwise velocity of the projected initial field
  {
    const HostField U = sim.download_u(0);
    const GridParams& gp = sim.grid().p;
    double m = 0;
    for (int k = 1; k <= gp.Un[2]; ++k)
      for (int j = 1; j <= gp.Un[1]; ++j)
        for (int i = 1; i <= gp.Un[0]; ++i) m += U(i, j, k);
    m /= double(gp.Un[0]) * gp.Un[1] * gp.Un[2];
    CHECK(m == Approx(0.9750897).epsilon(1e-6));
  }

  sim.run();
  const StepState s = sim.state();
  CHECK(s.step == 10);
  CHECK(s.status == kStepCap);
  // ELMM: time after 10 steps 0.04975683, u* = 6.876404e-02
  CHECK(s.time == Approx(0.04975683).epsilon(1e-6));
  REQUIRE(sim.series().size() == 11);
  CHECK(double(sim.series().back().ustar) == Approx(6.876404e-02).epsilon(2e-5));
}

namespace {
// max |div u| of the cells, relative to max |u| / dx. Without periodicity in x the last
// column is left out: at an outflow its eastern face is a ghost copy, not an unknown of the
// projection.
double relative_divergence(const Simulation& sim) {
  const GridParams& g = sim.grid().p;
  const HostField U = sim.download_u(0), V = sim.download_u(1), W = sim.download_u(2);
  double div = 0, scale = 0;
  for (int k = 1; k <= g.nz; ++k)
    for (int j = 1; j <= g.ny; ++j)
      for (int i = 1; i <= g.Un[0]; ++i) {
        const double d = (U(i, j, k) - U(i - 1, j, k)) / g.dx + (V(i, j, k) - V(i, j - 1, k)) / g.dy +
                         (W(i, j, k) - W(i, j, k - 1)) / g.dz;
        div = std::max(div, std::abs(d));
        scale = std::max({scale, double(std::abs(U(i, j, k)) / g.dx), double(std::abs(V(i, j, k)) / g.dy),
                          double(std::abs(W(i, j, k)) / g.dz)});
      }
  return div / scale;
}
}  // namespace

TEST_CASE("the RK3 step gives the same fields with and without CUDA graphs", "[simulation]") {
  // Two steps (both graph parities) of each family of step modes. The same kernels run in the
  // same order, so every field is bit-identical. Where the projection is the last thing a
  // step does to the velocity, it is divergence free.
  struct Family {
    const char* name;
    std::string dir;
    bool obstacles;
    bool small = false;  // run it on 32 x 32 x 16 cells
  };
  const Family families[] = {
      {.name = "plain", .dir = variant("channel_wale"), .obstacles = false},
      {.name = "scalars, explicit filter",
       .dir = std::string(ELMM_CASES_DIR) + "/cbl",
       .obstacles = false,
       .small = true},
      {.name = "turbulent inlet, side walls", .dir = variant("inlet_walls"), .obstacles = false},
      {.name = "obstacles, inlet, scalars", .dir = variant("inlet_box_scalars"), .obstacles = true},
  };
  for (const Family& f : families) {
    INFO(f.name);
    if (f.obstacles && !elmm::test::kWithCgal) continue;
    Config c = Config::load(f.dir);
    if (f.small) {
      c.nx = c.ny = 32;
      c.nz = 16;
    }
    RunOptions o = test_options();
    o.max_steps = 2;
    Simulation a(c, o);
    o.use_graphs = false;
    Simulation b(c, o);
    a.initialize();
    b.initialize();
    a.run();
    b.run();
    REQUIRE(a.state().step == 2);
    for (int comp = 0; comp < 3; ++comp) CHECK(a.download_u(comp).v == b.download_u(comp).v);
    std::vector<int> kinds;  // temperature, moisture, passive scalars
    if (c.enable_buoyancy) kinds.push_back(0);
    if (c.enable_moisture) kinds.push_back(1);
    for (int l = 0; l < c.num_scalars; ++l) kinds.push_back(2 + l);
    for (const int kind : kinds) CHECK(a.download_scalar(kind).v == b.download_scalar(kind).v);
    if (!f.obstacles) CHECK(relative_divergence(a) < 1e-4);
  }
}

TEST_CASE("cbl: buoyant convective boundary layer matches ELMM", "[simulation]") {
  // Temperature and moisture with surface fluxes (Monin-Obukhov wall model),
  // free-slip top, Vreman model, 2nd-order advection, geostrophic forcing and
  // randomised initial scalar profiles (ELMM examples/cbl).
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/cbl");
  REQUIRE(c.enable_buoyancy);
  REQUIRE(c.enable_moisture);
  RunOptions o = test_options();
  o.max_steps = 20;
  Simulation sim(c, o);
  sim.initialize();
  REQUIRE(sim.series().size() == 1);
  // single-precision ELMM, OMP_NUM_THREADS=1: u* (GroundUstarUVW) at t = 0. The
  // Monin-Obukhov iteration stops at a relative change of 1e-3, so rounding can
  // change its number of iterations.
  CHECK(double(sim.series()[0].ustar) == Approx(0.1935937).epsilon(1e-3));
  sim.run();
  const StepState s = sim.state();
  CHECK(s.step == 20);
  CHECK(s.time == Approx(113.61837).epsilon(2e-5));
  REQUIRE(sim.series().size() == 21);
  CHECK(double(sim.series().back().ustar) == Approx(0.19095002).epsilon(1e-4));
  // tflux.unf: -GroundTFlux / GroundUstar with the surface heat flux 0.1
  CHECK(-0.1 / double(sim.series().back().ustar_pr) == Approx(-0.52382994).epsilon(1e-4));
}

TEST_CASE("diplos: passive scalars with area sources and the MTS model match ELMM", "[simulation]") {
  // Three passive scalars released from circular area sources at the floor
  // (Dirichlet inflow / Neumann outflow in x while the velocity is periodic),
  // mixed time scale model, log-profile turbulent initial field (ELMM examples/DIPLOS).
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/diplos");
  REQUIRE(c.num_scalars == 3);
  RunOptions o = test_options();
  o.max_steps = 20;
  Simulation sim(c, o);
  sim.initialize();
  REQUIRE(sim.series().size() == 1);
  // single-precision ELMM, OMP_NUM_THREADS=1
  // (double-precision ELMM gives 0.0520466 here, so a double-precision build needs a wider margin)
  CHECK(double(sim.series()[0].ustar) == Approx(0.052044198).epsilon(sizeof(real) == 8 ? 1e-4 : 1e-5));
  sim.run();
  const StepState s = sim.state();
  CHECK(s.step == 20);
  CHECK(s.time == Approx(0.22225554).epsilon(1e-6));
  REQUIRE(sim.series().size() == 21);
  CHECK(double(sim.series().back().ustar) == Approx(0.050710127).epsilon(1e-5));
  // scalsumtime.unf: the released amount, flux * time, stays in the domain
  REQUIRE(sim.scalar_sums().size() == std::size_t{21} * 3);
  const double ref[3] = {0.00022225577, 0.00022225565, 0.00022225580};
  for (int l = 0; l < 3; ++l) CHECK(double(sim.scalar_sums()[20 * 3 + l]) == Approx(ref[l]).epsilon(1e-5));
}

TEST_CASE("horseshoe: polyhedral obstacle and side walls match ELMM", "[simulation]") {
  // Immersed boundaries around a polyhedron read from an OFF file (CGAL), no-slip
  // walls on all sides but x, sigma model, CD4 advection (ELMM examples/horseshoe).
  if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/horseshoe");
  REQUIRE(c.obstacles.size() == 1);
  RunOptions o = test_options();
  o.max_steps = 20;
  Simulation sim(c, o);
  sim.initialize();
  REQUIRE(sim.series().size() == 1);
  // single-precision ELMM (CGAL build), OMP_NUM_THREADS=1
  CHECK(double(sim.series()[0].ustar) == Approx(0.044719473).epsilon(1e-5));
  sim.run();
  const StepState s = sim.state();
  CHECK(s.step == 20);
  CHECK(s.time == Approx(3.2540803).epsilon(1e-6));
  REQUIRE(sim.series().size() == 21);
  CHECK(double(sim.series().back().ustar) == Approx(0.04502136).epsilon(1e-5));
}

// ---- variants of the examples that exercise the remaining ported features ----
// (tests/cases; references: single-precision ELMM with CGAL, OMP_NUM_THREADS=1, 10 steps)
namespace {
struct VariantRef {
  double time = 0, ustar0 = 0, ustar_end = 0, ustar_eps = 0;
  double time_eps = 2e-6;  // the references are single precision; the tests also run in a double-precision build
};

void run_variant(Simulation& sim, const VariantRef& ref) {
  sim.initialize();
  REQUIRE(sim.series().size() == 1);
  CHECK(double(sim.series()[0].ustar) == Approx(ref.ustar0).epsilon(ref.ustar_eps));
  sim.run();
  const StepState s = sim.state();
  CHECK(s.step == 10);
  CHECK(s.time == Approx(ref.time).epsilon(ref.time_eps));
  REQUIRE(sim.series().size() == 11);
  CHECK(double(sim.series().back().ustar) == Approx(ref.ustar_end).epsilon(ref.ustar_eps));
}

RunOptions variant_options() {
  RunOptions o = test_options();
  o.max_steps = 10;
  return o;
}

}  // namespace

TEST_CASE("turbulent inlet with an outflow and the mass flux correction match ELMM", "[simulation][inlet]") {
  // The synthetic turbulence generator runs on the device every step (the host only draws
  // its normals), Neumann outflow in the east, no-slip walls in y and z.
  const Config c = Config::load(variant("inlet_walls"));
  REQUIRE(c.btype[West] == BcType::TurbulentInlet);
  REQUIRE(c.btype[East] == BcType::Neumann);
  REQUIRE(c.correct_mass_flux[East]);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 1.6300659, .ustar0 = 0.044878382, .ustar_end = 0.049044006, .ustar_eps = 2e-5});
}

TEST_CASE("inlet, obstacle on the floor, buoyancy, moisture and passive scalars match ELMM", "[simulation][inlet]") {
  // General wall-point mode with scalars: a box standing on a rough floor, area sources, the
  // initial temperature and moisture profiles as inlet values.
  if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
  const Config c = Config::load(variant("inlet_box_scalars"));
  REQUIRE(c.obstacles.size() == 1);
  REQUIRE(c.num_scalars == 3);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 1.5708808, .ustar0 = 0.09358146, .ustar_end = 0.10376406, .ustar_eps = 2e-5});
  REQUIRE(sim.scalar_sums().size() == std::size_t{11} * 3);
  const double ref[3] = {0.0015711898, 0.0015711985, 0.0015712186};
  for (int l = 0; l < 3; ++l) CHECK(double(sim.scalar_sums()[10 * 3 + l]) == Approx(ref[l]).epsilon(1e-5));
}

TEST_CASE("WALE model matches ELMM", "[simulation][sgs]") {
  const Config c = Config::load(variant("channel_wale"));
  REQUIRE(c.sgs == SgsModel::WALE);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 0.05112692, .ustar0 = 0.0694125, .ustar_end = 0.068267442, .ustar_eps = 2e-5});
}

TEST_CASE("sigma_stability model matches ELMM", "[simulation][sgs]") {
  // ELMM's stability correction is dead code: the sigma model with C = 1.04 and Pr_sgs = 0.5
  const Config c = Config::load(variant("cbl_sigma_stability"));
  REQUIRE(c.sgs == SgsModel::SigmaStability);
  Simulation sim(c, variant_options());
  run_variant(sim,
              {.time = 57.557259, .ustar0 = 0.1935937, .ustar_end = 0.19221772, .ustar_eps = 1e-3, .time_eps = 5e-5});
}

TEST_CASE("free-slip walls in y match ELMM", "[simulation]") {
  const Config c = Config::load(variant("freeslip_y"));
  REQUIRE(c.btype[South] == BcType::Freeslip);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 1.6634296, .ustar0 = 0.044869509, .ustar_end = 0.044930939, .ustar_eps = 2e-5});
}

TEST_CASE("Smagorinsky model with advective CD2 advection matches ELMM", "[simulation][sgs]") {
  const Config c = Config::load(variant("channel_smagorinsky"));
  REQUIRE(c.sgs == SgsModel::Smagorinsky);
  REQUIRE(c.advection_method == 6);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 0.049694262, .ustar0 = 0.069412492, .ustar_end = 0.068054348, .ustar_eps = 2e-5});
}

TEST_CASE("a run without advection matches ELMM", "[simulation]") {
  const Config c = Config::load(variant("channel_no_advection"));
  REQUIRE(c.advection_method == 0);
  Simulation sim(c, variant_options());
  run_variant(sim, {.time = 0.051084466, .ustar0 = 0.069412492, .ustar_end = 0.067898877, .ustar_eps = 2e-5});
}

// ---- the time loop's control ----

TEST_CASE("a run stops at the end time with the last step shortened", "[simulation]") {
  const Config c = Config::load(variant("channel_wale"));
  RunOptions o = test_options();
  o.end_time = 0.02;
  Simulation sim(c, o);
  sim.initialize();
  sim.run();
  const StepState s = sim.state();
  CHECK(s.status == kEndTime);
  CHECK(s.time == real(0.02));  // the end time, in the working precision
  CHECK(s.step > 1);
}

TEST_CASE("the kernels stop a run as the step clock decides", "[simulation]") {
  // The order of the stop conditions is tested on the host (test_step_clock.cpp); this checks
  // that the end-of-step kernel applies it. A tiny CFL keeps every step's dt below dt_min, so
  // the run counts as diverged from its third step, unless the step cap ends it first.
  Config c = Config::load(variant("channel_wale"));
  c.ts.CFL = real(1e-6);
  c.ts.dt_min = real(0.01);
  c.ts.dt_max = real(0.05);
  for (const long cap : {2L, 4L}) {
    INFO("cap " << cap);
    RunOptions o = test_options();
    o.max_steps = cap;
    Simulation sim(c, o);
    sim.initialize();
    sim.run();
    const StepState s = sim.state();
    CHECK(s.step == std::min(cap, 3L));
    CHECK(s.status == (cap < 3 ? kStepCap : kDiverged));
    CHECK(sim.stats().status == s.status);
  }
}

TEST_CASE("the clock time limit stops the run at a check", "[simulation]") {
  Config c = Config::load(variant("channel_wale"));
  c.ts.clock_time_limit = 0;  // exceeded at the first check
  for (const long period : {1L, 3L}) {
    INFO("check period " << period);
    c.ts.check_period = period;
    RunOptions o = test_options();
    o.max_steps = 10;
    Simulation sim(c, o);
    sim.initialize();
    sim.run();
    CHECK(sim.state().step == period);
    CHECK(sim.stats().status == kClockLimit);
  }
}

TEST_CASE("zero steps leave the initial state", "[simulation]") {
  const Config c = Config::load(variant("channel_wale"));
  RunOptions o = test_options();
  o.max_steps = 0;
  Simulation sim(c, o);
  sim.initialize();
  const HostField u0 = sim.download_u(0);
  sim.run();
  CHECK(sim.state().step == 0);
  CHECK(sim.series().size() == 1);
  CHECK(sim.download_u(0).v == u0.v);
}

TEST_CASE("the batch length does not change the results", "[simulation]") {
  const Config c = Config::load(variant("channel_wale"));
  RunOptions o = test_options();
  o.max_steps = 7;
  o.batch = 1;
  Simulation a(c, o);
  o.batch = 4;  // two batches, the second one cut short by the step limit
  Simulation b(c, o);
  a.initialize();
  b.initialize();
  a.run();
  b.run();
  CHECK(a.state().step == 7);
  CHECK(b.state().step == 7);
  for (int comp = 0; comp < 3; ++comp) CHECK(a.download_u(comp).v == b.download_u(comp).v);
  REQUIRE(a.series().size() == b.series().size());
  CHECK(a.series().back().ustar == b.series().back().ustar);
}

TEST_CASE("the kernel timings (--profile) run with every kernel group of a step", "[simulation]") {
  // obstacles, scalars and the inlet record the most marks per step
  if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
  const Config c = Config::load(variant("inlet_box_scalars"));
  RunOptions o = test_options();
  o.max_steps = 20;
  o.profile = true;
  Simulation sim(c, o);
  sim.initialize();
  CHECK_NOTHROW(sim.run());
  CHECK(sim.state().step == 20);
  CHECK_NOTHROW(sim.print_profile());
}

}  // namespace elmm
