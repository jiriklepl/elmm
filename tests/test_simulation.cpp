// End-to-end regression against the Fortran ELMM reference (single precision,
// OMP_NUM_THREADS=1 so that its random initial conditions are reproducible).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>

#include "config/config.hpp"
#include "solver/simulation.hpp"

using namespace elmm;
using Catch::Approx;

namespace {
RunOptions test_options() {
  RunOptions o;
  o.write_outputs = false;
  o.quiet = true;
  o.batch = 4;
  o.output_dir = (std::filesystem::temp_directory_path() / "elmm_test_output").string();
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
  CHECK(s.status == 2);  // step limit
  // ELMM: time after 10 steps 0.04975683, u* = 6.876404e-02
  CHECK(s.time == Approx(0.04975683).epsilon(1e-6));
  REQUIRE(sim.series().size() == 11);
  CHECK(double(sim.series().back().ustar) == Approx(6.876404e-02).epsilon(2e-5));
}

TEST_CASE("graph and eager execution agree", "[simulation]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  RunOptions o = test_options();
  o.max_steps = 5;
  Simulation a(c, o);
  o.use_graphs = false;
  Simulation b(c, o);
  a.initialize();
  b.initialize();
  a.run();
  b.run();
  const HostField ua = a.download_u(0), ub = b.download_u(0);
  CHECK(ua.v == ub.v);  // deterministic: identical kernels in identical order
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
  REQUIRE(sim.scalar_sums().size() == 21 * 3);
  const double ref[3] = {0.00022225577, 0.00022225565, 0.00022225580};
  for (int l = 0; l < 3; ++l) CHECK(double(sim.scalar_sums()[20 * 3 + l]) == Approx(ref[l]).epsilon(1e-5));
}

TEST_CASE("horseshoe: polyhedral obstacle and side walls match ELMM", "[simulation]") {
  // Immersed boundaries around a polyhedron read from an OFF file (CGAL), no-slip
  // walls on all sides but x, sigma model, CD4 advection (ELMM examples/horseshoe).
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
