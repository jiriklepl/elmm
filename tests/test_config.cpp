#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <filesystem>
#include <string>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "geometry/obstacles.hpp"
#include "test_util.hpp"

namespace elmm {
using Catch::Approx;

TEST_CASE("channel example configuration", "[config]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  CHECK(c.nx == 128);
  CHECK(c.ny == 64);
  CHECK(c.nz == 64);
  CHECK(c.lx == Approx(12));
  CHECK(c.x0 == Approx(-6));
  CHECK(c.advection_method == 4);
  CHECK(c.discretization_order == 2);
  CHECK(c.molecular_viscosity == Approx(1.0 / 70000));
  CHECK(c.pr_gradient_x == Approx(-0.002));
  for (int s = West; s <= North; ++s) CHECK(c.btype[s] == BcType::Periodic);
  CHECK(c.btype[Bottom] == BcType::Noslip);
  CHECK(c.btype[Top] == BcType::Noslip);
  CHECK(c.z0_side[Bottom] == 0);
  CHECK(c.sgs == SgsModel::Sigma);
  // ELMM quirk: wall_model(type=default) is parsed as a filter
  CHECK(c.filtertype == 1);
  CHECK(c.wallmodeltype == 1);
  CHECK(c.ts.variable);
  CHECK(c.ts.dt_min == Approx(0.0015625));
  CHECK(c.ts.dt_max == Approx(0.046875));
  CHECK(c.ts.end_time == 50);
  CHECK(c.averaging());
  REQUIRE(c.frames.size() == 2);
  CHECK(c.frames[0].label == "z");
  CHECK(c.frames[0].direction == 3);
  CHECK(c.frames[0].nframes == 1001);
  CHECK(c.frames[1].flags.Pr == 1);
  CHECK(c.out.avg_U == 3);
  CHECK(c.stg.enabled);
  CHECK(c.stg.u_star == Approx(0.377));
  CHECK(c.stg.stress[4] == Approx(-1));
}

TEST_CASE("staggered grid sizes and coordinates", "[config]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  const HostGrid g = HostGrid::make(c);
  CHECK(g.p.Un[0] == 128);  // periodic x: Unx = Prnx
  CHECK(g.p.Vn[1] == 64);
  CHECK(g.p.Wn[2] == 63);  // walls in z: Wnz = Prnz - 1
  CHECK(g.xU(0) == Approx(-6));
  CHECK(g.zW(64) == Approx(2));
  CHECK(g.zPr(1) == Approx(0.015625));
  CHECK(g.p.wm_bottom);
  CHECK(g.p.ghost_vel[2].ax[2].lo == AxisRule::MirrorFace);
  CHECK(g.p.ghost_vel[0].ax[2].hi == AxisRule::MirrorCell);
}

TEST_CASE("a missing les.conf is rejected", "[config]") {
  // ELMM leaves its model selectors uninitialised without the file (see README, quirks)
  namespace fs = std::filesystem;
  const fs::path dir = elmm::test::unique_temp_path("no_les");
  fs::remove_all(dir);
  fs::create_directories(dir);
  for (const auto& f : fs::directory_iterator(std::string(ELMM_CASES_DIR) + "/channel"))
    if (f.path().filename() != "les.conf") fs::copy(f.path(), dir / f.path().filename());
  CHECK_THROWS(Config::load(dir.string()));
  fs::remove_all(dir);
}

TEST_CASE("cbl: scalars, free-slip top and profiles are read", "[config]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/cbl");
  CHECK(c.sgs == SgsModel::Vreman);
  CHECK(c.advection_method == 2);
  CHECK(c.btype[Top] == BcType::Freeslip);
  CHECK(c.temperature.btype[Bottom] == int(BcType::ConstFlux));
  CHECK(c.temperature.profile.sections.size() == 2);
  CHECK(c.moisture.profile.randomize);
  CHECK(c.geostrophic_profile.size() == 2);
  CHECK(c.profiles.enabled);
  CHECK(c.inlet_type == InletType::Constant);
  CHECK(c.Uinlet == Approx(4));
  const HostGrid g = HostGrid::make(c);
  CHECK(g.p.Wn[2] == 31);  // free-slip top: Wnz = Prnz - 1
  CHECK(g.p.ghost_vel[0].ax[2].hi == AxisRule::CopyEdge);
  CHECK(g.p.ghost_vel[2].ax[2].hi == AxisRule::MirrorFace);
}

TEST_CASE("diplos: passive scalars, area sources and MTS are read", "[config]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/diplos");
  CHECK(c.sgs == SgsModel::MTS);
  CHECK(c.advection_method == 5);
  CHECK(c.num_scalars == 3);
  CHECK(c.passive.btype[West] == int(BcType::Dirichlet));
  CHECK(c.passive.btype[East] == int(BcType::Neumann));
  CHECK(c.passive.btype[South] == int(BcType::Periodic));
  REQUIRE(c.area_sources.size() == 3);
  CHECK(c.area_sources[2].scalar == 3);
  CHECK(c.area_sources[2].xc == Approx(1));
  CHECK(c.area_sources[2].yc == Approx(-1.5));
  CHECK(c.area_sources[2].r == Approx(0.1));
  CHECK(c.area_sources[2].flux == Approx(1e-3));
  CHECK(c.stg.enabled);
  CHECK(c.stg.profile == 2);  // log
  CHECK(c.stg.z0 == Approx(0.1));
  CHECK(c.out.avg_UU_prime == 3);
  CHECK(c.out.avg_flux_scalar == 1);
  CHECK(c.out.scalars_variance == 1);
}


TEST_CASE("horseshoe: obstacle cells, IB points and wall points match ELMM", "[obstacles]") {
  // Counts from ELMM (CGAL build) for examples/horseshoe; the stencils, coefficients and
  // wall distances themselves were compared bit for bit with a debug build of ELMM.
  if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/horseshoe");
  REQUIRE(c.obstacles.size() == 1);
  const HostGrid g = HostGrid::make(c);
  const ObstacleSetup s = build_obstacles(c, g);
  int counts[3] = {0, 0, 0};  // ptype -1, 0, 1 over the interior cells (out.vtk)
  for (int k = 1; k <= g.p.nz; ++k)
    for (int j = 1; j <= g.p.ny; ++j)
      for (int i = 1; i <= g.p.nx; ++i) {
        const int t = s.Prtype[std::size_t(g.p.L(i, j, k))];
        counts[t < 0 ? 0 : (t == 0 ? 1 : 2)] += 1;
      }
  CHECK(counts[0] == 5558);
  CHECK(counts[1] == 100386);
  CHECK(counts[2] == 6556);
  CHECK(s.ib[0].size() == 3552);
  CHECK(s.ib[1].size() == 3572);
  CHECK(s.ib[2].size() == 3184);
  CHECK(s.nulled[0].size() == 2899);
  CHECK(s.nulled[1].size() == 2946);
  CHECK(s.nulled[2].size() == 2544);
  CHECK(s.scalfl.size() == 3592);
  CHECK(s.wall.size() == 68246);
}

}  // namespace elmm
