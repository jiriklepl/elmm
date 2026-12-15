#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <sstream>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/launch_limits.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "geometry/obstacles.hpp"
#include "init/initial_conditions.hpp"
#include "solver/effective_config.hpp"
#include "solver/forcing.hpp"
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

TEST_CASE("the effective configuration applies the overrides and derives the time-step bounds", "[config]") {
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  CHECK(c.ts.dt_min == 0);  // not given in time_stepping.conf
  RunOptions o;
  o.max_steps = 7;
  o.end_time = 3;
  o.batch = 0;
  const EffectiveConfig e = EffectiveConfig::derive(c, o);
  CHECK(e.ts.max_steps == 7);
  CHECK(e.ts.end_time == 3);
  CHECK(e.batch == 1);
  CHECK(e.c.ts.end_time == 50);  // the parsed configuration stays as it was
  // dt_min = CFL / (U_max / dx + ...), dt_max = CFL / (U_min / dx + ...)
  CHECK(e.ts.dt_min == Approx(0.0015625));
  CHECK(e.ts.dt_max == Approx(0.046875));
  // a grid changed after loading changes the bounds with it
  Config coarse = c;
  coarse.nx /= 2;
  coarse.ny /= 2;
  coarse.nz /= 2;
  CHECK(EffectiveConfig::derive(coarse, o).ts.dt_min == Approx(2 * 0.0015625));
  // the rings of a batch: a time-series sample and an instantaneous profile per step, plus two
  o.batch = 10;
  const EffectiveConfig b = EffectiveConfig::derive(c, o);
  CHECK(b.series_capacity == 12);
  CHECK(b.profile_capacity == 12);
  // a frame per time unit: at most batch * dt_max / interval + 2, plus one when starting at the
  // first frame time, instead of one per step: floor(10 * 0.046875 + 3) = 3
  REQUIRE(b.frame_capacity.size() == 2);
  CHECK(b.frame_capacity[0] == 3);
}

TEST_CASE("the effective configuration settles the wall model and its derived values once", "[config]") {
  SECTION("plane-based walls") {
    const EffectiveConfig e = EffectiveConfig::derive(Config::load(std::string(ELMM_CASES_DIR) + "/cbl"), {});
    CHECK_FALSE(e.general_walls);
    CHECK(e.grid.p.wm_bottom);
    CHECK(e.scalar_kind == std::vector<int>{0, 1});
    REQUIRE(e.c.temperature.btype[Bottom] == int(BcType::ConstFlux));
    CHECK(e.ground_mean.tflux == e.c.temperature.side[Bottom]);
    // summed point by point, as ELMM does, which rounds differently from n * flux
    CHECK(e.ground_sum.tflux == Approx(e.ground_mean.tflux * real(e.grid.p.nx * e.grid.p.ny)).epsilon(1e-3));
    CHECK(e.physics.scalar_wall == 1);
    // Ck = 0.1 times the filter width; wall_model(type=default) switches the filter on (README quirk 1)
    REQUIRE(e.c.filtertype == 1);
    const real width = 2 * std::cbrt(e.grid.p.dx * e.grid.p.dy * e.grid.p.dz);
    CHECK(e.tke_width == Approx(0.1 * width));
  }
  SECTION("general walls") {
    if (!elmm::test::kWithCgal) SKIP(elmm::test::kNoCgal);
    const EffectiveConfig e = EffectiveConfig::derive(Config::load(std::string(ELMM_CASES_DIR) + "/horseshoe"), {});
    CHECK(e.general_walls);
    CHECK_FALSE((e.grid.p.wm_bottom || e.grid.p.wm_top || e.grid.p.wm_south || e.grid.p.wm_north));
    CHECK_FALSE(e.obstacles.wall.empty());
    CHECK(e.ground_mean.tflux == 0);  // no scalars
    CHECK(e.ground_sum.tflux == 0);
  }
}

TEST_CASE("the time step InitialConditions leaves", "[config]") {
  // README quirk 3. With a turbulent initial field: min(hypot(dx, dy) / U_scale, the initial
  // dummy value) with gfortran's aliasing, min(hypot(dx, dy) / U_scale, dt_min) without it.
  const EffectiveConfig e = EffectiveConfig::derive(
      Config::load(std::string(ELMM_CASES_DIR) + "/../tests/cases/channel_wale"), {});
  const GridParams& p = e.grid.p;
  REQUIRE(e.c.stg.Uinlet == 1);  // the generator's Uinlet = [1, 0, 0]
  const real dummy = std::min({p.dx, p.dy, p.dz});
  const real aliased = make_initial_fields(e, 1, true).dt, copied = make_initial_fields(e, 1, false).dt;
  CHECK(aliased <= dummy);
  CHECK(copied <= e.ts.dt_min);
  if (aliased < dummy) CHECK(copied == std::min(aliased, e.ts.dt_min));  // both hypot(dx, dy) / U_scale
  // Without one, the dummy value in both models: cbl's ic(Uinlet=[4, 0, 0]) gives min(dx, dy, dz) / 4
  const EffectiveConfig cbl = EffectiveConfig::derive(Config::load(std::string(ELMM_CASES_DIR) + "/cbl"), {});
  REQUIRE(cbl.c.inlet_type != InletType::Turbulent);
  REQUIRE(cbl.c.Uinlet == 4);
  const GridParams& q = cbl.grid.p;
  const real expected = std::min({q.dx / real(4), q.dy / real(4), q.dz / real(4)});
  for (const bool alias : {true, false}) CHECK(make_initial_fields(cbl, 1, alias).dt == expected);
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

namespace {
namespace fs = std::filesystem;

std::vector<std::string> read_lines(const fs::path& file) {
  std::ifstream in(file);
  std::vector<std::string> lines;
  for (std::string s; std::getline(in, s);) lines.push_back(s);
  return lines;
}

void write_lines(const fs::path& file, const std::vector<std::string>& lines) {
  std::ofstream out(file);
  for (const auto& s : lines) out << s << '\n';
}

// Replaces the value number `index` (0-based) of an ELMM "get" file, found as ELMM reads it:
// two records are skipped, then blank ones.
void set_get_value(const fs::path& file, int index, const std::string& value) {
  auto lines = read_lines(file);
  std::size_t pos = 0;
  for (int v = 0; v <= index; ++v) {
    pos += (v == 0 ? 2 : 3);
    while (pos < lines.size() && lines[pos].find_first_not_of(" \t") == std::string::npos) ++pos;
  }
  REQUIRE(pos < lines.size());
  lines[pos] = value;
  write_lines(file, lines);
}

void replace_text(const fs::path& file, const std::string& from, const std::string& to) {
  const std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  std::string s = ss.str();
  const std::size_t at = s.find(from);
  REQUIRE(at != std::string::npos);
  s.replace(at, from.size(), to);
  std::ofstream(file) << s;
}
}  // namespace

TEST_CASE("invalid configurations are rejected with a message", "[config]") {
  struct Invalid {
    const char* what;
    std::function<void(const fs::path&)> edit;
    const char* message;
  };
  const std::vector<Invalid> cases = {
      {.what = "zero cells",
       .edit = [](const fs::path& d) { set_get_value(d / "grid.conf", 9, "0"); },
       .message = "cell count out of range"},
      {.what = "characters after a number",
       .edit = [](const fs::path& d) { set_get_value(d / "grid.conf", 6, "12abc"); },
       .message = "invalid real number"},
      {.what = "NaN",
       .edit = [](const fs::path& d) { set_get_value(d / "grid.conf", 6, "nan"); },
       .message = "non-finite"},
      {.what = "unknown subgrid model",
       .edit = [](const fs::path& d) { replace_text(d / "les.conf", "type=WALE", "type=foo"); },
       .message = "unknown subgrid model"},
      {.what = "frame direction",
       .edit = [](const fs::path& d) { replace_text(d / "frames.conf", "direction = z", "direction = 4"); },
       .message = "direction must be"},
      {.what = "frame label with a slash",
       .edit = [](const fs::path& d) { replace_text(d / "frames.conf", "label = \"z\"", "label = \"a/b\""); },
       .message = "must not contain '/'"},
      {.what = "empty averaging window",
       .edit =
           [](const fs::path& d) {
             set_get_value(d / "main.conf", 7, "5");
             set_get_value(d / "main.conf", 8, "5");
           },
       .message = "averaging window is empty"},
      {.what = "a misspelt time-stepping field",
       .edit = [](const fs::path& d) { replace_text(d / "time_stepping.conf", "end_time = 50", "end_tme = 50"); },
       .message = "unknown or unsupported field 'end_tme' in time_stepping()"},
      {.what = "an unknown frame flag",
       .edit = [](const fs::path& d) { replace_text(d / "frames.conf", "flags = (Pr=1)", "flags = (Pr=1, p=1)"); },
       .message = "unknown or unsupported field 'p' in ()"},
      {.what = "an output.conf entry ELMM does not know",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "output.conf", "store%avg_U = 3", "store%avg_U = 3, store%avgu = 1");
           },
       .message = "'store%avgu' in"},
      {.what = "an unknown display switch",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "output.conf", "store%avg_U = 3", "store%avg_U = 3, display%dt = 1");
           },
       .message = "'display%dt' in"},
      {.what = "an output ELMM writes and elmm-gpu does not",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "output.conf", "store%avg_U = 3", "store%avg_U = 3, store%U_interp = 1");
           },
       .message = "store%u_interp = 1"},
      {.what = "stg that is not an object",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "boundconds.conf", "type=noslip,\n)\n\nbc(\n  side=bottom",
                          "type=noslip,\n  stg=1,\n)\n\nbc(\n  side=bottom");
           },
       .message = "the field 'stg' of bc()"},
      {.what = "frame flags that are not an object",
       .edit = [](const fs::path& d) { replace_text(d / "frames.conf", "flags = (Pr=1)", "flags = 1"); },
       .message = "the field 'flags' of vtk_frame_domain()"},
      {.what = "an initial turbulence generator that is not an object",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "boundconds.conf",
                          "stg=(profile=\"constant\", u_star=0.377, Uinlet=[1,0,0], T_Lag=0.2, L_y=0.1, L_z=0.1, "
                          "stress=[4.9,3.4,1.8,0,-1,0])",
                          "stg=1");
           },
       .message = "the field 'stg' of ic()"},
      {.what = "Uinlet in ic() and in its stg=(...)",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "boundconds.conf", "ic(inlet_type=turbulent,",
                          "ic(inlet_type=turbulent, Uinlet=[1,0,0],");
           },
       .message = "multiple definitions of Uinlet"},
      {.what = "a constant generator profile without Uinlet",
       .edit = [](const fs::path& d) { replace_text(d / "boundconds.conf", ", Uinlet=[1,0,0]", ""); },
       .message = "the constant profile needs Uinlet"},
      {.what = "a malformed number ELMM converts and does not use",
       .edit =
           [](const fs::path& d) { replace_text(d / "boundconds.conf", "T_Lag=0.2,", "T_Lag=0.2, inlet_plane_i=x,"); },
       .message = "invalid integer"},
      {.what = "a misspelt mass-flux correction",
       .edit =
           [](const fs::path& d) {
             write_lines(d / "pressure_solution.conf",
                         {"pressure_solution(", "  correct_mass_flux_wst = .true.,", ")"});
           },
       .message = "field 'correct_mass_flux_wst' in pressure_solution()"},
      {.what = "a clock time limit without a unit",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "time_stepping.conf", "end_time = 50,", "end_time = 50, clock_time_limit = \"10\",");
           },
       .message = "clock_time_limit requires units"},
      {.what = "a check period of zero",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "time_stepping.conf", "end_time = 50,", "end_time = 50, check_period = 0,");
           },
       .message = "check_period must be positive"},
      {.what = "dt_min without U_max",
       .edit =
           [](const fs::path& d) { replace_text(d / "time_stepping.conf", "U_max = [30, 0, 0]", "dt_min = 0.001"); },
       .message = "U_max must have a nonzero component"},
      {.what = "dt_min above dt_max",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "time_stepping.conf", "end_time = 50,", "end_time = 50, dt_min = 0.1, dt_max = 0.05,");
           },
       .message = "exceeds dt_max"},
      {.what = "two frame domains with one label",
       .edit = [](const fs::path& d) { replace_text(d / "frames.conf", "label = \"y\"", "label = \"z\""); },
       .message = "two frame domains have the label 'z'"},
      {.what = "an explicit label equal to an automatic one",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "frames.conf", "label = \"z\",", "");  // the first domain becomes 'a'
             replace_text(d / "frames.conf", "label = \"y\"", "label = \"a\"");
           },
       .message = "two frame domains have the label 'a'"},
      {.what = "a pressure-gradient table without rows",
       .edit = [](const fs::path& d) { write_lines(d / "pressure_gradient_profile.conf", {"not-data"}); },
       .message = "no rows of three numbers"},
      {.what = "an empty geostrophic-wind table",
       .edit = [](const fs::path& d) { write_lines(d / "geostrophic_wind_profile.conf", {}); },
       .message = "no rows of three numbers"},
      {.what = "more cells in y than a launch allows",
       .edit =
           [](const fs::path& d) {
             set_get_value(d / "grid.conf", 9, "8");
             set_get_value(d / "grid.conf", 10, std::to_string(kMaxNy + 1));
             set_get_value(d / "grid.conf", 11, "8");
           },
       .message = "more than 262140 cells in y"},
      {.what = "walls in x and z with periodic y",
       .edit =
           [](const fs::path& d) {
             replace_text(d / "boundconds.conf", "sides=[w,e,s,n]", "sides=[s,n]");
             std::ofstream(d / "boundconds.conf", std::ios::app) << "\nbc(\n  sides=[w,e],\n  type=noslip,\n)\n";
           },
       .message = "no Poisson solver"},
  };
  for (const Invalid& c : cases) {
    INFO(c.what);
    const fs::path dir = elmm::test::unique_temp_path("invalid");
    fs::remove_all(dir);
    fs::copy(std::string(ELMM_CASES_DIR) + "/../tests/cases/channel_wale", dir, fs::copy_options::recursive);
    c.edit(dir);
    CHECK_THROWS_WITH(EffectiveConfig::derive(Config::load(dir.string()), RunOptions{}),
                      Catch::Matchers::ContainsSubstring(c.message));
    fs::remove_all(dir);
  }
}

namespace {
fs::path wale_copy(const char* tag) {
  const fs::path dir = elmm::test::unique_temp_path(tag);
  fs::remove_all(dir);
  fs::copy(std::string(ELMM_CASES_DIR) + "/../tests/cases/channel_wale", dir, fs::copy_options::recursive);
  return dir;
}
}  // namespace

TEST_CASE("Uinlet is ELMM's one module variable, set in the order of boundconds.conf", "[config]") {
  // a generator in bc() without Uinlet, then an ic() without stg=(...): the ic() sets it
  // (get_ic), and the generator uses it for the direction of its mean profile
  const fs::path dir = elmm::test::unique_temp_path("module_uinlet");
  fs::remove_all(dir);
  fs::copy(std::string(ELMM_CASES_DIR) + "/../tests/cases/inlet_walls", dir, fs::copy_options::recursive);
  replace_text(dir / "boundconds.conf", "profile=\"constant\", u_star=0.377, stress_gradeint=-0.0155, Uinlet=[1,0,0],",
               "profile=\"log\", u_star=0.377, z0=0.01,");
  std::ofstream(dir / "boundconds.conf", std::ios::app) << "\nic(\n  inlet_type=constant,\n  Uinlet=[1,0.2,0],\n)\n";
  const Config c = Config::load(dir.string());
  CHECK(c.inlet_type == InletType::Turbulent);  // the turbulent inlet decides
  CHECK(c.stg.Uinlet == Approx(std::sqrt(1.04)));
  CHECK(c.stg.Uinlet_vec[1] == Approx(0.2));
  CHECK(c.Uinlet == c.stg.Uinlet);
  fs::remove_all(dir);
}

TEST_CASE("the y extent is limited by the launch shape", "[config]") {
  static_assert(kMaxNy == 262140);  // 65535 blocks of 4 threads in y
  const fs::path dir = wale_copy("ny_limit");
  set_get_value(dir / "grid.conf", 9, "8");
  set_get_value(dir / "grid.conf", 10, std::to_string(kMaxNy));
  set_get_value(dir / "grid.conf", 11, "8");
  CHECK(Config::load(dir.string()).ny == kMaxNy);  // nothing is allocated
  fs::remove_all(dir);
}

TEST_CASE("the clock time limit and its check period are read", "[config]") {
  const fs::path dir = wale_copy("clock");
  CHECK(std::isinf(Config::load(dir.string()).ts.clock_time_limit));
  CHECK(Config::load(dir.string()).ts.check_period == 100);
  replace_text(dir / "time_stepping.conf", "end_time = 50,",
               "end_time = 50, clock_time_limit = \"1.5H\", check_period=7,");
  const Config c = Config::load(dir.string());
  CHECK(c.ts.clock_time_limit == 5400);
  CHECK(c.ts.check_period == 7);
  CHECK(c.ts.end_time == 50);
  fs::remove_all(dir);
}

TEST_CASE("numbers out of the range of the working precision are rejected", "[config]") {
  const auto load_with = [&](int index, const std::string& value, int index2 = -1, const std::string& value2 = "") {
    const fs::path d = wale_copy("range_case");
    set_get_value(d / "grid.conf", index, value);
    if (index2 >= 0) set_get_value(d / "grid.conf", index2, value2);
    const auto remove = [&] { fs::remove_all(d); };
    try {
      (void)Config::load(d.string());
    } catch (...) {
      remove();
      throw;
    }
    remove();
  };
  using Catch::Matchers::ContainsSubstring;
  if constexpr (sizeof(real) == sizeof(float)) {
    // lx: infinite in single precision, or a subnormal that makes dx zero
    CHECK_THROWS_WITH(load_with(6, "1e40"), ContainsSubstring("out of the range of the working precision"));
    CHECK_THROWS_WITH(load_with(6, "1e-44"), ContainsSubstring("out of the range of the working precision"));
    CHECK_NOTHROW(load_with(6, "1e30"));
  } else {
    CHECK_NOTHROW(load_with(6, "1e40"));
    CHECK_THROWS_WITH(load_with(6, "1e-307"), ContainsSubstring("cell size is zero or subnormal"));
    // x0 + lx overflows
    CHECK_THROWS_WITH(load_with(3, "1.7e308", 6, "1e308"), ContainsSubstring("beyond the range"));
  }
}

TEST_CASE("a malformed forcing table ends where ELMM's does", "[config]") {
  const fs::path dir = wale_copy("table");
  write_lines(dir / "pressure_gradient_profile.conf", {"0 1 0", "2, 2, 0", "", "4 4 0"});
  const Config c = Config::load(dir.string());  // warns about line 3
  REQUIRE(c.pr_gradient_profile.size() == 2);
  CHECK(c.pr_gradient_profile[1][1] == 2);
  fs::remove_all(dir);
}

TEST_CASE("a variance of passive scalars without their mean is ignored", "[config]") {
  Config c = Config::load(std::string(ELMM_CASES_DIR) + "/diplos");
  REQUIRE(c.num_scalars > 0);
  CHECK(c.out.scalars_variance == 1);  // with the mean (stored by default)
  const fs::path dir = elmm::test::unique_temp_path("variance");
  fs::remove_all(dir);
  fs::copy(std::string(ELMM_CASES_DIR) + "/diplos", dir, fs::copy_options::recursive);
  std::ofstream(dir / "output.conf") << "&output\n store%scalars_avg = 0\n store%scalars_variance = 1\n/\n";
  c = Config::load(dir.string());
  CHECK(c.out.scalars_avg == 0);
  CHECK(c.out.scalars_variance == 0);
  std::ofstream(dir / "output.conf") << "&output\n store%scalars_avg = 1\n store%scalars_variance = 1\n/\n";
  CHECK(Config::load(dir.string()).out.scalars_variance == 1);
  fs::remove_all(dir);
}

TEST_CASE("the pressure-gradient tables are resolved per axis as in ELMM", "[config]") {
  Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  REQUIRE(c.pr_gradient_x == Approx(-0.002));  // large_scale.conf
  c.coriolis = real(1e-4);
  const real f = c.coriolis;
  const HostGrid g = HostGrid::make(c);
  const auto nz = std::size_t(c.nz);
  using Rows = std::vector<std::array<real, 3>>;
  SECTION("a pressure profile and a one-row wind table") {
    c.pr_gradient_profile = Rows{{0, 1, 0}, {2, 2, 0}};
    c.geostrophic_profile = Rows{{0, 0, 0}};
    const PressureGradient p = resolve_pressure_gradient(c, g);
    REQUIRE(p.profile[0].size() == nz);
    for (std::size_t k = 0; k < nz; ++k) CHECK(p.profile[0][k] == Approx(1 + g.zPr(int(k) + 1) / 2));
    CHECK(p.profile[1].empty());  // zero everywhere
    CHECK(p.uniform[0] == 0);     // the wind row sets both (x keeps its profile)
    CHECK(p.uniform[1] == 0);
  }
  SECTION("a wind profile and a one-row pressure table") {
    c.pr_gradient_profile = Rows{{0, real(0.5), real(0.25)}};
    c.geostrophic_profile = Rows{{0, 3, 0}, {2, 5, 0}};  // ug = 3 + z, vg = 0
    const PressureGradient p = resolve_pressure_gradient(c, g);
    CHECK(p.profile[0].empty());  // dp/dx = f vg = 0
    REQUIRE(p.profile[1].size() == nz);
    for (std::size_t k = 0; k < nz; ++k) CHECK(p.profile[1][k] == Approx(-f * (3 + g.zPr(int(k) + 1))));
    CHECK(p.uniform[0] == real(0.5));
    CHECK(p.uniform[1] == real(0.25));
  }
  SECTION("a pressure table alone keeps the uniform value of its zero axis") {
    c.pr_gradient_y = real(0.003);
    c.pr_gradient_profile = Rows{{0, 1, 0}, {2, 2, 0}};
    const PressureGradient p = resolve_pressure_gradient(c, g);
    CHECK(p.profile[0].size() == nz);
    CHECK(p.profile[1].empty());
    CHECK(p.uniform[1] == real(0.003));
  }
  SECTION("of two one-row tables the wind table is read last") {
    c.pr_gradient_profile = Rows{{0, 1, 2}};
    c.geostrophic_profile = Rows{{0, 3, 4}};
    const PressureGradient p = resolve_pressure_gradient(c, g);
    CHECK((p.profile[0].empty() && p.profile[1].empty()));
    CHECK(p.uniform[0] == f * 4);
    CHECK(p.uniform[1] == -f * 3);
  }
  SECTION("no tables: the uniform values of large_scale.conf") {
    const PressureGradient p = resolve_pressure_gradient(c, g);
    CHECK(p.uniform[0] == c.pr_gradient_x);
    CHECK((p.profile[0].empty() && p.profile[1].empty()));
  }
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
