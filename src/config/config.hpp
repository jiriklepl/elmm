#pragma once

// Typed simulation configuration, read from an ELMM case directory.
//
// Only the subset of ELMM needed by the targeted cases is supported (see
// README.md, "Supported configuration subset"); anything else is rejected with a
// clear error message instead of being silently ignored.

#include <array>
#include <limits>
#include <string>
#include <vector>

#include "core/precision.hpp"

namespace elmm {

enum Side : int { West = 0, East = 1, South = 2, North = 3, Bottom = 4, Top = 5 };

// ELMM numbering (parameters.f90)
enum class BcType : int {
  None = 0,
  Noslip = 1,
  Freeslip = 2,
  Periodic = 3,
  Dirichlet = 4,
  Neumann = 5,
  ConstFlux = 6,  // scalars only
  TurbulentInlet = 7,
  InletFromFile = 8,
  InletNoBackflow = 10,
  OutletNoBackflow = 11,
};

enum class SgsModel : int { None = 0, Smagorinsky = 1, Sigma = 2, Vreman = 3, SigmaStability = 4, MTS = 5, WALE = 6 };

// ELMM numbering (parameters.f90)
enum class InletType : int {
  Zero = 0,
  Constant = 1,
  Shear = 2,
  Parabolic = 3,
  Turbulent = 4,
  FromFile = 5,
  Geostrophic = 6
};

// Piecewise-linear initial profile of a scalar (temp_profile.conf, moist_profile.conf).
struct ScalarProfileSection {
  real top = 0, jump = 0, gradient = 0;
};
struct ScalarProfileConfig {
  bool randomize = false;
  real randomize_top = 0, randomize_amplitude = 0;
  std::vector<ScalarProfileSection> sections;
};

// One transported scalar with boundary conditions (thermal.conf, moisture.conf).
// Boundary types use ELMM's numbers: 3 periodic, 4 Dirichlet, 5 Neumann,
// 6 constant flux; anything else is a zero-gradient mirror.
struct ScalarFieldConfig {
  bool enabled = false;
  std::array<int, 6> btype{0, 0, 0, 0, 0, 0};
  std::array<real, 6> side{0, 0, 0, 0, 0, 0};
  ScalarProfileConfig profile;
};

// area_sources.conf (areasources.f90): a constant total release rate spread
// uniformly over the first fluid cells above the floor inside a circle.
struct AreaSourceConfig {
  int scalar = 1;  // 1-based scalar_number
  real flux = 0;   // total amount per unit time
  real xc = 0, yc = 0, r = 0;
};

// obstacles.conf (get_obstacles): solid bodies. Only obstacle_file(file=...) with an
// OFF polyhedron is ported; ELMM ignores roughness or fluxes given there (smooth walls).
struct ObstacleConfig {
  std::string file;  // path of the OFF file (relative paths: relative to the case directory)
};

// profiles.conf (vertical_profiles.f90)
struct ProfilesConfig {  // ProfileSwitches defaults (in working precision)
  bool enabled = false;
  real average_start = 0, average_end = -1;
  real instant_start = 0, instant_end = -1, instant_interval = std::numeric_limits<real>::max();
  real running_start = 0, running_end = -1, running_interval = std::numeric_limits<real>::max();
};

struct StgConfig {  // synthetic turbulence generator (turbinlet.f90)
  bool enabled = false;
  int profile = 1;  // 1 constant, 2 log, 3 power, 4 file
  real u_star = 0, stress_gradient = 0;
  real U_ref = -1, z_ref = -1, z0 = -1, power_exponent = -1;
  real T_lag = 1, L_y = 1, L_z = 1;
  std::array<real, 6> stress{1, 1, 1, 0, 0, 0};  // relative stress: uu vv ww uv uw vw
  std::array<real, 3> Uinlet_vec{0, 0, 0};
  real Uinlet = -1;
  int direction = 1;
};

struct TimeSteppingConfig {
  bool variable = true;
  long max_steps = 1L << 30;
  real CFL = real(0.3);
  real CFL_max = 0;
  bool enable_CFL_check = false;
  std::array<real, 3> U_max{0, 0, 0}, U_min{0, 0, 0}, U_scaling{0, 0, 0};
  real dt_constant = 0;
  real dt_min = 0, dt_max = 0;  // as given; EffectiveConfig::derive fills in those not given
  real start_time = 0, end_time = 0;  // in the working precision, as ELMM keeps times
  // wall-clock seconds allowed for the time steps (no limit if infinite), checked every
  // check_period steps; the run then stops and writes its outputs (main.f90)
  double clock_time_limit = std::numeric_limits<double>::infinity();
  long check_period = 100;
};

struct FrameFlags {  // vtkframes.f90 TFrameFlags defaults
  int U = 1, vorticity = 0, Pr = 0, lambda2 = 0;
  int temperature = 1, moisture = 1;
  int scalars = 1, sumscalars = 0;  // passive scalars one by one, or else their sum
};

struct FrameDomainConfig {
  std::string label;
  int dimension = 2;
  int direction = 3;  // 1 x, 2 y, 3 z
  real position = 0;
  real start = 0, end = 0;
  long nframes = 0;
  FrameFlags flags;
};

struct OutputConfig {  // outputs.f90 `store` defaults
  int U = 1, V = 1, W = 1;
  int out = 1, avg = 1;
  int out_U = 1, out_Pr = 1, out_Prtype = 0, out_viscosity = 0, out_divergence = 0;
  int out_temperature = 1, out_moisture = 1;
  int avg_U = 1, avg_Pr = 1, avg_Prtype = 1, avg_UU_prime = 0;
  int avg_temperature = 1, avg_moisture = 1;
  int ustar = 1, tstar = 1, mstar = 1;
  // passive scalars (reset to 0 by ReadConfiguration without scalars.conf)
  int scalars = 1, scalars_avg = 1, scalars_variance = 0, avg_flux_scalar = 0, scalsum_time = 1;
};

struct Config {
  std::string case_dir = ".";

  // main.conf
  int advection_method = 4;
  int limiter_type = 0;
  real limiter_parameter = 0;
  int steady = 0;
  int task_type = 0;
  int initcondsfromfile = 0;
  real timeavg1 = 0, timeavg2 = 0;
  real Re = 0;
  real molecular_viscosity = 0;
  int discretization_order = 2;  // only settable on the ELMM command line / cmd.conf
  bool explicit_diffusion = true;

  // grid.conf
  real x0 = 0, y0 = 0, z0 = 0, lx = 1, ly = 1, lz = 1;
  int nx = 1, ny = 1, nz = 1;

  // large_scale.conf
  real coriolis = 0, pr_gradient_x = 0, pr_gradient_y = 0, subsidence_gradient = 0;

  // les.conf
  SgsModel sgs = SgsModel::None;
  real C_sigma = real(1.04), C_smagorinsky = real(0.122), C_vreman = real(0.041), C_mts = real(0.05),
       C_wale = real(0.58);
  int filtertype = 0;
  int wallmodeltype = 0;

  // boundconds.conf
  std::array<BcType, 6> btype{};
  std::array<real, 6> z0_side{0, 0, 0, 0, 0, 0};
  StgConfig stg;
  InletType inlet_type = InletType::Zero;  // initial velocity profile (ic(...)); zero-initialised in ELMM without ic()
  // ELMM's module Uinlet: |Uinlet| of ic() or of a generator's stg=(...), whichever sets it first in
  // boundconds.conf (get_ic, get_stg_properties); < 0 if none does (StgConfig holds the same value)
  real Uinlet = -1;
  real windangle = 0;  // cmd.conf, degrees

  // thermal.conf, moisture.conf
  bool enable_buoyancy = false, enable_moisture = false;
  real Prandtl = real(0.7), grav_acc = real(9.81), temperature_ref = 295, moisture_ref = real(0.001);
  ScalarFieldConfig temperature, moisture;
  real molecular_diffusivity = 0;

  // scalars.conf: passive scalars sharing one set of boundary conditions
  int num_scalars = 0;
  ScalarFieldConfig passive;
  std::vector<AreaSourceConfig> area_sources;

  // obstacles.conf
  std::vector<ObstacleConfig> obstacles;
  // obstacles_bbox(xmin=..., ...): cells outside it are not tested (W, E, S, N, B, T)
  std::array<real, 6> obstacles_bbox{-std::numeric_limits<real>::max() / 2, std::numeric_limits<real>::max(),
                                     -std::numeric_limits<real>::max() / 2, std::numeric_limits<real>::max(),
                                     -std::numeric_limits<real>::max() / 2, std::numeric_limits<real>::max()};

  // geostrophic_wind_profile.conf / pressure_gradient_profile.conf: rows of (z, a, b)
  std::vector<std::array<real, 3>> geostrophic_profile, pr_gradient_profile;

  // pressure_solution.conf
  real bottom_pressure = 0;
  // pressure_solution(correct_mass_flux_west=..., ...): spread the net boundary flux over these sides
  std::array<bool, 6> correct_mass_flux{false, false, false, false, false, false};

  ProfilesConfig profiles;

  TimeSteppingConfig ts;
  std::vector<FrameDomainConfig> frames;
  OutputConfig out;

  [[nodiscard]] bool averaging() const { return timeavg2 >= timeavg1 && timeavg2 > 0; }
  [[nodiscard]] bool has_scalars() const { return enable_buoyancy || enable_moisture || num_scalars > 0; }

  // Reads the case directory. Throws on parse errors or unsupported features.
  static Config load(const std::string& dir);
  void print_summary() const;  // without the time stepping (EffectiveConfig::print_summary adds it)
};

}  // namespace elmm
