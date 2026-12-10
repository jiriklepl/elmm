#pragma once

// Typed simulation configuration, read from an ELMM case directory.
//
// Only the subset of ELMM needed by the targeted cases is supported (see
// README.md, "Supported configuration subset"); anything else is rejected with a
// clear error message instead of being silently ignored.

#include <array>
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
  TurbulentInlet = 7,
  InletFromFile = 8,
  InletNoBackflow = 10,
  OutletNoBackflow = 11,
};

enum class SgsModel : int { None = 0, Smagorinsky = 1, Sigma = 2, Vreman = 3, SigmaStability = 4, MTS = 5, WALE = 6 };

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
  real dt_constant = 0, dt_min = 0, dt_max = 0;
  double start_time = 0, end_time = 0;
};

struct FrameFlags {  // vtkframes.f90 TFrameFlags defaults
  int U = 1, vorticity = 0, Pr = 0, lambda2 = 0;
};

struct FrameDomainConfig {
  std::string label;
  int dimension = 2;
  int direction = 3;  // 1 x, 2 y, 3 z
  real position = 0;
  double start = 0, end = 0;
  long nframes = 0;
  FrameFlags flags;
};

struct OutputConfig {  // outputs.f90 `store` defaults
  int U = 1, V = 1, W = 1;
  int out = 1, avg = 1;
  int out_U = 1, out_Pr = 1, out_Prtype = 0, out_viscosity = 0, out_divergence = 0;
  int avg_U = 1, avg_Pr = 1, avg_Prtype = 1, avg_UU_prime = 0;
  int ustar = 1;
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
  double timeavg1 = 0, timeavg2 = 0;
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
  real C_sigma = real(1.04), C_smagorinsky = real(0.122);
  int filtertype = 0;
  int wallmodeltype = 0;

  // boundconds.conf
  std::array<BcType, 6> btype{};
  std::array<real, 6> z0_side{0, 0, 0, 0, 0, 0};
  StgConfig stg;

  TimeSteppingConfig ts;
  std::vector<FrameDomainConfig> frames;
  OutputConfig out;

  bool averaging() const { return timeavg2 >= timeavg1 && timeavg2 > 0; }

  // Reads the case directory. Throws on parse errors or unsupported features.
  static Config load(const std::string& dir);
  void print_summary() const;
};

}  // namespace elmm
