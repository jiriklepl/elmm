#pragma once

// The effective configuration (GLOSSARY.md): everything a case runs with once ELMM's
// defaults, its derived values and the command-line overrides are applied. It is
// derived once, on the host, from the parsed Config. The solver allocates and uploads
// what it describes; the initial conditions and the outputs read it instead of the raw
// Config, so that each derived value has one definition.

#include <cstddef>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "geometry/obstacles.hpp"
#include "physics/kernels.hpp"
#include "solver/forcing.hpp"

namespace elmm {

struct RunOptions {
  std::string output_dir = "output/";
  int batch = 64;              // time steps per host synchronisation
  int rng_threads = 1;         // emulate ELMM's random streams of OMP_NUM_THREADS threads
  // the model of the initial generator's time step and of the time step InitialConditions
  // leaves (README quirk 3)
  bool stg_dt_aliased = true;
  long max_steps = -1;         // override time_stepping%max_number_of_time_steps
  double end_time = -1;        // override time_stepping%end_time
  bool use_graphs = true;      // capture whole time steps as CUDA graphs
  bool quiet = false;          // suppress per-step console lines
  bool write_outputs = true;
  bool profile = false;  // time the kernel groups of a sampled step on the device (slower; see StepProfiler)
};

// Surface fluxes of the bottom wall points (GroundTFlux, GroundMFlux).
struct GroundFluxes {
  real tflux = 0, mflux = 0;
};

struct EffectiveConfig {
  Config c;               // as parsed
  TimeSteppingConfig ts;  // c.ts with the overrides of RunOptions and the derived dt_min and dt_max
  int batch = 1;          // time steps per batch (RunOptions::batch, at least 1)

  // The grid. With obstacles, with wall-model walls in x, or with wall-model walls in y and
  // scalars, every wall-model point is a general one (the obstacle set-up holds them, also
  // those of the other domain walls), and the plane-based wall models of grid.p are off.
  HostGrid grid;
  bool general_walls = false;
  ObstacleSetup obstacles;  // with general walls; empty otherwise
  double obstacle_seconds = 0;
  // The scalar immersed-boundary points (obstacles.scalfl) in dependency levels: ELMM updates
  // their viscosity in list order, in place, so a point that reads another one after its
  // update runs in a later level (README quirk 19). A level per point; at most
  // kMaxScalarIbLevels levels.
  std::vector<int> scalar_ib_level;
  int n_scalar_ib_levels = 0;

  // Physics constants (no device pointers: the solver sets those) and the imposed pressure
  // gradient, whose input profiles the solver uploads.
  PhysicsParams physics;
  PressureGradient pressure_gradient;
  real filter_width = 0;  // the subgrid filter width: (dx dy dz)^(1/3), doubled by the explicit filter

  // Transported scalars: temperature (kind 0) and moisture (1) when enabled, then passive
  // scalar l (kind 2 + l). Their boundary specs have no device pointers.
  std::vector<int> scalar_kind;
  std::vector<ScalarSpec> scalar_spec;
  // Temperature and moisture behind a turbulent inlet with a Dirichlet western side take the
  // initial profile per level (TempIn, MoistIn) as their side value.
  std::vector<bool> scalar_inlet_profile;
  bool tdiff_dynamic = false;  // ComputeTDiff runs every stage (with buoyancy); frozen otherwise
  // Area sources (InitAreaSources), per scalar: the release per unit volume of each column's
  // source cell (nx * ny), or empty; the level of that cell, the first fluid cell from below
  // (0: the top cell of the column is solid); the area sources that contain no cell centre.
  std::vector<std::vector<real>> area_source;
  std::vector<int> area_source_level;
  std::vector<int> empty_area_sources;  // indices into c.area_sources
  // the index among the transported scalars of the scalar of `kind`, or -1
  [[nodiscard]] int scalar_index(int kind) const {
    for (std::size_t q = 0; q < scalar_kind.size(); ++q)
      if (scalar_kind[q] == kind) return int(q);
    return -1;
  }

  // Outputs
  bool averaging = false;     // time averages over the averaging window
  bool scalar_stats = false;  // passive-scalar statistics (they read the ghost cells at the step end)
  bool stresses = false;      // avg_UU_prime: second moments and subgrid stresses
  bool scalar_sums = false;   // scalsum_time: volume integrals of the passive scalars
  // per scalar: time average, variance (passive), mean fluxes (passive)
  std::vector<bool> scalar_average, scalar_variance, scalar_fluxes;
  bool profiles = false;  // vertical profiles (profiles.conf)
  // Profile windows clipped to the run (AllocateOutputs): average_profiles (`running` 0), then
  // running_average_profiles number `running`; and the schedule of the instantaneous profiles.
  struct ProfileWindow {
    real start = 0, end = 0;
    int running = 0;
  };
  std::vector<ProfileWindow> profile_windows;
  struct {
    bool enabled = false;
    real start = 0, end = 0, interval = 0;
  } instant_profiles;
  real tke_width = 0;  // Ck * filter width (AddSubgridStresses, StressProfiles)
  GroundFluxes ground_mean;   // mean flux of the bottom wall points (tflux.unf, mflux.unf)
  GroundFluxes ground_sum;    // the same summed in ELMM's order over the bottom U/V points (profiles)
  // Capacities of the rings the device fills during a batch: time-series samples and
  // instantaneous profiles (one per step, plus the initial state and one spare), frames.
  int series_capacity = 0;
  int profile_capacity = 0;
  std::vector<int> frame_capacity;
  int inlet_capacity = 0;  // steps of normal deviates of the turbulent inlet (one batch)

  // Applies `o` to `c`, works out the derived values and checks what only they reveal.
  // Throws on a configuration outside the supported subset.
  static EffectiveConfig derive(Config c, const RunOptions& o);
  void print_summary() const;
};

}  // namespace elmm
