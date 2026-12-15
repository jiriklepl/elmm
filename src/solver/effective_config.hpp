#pragma once

// The effective configuration (GLOSSARY.md): everything a case runs with once ELMM's
// defaults, its derived values and the command-line overrides are applied. It is
// derived once, on the host, from the parsed Config. The solver allocates and uploads
// what it describes; the initial conditions and the outputs read it instead of the raw
// Config, so that each derived value has one definition.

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
  bool stg_dt_aliased = true;  // time step used for the initial STG planes (see initial_conditions.cpp)
  long max_steps = -1;         // override time_stepping%max_number_of_time_steps
  double end_time = -1;        // override time_stepping%end_time
  bool use_graphs = true;      // capture whole time steps as CUDA graphs
  bool quiet = false;          // suppress per-step console lines
  bool write_outputs = true;
  bool profile = false;  // time each kernel of every step on the device (slower; see StepProfiler)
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

  // Physics constants (no device pointers: the solver sets those) and the imposed pressure
  // gradient, whose profiles the solver uploads.
  PhysicsParams physics;
  PressureGradient pressure_gradient;

  // Transported scalars: temperature (kind 0) and moisture (1) when enabled, then passive
  // scalar l (kind 2 + l). Their boundary specs have no device pointers.
  std::vector<int> scalar_kind;
  std::vector<ScalarSpec> scalar_spec;
  // Temperature and moisture behind a turbulent inlet with a Dirichlet western side take the
  // initial profile per level (TempIn, MoistIn) as their side value.
  std::vector<bool> scalar_inlet_profile;
  bool tdiff_dynamic = false;  // ComputeTDiff runs every stage (with buoyancy); frozen otherwise

  // Outputs
  bool averaging = false;     // time averages over the averaging window
  bool scalar_stats = false;  // passive-scalar statistics (they read the ghost cells at the step end)
  bool profiles = false;      // vertical profiles (profiles.conf)
  real tke_width = 0;         // Ck * filter width (AddSubgridStresses, StressProfiles)
  GroundFluxes ground_mean;   // mean flux of the bottom wall points (tflux.unf, mflux.unf)
  GroundFluxes ground_sum;    // the same summed in ELMM's order over the bottom U/V points (profiles)
  // Capacities of the rings the device fills during a batch: time-series samples and
  // instantaneous profiles (one per step, plus the initial state and one spare), frames.
  int series_capacity = 0;
  int profile_capacity = 0;
  std::vector<int> frame_capacity;

  // Applies `o` to `c`, works out the derived values and checks what only they reveal.
  // Throws on a configuration outside the supported subset.
  static EffectiveConfig derive(Config c, const RunOptions& o);
  void print_summary() const;
};

}  // namespace elmm
