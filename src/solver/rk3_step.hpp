#pragma once

// The RK3 step (GLOSSARY.md: Step, Stage) on the device: ELMM's TMarchRK3. Each of the three
// stages runs the prologue (subgrid model, wall model, advection, and before the first stage
// the time-step length), the immersed boundaries, the filtered momentum update, the scalar
// update and the projection, and completes the ghost cells in the order ELMM's BoundUVW
// calls imply. The mode (obstacles, turbulent inlet, explicit filter, scalars, solid cells,
// mass-flux correction) is fixed when the step is built, so that every launch of a step is a
// node of its CUDA graph.

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>

#include "core/grid.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/poisson.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"
#include "solver/turbulent_inlet.hpp"

namespace elmm {

// The solver's fields a step reads and writes.
struct Rk3Fields {
  Vel u[2];                     // velocity ping-pong: a step of parity p goes from u[p] to u[1 - p]
  Vel adv, adv_filtered, tend;  // advection tendency (with ghosts), its xy-filtered form, the RK tendency
  real* pr = nullptr;
  real* phi = nullptr;  // pressure correction
  real* rhs = nullptr;  // divergence, the right-hand side of the Poisson equation
  real* nu = nullptr;
  real* tdiff = nullptr;  // turbulent diffusivity, or nullptr without scalars
  WallModel wm;
  const ObstacleDev* ob = nullptr;  // immersed boundaries and general wall points (ob->enabled)
  ScalarFields scalars[2];          // the scalars of buffer b in `in`, those of 1 - b in `out`
  const int* solids = nullptr;      // interior solid cells, whose temperature and moisture are reset
  int n_solids = 0;
  const TurbulentInlet* inlet = nullptr;
};

class Rk3Step {
 public:
  // `gp`, `pp` and `poisson` are the solver's, read at every launch.
  Rk3Step(const EffectiveConfig& e, const GridParams& gp, const PhysicsParams& pp, PoissonSolver& poisson, Rk3Fields f);
  // Called after each group of launches with its label (the kernel timings of --profile); may be empty.
  using Marker = std::function<void(const char*)>;
  // Enqueues the step from the velocity and scalars of buffer `parity` to those of the other
  // buffer on `s`, also during the capture of a CUDA graph.
  void enqueue(int parity, StepState* st, cudaStream_t s, const Marker& mark) const;

 private:
  [[nodiscard]] real* scalar(int buffer, int index) const {
    return index < 0 ? nullptr : f_.scalars[buffer].in[std::size_t(index)];
  }

  const GridParams& gp_;
  const PhysicsParams& pp_;
  PoissonSolver& poisson_;
  Rk3Fields f_;
  // the mode
  bool obstacles_, inlet_, filter_, scalars_, tdiff_dynamic_;
  int temperature_, moisture_;  // their index among the scalars, or -1
  bool solids_;
  bool correct_west_, correct_east_;
  real moisture_ref_;
};

}  // namespace elmm
