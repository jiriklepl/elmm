#pragma once

#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"

namespace elmm {

struct InitialVelocity {
  std::vector<real> U, V, W;  // full fields in the common Layout (ghosts zero)
  real stg_dt = 0;            // time step used to advance the generator between planes
};

// Turbulent initial conditions (initial.f90 InitialConditions, TurbulentInletType):
// consecutive time samples of the synthetic turbulence generator are laid out as
// successive x-planes of the domain (Taylor's frozen-turbulence hypothesis).
//
// `dt_aliased` selects the generator time step. ELMM passes `time_stepping%dt`
// both as the dummy argument `dt` and as the actual STG time step, so with
// visible aliasing the step is hypot(dx,dy)/U_scale; without it, dt_min.
InitialVelocity make_initial_velocity(const Config& c, const HostGrid& g, int rng_threads, bool dt_aliased);

}  // namespace elmm
