#pragma once

#include <memory>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "init/stg.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

struct InitialFields {
  std::vector<real> U, V, W;  // full fields in the common Layout (ghosts zero)
  std::vector<real> T, Q;     // temperature / moisture (empty when disabled); ghosts are filled later
  std::vector<real> Pr;       // initial pressure: hydrostatic with buoyancy, otherwise empty (zero)
  std::vector<real> T_inlet, Q_inlet;  // their undisturbed profiles per level 1..nz (TempIn, MoistIn)
  real stg_dt = 0;            // time step used to advance the generator between planes
  // time_stepping%dt as InitialConditions leaves it: the step length the outputs at the start
  // time see (OutTStep before the time loop weighs the time averages with it)
  real dt = 0;
  double top_pressure = 0;    // InitHydrostaticPressure's reference at the top (printed only)
};

// Initial conditions (initial.f90 InitialConditions):
//  - turbulent inlet type: consecutive time samples of the synthetic turbulence
//    generator are laid out as successive x-planes of the domain (Taylor's
//    frozen-turbulence hypothesis);
//  - otherwise the inlet profile (zero, constant, shear, parabolic, geostrophic)
//    fills every x-plane;
//  - temperature and moisture follow their piecewise-linear profiles with
//    optional random perturbations (InitScalarProfile, InitScalar);
//  - with buoyancy, the pressure starts hydrostatic (InitHydrostaticPressure).
//
// `rng_threads` emulates the random streams of an ELMM run with that many
// OpenMP threads. `dt_aliased` selects the model of the time step (README quirk 3): ELMM
// passes `time_stepping%dt` both as the dummy argument `dt` and to the turbulence
// generator. With gfortran's aliasing (true) the generator steps with
// min(hypot(dx,dy)/U_scale, initial dummy value); without it (false) with dt_min. Both
// give InitialFields::dt, the value time_stepping%dt holds afterwards.
// With `keep`, the generator of a turbulent initial field is handed over in the state the
// time loop continues from (the turbulent inlet boundary).
InitialFields make_initial_fields(const EffectiveConfig& e, int rng_threads, bool dt_aliased,
                                  std::unique_ptr<SyntheticTurbulenceGenerator>* keep = nullptr);

}  // namespace elmm
