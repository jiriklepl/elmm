#include "solver/rk3_step.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/poisson.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

namespace {
// the index of the scalar of `kind` among the transported ones, or -1
int scalar_index(const std::vector<int>& kinds, int kind) {
  for (std::size_t c = 0; c < kinds.size(); ++c)
    if (kinds[c] == kind) return int(c);
  return -1;
}
}  // namespace

Rk3Step::Rk3Step(const EffectiveConfig& e, const GridParams& gp, const PhysicsParams& pp, PoissonSolver& poisson,
                 Rk3Fields f)
    : gp_(gp),
      pp_(pp),
      poisson_(poisson),
      f_(std::move(f)),
      obstacles_(f_.ob && f_.ob->enabled),
      inlet_(f_.inlet != nullptr),
      filter_(pp_.filter != 0),
      scalars_(!e.scalar_kind.empty()),
      tdiff_dynamic_(e.tdiff_dynamic),
      temperature_(scalar_index(e.scalar_kind, 0)),
      moisture_(scalar_index(e.scalar_kind, 1)),
      solids_(f_.n_solids > 0 && (temperature_ >= 0 || moisture_ >= 0)),
      correct_west_(e.c.correct_mass_flux[West]),
      correct_east_(e.c.correct_mass_flux[East]),
      moisture_ref_(e.c.moisture_ref) {}

void Rk3Step::enqueue(int parity, StepState* st, cudaStream_t s, const Marker& mark) const {
  const auto marked = [&](const char* label) {
    if (mark) mark(label);
  };
  Vel in = f_.u[parity], out = f_.u[1 - parity];
  const Vel adv = f_.adv, advf = f_.adv_filtered, tend = f_.tend;
  real* const tdiff = tdiff_dynamic_ ? f_.tdiff : nullptr;
  int sc_in = parity;  // the scalar ping-pong buffers swap with the velocity
  launch_begin_step(st, s);
  // step_xc before TimeStepLength: the inlet planes of this step, from the previous step's length
  if (inlet_) launch_inlet_step(f_.inlet->device(), st, s);
  marked("begin_step");
  for (int stage = 1; stage <= 3; ++stage) {
    const ScalarFields& sf = f_.scalars[sc_in];
    // SubgridStresses + advection (+ TimeStepLength before the first stage)
    launch_stage_prologue(gp_, pp_, in, adv, f_.nu, tdiff, f_.wm, true, stage == 1, st, s);
    marked("prologue");
    if (obstacles_) {
      // after BoundViscosity, as in SubgridStresses
      launch_ib_viscosity(gp_, pp_, f_.nu, tdiff, *f_.ob, st, s);
      launch_wall_points(gp_, pp_, in, *f_.ob, st, s);
      marked("ib_wall");
    }
    if (scalars_) {
      launch_scalar_bounds(gp_, sf, st, s);  // BoundTemperature / BoundMoisture at the start of ScalarRK3
      marked("scalar_bounds");
    }
    // Convection (explicit filter) + OtherTerms
    if (filter_) {
      launch_replicate_ghosts(gp_, adv, st, s);  // BoundUVW(regime=2) on free-slip walls
      launch_filter_xy(gp_, adv, advf, st, s);
      marked("filter_xy");
    }
    MomentumArgs m{};
    m.u = in;
    m.temperature = scalar(sc_in, temperature_);
    m.moisture = scalar(sc_in, moisture_);
    m.adv = adv;
    m.adv_xy = advf;
    m.nu = f_.nu;
    m.pr = f_.pr;
    m.wm = f_.wm;
    m.ob = f_.ob;
    m.tend = tend;
    m.u_new = out;
    launch_momentum(gp_, pp_, m, stage, st, s);
    marked("momentum");
    if (scalars_) {
      launch_scalar_update(gp_, in, sf, stage, st, s);  // ScalarRK3
      marked("scalars");
    }
    // BoundUVW(U2): the forcing-point stencils may read any ghost layer; the inlet's ghost cells
    if (obstacles_ || inlet_) launch_replicate_ghosts(gp_, out, st, s);
    if (obstacles_) {
      launch_ib_apply(gp_, out, *f_.ob, true, st, s);  // IBMomentum(U2), BoundUVW(U2)
      if (inlet_) launch_replicate_ghosts(gp_, out, st, s);
      marked("ib_apply");
    }
    launch_boundary_flux_correction(gp_, out, inlet_ ? f_.inlet->partial() : nullptr, correct_west_, correct_east_, st,
                                    s);
    // PressureCorrection (with IBMassSources)
    launch_divergence(gp_, out, f_.rhs, stage, st, s, obstacles_ ? f_.ob->ib_faces : nullptr);
    marked("divergence");
    poisson_.solve(f_.phi, f_.rhs, s);
    marked("poisson");
    launch_projection(gp_, out, f_.pr, f_.phi, stage, true, st, s);
    launch_replicate_ghosts(gp_, out, st, s);
    marked("projection");
    std::swap(in, out);  // exchange_alloc(U, U2)
    sc_in = 1 - sc_in;
    if (obstacles_) {
      launch_ib_null(gp_, in, *f_.ob, st, s);  // NullInterior, BoundUVW, IBMomentum, BoundUVW
      launch_replicate_ghosts(gp_, in, st, s);
      launch_ib_apply(gp_, in, *f_.ob, true, st, s);
      launch_replicate_ghosts(gp_, in, st, s);
      marked("ib_apply");
    }
    if (solids_) {
      // ScalarRK3 after the stage: temperature of solid cells from their fluid neighbours (which
      // may be ghost cells of the updated field), moisture_ref in solid cells
      const ScalarFields& upd = f_.scalars[sc_in];
      launch_scalar_bounds(gp_, upd, st, s);
      if (real* T = scalar(sc_in, temperature_))
        launch_scalar_solids(gp_, T, upd.mask, f_.solids, f_.n_solids, 0, real(0), st, s);
      if (real* Q = scalar(sc_in, moisture_))
        launch_scalar_solids(gp_, Q, upd.mask, f_.solids, f_.n_solids, 1, moisture_ref_, st, s);
      marked("scalar_solids");
    }
  }
}

}  // namespace elmm
