#pragma once

// Host-callable launchers of all simulation kernels. Every kernel reads the
// device-resident StepState and returns immediately once the run has stopped,
// so complete time steps can be replayed as CUDA graphs without host checks.

#include <cuda_runtime.h>

#include "core/grid.hpp"
#include "physics/state.hpp"

namespace elmm {

struct Vel {
  real* u;
  real* v;
  real* w;
};
struct CVel {
  const real* u;
  const real* v;
  const real* w;
  CVel() = default;
  CVel(const real* a, const real* b, const real* c) : u(a), v(b), w(c) {}
  CVel(const Vel& x) : u(x.u), v(x.v), w(x.w) {}  // NOLINT(implicit)
};

struct PhysicsParams {
  real nu_mol = 0;
  real sgs_C = 0;    // (C_sigma * filter width)^2, 0 = no subgrid model
  int filter = 0;    // explicit filtering of the advection term (Filter3ord)
  real coriolis = 0;
  real pr_grad_x = 0, pr_grad_y = 0;  // imposed mean pressure gradients (kinematic)
  real wm_dist_uv_bottom = 0, wm_dist_uv_top = 0;  // distance of first U/V point from the wall
  real wm_z0_bottom = 0, wm_z0_top = 0;
};

// Wall-model state on the z walls: 4 planes of nx*ny values:
// 0 = U bottom, 1 = U top, 2 = V bottom, 3 = V top.
struct WallModel {
  real* ustar;  // persistent friction velocity (initial guess of the next solve)
  real* flux;   // wall stress flux added to the momentum tendency
  int nxy;
};

struct FrameDesc {
  int direction;  // 1 x, 2 y, 3 z (normal of the slice)
  int index;      // cell index of the slice
  int capacity;   // ring capacity (frames)
  real* data;     // capacity * 4 * plane values: p, then (u,v,w) interleaved
  double* times;  // capacity
};

struct FrameSet {
  int n = 0;
  FrameDesc f[kMaxFrameDomains];
};

// ---- time stepping control --------------------------------------------------
void launch_begin_step(StepState* st, cudaStream_t s);
// Advances time (if `advance`), decides outputs / stop conditions, records the
// time-series sample (wall-model u*) and the pressure reference for outputs.
void launch_end_step(const GridParams& gp, const real* pr, const WallModel& wm, StepState* st, TimeSeriesSample* ts,
                     int ts_capacity, const FrameSet& frames, bool advance, cudaStream_t s);

// ---- momentum ---------------------------------------------------------------
// Fused stage prologue: sigma viscosity (+ BoundViscosity), wall-model fluxes and,
// optionally, the 4th-order advection tendency (with ghosts) and the CFL-based
// time-step length (stage 1). All only need the stage-start velocity.
void launch_stage_prologue(const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv, real* nu, WallModel wm,
                           bool advection, bool time_step, StepState* st, cudaStream_t s);
void launch_filter_xy(const GridParams& gp, CVel adv, Vel filtered, const StepState* st, cudaStream_t s);

struct MomentumArgs {
  CVel u;          // velocity at the stage start (with ghosts)
  CVel adv;        // advection tendency (with ghosts, for the z-filter halo)
  CVel adv_xy;     // xy-filtered advection tendency (interior)
  const real* nu;  // viscosity (with 1 ghost layer)
  const real* pr;  // pressure
  WallModel wm;
  Vel tend;        // in: tendency of the previous stage, out: tendency of this stage
  Vel u_new;       // out: new velocity (before projection), with ghosts
};
void launch_momentum(const GridParams& gp, const PhysicsParams& pp, const MomentumArgs& a, int stage,
                     const StepState* st, cudaStream_t s);

// ---- pressure ---------------------------------------------------------------
// stage 1..3: dt2 = 2*alpha(stage)*dt; stage 0: dt2 = 1 (initial projection)
void launch_divergence(const GridParams& gp, CVel u, real* rhs, int stage, const StepState* st, cudaStream_t s);
void launch_projection(const GridParams& gp, Vel u, real* pr, const real* phi, int stage, bool velocity_ghosts,
                       const StepState* st, cudaStream_t s);

// ---- helpers ----------------------------------------------------------------
void launch_fill_velocity_ghosts(const GridParams& gp, Vel u, cudaStream_t s);
void launch_fill_scalar(real* f, long n, real value, cudaStream_t s);

// ---- outputs ----------------------------------------------------------------
void launch_accumulate_averages(const GridParams& gp, CVel u, const real* pr, Vel avg, real* pr_avg,
                                const StepState* st, cudaStream_t s);
void launch_frames(const GridParams& gp, CVel u, const real* pr, const FrameSet& frames, const StepState* st,
                   cudaStream_t s);

}  // namespace elmm
