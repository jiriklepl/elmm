// The kernels at the begin and the end of a step (they apply the step clock,
// physics/step_clock.hpp) and the per-step output accumulation (outputs.f90 OutTStep) on
// the device. The time-step length itself is computed in the fused stage-prologue kernel
// (step_device.cuh).

#include <algorithm>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"
#include "physics/state.hpp"
#include "physics/step_clock.hpp"

namespace elmm {

namespace {

__global__ void begin_step_kernel(StepState* st) {
  st->active = st->stop ? 0 : 1;
  st->cfl_max = 0;
  st->nan_flag = 0;
  st->blocks_done = 0;
}

// Thread 0: advance time, decide outputs, stop conditions. Whole block: the
// time-series sample (GroundUstarUVW: mean u* over bottom U and V wall points)
// and the pressure reference (mean of Pr over the top layer).
__global__ void end_step_kernel(GridParams gp, const real* __restrict__ pr, WallModel wm, StepState* st,
                                TimeSeriesSample* ts, int ts_capacity, FrameSet frames, bool advance,
                                const real* __restrict__ ob_ustar, const int* __restrict__ ob_ground, int n_ob_ground,
                                const int* __restrict__ ob_ground_pr, int n_ob_ground_pr) {
  if (!st->active) return;
  if (advance && threadIdx.x == 0) {
    const real t0 = st->time;
    step_clock::advance(*st);
    TimeSeriesSample& s = ts[st->ts_count % ts_capacity];
    s.step = st->step;
    s.time = st->time;
    s.time0 = t0;
    s.dt = st->dt;
    for (int f = 0; f < st->n_frames; ++f)
      if (st->frame_trigger[f]) frames.f[f].times[st->frame_number[f] % frames.f[f].capacity] = st->time;
  }
  if (threadIdx.x == 0) step_clock::decide_profile(*st);
  // reductions (independent of the time advance above)
  const Layout& L = gp.L;
  const int nxy = gp.nx * gp.ny;
  // GroundUstarUVW: mean u* of all U and V wall-model points in the first level
  // (bottom wall, and the bottom row of the y walls); GroundUstar: scalar points
  const bool ground = gp.wm_bottom || gp.wm_south || gp.wm_north;
  real us = 0, usp = 0, ps = 0;
  for (int t = threadIdx.x; t < nxy; t += blockDim.x) {
    const int i = t % gp.nx + 1, j = t / gp.nx + 1;
    if (gp.wm_bottom) {
      if (i <= gp.Un[0] && j <= gp.Un[1]) us += wm.ustar[0 * wm.nxy + t];
      if (i <= gp.Vn[0] && j <= gp.Vn[1]) us += wm.ustar[2 * wm.nxy + t];
      usp += wm.ustar[4 * wm.nxy + t];
    }
    ps += pr[L(i, j, gp.nz)];
  }
  for (int t = threadIdx.x; t < gp.nx; t += blockDim.x) {  // k = 1 row of the y-wall planes
    const int i = t + 1;
    for (int side = 0; side < 2; ++side) {
      if (side == 0 ? !gp.wm_south : !gp.wm_north) continue;
      if (i <= gp.Un[0]) us += wm.ustar_y[(0 + side) * wm.nxz + t];
      if (i <= gp.Vn[0]) us += wm.ustar_y[(2 + side) * wm.nxz + t];
    }
  }
  for (int t = threadIdx.x; t < n_ob_ground; t += blockDim.x) us += ob_ustar[ob_ground[t]];  // general points
  for (int t = threadIdx.x; t < n_ob_ground_pr; t += blockDim.x) usp += ob_ustar[ob_ground_pr[t]];
  us = block_reduce_sum(us);
  usp = block_reduce_sum(usp);
  ps = block_reduce_sum(ps);
  if (threadIdx.x == 0) {
    TimeSeriesSample& smp = ts[st->ts_count % ts_capacity];
    const int n_us = (gp.wm_bottom ? gp.Un[0] * gp.Un[1] + gp.Vn[0] * gp.Vn[1] : 0) +
                     (int(gp.wm_south) + int(gp.wm_north)) * (gp.Un[0] + gp.Vn[0]) + n_ob_ground;
    smp.ustar = (ground || n_ob_ground > 0) ? us / real(n_us) : real(0);
    smp.ustar_pr = n_ob_ground_pr > 0 ? usp / real(n_ob_ground_pr) : (gp.wm_bottom ? usp / real(nxy) : real(0));
    st->ts_count += 1;
    st->pr_ref = ps / real(nxy);
  }
}

__global__ void accumulate_averages_kernel(long n, const real* __restrict__ U, const real* __restrict__ V,
                                           const real* __restrict__ W, const real* __restrict__ pr,
                                           const real* __restrict__ T, const real* __restrict__ Q,
                                           real* __restrict__ Ua, real* __restrict__ Va, real* __restrict__ Wa,
                                           real* __restrict__ pra, real* __restrict__ Ta, real* __restrict__ Qa,
                                           const StepState* st) {
  if (!st->active) return;
  const real w = st->avg_weight;
  if (!(w > 0)) return;
  const real ref = st->pr_ref;
  for (long id = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; id < n;
       id += static_cast<long>(gridDim.x) * blockDim.x) {
    Ua[id] = Ua[id] + U[id] * w;
    Va[id] = Va[id] + V[id] * w;
    Wa[id] = Wa[id] + W[id] * w;
    pra[id] = pra[id] + (pr[id] - ref) * w;
    if (Ta) Ta[id] = Ta[id] + T[id] * w;
    if (Qa) Qa[id] = Qa[id] + Q[id] * w;
  }
}

__global__ void frames_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                              const real* __restrict__ W, const real* __restrict__ pr, const real* __restrict__ T,
                              const real* __restrict__ Q, FrameSet frames, const StepState* st) {
  if (!st->active) return;
  const int f = blockIdx.y;
  if (!st->frame_trigger[f]) return;
  const FrameDesc d = frames.f[f];
  const int na = d.direction == 1 ? gp.ny : gp.nx;
  const int nb = d.direction == 3 ? gp.ny : gp.nz;
  const int np = na * nb;
  const long slot = st->frame_number[f] % d.capacity;
  real* out = d.data + slot * long(d.nvalues) * np;
  real* outT = out + long(d.temperature_plane()) * np;
  real* outQ = out + long(d.moisture_plane()) * np;
  real* outU = out + long(d.velocity_plane()) * np;
  const real ref = st->pr_ref;
  const Layout& L = gp.L;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < np; t += gridDim.x * blockDim.x) {
    const int a = t % na + 1, b = t / na + 1;
    const int i = d.direction == 1 ? d.index : a;
    const int j = d.direction == 1 ? a : (d.direction == 2 ? d.index : b);
    const int k = d.direction == 3 ? d.index : b;
    const bool solid = frames.solid && frames.solid[L(i, j, k)];
    out[t] = pr[L(i, j, k)] - ref;
    if (d.temperature) outT[t] = solid ? frames.temperature_ref : T[L(i, j, k)];
    if (d.moisture) outQ[t] = solid ? frames.moisture_ref : Q[L(i, j, k)];
    outU[3 * t + 0] = solid ? real(0) : (U[L(i, j, k)] + U[L(i - 1, j, k)]) / real(2);
    outU[3 * t + 1] = solid ? real(0) : (V[L(i, j, k)] + V[L(i, j - 1, k)]) / real(2);
    outU[3 * t + 2] = solid ? real(0) : (W[L(i, j, k)] + W[L(i, j, k - 1)]) / real(2);
  }
}

// Passive scalar l of the triggered frames, or its part of the sum of the scalars.
__global__ void frame_scalar_kernel(GridParams gp, const real* __restrict__ S, int l, FrameSet frames,
                                    const StepState* st) {
  if (!st->active) return;
  const int f = blockIdx.y;
  if (!st->frame_trigger[f]) return;
  const FrameDesc d = frames.f[f];
  if (d.nscal == 0) return;
  const int na = d.direction == 1 ? gp.ny : gp.nx;
  const int nb = d.direction == 3 ? gp.ny : gp.nz;
  const int np = na * nb;
  const long slot = st->frame_number[f] % d.capacity;
  real* out = d.data + slot * long(d.nvalues) * np + long(d.scalar_plane(l)) * np;
  const Layout& L = gp.L;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < np; t += gridDim.x * blockDim.x) {
    const int a = t % na + 1, b = t / na + 1;
    const int i = d.direction == 1 ? d.index : a;
    const int j = d.direction == 1 ? a : (d.direction == 2 ? d.index : b);
    const int k = d.direction == 3 ? d.index : b;
    const real v = frames.solid && frames.solid[L(i, j, k)] ? real(0) : S[L(i, j, k)];
    out[t] = d.sum && l > 0 ? out[t] + v : v;
  }
}

}  // namespace

void launch_begin_step(StepState* st, cudaStream_t s) {
  begin_step_kernel<<<1, 1, 0, s>>>(st);
  cuda_check_launch();
}

void launch_end_step(const GridParams& gp, const real* pr, const WallModel& wm, StepState* st, TimeSeriesSample* ts,
                     int ts_capacity, const FrameSet& frames, bool advance, cudaStream_t s, const ObstacleDev* ob) {
  const bool og = ob && ob->enabled;
  end_step_kernel<<<1, 1024, 0, s>>>(gp, pr, wm, st, ts, ts_capacity, frames, advance, og ? ob->wall_ustar : nullptr,
                                     og ? ob->ground : nullptr, og ? ob->n_ground : 0, og ? ob->ground_pr : nullptr,
                                     og ? ob->n_ground_pr : 0);
  cuda_check_launch();
}

void launch_accumulate_averages(const GridParams& gp, CVel u, const real* pr, const real* const scalars[2], Vel avg,
                                real* pr_avg, real* const scalar_avg[2], const StepState* st, cudaStream_t s) {
  const int b = 256;
  const int g = std::min(div_up(gp.L.size, b), 4096);
  accumulate_averages_kernel<<<g, b, 0, s>>>(gp.L.size, u.u, u.v, u.w, pr, scalars[0], scalars[1], avg.u, avg.v, avg.w,
                                             pr_avg, scalar_avg[0], scalar_avg[1], st);
  cuda_check_launch();
}

void launch_frames(const GridParams& gp, CVel u, const real* pr, const real* temperature, const real* moisture,
                   const FrameSet& frames, const StepState* st, cudaStream_t s) {
  if (frames.n == 0) return;
  frames_kernel<<<dim3(32, frames.n), 256, 0, s>>>(gp, u.u, u.v, u.w, pr, temperature, moisture, frames, st);
  cuda_check_launch();
}

void launch_frame_scalar(const GridParams& gp, const real* scalar, int l, const FrameSet& frames, const StepState* st,
                         cudaStream_t s) {
  if (frames.n == 0) return;
  frame_scalar_kernel<<<dim3(32, frames.n), 256, 0, s>>>(gp, scalar, l, frames, st);
  cuda_check_launch();
}

}  // namespace elmm
