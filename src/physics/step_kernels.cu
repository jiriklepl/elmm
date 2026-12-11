// Time-step control (main.f90 loop) and the per-step output accumulation
// (outputs.f90 OutTStep) on the device. The time-step length itself is
// computed in the fused stage-prologue kernel (step_device.cuh).

#include <cfloat>

#include "core/cuda_utils.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"

namespace elmm {

namespace {

__global__ void begin_step_kernel(StepState* st) {
  st->active = st->stop ? 0 : 1;
  st->cfl_max = 0;
  st->nan_flag = 0;
  st->blocks_done = 0;
}

__device__ double float_spacing(double x) {  // spacing() of a single-precision value
  const float f = static_cast<float>(x);
  return static_cast<double>(nextafterf(fabsf(f), FLT_MAX) - fabsf(f));
}

// Thread 0: advance time, decide outputs, stop conditions. Whole block: the
// time-series sample (GroundUstarUVW: mean u* over bottom U and V wall points)
// and the pressure reference (mean of Pr over the top layer).
__global__ void end_step_kernel(GridParams gp, const real* __restrict__ pr, WallModel wm, StepState* st,
                                TimeSeriesSample* ts, int ts_capacity, FrameSet frames, bool advance) {
  if (!st->active) return;
  if (advance && threadIdx.x == 0) {
    const double dt = st->dt;
    const double t0 = st->time;
    double t = t0 + dt;
    if (fabs(t - st->end_time) < 5 * float_spacing(st->end_time)) t = st->end_time;
    st->time = t;
    st->step += 1;

    TimeSeriesSample& s = ts[st->ts_count % ts_capacity];
    s.step = st->step;
    s.time = t;
    s.time0 = t0;
    s.dt = st->dt;

    // time averaging weight: the state represents [t-dt, t] clipped to [t1, t2]
    st->avg_weight = 0;
    if (st->averaging && t >= st->avg_t1 && t - dt < st->avg_t2) {
      const double t1 = st->avg_t1, t2 = st->avg_t2;
      const double w = fmin(fmin(dt, t - t1), fmin(t2 - (t - dt), t2 - t1)) / (t2 - t1);
      st->avg_weight = static_cast<real>(w);
    }

    // frames (frames_common.f90 TFrameBase_Save): at most one frame per step
    for (int f = 0; f < st->n_frames; ++f) {
      st->frame_trigger[f] = 0;
      const double start = st->frame_start[f], end = st->frame_end[f];
      const long n = st->frame_n[f];
      const double interval = n > 1 ? (end - start) / double(n - 1) : 0.0;
      const long next = st->frame_number[f] + 1;
      const bool due = n > 1 ? (t >= start && t <= end + interval && t >= start + double(next) * interval)
                             : (next == 0 && t >= start);
      if (due) {
        st->frame_trigger[f] = 1;
        st->frame_number[f] = next;
        frames.f[f].times[next % frames.f[f].capacity] = t;
      }
    }

    st->step_dt = dt;
    if (t >= st->end_time) {
      st->stop = 1;
      st->status = 1;
    } else if (st->step >= st->max_steps) {
      st->stop = 1;
      st->status = 2;
    } else if (st->step >= 3 && st->dt < st->dt_min) {
      st->stop = 1;
      st->status = 3;
    }
  }
  // InstantaneousProfiles_TimeStep (in working precision): at most one per step
  if (threadIdx.x == 0 && st->prof_inst) {
    const real t = real(st->time), dt = real(st->step_dt);
    const long nth = st->prof_inst_number + 2;
    const real due = real(st->prof_inst_start) + real(nth - 1) * real(st->prof_inst_interval);
    st->prof_inst_trigger = (t - dt < due && t >= due && t <= real(st->prof_inst_end)) ? 1 : 0;
    if (st->prof_inst_trigger) st->prof_inst_number += 1;
  }
  // reductions (independent of the time advance above)
  const Layout& L = gp.L;
  const int nxy = gp.nx * gp.ny;
  // GroundUstarUVW / GroundUstar: only when there are wall-model points at the bottom
  const bool ground = gp.wm_bottom;
  real us = 0, usp = 0, ps = 0;
  for (int t = threadIdx.x; t < nxy; t += blockDim.x) {
    if (ground) {
      us += wm.ustar[0 * wm.nxy + t] + wm.ustar[2 * wm.nxy + t];
      usp += wm.ustar[4 * wm.nxy + t];
    }
    ps += pr[L(t % gp.nx + 1, t / gp.nx + 1, gp.nz)];
  }
  us = block_reduce_sum(us);
  usp = block_reduce_sum(usp);
  ps = block_reduce_sum(ps);
  if (threadIdx.x == 0) {
    TimeSeriesSample& smp = ts[st->ts_count % ts_capacity];
    smp.ustar = ground ? us / real(2 * nxy) : real(0);
    smp.ustar_pr = ground ? usp / real(nxy) : real(0);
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
  real* outT = out + np;
  real* outQ = outT + (d.temperature ? np : 0);
  real* outU = outQ + (d.moisture ? np : 0);
  const real ref = st->pr_ref;
  const Layout& L = gp.L;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < np; t += gridDim.x * blockDim.x) {
    const int a = t % na + 1, b = t / na + 1;
    const int i = d.direction == 1 ? d.index : a;
    const int j = d.direction == 1 ? a : (d.direction == 2 ? d.index : b);
    const int k = d.direction == 3 ? d.index : b;
    out[t] = pr[L(i, j, k)] - ref;
    if (d.temperature) outT[t] = T[L(i, j, k)];
    if (d.moisture) outQ[t] = Q[L(i, j, k)];
    outU[3 * t + 0] = (U[L(i, j, k)] + U[L(i - 1, j, k)]) / real(2);
    outU[3 * t + 1] = (V[L(i, j, k)] + V[L(i, j - 1, k)]) / real(2);
    outU[3 * t + 2] = (W[L(i, j, k)] + W[L(i, j, k - 1)]) / real(2);
  }
}

}  // namespace

void launch_begin_step(StepState* st, cudaStream_t s) {
  begin_step_kernel<<<1, 1, 0, s>>>(st);
  CUDA_CHECK_LAUNCH();
}

void launch_end_step(const GridParams& gp, const real* pr, const WallModel& wm, StepState* st, TimeSeriesSample* ts,
                     int ts_capacity, const FrameSet& frames, bool advance, cudaStream_t s) {
  end_step_kernel<<<1, 1024, 0, s>>>(gp, pr, wm, st, ts, ts_capacity, frames, advance);
  CUDA_CHECK_LAUNCH();
}

void launch_accumulate_averages(const GridParams& gp, CVel u, const real* pr, const real* const scalars[2], Vel avg,
                                real* pr_avg, real* const scalar_avg[2], const StepState* st, cudaStream_t s) {
  const int b = 256;
  const int g = std::min(div_up(gp.L.size, b), 4096);
  accumulate_averages_kernel<<<g, b, 0, s>>>(gp.L.size, u.u, u.v, u.w, pr, scalars[0], scalars[1], avg.u, avg.v,
                                             avg.w, pr_avg, scalar_avg[0], scalar_avg[1], st);
  CUDA_CHECK_LAUNCH();
}

void launch_frames(const GridParams& gp, CVel u, const real* pr, const real* temperature, const real* moisture,
                   const FrameSet& frames, const StepState* st, cudaStream_t s) {
  if (frames.n == 0) return;
  frames_kernel<<<dim3(32, frames.n), 256, 0, s>>>(gp, u.u, u.v, u.w, pr, temperature, moisture, frames, st);
  CUDA_CHECK_LAUNCH();
}

}  // namespace elmm
