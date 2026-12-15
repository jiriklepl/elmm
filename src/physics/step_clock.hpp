#pragma once

// The step clock (GLOSSARY.md): ELMM's rules for the length of a step, the time after it,
// the stop, and the outputs due at its end. The functions work on a StepState and compile
// for the host and the device: the kernels apply them during a batch, the host applies
// them to the initial state, and the tests to tables of cases.

#include <cfloat>
#include <cmath>

#include "core/layout.hpp"  // ELMM_HD
#include "core/precision.hpp"
#include "physics/state.hpp"

namespace elmm::step_clock {

// Fortran spacing() of a single-precision value.
ELMM_HD double float_spacing(double x) {
  const float f = static_cast<float>(x);
  return static_cast<double>(nextafterf(fabsf(f), FLT_MAX) - fabsf(f));
}

// dynamics.f90 TimeStepLength: the length of the next step from the largest sum over the
// axes of |u| / dx of a cell (`umax`), and whether any velocity was NaN. A NaN gives the
// smallest normal number, which stops the run below dt_min; the step is shortened to end at
// the end time.
ELMM_HD real step_length(const StepState& st, real umax, bool nan) {
  const real cfl_dt = st.CFL / umax;
  real dt = umax > 0 && cfl_dt < st.dt_max ? cfl_dt : st.dt_max;  // fmin, in the working precision
  if (nan) dt = sizeof(real) == 4 ? real(FLT_MIN) : real(DBL_MIN);
  if (st.time + dt > st.end_time) dt = static_cast<real>(st.end_time - st.time);
  return dt;
}

// main.f90: the time after a step from t0 of length dt, set to the end time when it is
// within 5 single-precision spacings of it.
ELMM_HD double time_after(double t0, real dt, double end_time) {
  double t = t0 + double(dt);
  if (fabs(t - end_time) < 5 * float_spacing(end_time)) t = end_time;
  return t;
}

// main.f90: what stops the run after step number `step`, of length dt, that ended at time t.
// The end time comes first (a shortened last step is no divergence), then a divergence,
// counted from the third step on, then the step cap, which ELMM checks before the next
// step. Returns StepState::status: 0 none, 1 end time, 2 step cap, 3 diverged.
ELMM_HD int stop_status(double t, double end_time, long step, real dt, real dt_min, long max_steps) {
  if (t >= end_time) return 1;
  if (step >= 3 && dt < dt_min) return 3;
  if (step >= max_steps) return 2;
  return 0;
}

// outputs.f90 OutTStep: the weight in the time averages of the state at time t after a step
// of length dt, which represents [t - dt, t] clipped to the averaging window [t1, t2].
ELMM_HD real averaging_weight(double t, double dt, double t1, double t2) {
  if (!(t >= t1 && t - dt < t2)) return 0;
  const double w = fmin(fmin(dt, t - t1), fmin(t2 - (t - dt), t2 - t1)) / (t2 - t1);
  return static_cast<real>(w);
}

// frames_common.f90 TFrameBase_Save: whether frame number `next` of a domain of n frames
// over [start, end] is due at time t. A domain of one frame is never saved, as ELMM divides
// by n - 1 there (README quirk 26); a call saves at most the next frame.
ELMM_HD bool frame_due(double t, double start, double end, long n, long next) {
  const double interval = n > 1 ? (end - start) / double(n - 1) : 0.0;
  return n > 1 && t >= start && t <= end + interval && t >= start + double(next) * interval;
}

// vertical_profiles.f90 InstantaneousProfiles_TimeStep, in the working precision: whether
// the next instantaneous profile is due at time t after a step of length dt (at most one).
ELMM_HD bool profile_due(const StepState& st, double t, double dt) {
  const real tr = real(t), dtr = real(dt);
  const long nth = st.prof_inst_number + 2;
  const real due = real(st.prof_inst_start) + real(nth - 1) * real(st.prof_inst_interval);
  return tr - dtr < due && tr >= due && tr <= real(st.prof_inst_end);
}

// The frames due at the current time: sets frame_trigger, and advances frame_number of
// those due.
ELMM_HD void decide_frames(StepState& st) {
  for (int f = 0; f < st.n_frames; ++f) {
    const long next = st.frame_number[f] + 1;
    const bool due = frame_due(st.time, st.frame_start[f], st.frame_end[f], st.frame_n[f], next);
    st.frame_trigger[f] = due ? 1 : 0;
    if (due) st.frame_number[f] = next;
  }
}

// The instantaneous profile due at the current time: sets prof_inst_trigger, and advances
// prof_inst_number if one is due.
ELMM_HD void decide_profile(StepState& st) {
  if (!st.prof_inst) return;
  st.prof_inst_trigger = profile_due(st, st.time, st.step_dt) ? 1 : 0;
  if (st.prof_inst_trigger) st.prof_inst_number += 1;
}

// After a step of length st.dt: advances the time and the step counter, then decides the
// averaging weight, the frames due and the stop.
ELMM_HD void advance(StepState& st) {
  const real dt = st.dt;
  const double t = time_after(st.time, dt, st.end_time);
  st.time = t;
  st.step += 1;
  st.avg_weight = st.averaging ? averaging_weight(t, double(dt), st.avg_t1, st.avg_t2) : real(0);
  decide_frames(st);
  st.step_dt = dt;
  const int status = stop_status(t, st.end_time, st.step, st.dt, st.dt_min, st.max_steps);
  if (status != 0) {
    st.stop = 1;
    st.status = status;
  }
}

// The initial state at the start time, output like the end of a step (OutTStep before the
// time loop): the frames due then. main.f90 enters the time loop only if the end time lies
// after the start time and at least one step is allowed. `dummy_dt` stands for the time
// step InitialConditions leaves; the outputs at the start time only need it to be positive.
ELMM_HD void start(StepState& st, double dummy_dt) {
  st.step_dt = dummy_dt;
  st.avg_weight = 0;
  decide_frames(st);
  if (st.max_steps < 1 || st.end_time <= st.time) st.stop = 1;
}

}  // namespace elmm::step_clock
