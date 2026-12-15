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

// Fortran spacing() of a value of the working precision.
ELMM_HD float spacing(float x) {
  const float a = x < 0 ? -x : x;
  return nextafterf(a, FLT_MAX) - a;
}
ELMM_HD double spacing(double x) {
  const double a = x < 0 ? -x : x;
  return nextafter(a, DBL_MAX) - a;
}

// The smaller of two values (Fortran min; no NaN reaches it here).
ELMM_HD real min_of(real a, real b) {
  return b < a ? b : a;
}

// The clock works in the working precision throughout, as ELMM, whose times are
// real(tim) with tim = knd.

// dynamics.f90 TimeStepLength: the length of the next step from the largest sum over the
// axes of |u| / dx of a cell (`umax`), and whether any velocity was NaN. A NaN gives the
// smallest normal number, which stops the run below dt_min; the step is shortened to end at
// the end time.
ELMM_HD real step_length(const StepState& st, real umax, bool nan) {
  real dt = umax > 0 ? min_of(st.CFL / umax, st.dt_max) : st.dt_max;
  if (nan) dt = sizeof(real) == 4 ? real(FLT_MIN) : real(DBL_MIN);
  if (dt + st.time > st.end_time) dt = st.end_time - st.time;
  return dt;
}

// main.f90: the time after a step from t0 of length dt, set to the end time when it is
// within 5 spacings of it.
ELMM_HD real time_after(real t0, real dt, real end_time) {
  real t = t0 + dt;
  const real off = t > end_time ? t - end_time : end_time - t;
  if (off < 5 * spacing(end_time)) t = end_time;
  return t;
}

// main.f90: what stops the run after step number `step`, of length dt, that ended at time t.
// The end time comes first (a shortened last step does not make a diverged run), then a
// diverged run, which ELMM counts from the third step on, then the step cap, which ELMM checks
// before the next step.
ELMM_HD StopStatus stop_status(real t, real end_time, long step, real dt, real dt_min, long max_steps) {
  if (t >= end_time) return kEndTime;
  if (step >= 3 && dt < dt_min) return kDiverged;
  if (step >= max_steps) return kStepCap;
  return kRunning;
}

// outputs.f90 OutTStep: the weight in the time averages of the state at time t after a step
// of length dt, which represents [t - dt, t] clipped to the averaging window [t1, t2].
ELMM_HD real averaging_weight(real t, real dt, real t1, real t2) {
  if (!(t >= t1 && t - dt < t2)) return 0;
  return min_of(min_of(min_of(dt, t - t1), t2 - (t - dt)), t2 - t1) / (t2 - t1);
}

// frames_common.f90 TFrameBase_Save: whether frame number `next` of a domain of n frames
// over [start, end] is due at time t. A domain of one frame is never saved, as ELMM divides
// by n - 1 there (README quirk 26); a call saves at most the next frame.
ELMM_HD bool frame_due(real t, real start, real end, long n, long next) {
  if (n <= 1) return false;
  return t >= start && t <= end + (end - start) / real(n - 1) && t >= start + real(next) * (end - start) / real(n - 1);
}

// vertical_profiles.f90 InstantaneousProfiles_TimeStep: whether the next instantaneous
// profile is due at time t after a step of length dt (at most one).
ELMM_HD bool profile_due(const StepState& st, real t, real dt) {
  const long nth = st.prof_inst_number + 2;
  const real due = st.prof_inst_start + real(nth - 1) * st.prof_inst_interval;
  return t - dt < due && t >= due && t <= st.prof_inst_end;
}

// vertical_profiles.f90 TimeAveragedProfiles_TimeStep: whether the state at time t after a
// step of length dt falls into the profile window [start, end] (also when it only touches
// it), and its weight there.
ELMM_HD bool profile_window_weight(real t, real dt, real start, real end, real& weight) {
  if (!(t >= start && t - dt <= end)) return false;
  weight = min_of(min_of(dt, t - start), min_of(end - (t - dt), end - start)) / (end - start);
  return true;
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
  const real t = time_after(st.time, dt, st.end_time);
  st.time = t;
  st.step += 1;
  st.avg_weight = st.averaging ? averaging_weight(t, dt, st.avg_t1, st.avg_t2) : real(0);
  decide_frames(st);
  st.step_dt = dt;
  const StopStatus status = stop_status(t, st.end_time, st.step, dt, st.dt_min, st.max_steps);
  if (status != kRunning) {
    st.stop = 1;
    st.status = status;
  }
}

// The initial state at the start time, output like the end of a step (OutTStep before the
// time loop): the frames due then, and the weight of the state in the time averages, which
// is not zero only when the averaging window began before the start time. `dt` is the time
// step InitialConditions leaves in time_stepping%dt (README quirk 3). main.f90 enters the time loop only if
// the end time lies after the start time and at least one step is allowed.
ELMM_HD void start(StepState& st, real dt) {
  st.step_dt = dt;
  st.avg_weight = st.averaging ? averaging_weight(st.time, dt, st.avg_t1, st.avg_t2) : real(0);
  decide_frames(st);
  if (st.max_steps < 1 || st.end_time <= st.time) st.stop = 1;
}

}  // namespace elmm::step_clock
