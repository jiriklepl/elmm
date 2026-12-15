#pragma once

#include "core/precision.hpp"

namespace elmm {

constexpr int kMaxFrameDomains = 8;

// Why a run stopped (StepState::status, RunStats::status).
enum StopStatus : int {
  kRunning = 0,
  kEndTime = 1,     // the end time was reached
  kStepCap = 2,     // the step cap was reached
  kDiverged = 3,    // a diverged run: dt below dt_min from the third step on
  kClockLimit = 4,  // clock_time_limit (decided on the host)
};

// Scalar simulation state that lives in device memory, so that whole time steps
// (including the CFL-based time-step length and all output decisions) can run
// as CUDA graphs without any host round trip. The host reads it back only
// between batches of steps. Times are in the working precision, as ELMM keeps
// them (real(tim), tim = knd).
struct StepState {
  // ---- time stepping ----
  real time;        // time at the start of the current step
  real end_time;
  real dt;          // length of the current step
  real dt_max, dt_min, CFL;
  long step;        // number of completed steps
  long max_steps;
  int active;       // 1 while the current step is being computed (latched at step begin)
  int stop;         // set once the run should end
  int status;       // StopStatus (kClockLimit is decided on the host only)

  // ---- reduction scratch ----
  real cfl_max;              // max over cells of sum |u|/dx (values are >= 0)
  int nan_flag;
  unsigned int blocks_done;  // last-block-done counter
  real pr_ref;               // mean pressure over the top layer (output reference)

  // ---- outputs ----
  real avg_weight;            // weight of the current state in the time averages
  real avg_t1, avg_t2;
  int averaging;
  int n_frames;               // number of frame domains
  int frame_trigger[kMaxFrameDomains];
  long frame_number[kMaxFrameDomains];  // last saved frame (-1 = none)
  real frame_start[kMaxFrameDomains], frame_end[kMaxFrameDomains];
  long frame_n[kMaxFrameDomains];
  long ts_count;              // number of time-series samples written

  // ---- instantaneous profiles ----
  int prof_inst;              // instantaneous profiles enabled
  int prof_inst_trigger;      // the current step saves one
  long prof_inst_number;      // last saved profile number (nth - 1, -1 = none)
  real prof_inst_start, prof_inst_end, prof_inst_interval;
  real step_dt;               // length of the step that just ended; at the start time, InitialConditions' dt
};

// One time-series sample per OutTStep call (t = start time is sample 0).
struct TimeSeriesSample {
  long step;
  double time;   // time after the step
  double time0;  // time at the start of the step (printed as "tstep ... time")
  real dt;
  real ustar;    // mean wall-model u* over bottom U and V points (GroundUstarUVW)
  real ustar_pr; // mean u* of the bottom scalar wall points (GroundUstar)
};

}  // namespace elmm
