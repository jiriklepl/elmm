// The step clock on the host: ELMM's rules for the step length, the time after a step, the
// stop and the outputs due, as tables of cases (no GPU).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

#include "core/precision.hpp"
#include "physics/state.hpp"
#include "physics/step_clock.hpp"

namespace elmm {
using Catch::Approx;

namespace {
StepState running(real time, real end_time, long max_steps = 1000) {
  StepState s{};
  s.time = time;
  s.end_time = end_time;
  s.CFL = real(0.5);
  s.dt_min = real(0.01);
  s.dt_max = real(0.1);
  s.max_steps = max_steps;
  s.prof_inst_number = -1;
  for (long& n : s.frame_number) n = -1;
  return s;
}
}  // namespace

TEST_CASE("step clock: the step length", "[clock]") {
  const StepState s = running(1, 10);
  CHECK(step_clock::step_length(s, real(10), false) == Approx(0.05));  // CFL / umax
  CHECK(step_clock::step_length(s, real(1), false) == real(0.1));      // at most dt_max
  CHECK(step_clock::step_length(s, real(0), false) == real(0.1));      // at rest: dt_max
  // NaN: the smallest normal number, so that the run counts as diverged
  CHECK(step_clock::step_length(s, real(10), true) == std::numeric_limits<real>::min());
  // the last step ends at the end time
  CHECK(step_clock::step_length(running(real(9.97), 10), real(1), false) == real(10) - real(9.97));
}

TEST_CASE("step clock: the time snaps to the end time within 5 spacings", "[clock]") {
  // in the working precision, as ELMM: spacing(end_time) of real(tim)
  const real end = 50, sp = step_clock::spacing(end);
  CHECK(sp == std::nextafter(end, real(100)) - end);
  CHECK(step_clock::time_after(49, real(1) - 4 * sp, end) == end);
  CHECK(step_clock::time_after(49, real(1) - 8 * sp, end) < end);
  if constexpr (sizeof(real) == sizeof(float)) {
    // TimeStepLength rounds dt + time before comparing it with the end time: 49.9f + 0.1f
    // exceeds 50 by less than half a spacing, so the step is not shortened, and it lands on
    // the end time
    StepState s = running(real(49.9), end);
    s.dt_max = real(0.1);
    REQUIRE(double(s.time) + double(s.dt_max) > double(end));
    const real dt = step_clock::step_length(s, real(1e-6), false);
    CHECK(dt == s.dt_max);
    CHECK(step_clock::time_after(s.time, dt, end) == end);
  }
}

TEST_CASE("step clock: the order of the stop conditions (main.f90)", "[clock]") {
  struct Row {
    real t;
    long step;
    real dt;
    long max_steps;
    StopStatus status;
  };
  // dt_min = 0.01, end time 10
  const Row rows[] = {
      {.t = 5, .step = 2, .dt = real(0.001), .max_steps = 100, .status = kRunning},  // no diverged run before step 3
      {.t = 5, .step = 3, .dt = real(0.001), .max_steps = 100, .status = kDiverged},
      {.t = 10, .step = 3, .dt = real(0.001), .max_steps = 100, .status = kEndTime},  // a shortened last step
      {.t = 5, .step = 3, .dt = real(0.001), .max_steps = 3, .status = kDiverged},  // diverged on the step of the cap
      {.t = 5, .step = 2, .dt = real(0.001), .max_steps = 2, .status = kStepCap},  // the cap
      {.t = 10, .step = 5, .dt = real(0.05), .max_steps = 5, .status = kEndTime},  // end time on the step of the cap
      {.t = 5, .step = 4, .dt = real(0.05), .max_steps = 5, .status = kRunning},
  };
  for (const Row& r : rows) {
    INFO("t " << r.t << ", step " << r.step << ", dt " << r.dt << ", cap " << r.max_steps);
    CHECK(step_clock::stop_status(r.t, 10, r.step, r.dt, real(0.01), r.max_steps) == r.status);
  }
  // through advance(): the state records the stop
  StepState s = running(real(9.99), 10, 1000);
  s.step = 4;
  s.dt = real(10) - real(9.99);
  step_clock::advance(s);
  CHECK(s.step == 5);
  CHECK(s.time == 10);
  CHECK(s.stop == 1);
  CHECK(s.status == kEndTime);
}

TEST_CASE("step clock: the averaging weight clips the step to the window", "[clock]") {
  // window [2, 4]: weights are fractions of its length
  CHECK(step_clock::averaging_weight(1.5, 0.5, 2, 4) == 0);  // before
  CHECK(step_clock::averaging_weight(2.0, 0.5, 2, 4) == 0);  // ends at its start
  CHECK(step_clock::averaging_weight(2.25, 0.5, 2, 4) == Approx(0.125));  // straddles its start
  CHECK(step_clock::averaging_weight(3.0, 0.5, 2, 4) == Approx(0.25));  // inside
  CHECK(step_clock::averaging_weight(4.25, 0.5, 2, 4) == Approx(0.125));  // straddles its end
  CHECK(step_clock::averaging_weight(4.75, 0.5, 2, 4) == 0);  // after
  CHECK(step_clock::averaging_weight(5.0, 4.0, 2, 4) == Approx(1));  // longer than the window
}

TEST_CASE("step clock: the profile windows also take a step that ends on their start", "[clock]") {
  // TimeAveragedProfiles_TimeStep: [t - dt, t] clipped to the window [start, end]
  real w = -1;
  CHECK_FALSE(step_clock::profile_window_weight(real(1.5), real(0.5), 2, 4, w));  // before
  CHECK(step_clock::profile_window_weight(real(2), real(0.5), 2, 4, w));  // ends on its start
  CHECK(w == 0);
  CHECK(step_clock::profile_window_weight(real(3), real(0.5), 2, 4, w));
  CHECK(w == Approx(0.25));
  CHECK(step_clock::profile_window_weight(real(4.5), real(0.5), 2, 4, w));  // starts on its end
  CHECK(w == 0);
  CHECK_FALSE(step_clock::profile_window_weight(real(4.75), real(0.5), 2, 4, w));  // after
}

TEST_CASE("step clock: frames", "[clock]") {
  SECTION("a frame time every 0.5, saved at the first step end at or after it") {
    StepState s = running(0, 10);
    s.n_frames = 1;
    s.frame_start[0] = 1;
    s.frame_end[0] = 2;
    s.frame_n[0] = 3;  // 1, 1.5, 2
    step_clock::start(s, 1);
    CHECK(s.frame_trigger[0] == 0);
    const real ends[] = {real(0.75), 1, real(1.25), real(1.75), 2, real(2.4), real(2.6)};
    const int saved[] = {0, 1, 0, 1, 1, 0, 0};
    for (int q = 0; q < 7; ++q) {
      s.dt = ends[q] - s.time;
      step_clock::advance(s);
      INFO("t " << s.time);
      CHECK(s.frame_trigger[0] == saved[q]);
    }
    CHECK(s.frame_number[0] == 2);
  }
  SECTION("a run behind the frame times catches up with one frame per step") {
    StepState s = running(0, 10);
    s.n_frames = 1;
    s.frame_start[0] = 0;
    s.frame_end[0] = 1;
    s.frame_n[0] = 11;  // every 0.1
    step_clock::start(s, 1);
    CHECK(s.frame_trigger[0] == 1);
    CHECK(s.frame_number[0] == 0);
    s.dt = real(0.5);
    step_clock::advance(s);
    CHECK(s.frame_trigger[0] == 1);
    CHECK(s.frame_number[0] == 1);  // not 5
  }
  SECTION("a domain of one frame is never saved (README quirk 26)") {
    CHECK_FALSE(step_clock::frame_due(1, 1, 1, 1, 0));
    CHECK(step_clock::frame_due(1, 1, 2, 2, 0));
  }
}

TEST_CASE("step clock: the initial state", "[clock]") {
  StepState s = running(0, 10, 5);
  step_clock::start(s, 1);
  CHECK(s.stop == 0);
  CHECK(s.step_dt == 1);
  // OutTStep before the loop weighs the initial state with InitialConditions' dt: nothing
  // when the averaging window starts at or after the start time
  s.averaging = 1;
  s.avg_t1 = 0;
  s.avg_t2 = 4;
  step_clock::start(s, real(0.5));
  CHECK(s.avg_weight == 0);
  StepState late = running(2, 10, 5);  // a window that began before the start time
  late.averaging = 1;
  late.avg_t1 = 1;
  late.avg_t2 = 5;
  step_clock::start(late, real(0.5));
  CHECK(late.avg_weight == Approx(0.5 / 4));  // min(dt, t - t1, t2 - (t - dt), t2 - t1) / (t2 - t1)
  StepState none = running(0, 10, 0);  // no step allowed
  step_clock::start(none, 1);
  CHECK(none.stop == 1);
  StepState ended = running(10, 10, 5);  // the end time is the start time
  step_clock::start(ended, 1);
  CHECK(ended.stop == 1);
}

TEST_CASE("step clock: instantaneous profiles", "[clock]") {
  StepState s = running(0, 10);
  s.prof_inst = 1;
  s.prof_inst_start = 0;
  s.prof_inst_end = 3;
  s.prof_inst_interval = 1;
  step_clock::start(s, 1);
  step_clock::decide_profile(s);  // at the start time
  CHECK(s.prof_inst_trigger == 1);
  CHECK(s.prof_inst_number == 0);
  const real ends[] = {real(0.6), real(1.2), real(1.4), real(2.5), real(3.5)};
  const int saved[] = {0, 1, 0, 1, 0};  // profiles at 1 and 2; 3 is passed after the end
  for (int q = 0; q < 5; ++q) {
    s.dt = ends[q] - s.time;
    step_clock::advance(s);
    step_clock::decide_profile(s);
    INFO("t " << s.time);
    CHECK(s.prof_inst_trigger == saved[q]);
  }
}

}  // namespace elmm
