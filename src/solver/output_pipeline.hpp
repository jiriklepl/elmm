#pragma once

// The output pipeline (GLOSSARY.md): everything that turns the solution at the end of a
// step, or the initial state, into output files (outputs.f90 OutTStep and the final
// outputs). It owns the device buffers the outputs accumulate into (time averages, the
// statistics, the profiles), the rings the device fills during a batch (time series,
// scalar sums, frames, instantaneous profiles), their draining after a batch, and the
// files. The step clock (physics/step_clock.hpp) decides when an output is due; the
// pipeline decides what it holds and where it goes.

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "io/outputs.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

// The solution and the solver state the outputs read at the end of a step.
struct StepSolution {
  CVel u;                       // velocity, ghost cells complete
  const real* pr = nullptr;     // pressure (not shifted to the reference)
  real* nu = nullptr;           // viscosity (the scalar wall points of the profiles update u* with it)
  const real* tdiff = nullptr;  // turbulent diffusivity, or nullptr without scalars
  ScalarFields scalars;         // the scalars in `in`; their ghost cells are refreshed here
  WallModel wm;
  const ObstacleDev* ob = nullptr;  // general wall-model points (ground u*), or nullptr
};

class OutputPipeline {
 public:
  // Allocates the buffers and rings `e` asks for. `gp` and `pp` are the solver's, read at
  // every launch. Points the flux profiles of `sf` at the profile buffers (the scalar update
  // sums the advective fluxes into them in the last stage of a step).
  OutputPipeline(const EffectiveConfig& e, const RunOptions& o, const GridParams& gp, const PhysicsParams& pp,
                 ScalarFields& sf);
  OutputPipeline(const OutputPipeline&) = delete;
  OutputPipeline& operator=(const OutputPipeline&) = delete;
  OutputPipeline(OutputPipeline&&) = delete;
  OutputPipeline& operator=(OutputPipeline&&) = delete;
  ~OutputPipeline();

  // Fills the output schedule of the step state, which the step clock reads: the
  // averaging window, the frame domains and the instantaneous profiles.
  void schedule(StepState& s) const;
  // Before the initial state's outputs, with `s` the host copy of the step state after the
  // step clock's start: creates the time-series files and records the time of the frames
  // and of the time-series sample of the initial state.
  void start(const StepState& s);
  // The outputs at the end of a step, or of the initial state (`initial`): enqueued on `s`,
  // also during the capture of a step into a CUDA graph. Includes the end-of-step kernel,
  // which applies the step clock.
  void enqueue_end_of_step(const StepSolution& sol, bool initial, StepState* st, cudaStream_t s);
  // After a batch: copies the step state to `st_host`, then the samples and frames the batch
  // produced, and writes them. Throws if a ring overflowed. `print`: the per-step console lines.
  void drain(const StepState* st, StepState* st_host, bool print, cudaStream_t s);
  // At the end of the run: the final fields of `final` (the scalars in `in`), the time
  // series, the averages and statistics, the frame times and the averaged profiles.
  void finish(const StepSolution& final, const StepState& s);

  [[nodiscard]] const std::vector<TimeSeriesSample>& series() const { return series_; }
  [[nodiscard]] const std::vector<real>& scalar_sums() const { return scalsum_series_; }

 private:
  [[nodiscard]] HostField download(const real* p) const;
  void drain_profiles(const StepState& s, bool final);

  const EffectiveConfig& e_;
  const Config& c_;
  const RunOptions& o_;
  const GridParams& gp_;
  const PhysicsParams& pp_;
  OutputWriter out_;

  // ---- time averages and statistics ----
  DeviceBuffer<real> avg_[3], pr_avg_;
  std::vector<DeviceBuffer<real>> sc_avg_;  // per scalar: time average (or unallocated)
  std::vector<DeviceBuffer<real>> sc_var_;  // <s^2> (scalars_variance, passive scalars)
  std::vector<DeviceBuffer<real>> sc_fl_;   // mean fluxes [3 * scalar + component] (avg_flux_scalar)
  std::vector<DeviceBuffer<real>> stress_buf_;
  StressStats stress_{};  // avg_UU_prime

  // ---- time series and scalar sums: rings of series_capacity samples ----
  int ts_cap_ = 0;
  DeviceBuffer<TimeSeriesSample> ts_;
  PinnedBuffer<TimeSeriesSample> ts_host_;
  long ts_drained_ = 0;
  std::vector<TimeSeriesSample> series_;  // samples not yet written
  DeviceBuffer<real> scalsum_partial_, scalsum_ring_;
  PinnedBuffer<real> scalsum_host_;
  std::vector<real> scalsum_series_;  // [sample][passive scalar], not yet written

  // ---- frames ----
  FrameSet frames_{};
  std::vector<DeviceBuffer<real>> frame_data_;
  std::vector<DeviceBuffer<double>> frame_times_;
  std::vector<PinnedBuffer<real>> frame_host_;
  std::vector<PinnedBuffer<double>> frame_times_host_;
  DeviceBuffer<unsigned char> frame_solid_;
  std::vector<long> frames_written_;
  std::vector<std::vector<double>> frame_time_log_;

  // ---- vertical profiles (profiles.conf) ----
  ProfileBuffers pb_{};
  DeviceBuffer<real> prof_cur_, prof_part_, prof_flux_, prof_flux_part_, prof_win_, prof_ring_;
  DeviceBuffer<double> prof_win_start_, prof_win_end_;
  struct WindowFiles {  // where an averaging window of the profiles goes, and whether it went
    std::string dir;
    real end;
    bool saved = false;
  };
  std::vector<WindowFiles> window_files_;
  std::string prof_inst_dir_;
  long prof_inst_written_ = -1;
};

// A copy of the device field `device` in the Layout L.
HostField download_field(const real* device, const Layout& L);

}  // namespace elmm
