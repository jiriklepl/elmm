#pragma once

#include <memory>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "io/outputs.hpp"
#include "physics/kernels.hpp"
#include "physics/poisson.hpp"
#include "physics/state.hpp"

namespace elmm {

struct RunOptions {
  std::string output_dir = "output/";
  int batch = 64;             // time steps per host synchronisation
  int rng_threads = 1;        // emulate ELMM's random streams of OMP_NUM_THREADS threads
  bool stg_dt_aliased = true; // time step used for the initial STG planes (see initial_conditions.cpp)
  long max_steps = -1;        // override time_stepping%max_number_of_time_steps
  double end_time = -1;       // override time_stepping%end_time
  bool use_graphs = true;     // capture whole time steps as CUDA graphs
  bool quiet = false;         // suppress per-step console lines
  bool write_outputs = true;
  bool profile = false;       // time each kernel of every step on the device (slower; see StepProfiler)
};

struct RunStats {
  long steps = 0;
  double time = 0;
  double wall_seconds = 0;    // time loop only
  double init_seconds = 0;
  int status = 0;
};

class StepProfiler;

class Simulation {
 public:
  Simulation(const Config& c, const RunOptions& o);
  ~Simulation();

  void initialize();  // initial conditions + t=start outputs
  void run();         // time integration with batched graph launches
  void print_profile() const;  // per-kernel device times (with RunOptions::profile)
  void finalize();    // final output files
  const RunStats& stats() const { return stats_; }

  // ---- access for tests / tools ----
  const HostGrid& grid() const { return grid_; }
  HostField download_u(int comp) const;  // current velocity component
  StepState state() const;
  const std::vector<TimeSeriesSample>& series() const { return series_; }

 private:
  Vel vel(int buffer) const { return {u_[buffer][0].get(), u_[buffer][1].get(), u_[buffer][2].get()}; }
  Vel tmp3(const DeviceBuffer<real> (&b)[3]) const { return {b[0].get(), b[1].get(), b[2].get()}; }
  void allocate();
  void initial_conditions();
  void enqueue_step(int parity, cudaStream_t s);
  void build_graphs();
  void launch_batch(int n);
  void drain(bool print);
  void upload_state();
  HostField download(const DeviceBuffer<real>& b) const;

  Config cfg_;
  RunOptions opt_;
  HostGrid grid_;
  GridParams gp_;
  PhysicsParams pp_;
  Stream stream_;
  std::unique_ptr<PoissonSolver> poisson_;
  std::unique_ptr<OutputWriter> out_;

  // ---- device fields (common Layout) ----
  DeviceBuffer<real> u_[2][3];        // ping-pong velocity (U, V, W)
  DeviceBuffer<real> tend_[3];        // RK tendency kept between stages (Ustar)
  DeviceBuffer<real> adv_[3];         // advection tendency with ghosts
  DeviceBuffer<real> advf_[3];        // xy-filtered advection tendency
  DeviceBuffer<real> avg_[3], pr_avg_;
  DeviceBuffer<real> pr_, phi_, rhs_, nu_;
  DeviceBuffer<real> wm_ustar_, wm_flux_;
  WallModel wm_{};

  // ---- device state, time series and frame rings ----
  DeviceBuffer<StepState> st_;
  PinnedBuffer<StepState> st_host_;
  StepState st0_{};
  int ts_cap_ = 0;
  DeviceBuffer<TimeSeriesSample> ts_;
  PinnedBuffer<TimeSeriesSample> ts_host_;
  long ts_drained_ = 0;
  std::unique_ptr<StepProfiler> prof_;
  std::vector<TimeSeriesSample> series_;
  FrameSet frames_{};
  std::vector<DeviceBuffer<real>> frame_data_;
  std::vector<DeviceBuffer<double>> frame_times_;
  std::vector<PinnedBuffer<real>> frame_host_;
  std::vector<PinnedBuffer<double>> frame_times_host_;
  std::vector<long> frames_written_;
  std::vector<std::vector<double>> frame_time_log_;

  cudaGraphExec_t graph_[2] = {nullptr, nullptr};
  RunStats stats_;
};

}  // namespace elmm
