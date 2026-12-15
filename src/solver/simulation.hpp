#pragma once

#include <memory>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "init/stg.hpp"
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
  int status = 0;  // StepState::status, or 4 when the clock time limit stopped the run
};

class StepProfiler;

class Simulation {
 public:
  Simulation(Config c, RunOptions o);
  ~Simulation();
  // owns device memory, CUDA graphs and a stream
  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;
  Simulation(Simulation&&) = delete;
  Simulation& operator=(Simulation&&) = delete;

  void initialize();  // initial conditions + t=start outputs
  void run();         // time integration with batched graph launches
  void print_profile() const;  // per-kernel device times (with RunOptions::profile)
  void finalize();    // final output files
  [[nodiscard]] const RunStats& stats() const { return stats_; }

  // ---- access for tests / tools ----
  [[nodiscard]] const HostGrid& grid() const { return grid_; }
  [[nodiscard]] HostField download_u(int comp) const;  // current velocity component
  [[nodiscard]] HostField download_scalar(
      int kind) const;  // current temperature (0), moisture (1), passive scalar l (2 + l)
  [[nodiscard]] StepState state() const;
  [[nodiscard]] const std::vector<TimeSeriesSample>& series() const { return series_; }
  // scalsum_time samples not yet written: [sample][passive scalar]
  [[nodiscard]] const std::vector<real>& scalar_sums() const { return scalsum_series_; }

 private:
  [[nodiscard]] Vel vel(int buffer) const {
    return {.u = u_[buffer][0].get(), .v = u_[buffer][1].get(), .w = u_[buffer][2].get()};
  }
  [[nodiscard]] static Vel tmp3(const DeviceBuffer<real> (&b)[3]) {
    return {.u = b[0].get(), .v = b[1].get(), .w = b[2].get()};
  }
  // Scalar field of kind `kind` (see scalar_kind_) in ping-pong buffer `buffer`, or nullptr.
  [[nodiscard]] real* scalar(int buffer, int kind) const;
  [[nodiscard]] ScalarFields scalars(int in_buffer) const;
  void setup_scalars();
  void allocate();
  void initial_conditions();
  void enqueue_step(int parity, cudaStream_t s);
  void build_graphs();
  void launch_batch(int n);
  void drain(bool print);
  void upload_state();
  [[nodiscard]] HostField download(const DeviceBuffer<real>& b) const;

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
  DeviceBuffer<real> wm_ustar_, wm_flux_, wm_ustar_y_, wm_flux_y_;
  WallModel wm_{};

  // ---- scalars: temperature, moisture (when enabled), then the passive scalars ----
  // kind: 0 temperature, 1 moisture, 2 + l passive scalar l (0-based)
  int n_scalars_ = 0;
  std::vector<int> scalar_kind_;
  std::vector<DeviceBuffer<real>> sc_[2];     // ping-pong per scalar
  std::vector<DeviceBuffer<real>> sc_tend_;   // tendency kept between stages
  std::vector<DeviceBuffer<real>> sc_avg_;    // time averages (or unallocated)
  std::vector<DeviceBuffer<real>> sc_var_;    // <s^2> (scalars_variance, passive scalars)
  std::vector<DeviceBuffer<real>> sc_fl_;     // mean fluxes [3 * scalar + component] (avg_flux_scalar)
  std::vector<DeviceBuffer<real>> area_src_;  // area-source tendencies per scalar (or unallocated)
  DeviceBuffer<real> tdiff_;          // turbulent diffusivity
  bool tdiff_dynamic_ = false;        // ComputeTDiff every stage (with buoyancy); frozen otherwise
  ScalarFields sf_{};                 // sides, diffusivity; field pointers set per stage
  DeviceBuffer<real> pr_grad_prof_[2];  // pressure-gradient profiles in x and y (per level)
  [[nodiscard]] bool passive(int c) const { return scalar_kind_[std::size_t(c)] >= 2; }
  bool scalar_stats_ = false;  // passive-scalar statistics read the ghost cells at the step end

  // ---- obstacles (immersed boundaries) and general wall-model points ----
  bool general_walls_ = false;  // obstacles, or wall-model walls in x
  ObstacleDev ob_{};
  std::vector<int> prtype_;  // cell types (Prtype) for the ptype outputs, empty without obstacles
  std::vector<int> utype_[3];  // velocity point types (initial conditions)
  DeviceBuffer<IBPointDev> ob_ib_, ob_scalfl_;
  DeviceBuffer<real> ob_ib_val_;
  DeviceBuffer<unsigned char> frame_solid_;
  // ---- turbulent inlet (west) with an outflow (east) ----
  std::unique_ptr<SyntheticTurbulenceGenerator> stg_;  // host: random streams of the generator
  InletDev inlet_;
  DeviceBuffer<real> inlet_random_, inlet_filter_, inlet_avg_, inlet_tt_, inlet_psi_, inlet_uin_, inlet_partial_;
  std::vector<real> inlet_host_;
  void setup_inlet(real first_dt);
  DeviceBuffer<unsigned char> ob_ib_faces_;
  DeviceBuffer<signed char> ob_adv_type_[3];
  DeviceBuffer<WallPointDev> ob_wall_;
  DeviceBuffer<real> ob_wall_ustar_, ob_wall_flux_;
  DeviceBuffer<int> ob_wall_map_[3], ob_ground_, ob_ground_pr_;
  // general scalar mode (side walls or obstacles): face masks, wall points of the cells, solid cells
  DeviceBuffer<unsigned char> sc_mask_;
  DeviceBuffer<int> sc_wall_, sc_solids_, area_k_;
  DeviceBuffer<real> sc_wall_tflux_, sc_wall_mflux_;
  DeviceBuffer<real> sc_inlet_profile_[2];  // TempIn, MoistIn per level
  int n_solids_ = 0;
  DeviceBuffer<WallRec> ob_wall_rec_;
  void setup_obstacles();

  // ---- avg_UU_prime ----
  std::vector<DeviceBuffer<real>> stress_buf_;
  StressStats stress_{};

  // ---- scalsum_time: volume integrals of the passive scalars per sample ----
  DeviceBuffer<real> scalsum_partial_, scalsum_ring_;
  PinnedBuffer<real> scalsum_host_;
  std::vector<real> scalsum_series_;  // [sample][scalar], drained
  void enqueue_scalar_sums(int sc_buffer, cudaStream_t s);

  // ---- vertical profiles (profiles.conf) ----
  bool profiles_ = false;
  ProfileBuffers pb_{};
  DeviceBuffer<real> prof_cur_, prof_part_, prof_flux_, prof_flux_part_, prof_win_, prof_ring_;
  DeviceBuffer<double> prof_win_start_, prof_win_end_;
  struct ProfileWindow {
    std::string dir;
    real end;
    bool saved = false;
  };
  std::vector<ProfileWindow> prof_windows_;
  std::string prof_inst_dir_;
  struct {
    bool enabled = false;
    real start = 0, end = 0, interval = 0;
  } prof_inst_;
  long prof_inst_written_ = -1;
  void setup_profiles();
  void end_of_step_outputs(CVel u, int sc_buffer, cudaStream_t s);  // ComputeViscsWM + profiles
  void drain_profiles(bool final);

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
