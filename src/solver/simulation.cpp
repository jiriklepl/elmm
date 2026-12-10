#include "solver/simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "init/initial_conditions.hpp"

namespace elmm {

namespace {
using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}
}  // namespace

// Device time of each kernel group of a time step (--profile). While a step is
// captured into its CUDA graph, an event record is added after each group. The
// graphs then run as usual in short batches, and after each batch the events
// give the durations within its last step.
class StepProfiler {
 public:
  StepProfiler() {
    for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
  }
  ~StepProfiler() {
    for (auto& e : ev_) cudaEventDestroy(e);
  }
  void begin(cudaStream_t s) {
    n_ = 0;
    record(ev_[0], s);
  }
  // everything queued since the previous mark belongs to `label`
  void mark(const char* label, cudaStream_t s) {
    if (n_ >= kMaxMarks) throw std::runtime_error("StepProfiler: too many marks");
    label_[n_] = label;
    record(ev_[++n_], s);
  }
  // after a step has run and the stream has been synchronised
  void collect(bool count) {
    for (int m = 0; m < n_ && count; ++m) {
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[m], ev_[m + 1]));
      auto row = std::find_if(rows_.begin(), rows_.end(), [&](const Row& r) { return r.label == label_[m]; });
      if (row == rows_.end()) row = rows_.insert(rows_.end(), Row{label_[m], 0, 0.0});
      row->launches += 1;
      row->ms += ms;
    }
    steps_ += count;
  }
  void print(double field_mb) const {
    double total = 0;
    for (const Row& r : rows_) total += r.ms;
    if (steps_ == 0) return;
    std::printf(" Kernel profile: device time of %ld sampled steps (every %dth), one field = %.2f MB\n", steps_,
                kBatch, field_mb);
    std::printf("   %-12s %10s %12s %12s %7s\n", "kernels", "per step", "us each", "us/step", "share");
    for (const Row& r : rows_)
      std::printf("   %-12s %10.1f %12.2f %12.2f %6.1f%%\n", r.label, double(r.launches) / double(steps_),
                  1e3 * r.ms / double(r.launches), 1e3 * r.ms / double(steps_), 100 * r.ms / total);
    std::printf("   %-12s %10s %12s %12.2f\n", "total", "", "", 1e3 * total / double(steps_));
  }
  static constexpr int kBatch = 8;  // steps per sample: the sampled step follows busy ones

 private:
  // Stream capture drops cudaEventRecord, so the event node is added to the
  // graph being captured by hand, after everything captured so far.
  static void record(cudaEvent_t e, cudaStream_t s) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph;
    const cudaGraphNode_t* deps;
    std::size_t ndeps;
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &deps, nullptr, &ndeps));
#else
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &deps, &ndeps));
#endif
    if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("StepProfiler: stream is not capturing");
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddEventRecordNode(&node, graph, deps, ndeps, e));
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, 1, cudaStreamSetCaptureDependencies));
#endif
  }
  static constexpr int kMaxMarks = 32;
  struct Row {
    const char* label;
    long launches;
    double ms;
  };
  cudaEvent_t ev_[kMaxMarks + 1];
  const char* label_[kMaxMarks];
  int n_ = 0;
  long steps_ = 0;
  std::vector<Row> rows_;
};

Simulation::Simulation(const Config& c, const RunOptions& o) : cfg_(c), opt_(o) {
  if (opt_.max_steps >= 0) cfg_.ts.max_steps = opt_.max_steps;
  if (opt_.end_time >= 0) cfg_.ts.end_time = opt_.end_time;
  if (int(cfg_.frames.size()) > kMaxFrameDomains) throw std::runtime_error("too many frame domains");
  opt_.batch = std::max(1, opt_.batch);
  if (opt_.profile) opt_.use_graphs = true;

  grid_ = HostGrid::make(cfg_);
  gp_ = grid_.p;

  // ---- physics parameters ----
  pp_.nu_mol = cfg_.molecular_viscosity;
  if (cfg_.sgs == SgsModel::Sigma) {
    const real filter_ratio = cfg_.filtertype == 1 ? real(2) : real(1);  // filters.f90 filter_ratios
    const real width = filter_ratio * std::pow(gp_.dx * gp_.dy * gp_.dz, real(1) / real(3));
    pp_.sgs_C = (cfg_.C_sigma * width) * (cfg_.C_sigma * width);
  }
  pp_.filter = cfg_.filtertype;
  pp_.coriolis = cfg_.coriolis;
  pp_.pr_grad_x = cfg_.pr_gradient_x;
  pp_.pr_grad_y = cfg_.pr_gradient_y;
  // wall distance of the first U/V point: |zW(0) - zPr(1)| and |zW(Wnz+1) - zPr(Prnz)|
  pp_.wm_dist_uv_bottom = std::abs(grid_.zW(0) - grid_.zPr(1));
  pp_.wm_dist_uv_top = std::abs(grid_.zW(gp_.Wn[2] + 1) - grid_.zPr(gp_.nz));
  pp_.wm_z0_bottom = cfg_.z0_side[Bottom];
  pp_.wm_z0_top = cfg_.z0_side[Top];

  poisson_ = std::make_unique<PoissonSolver>(cfg_, gp_);
  out_ = std::make_unique<OutputWriter>(cfg_, grid_, opt_.output_dir);
  allocate();
}

Simulation::~Simulation() {
  for (auto& g : graph_)
    if (g) cudaGraphExecDestroy(g);
}

void Simulation::allocate() {
  const std::size_t n = std::size_t(gp_.L.size);
  auto alloc = [&](DeviceBuffer<real>& b) {
    b.allocate(n);
    b.zero();  // also establishes the zero wall-face planes of W-like fields
  };
  for (auto& buf : u_)
    for (auto& c : buf) alloc(c);
  for (int c = 0; c < 3; ++c) {
    alloc(tend_[c]);
    alloc(adv_[c]);
    alloc(advf_[c]);
    alloc(avg_[c]);
  }
  alloc(pr_avg_);
  alloc(pr_);
  alloc(phi_);
  alloc(rhs_);
  alloc(nu_);

  const int nxy = gp_.nx * gp_.ny;
  wm_ustar_.allocate(4 * std::size_t(nxy));
  wm_flux_.allocate(4 * std::size_t(nxy));
  wm_flux_.zero();
  {
    std::vector<real> ones(4 * std::size_t(nxy), real(1));  // WMPointUVW%ustar default = 1
    wm_ustar_.upload(ones.data(), ones.size());
  }
  const bool any_wm = gp_.wm_bottom || gp_.wm_top;
  wm_ = WallModel{any_wm ? wm_ustar_.get() : nullptr, wm_flux_.get(), nxy};

  st_.allocate(1);
  st_host_.allocate(1);
  ts_cap_ = opt_.batch + 2;
  ts_.allocate(std::size_t(ts_cap_));
  ts_host_.allocate(std::size_t(ts_cap_));

  frames_.n = int(cfg_.frames.size());
  for (int f = 0; f < frames_.n; ++f) {
    // Ring capacity = most frames one batch can produce: one per step, and no
    // more than the frame times crossed while time advances by batch * dt_max.
    const auto& fr = cfg_.frames[f];
    long fcap = opt_.batch + 1;
    if (fr.nframes > 1 && fr.end > fr.start && cfg_.ts.dt_max > 0) {
      const double interval = (fr.end - fr.start) / double(fr.nframes - 1);
      fcap = std::min<long>(fcap, long(opt_.batch * double(cfg_.ts.dt_max) / interval) + 2);
    }
    const std::size_t np = std::size_t(out_->frame_plane_size(f));
    frame_data_.emplace_back(std::size_t(fcap) * 4 * np);
    frame_times_.emplace_back(std::size_t(fcap));
    frame_host_.emplace_back(std::size_t(fcap) * 4 * np);
    frame_times_host_.emplace_back(std::size_t(fcap));
    frames_.f[f] = FrameDesc{fr.direction, out_->frame_index(f), int(fcap), frame_data_.back().get(),
                             frame_times_.back().get()};
  }
  frames_written_.assign(frames_.n, -1);
  frame_time_log_.assign(frames_.n, {});
}

void Simulation::upload_state() { CUDA_CHECK(cudaMemcpy(st_.get(), &st0_, sizeof(StepState), cudaMemcpyHostToDevice)); }

StepState Simulation::state() const {
  StepState s;
  CUDA_CHECK(cudaMemcpy(&s, st_.get(), sizeof(StepState), cudaMemcpyDeviceToHost));
  return s;
}

void Simulation::initialize() {
  const auto t0 = Clock::now();
  // ---- device step state ----
  StepState& s = st0_;
  std::memset(&s, 0, sizeof s);
  s.time = cfg_.ts.start_time;
  s.end_time = cfg_.ts.end_time;
  s.dt = cfg_.ts.dt_min;
  s.dt_max = cfg_.ts.dt_max;
  s.dt_min = cfg_.ts.dt_min;
  s.CFL = cfg_.ts.CFL;
  s.max_steps = cfg_.ts.max_steps;
  s.active = 1;
  // main.f90 enters the time loop only if end_time > start_time and max steps >= 1
  s.stop = (cfg_.ts.max_steps < 1 || cfg_.ts.end_time <= cfg_.ts.start_time) ? 1 : 0;
  s.averaging = cfg_.averaging() ? 1 : 0;
  s.avg_t1 = cfg_.timeavg1;
  s.avg_t2 = cfg_.timeavg2;
  s.n_frames = frames_.n;
  for (int f = 0; f < frames_.n; ++f) {
    s.frame_number[f] = -1;
    s.frame_start[f] = cfg_.frames[f].start;
    s.frame_end[f] = cfg_.frames[f].end;
    s.frame_n[f] = cfg_.frames[f].nframes;
  }
  upload_state();

  initial_conditions();

  // ---- outputs at the start time (OutTStep before the time loop) ----
  if (opt_.write_outputs) out_->init_time_series();
  const double t = s.time;
  for (int f = 0; f < frames_.n; ++f) {
    const auto& fr = cfg_.frames[f];
    const double interval = fr.nframes > 1 ? (fr.end - fr.start) / double(fr.nframes - 1) : 0.0;
    const bool due = fr.nframes > 1 ? (t >= fr.start && t <= fr.end + interval) : t >= fr.start;
    s.frame_trigger[f] = due ? 1 : 0;
    if (due) {
      s.frame_number[f] = 0;
      CUDA_CHECK(cudaMemcpy(frame_times_[f].get(), &t, sizeof(double), cudaMemcpyHostToDevice));
    }
  }
  TimeSeriesSample s0{0, t, t, 0, 0};
  CUDA_CHECK(cudaMemcpy(ts_.get(), &s0, sizeof s0, cudaMemcpyHostToDevice));
  upload_state();
  const Vel u = vel(0);
  launch_end_step(gp_, pr_.get(), wm_, st_.get(), ts_.get(), ts_cap_, frames_, false, stream_);
  launch_frames(gp_, u, pr_.get(), frames_, st_.get(), stream_);
  // TMarchRK3, first call: BoundUVW(U, V, W)
  launch_fill_velocity_ghosts(gp_, u, stream_);
  stream_.sync();
  drain(false);

  if (opt_.profile) prof_ = std::make_unique<StepProfiler>();
  if (opt_.use_graphs) build_graphs();
  stats_.init_seconds = seconds_since(t0);
}

void Simulation::initial_conditions() {
  const InitialVelocity iv = make_initial_velocity(cfg_, grid_, opt_.rng_threads, opt_.stg_dt_aliased);
  const std::size_t n = std::size_t(gp_.L.size);
  u_[0][0].upload(iv.U.data(), n);
  u_[0][1].upload(iv.V.data(), n);
  u_[0][2].upload(iv.W.data(), n);
  launch_fill_scalar(nu_.get(), gp_.L.size, pp_.nu_mol, stream_);

  const Vel u = vel(0);
  StepState* st = st_.get();
  // BoundUVW + PressureCorrection(U, V, W, Pr, Q, 1): projection with dt2 = 1.
  // Velocity ghosts are *not* refreshed afterwards (as in ELMM, where the
  // following SubgridModel / ComputeUVWFluxesWM see the pre-projection ghosts).
  launch_fill_velocity_ghosts(gp_, u, stream_);
  launch_divergence(gp_, u, rhs_.get(), 0, st, stream_);
  poisson_->solve(phi_.get(), rhs_.get(), stream_);
  launch_projection(gp_, u, pr_.get(), phi_.get(), 0, false, st, stream_);
  launch_stage_prologue(gp_, pp_, u, tmp3(adv_), nu_.get(), wm_, false, false, st, stream_);
  stream_.sync();
}

void Simulation::enqueue_step(int parity, cudaStream_t s) {
  StepState* st = st_.get();
  Vel in = vel(parity), out = vel(1 - parity);
  const Vel adv = tmp3(adv_), advf = tmp3(advf_), tend = tmp3(tend_);
  const auto mark = [&](const char* label) {
    if (prof_) prof_->mark(label, s);
  };

  launch_begin_step(st, s);
  mark("begin_step");
  for (int stage = 1; stage <= 3; ++stage) {
    // SubgridStresses + advection (+ TimeStepLength before the first stage)
    launch_stage_prologue(gp_, pp_, in, adv, nu_.get(), wm_, true, stage == 1, st, s);
    mark("prologue");
    // Convection (explicit filter) + OtherTerms
    if (pp_.filter) {
      launch_filter_xy(gp_, adv, advf, st, s);
      mark("filter_xy");
    }
    MomentumArgs m{in, adv, advf, nu_.get(), pr_.get(), wm_, tend, out};
    launch_momentum(gp_, pp_, m, stage, st, s);
    mark("momentum");
    // PressureCorrection
    launch_divergence(gp_, out, rhs_.get(), stage, st, s);
    mark("divergence");
    poisson_->solve(phi_.get(), rhs_.get(), s);
    mark("poisson");
    launch_projection(gp_, out, pr_.get(), phi_.get(), stage, true, st, s);
    mark("projection");
    std::swap(in, out);  // exchange_alloc(U, U2)
  }
  // time advance + OutTStep
  launch_end_step(gp_, pr_.get(), wm_, st, ts_.get(), ts_cap_, frames_, true, s);
  if (cfg_.averaging()) launch_accumulate_averages(gp_, in, pr_.get(), tmp3(avg_), pr_avg_.get(), st, s);
  launch_frames(gp_, in, pr_.get(), frames_, st, s);
  mark("step_end");
}

void Simulation::build_graphs() {
  for (int parity = 0; parity < 2; ++parity) {
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    try {
      if (prof_) prof_->begin(stream_);
      enqueue_step(parity, stream_);
    } catch (...) {
      cudaStreamEndCapture(stream_, &g);
      throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
    CUDA_CHECK(cudaGraphInstantiate(&graph_[parity], g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
  }
}

void Simulation::launch_batch(int n) {
  long step = st_host_[0].step;  // buffer parity = completed steps (mod 2)
  for (int b = 0; b < n; ++b, ++step) {
    const int parity = int(step % 2);
    if (opt_.use_graphs) CUDA_CHECK(cudaGraphLaunch(graph_[parity], stream_));
    else enqueue_step(parity, stream_);
  }
}

void Simulation::print_profile() const {
  if (prof_) prof_->print(double(gp_.L.size) * sizeof(real) / 1e6);
}

void Simulation::drain(bool print) {
  // 1) small state + time-series ring
  CUDA_CHECK(cudaMemcpyAsync(st_host_.get(), st_.get(), sizeof(StepState), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(ts_host_.get(), ts_.get(), sizeof(TimeSeriesSample) * ts_cap_, cudaMemcpyDeviceToHost,
                             stream_));
  stream_.sync();
  // 2) only the frame slots written since the last drain
  bool copied = false;
  for (int f = 0; f < frames_.n; ++f) {
    const int cap = frames_.f[f].capacity;
    const std::size_t slot_size = 4 * std::size_t(out_->frame_plane_size(f));
    for (long n = frames_written_[f] + 1; n <= st_host_[0].frame_number[f]; ++n) {
      const long slot = n % cap;
      CUDA_CHECK(cudaMemcpyAsync(frame_host_[f].get() + slot * slot_size, frame_data_[f].get() + slot * slot_size,
                                 slot_size * sizeof(real), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(frame_times_host_[f].get() + slot, frame_times_[f].get() + slot, sizeof(double),
                                 cudaMemcpyDeviceToHost, stream_));
      copied = true;
    }
  }
  if (copied) stream_.sync();
  const StepState& s = st_host_[0];

  for (long i = ts_drained_; i < s.ts_count; ++i) {
    const TimeSeriesSample& smp = ts_host_[std::size_t(i % ts_cap_)];
    if (print && !opt_.quiet && smp.step > 0) {
      std::printf("tstep: %12ld   time: %12.6f\n", smp.step, smp.time0);
      std::printf("  dt: %12.6f\n", double(smp.dt));
    }
    series_.push_back(smp);
  }
  ts_drained_ = s.ts_count;

  for (int f = 0; f < frames_.n; ++f) {
    const int cap = frames_.f[f].capacity;
    const std::size_t np = std::size_t(out_->frame_plane_size(f));
    for (long n = frames_written_[f] + 1; n <= s.frame_number[f]; ++n) {
      const long slot = n % cap;
      if (opt_.write_outputs) out_->write_frame(f, n, frame_host_[f].get() + slot * 4 * np);
      frame_time_log_[f].push_back(frame_times_host_[f][std::size_t(slot)]);
    }
    frames_written_[f] = s.frame_number[f];
  }
  if (opt_.write_outputs && series_.size() >= 10000) {  // like ELMM's time_series_max_length
    out_->append_time_series(series_);
    series_.clear();
  }
}

void Simulation::run() {
  stream_.sync();
  const auto t0 = Clock::now();
  while (!st_host_[0].stop) {
    // Steps launched after the run has stopped are skipped on the device, but
    // their Poisson solves (library kernels) still execute; avoid most of them
    // by not launching beyond the step limit / the estimated end of the run.
    const StepState& s = st_host_[0];
    long n = std::min<long>(opt_.batch, s.max_steps - s.step);
    if (s.step > 0 && s.dt > 0) n = std::min<long>(n, long((s.end_time - s.time) / double(s.dt)) + 2);
    if (prof_) n = std::min<long>(n, StepProfiler::kBatch);
    launch_batch(int(std::max<long>(n, 1)));
    drain(true);
    // the events hold the timestamps of the last step of the batch
    if (prof_) prof_->collect(s.step > StepProfiler::kBatch && !s.stop);
  }
  stats_.wall_seconds = seconds_since(t0);
  stats_.steps = st_host_[0].step;
  stats_.time = st_host_[0].time;
  stats_.status = st_host_[0].status;
  if (stats_.status == 1) std::printf(" Time limit reached.\n");
  if (stats_.status == 3) std::printf(" Solution diverged. 1\n");
}

HostField Simulation::download(const DeviceBuffer<real>& b) const {
  HostField h;
  h.L = &gp_.L;
  h.v.resize(std::size_t(gp_.L.size));
  b.download(h.v.data(), h.v.size());
  return h;
}

HostField Simulation::download_u(int comp) const { return download(u_[st_host_[0].step % 2][comp]); }

void Simulation::finalize() {
  stream_.sync();
  if (!opt_.write_outputs) return;
  const int cur = int(st_host_[0].step % 2);
  HostField U = download(u_[cur][0]), V = download(u_[cur][1]), W = download(u_[cur][2]), P = download(pr_);
  {  // FixPressureToReference: zero mean over the top layer (applied lazily, see projection kernel)
    double sum = 0;
    for (int j = 1; j <= gp_.ny; ++j)
      for (int i = 1; i <= gp_.nx; ++i) sum += P(i, j, gp_.nz);
    const real ref = real(sum / (double(gp_.nx) * gp_.ny));
    for (auto& x : P.v) x -= ref;
  }
  out_->write_final_fields(U, V, W, P);
  out_->append_time_series(series_);
  series_.clear();
  const double t = st_host_[0].time;
  if (cfg_.averaging() && t >= cfg_.timeavg1) {
    HostField Ua = download(avg_[0]), Va = download(avg_[1]), Wa = download(avg_[2]), Pa = download(pr_avg_);
    if (t > cfg_.timeavg1 && t < cfg_.timeavg2) {  // OutputAvg: rescale an unfinished averaging window
      const real factor = real((cfg_.timeavg2 - cfg_.timeavg1) / (t - cfg_.timeavg1));
      for (auto* f : {&Ua, &Va, &Wa, &Pa})
        for (auto& x : f->v) x *= factor;
    }
    out_->write_averages(Ua, Va, Wa, Pa);
  }
  for (int f = 0; f < frames_.n; ++f) out_->write_frame_times(f, frame_time_log_[f]);
}

}  // namespace elmm
