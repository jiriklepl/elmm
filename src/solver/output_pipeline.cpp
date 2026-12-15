#include "solver/output_pipeline.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/outputs.hpp"
#include "io/profiles.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

namespace {
// A ring of `capacity` slots holds at most that many items produced since the last drain.
void check_ring(const char* what, long produced, long capacity) {
  if (produced > capacity)
    throw std::logic_error(std::string("output pipeline: the ") + what + " ring overflowed (" +
                           std::to_string(produced) + " since the last drain, capacity " + std::to_string(capacity) +
                           ")");
}
}  // namespace

OutputPipeline::OutputPipeline(const EffectiveConfig& e, const RunOptions& o, const GridParams& gp,
                               const PhysicsParams& pp, ScalarFields& sf)
    : e_(e), c_(e.c), o_(o), gp_(gp), pp_(pp), out_(e, o.output_dir, o.write_outputs) {
  const auto n = std::size_t(gp_.L.size);
  const auto alloc = [&](DeviceBuffer<real>& b) {
    b.allocate(n);
    b.zero();
  };
  const std::size_t ns = e_.scalar_kind.size();

  // ---- time averages and statistics ----
  sc_avg_.resize(ns);
  sc_var_.resize(ns);
  sc_fl_.resize(3 * ns);
  if (e_.averaging) {
    for (auto& b : avg_) alloc(b);
    alloc(pr_avg_);
    for (std::size_t c = 0; c < ns; ++c) {
      const int kind = e_.scalar_kind[c];
      const bool avg = kind == 0 ? c_.out.avg_temperature : kind == 1 ? c_.out.avg_moisture : c_.out.scalars_avg;
      if (avg) alloc(sc_avg_[c]);
      if (kind >= 2 && c_.out.scalars_variance) alloc(sc_var_[c]);
      if (kind >= 2 && c_.out.avg_flux_scalar)
        for (std::size_t a = 0; a < 3; ++a) alloc(sc_fl_[3 * c + a]);
    }
    // avg_UU_prime: <uu>, <vv>, <ww>, <uv>, <uw>, <vw> and their subgrid parts, subgrid TKE
    if (c_.out.avg_UU_prime > 0) {
      stress_buf_.resize(13);
      for (auto& b : stress_buf_) alloc(b);
      real** dst[13] = {&stress_.uu,     &stress_.vv,     &stress_.ww,     &stress_.uv,     &stress_.uw,
                        &stress_.vw,     &stress_.uu_sgs, &stress_.vv_sgs, &stress_.ww_sgs, &stress_.uv_sgs,
                        &stress_.uw_sgs, &stress_.vw_sgs, &stress_.tke_sgs};
      for (std::size_t q = 0; q < 13; ++q) *dst[q] = stress_buf_[q].get();
      stress_.tke_width = e_.tke_width;
    }
  }

  // ---- time series and scalar sums ----
  ts_cap_ = e_.series_capacity;
  ts_.allocate(std::size_t(ts_cap_));
  ts_host_.allocate(std::size_t(ts_cap_));
  if (c_.out.scalsum_time && c_.num_scalars > 0) {
    const auto nsum = std::size_t(c_.num_scalars);
    scalsum_partial_.allocate(nsum * kScalarSumBlocks);
    scalsum_ring_.allocate(nsum * std::size_t(ts_cap_));
    scalsum_host_.allocate(nsum * std::size_t(ts_cap_));
  }

  // ---- frames ----
  frames_.n = int(c_.frames.size());
  for (int f = 0; f < frames_.n; ++f) {
    FrameDesc fd = out_.frame_layout(f);
    fd.capacity = e_.frame_capacity[std::size_t(f)];
    const std::size_t slots = std::size_t(fd.capacity) * std::size_t(fd.nvalues) *
                              std::size_t(out_.frame_plane_size(f));
    frame_data_.emplace_back(slots);
    frame_times_.emplace_back(std::size_t(fd.capacity));
    frame_host_.emplace_back(slots);
    frame_times_host_.emplace_back(std::size_t(fd.capacity));
    fd.data = frame_data_.back().get();
    fd.times = frame_times_.back().get();
    frames_.f[f] = fd;
  }
  frames_.temperature_ref = c_.temperature_ref;
  frames_.moisture_ref = c_.moisture_ref;
  if (frames_.n > 0 && e_.general_walls) {  // the cell types of the obstacles (none without bodies)
    const std::vector<int>& prtype = e_.obstacles.Prtype;
    std::vector<unsigned char> solid(prtype.size());
    for (std::size_t q = 0; q < solid.size(); ++q) solid[q] = prtype[q] > 0;
    frame_solid_.allocate(solid.size());
    frame_solid_.upload(solid.data(), solid.size());
    frames_.solid = frame_solid_.get();
  }
  frames_written_.assign(std::size_t(frames_.n), -1);
  frame_time_log_.assign(std::size_t(frames_.n), {});

  // ---- vertical profiles (AllocateOutputs): the averaging windows and the instantaneous profiles ----
  if (!e_.profiles) return;
  const auto& pc = c_.profiles;
  const real t0 = e_.ts.start_time, t1 = e_.ts.end_time;
  const real avg_end = std::min(pc.average_end, t1), run_end = std::min(pc.running_end, t1);
  const real inst_end = std::min(pc.instant_end, t1);
  const real avg_start = std::max(pc.average_start, t0), run_start = std::max(pc.running_start, t0);
  const real inst_start = std::max(pc.instant_start, t0);
  std::vector<double> ws, we;
  const std::string dir = o_.output_dir + (o_.output_dir.empty() || o_.output_dir.back() == '/' ? "" : "/");
  if (avg_end > avg_start) {
    prof_windows_.push_back({.dir = dir + "average_profiles/", .end = avg_end});
    ws.push_back(avg_start);
    we.push_back(avg_end);
  }
  if (run_end > run_start && pc.running_interval > 0) {
    const long nw = long(std::ceil((run_end - run_start) / pc.running_interval));
    for (long k = 1; k <= nw; ++k) {
      const real a = run_start + real(k - 1) * pc.running_interval, b = run_start + real(k) * pc.running_interval;
      prof_windows_.push_back({.dir = dir + "average_profiles-" + std::to_string(k) + "/", .end = b});
      ws.push_back(a);
      we.push_back(b);
    }
  }
  const bool inst = inst_end > inst_start;
  if (inst) prof_inst_dir_ = dir + "instant_profiles/";
  if (o_.write_outputs) {
    for (const auto& w : prof_windows_) std::filesystem::create_directories(w.dir);
    if (inst) std::filesystem::create_directories(prof_inst_dir_);
  }

  ProfileBuffers& pb = pb_;
  pb.nlev = gp_.nz + 2;
  const std::size_t np = std::size_t(kNumProfileQuantities) * std::size_t(pb.nlev);
  prof_cur_.allocate(np);
  prof_cur_.zero();
  pb.cur = prof_cur_.get();
  {  // about 16 blocks of the column sums per multiprocessor, at least 256 columns each
    int device = 0, sms = 1;
    cuda_check(cudaGetDevice(&device));
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const int ncol = gp_.nx * gp_.ny;
    pb.chunks = std::clamp(div_up(16L * sms, pb.nlev), 1, std::max(1, ncol / 256));
    prof_part_.allocate(np * std::size_t(pb.chunks));
    pb.part = prof_part_.get();
  }
  if (ns > 0) {  // temperature (0) and moisture (1); passive scalars have no profiles here
    prof_flux_.allocate(2 * std::size_t(pb.nlev));
    prof_flux_.zero();
    pb.adv_flux = prof_flux_.get();
    sf.flux_profile = pb.adv_flux;
    const std::size_t npart = scalar_flux_partial_size(gp_);
    prof_flux_part_.allocate(2 * npart);
    for (std::size_t c = 0; c < ns; ++c) {
      const auto kind = static_cast<std::size_t>(e_.scalar_kind[c]);
      if (kind >= 2) continue;
      sf.spec[c].flux_profile = pb.adv_flux + std::ptrdiff_t(kind) * pb.nlev;
      sf.spec[c].flux_partial = prof_flux_part_.get() + kind * npart;
    }
  }
  pb.tke_width = e_.tke_width;
  pb.ground_tflux = e_.ground_sum.tflux;
  pb.ground_mflux = e_.ground_sum.mflux;
  pb.n_windows = int(prof_windows_.size());
  if (pb.n_windows) {
    prof_win_.allocate(np * prof_windows_.size());
    prof_win_.zero();
    prof_win_start_.allocate(ws.size());
    prof_win_end_.allocate(we.size());
    prof_win_start_.upload(ws.data(), ws.size());
    prof_win_end_.upload(we.data(), we.size());
    pb.win = prof_win_.get();
    pb.win_start = prof_win_start_.get();
    pb.win_end = prof_win_end_.get();
  }
  pb.inst_capacity = e_.profile_capacity;
  prof_ring_.allocate(np * std::size_t(pb.inst_capacity));
  pb.inst_ring = prof_ring_.get();
  prof_inst_.enabled = inst;
  prof_inst_.start = inst_start;
  prof_inst_.end = inst_end;
  prof_inst_.interval = pc.instant_interval;
}

OutputPipeline::~OutputPipeline() = default;

void OutputPipeline::schedule(StepState& s) const {
  s.averaging = e_.averaging ? 1 : 0;
  s.avg_t1 = c_.timeavg1;
  s.avg_t2 = c_.timeavg2;
  s.n_frames = frames_.n;
  for (int f = 0; f < frames_.n; ++f) {
    s.frame_number[f] = -1;
    s.frame_start[f] = c_.frames[std::size_t(f)].start;
    s.frame_end[f] = c_.frames[std::size_t(f)].end;
    s.frame_n[f] = c_.frames[std::size_t(f)].nframes;
  }
  s.prof_inst = prof_inst_.enabled ? 1 : 0;
  s.prof_inst_number = -1;
  s.prof_inst_start = prof_inst_.start;
  s.prof_inst_end = prof_inst_.end;
  s.prof_inst_interval = prof_inst_.interval;
}

void OutputPipeline::start(const StepState& s) {
  if (o_.write_outputs) out_.init_time_series();
  const double t = s.time;
  for (int f = 0; f < frames_.n; ++f)
    if (s.frame_trigger[f])
      cuda_check(cudaMemcpy(frame_times_[std::size_t(f)].get() + s.frame_number[f] % frames_.f[f].capacity, &t,
                            sizeof(double), cudaMemcpyHostToDevice));
  const TimeSeriesSample s0{.step = 0, .time = t, .time0 = t, .dt = 0, .ustar = 0, .ustar_pr = 0};
  cuda_check(cudaMemcpy(ts_.get() + s.ts_count % ts_cap_, &s0, sizeof s0, cudaMemcpyHostToDevice));
}

// OutTStep: with profiles, ComputeViscsWM on the end-of-step velocity (README quirk 8);
// the scalar ghost cells, which the profiles and the scalar statistics read (ELMM's are up
// to date at both points: InitialConditions ends with Bound*, every stage of ScalarRK3 too);
// the time advance and the time-series sample; the time averages and statistics; frames;
// profiles.
void OutputPipeline::enqueue_end_of_step(const StepSolution& sol, bool initial, StepState* st, cudaStream_t s) {
  const std::size_t ns = e_.scalar_kind.size();
  const auto scalar = [&](int kind) -> real* {
    for (std::size_t c = 0; c < ns; ++c)
      if (e_.scalar_kind[c] == kind) return sol.scalars.in[c];
    return nullptr;
  };
  if (e_.profiles) launch_scalar_wall_points(gp_, pp_, sol.u, sol.nu, sol.wm, false, st, s);
  if (ns > 0 && (e_.profiles || e_.scalar_stats)) launch_scalar_bounds(gp_, sol.scalars, st, s);
  launch_end_step(gp_, sol.pr, sol.wm, st, ts_.get(), ts_cap_, frames_, !initial, s, sol.ob);
  if (scalsum_ring_.get()) {
    std::vector<const real*> passive;
    for (std::size_t c = 0; c < ns; ++c)
      if (e_.scalar_kind[c] >= 2) passive.push_back(sol.scalars.in[c]);
    launch_scalar_sums(gp_, passive, scalsum_partial_.get(), scalsum_ring_.get(), ts_cap_, st, s);
  }
  if (e_.averaging) {  // at the start time too, with the weight the step clock gave the initial state
    const real* sc[2] = {nullptr, nullptr};
    real* sca[2] = {nullptr, nullptr};
    for (std::size_t c = 0; c < ns; ++c) {
      const int kind = e_.scalar_kind[c];
      if (kind < 2 && sc_avg_[c].get()) {
        sc[kind] = sol.scalars.in[c];
        sca[kind] = sc_avg_[c].get();
      }
    }
    const Vel avg{.u = avg_[0].get(), .v = avg_[1].get(), .w = avg_[2].get()};
    launch_accumulate_averages(gp_, sol.u, sol.pr, sc, avg, pr_avg_.get(), sca, st, s);
    if (stress_.uu) launch_accumulate_stresses(gp_, sol.u, sol.nu, pp_.nu_mol, stress_, st, s);
    for (std::size_t c = 0; c < ns; ++c) {
      if (e_.scalar_kind[c] < 2) continue;
      ScalarStats ss;
      ss.s = sol.scalars.in[c];
      ss.avg = sc_avg_[c].get();
      ss.var = sc_var_[c].get();
      for (std::size_t a = 0; a < 3; ++a) ss.fl[a] = sc_fl_[3 * c + a].get();
      if (ss.avg || ss.var || ss.fl[0]) launch_accumulate_scalar_stats(gp_, sol.u, sol.tdiff, ss, st, s);
    }
  }
  launch_frames(gp_, sol.u, sol.pr, scalar(0), scalar(1), frames_, st, s);
  for (int l = 0; l < c_.num_scalars; ++l) launch_frame_scalar(gp_, scalar(2 + l), l, frames_, st, s);
  if (e_.profiles) {
    launch_profile_sums(gp_, pp_, sol.u, sol.nu, ns ? sol.tdiff : nullptr, scalar(0), scalar(1), pb_, st, s);
    launch_profile_accumulate(pb_, st, s);
  }
}

void OutputPipeline::drain(const StepState* st, StepState* st_host, bool print, cudaStream_t s) {
  // 1) the step state and the rings of samples
  cuda_check(cudaMemcpyAsync(st_host, st, sizeof(StepState), cudaMemcpyDeviceToHost, s));
  cuda_check(cudaMemcpyAsync(ts_host_.get(), ts_.get(), sizeof(TimeSeriesSample) * std::size_t(ts_cap_),
                             cudaMemcpyDeviceToHost, s));
  const auto nsum = std::size_t(c_.num_scalars);
  if (scalsum_ring_.get())
    cuda_check(cudaMemcpyAsync(scalsum_host_.get(), scalsum_ring_.get(), sizeof(real) * nsum * std::size_t(ts_cap_),
                               cudaMemcpyDeviceToHost, s));
  cuda_check(cudaStreamSynchronize(s));
  const StepState& hs = *st_host;
  check_ring("time-series", hs.ts_count - ts_drained_, ts_cap_);
  // 2) only the frame slots written since the last drain
  bool copied = false;
  for (int f = 0; f < frames_.n; ++f) {
    const auto fi = std::size_t(f);
    const int cap = frames_.f[f].capacity;
    check_ring("frame", hs.frame_number[f] - frames_written_[fi], cap);
    const std::size_t slot_size = std::size_t(frames_.f[f].nvalues) * std::size_t(out_.frame_plane_size(f));
    for (long n = frames_written_[fi] + 1; n <= hs.frame_number[f]; ++n) {
      const long slot = n % cap;
      cuda_check(cudaMemcpyAsync(frame_host_[fi].get() + slot * slot_size, frame_data_[fi].get() + slot * slot_size,
                                 slot_size * sizeof(real), cudaMemcpyDeviceToHost, s));
      cuda_check(cudaMemcpyAsync(frame_times_host_[fi].get() + slot, frame_times_[fi].get() + slot, sizeof(double),
                                 cudaMemcpyDeviceToHost, s));
      copied = true;
    }
  }
  if (copied) cuda_check(cudaStreamSynchronize(s));

  for (long i = ts_drained_; i < hs.ts_count; ++i) {
    const TimeSeriesSample& smp = ts_host_[std::size_t(i % ts_cap_)];
    if (print && !o_.quiet && smp.step > 0) {
      std::printf("tstep: %12ld   time: %12.6f\n", smp.step, smp.time0);
      std::printf("  dt: %12.6f\n", double(smp.dt));
    }
    series_.push_back(smp);
    if (scalsum_ring_.get()) {
      const real* row = scalsum_host_.get() + std::size_t(i % ts_cap_) * nsum;
      scalsum_series_.insert(scalsum_series_.end(), row, row + nsum);
    }
  }
  ts_drained_ = hs.ts_count;

  for (int f = 0; f < frames_.n; ++f) {
    const auto fi = std::size_t(f);
    const int cap = frames_.f[f].capacity;
    const std::size_t slot_size = std::size_t(frames_.f[f].nvalues) * std::size_t(out_.frame_plane_size(f));
    for (long n = frames_written_[fi] + 1; n <= hs.frame_number[f]; ++n) {
      const long slot = n % cap;
      if (o_.write_outputs) out_.write_frame(f, n, frame_host_[fi].get() + slot * slot_size);
      frame_time_log_[fi].push_back(frame_times_host_[fi][std::size_t(slot)]);
    }
    frames_written_[fi] = hs.frame_number[f];
  }
  drain_profiles(hs, false);
  constexpr std::size_t kSeriesChunk = 10000;  // like ELMM's time_series_max_length
  if (o_.write_outputs && series_.size() >= kSeriesChunk) {
    out_.append_time_series(series_);
    series_.clear();
    out_.append_scalar_sums(scalsum_series_);
    scalsum_series_.clear();
  } else if (!o_.write_outputs && series_.size() >= 2 * kSeriesChunk) {
    // nothing is written: keep the initial sample and the latest ones, so that memory stays bounded
    const auto drop = static_cast<std::ptrdiff_t>(series_.size() - kSeriesChunk - 1);
    series_.erase(series_.begin() + 1, series_.begin() + 1 + drop);
    const auto per = static_cast<std::ptrdiff_t>(c_.num_scalars);
    if (per > 0 && std::ssize(scalsum_series_) >= per * (drop + 1))
      scalsum_series_.erase(scalsum_series_.begin() + per, scalsum_series_.begin() + per * (1 + drop));
  }
}

void OutputPipeline::drain_profiles(const StepState& s, bool final) {
  if (!e_.profiles || !o_.write_outputs) return;
  const std::size_t n = std::size_t(kNumProfileQuantities) * std::size_t(pb_.nlev);
  std::vector<real> buf(n);
  check_ring("instantaneous-profile", s.prof_inst_number - prof_inst_written_, pb_.inst_capacity);
  for (long k = prof_inst_written_ + 1; k <= s.prof_inst_number; ++k) {
    const long slot = k % pb_.inst_capacity;
    cuda_check(cudaMemcpy(buf.data(), pb_.inst_ring + slot * long(n), n * sizeof(real), cudaMemcpyDeviceToHost));
    save_profiles(e_, buf, prof_inst_dir_, k + 1);
  }
  prof_inst_written_ = s.prof_inst_number;
  for (std::size_t w = 0; w < prof_windows_.size(); ++w) {
    auto& win = prof_windows_[w];
    // no later step can add to a window that ended before the current time
    if (win.saved || !(final || s.time > win.end)) continue;
    cuda_check(cudaMemcpy(buf.data(), pb_.win + w * n, n * sizeof(real), cudaMemcpyDeviceToHost));
    save_profiles(e_, buf, win.dir, 0);
    win.saved = true;
  }
}

HostField OutputPipeline::download(const real* p) const {
  HostField h;
  h.L = &gp_.L;
  h.v.resize(std::size_t(gp_.L.size));
  cuda_check(cudaMemcpy(h.v.data(), p, h.v.size() * sizeof(real), cudaMemcpyDeviceToHost));
  return h;
}

void OutputPipeline::finish(const StepSolution& final, const StepState& s) {
  if (!o_.write_outputs) return;
  const std::size_t ns = e_.scalar_kind.size();
  const auto scalar = [&](int kind) -> const real* {
    for (std::size_t c = 0; c < ns; ++c)
      if (e_.scalar_kind[c] == kind) return final.scalars.in[c];
    return nullptr;
  };
  const HostField U = download(final.u.u), V = download(final.u.v), W = download(final.u.w);
  HostField P = download(final.pr);  // shifted by the reference pressure below
  OutputScalars sc;
  HostField T, Q, Nu;
  if (c_.enable_buoyancy) sc.T = &(T = download(scalar(0)));
  if (c_.enable_moisture) sc.Q = &(Q = download(scalar(1)));
  if (c_.out.out_viscosity) sc.visc = &(Nu = download(final.nu));
  {  // FixPressureToReference: zero mean over the top layer (applied lazily, see projection kernel)
    double sum = 0;
    for (int j = 1; j <= gp_.ny; ++j)
      for (int i = 1; i <= gp_.nx; ++i) sum += P(i, j, gp_.nz);
    const real ref = real(sum / (double(gp_.nx) * gp_.ny));
    for (auto& x : P.v) x -= ref;
  }
  out_.write_final_fields(U, V, W, P, sc);
  std::vector<HostField> passive_now;
  for (std::size_t c = 0; c < ns; ++c)
    if (e_.scalar_kind[c] >= 2) passive_now.push_back(download(final.scalars.in[c]));
  if (c_.num_scalars > 0 && c_.out.scalars) out_.write_scalars(passive_now);
  out_.append_time_series(series_);
  series_.clear();
  out_.append_scalar_sums(scalsum_series_);
  scalsum_series_.clear();
  const real t = s.time;
  if (e_.averaging && t > c_.timeavg1) {
    HostField Ua = download(avg_[0].get()), Va = download(avg_[1].get()), Wa = download(avg_[2].get()),
              Pa = download(pr_avg_.get());
    OutputScalars sa;
    HostField Ta, Qa;
    std::vector<HostField*> fields{&Ua, &Va, &Wa, &Pa};
    std::vector<HostField> s_avg, s_var, s_fl;  // passive scalars
    for (std::size_t c = 0; c < ns; ++c) {
      const int kind = e_.scalar_kind[c];
      if (kind == 0 && sc_avg_[c].get()) {
        Ta = download(sc_avg_[c].get());
        fields.push_back(&Ta);
        sa.T = &Ta;
      }
      if (kind == 1 && sc_avg_[c].get()) {
        Qa = download(sc_avg_[c].get());
        fields.push_back(&Qa);
        sa.Q = &Qa;
      }
      if (kind >= 2 && sc_avg_[c].get()) s_avg.push_back(download(sc_avg_[c].get()));
      if (kind >= 2 && sc_var_[c].get()) s_var.push_back(download(sc_var_[c].get()));
      if (kind >= 2 && sc_fl_[3 * c].get())
        for (std::size_t a = 0; a < 3; ++a) s_fl.push_back(download(sc_fl_[3 * c + a].get()));
    }
    std::unique_ptr<StressFields> stress;
    if (stress_.uu) {
      stress = std::make_unique<StressFields>();
      HostField* dst[13] = {&stress->uu,     &stress->vv,     &stress->ww,     &stress->uv,     &stress->uw,
                            &stress->vw,     &stress->uu_sgs, &stress->vv_sgs, &stress->ww_sgs, &stress->uv_sgs,
                            &stress->uw_sgs, &stress->vw_sgs, &stress->tke_sgs};
      for (std::size_t q = 0; q < 13; ++q) {
        *dst[q] = download(stress_buf_[q].get());
        fields.push_back(dst[q]);
      }
    }
    for (auto& f : s_avg) fields.push_back(&f);
    for (auto& f : s_var) fields.push_back(&f);
    for (auto& f : s_fl) fields.push_back(&f);
    if (t < c_.timeavg2) {  // OutputAvg, OutputScalarStats, OutputAvgFluxes: rescale an unfinished window
      const real factor = (c_.timeavg2 - c_.timeavg1) / (t - c_.timeavg1);
      for (auto* f : fields)
        for (auto& x : f->v) x *= factor;
    }
    out_.write_averages(Ua, Va, Wa, Pa, sa, stress.get());
    if (!s_avg.empty()) out_.write_scalar_stats(s_avg, s_var.empty() ? nullptr : &s_var);
    if (!s_fl.empty()) out_.write_scalar_fluxes(s_fl, s_avg, Ua, Va, Wa);
  }
  for (int f = 0; f < frames_.n; ++f) out_.write_frame_times(f, frame_time_log_[std::size_t(f)]);
  drain_profiles(s, true);  // OutputProfiles: ForceSave of the averaging windows
}

}  // namespace elmm
