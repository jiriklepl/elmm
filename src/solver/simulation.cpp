#include "solver/simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/precision.hpp"
#include "geometry/obstacles.hpp"
#include "init/initial_conditions.hpp"
#include "init/stg.hpp"
#include "io/outputs.hpp"
#include "io/profiles.hpp"
#include "physics/kernels.hpp"
#include "physics/poisson.hpp"
#include "physics/state.hpp"

namespace elmm {

namespace {
using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
}  // namespace

// Device time of each kernel group of a time step (--profile). While a step is
// captured into its CUDA graph, an event record is added after each group. The
// graphs then run as usual in short batches, and after each batch the events
// give the durations within its last step.
class StepProfiler {
 public:
  StepProfiler() {
    for (auto& e : ev_) cuda_check(cudaEventCreate(&e));
  }
  ~StepProfiler() {
    for (auto& e : ev_) cudaEventDestroy(e);
  }
  StepProfiler(const StepProfiler&) = delete;
  StepProfiler& operator=(const StepProfiler&) = delete;
  StepProfiler(StepProfiler&&) = delete;
  StepProfiler& operator=(StepProfiler&&) = delete;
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
      cuda_check(cudaEventElapsedTime(&ms, ev_[m], ev_[m + 1]));
      auto row = std::ranges::find_if(rows_, [&](const Row& r) { return r.label == label_[m]; });
      if (row == rows_.end()) row = rows_.insert(rows_.end(), Row{.label = label_[m], .launches = 0, .ms = 0.0});
      row->launches += 1;
      row->ms += ms;
    }
    steps_ += count;
  }
  void print(double field_mb) const {
    double total = 0;
    for (const Row& r : rows_) total += r.ms;
    if (steps_ == 0) {
      std::printf(" Kernel profile: no step sampled (every %dth step after the first %d is)\n", kBatch, kBatch);
      return;
    }
    std::printf(" Kernel profile: device time of %ld sampled steps (every %dth), one field = %.2f MB\n", steps_, kBatch,
                field_mb);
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
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t ndeps = 0;
#if CUDART_VERSION >= 13000
    cuda_check(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &deps, nullptr, &ndeps));
#else
    cuda_check(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &deps, &ndeps));
#endif
    if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("StepProfiler: stream is not capturing");
    cudaGraphNode_t node = nullptr;
    cuda_check(cudaGraphAddEventRecordNode(&node, graph, deps, ndeps, e));
#if CUDART_VERSION >= 13000
    cuda_check(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
    cuda_check(cudaStreamUpdateCaptureDependencies(s, &node, 1, cudaStreamSetCaptureDependencies));
#endif
  }
  static constexpr int kMaxMarks = 64;  // a step records at most 38
  struct Row {
    const char* label;
    long launches;
    double ms;
  };
  cudaEvent_t ev_[kMaxMarks + 1];
  const char* label_[kMaxMarks] = {};
  int n_ = 0;
  long steps_ = 0;
  std::vector<Row> rows_;
};

Simulation::Simulation(Config c, RunOptions o) : cfg_(std::move(c)), opt_(std::move(o)) {
  if (opt_.max_steps >= 0) cfg_.ts.max_steps = opt_.max_steps;
  if (opt_.end_time >= 0) cfg_.ts.end_time = opt_.end_time;
  if (int(cfg_.frames.size()) > kMaxFrameDomains) throw std::runtime_error("too many frame domains");
  opt_.batch = std::max(1, opt_.batch);
  if (opt_.profile && !opt_.use_graphs)
    std::printf(" --profile records into the CUDA graphs; --no-graphs is ignored\n");
  if (opt_.profile) opt_.use_graphs = true;

  grid_ = HostGrid::make(cfg_);
  gp_ = grid_.p;
  // With obstacles, or with wall-model walls in x, every wall-model point (also those
  // on the other domain walls) is a general one (ObstacleDev); the plane-based wall
  // models of the y and z walls are switched off.
  // Scalars need the general wall points (and face masks) with any no-slip side wall.
  const bool x_walls = cfg_.btype[West] == BcType::Noslip || cfg_.btype[East] == BcType::Noslip;
  const bool y_walls = cfg_.btype[South] == BcType::Noslip || cfg_.btype[North] == BcType::Noslip;
  general_walls_ = !cfg_.obstacles.empty() || (cfg_.wallmodeltype > 0 && (x_walls || (y_walls && cfg_.has_scalars())));
  if (general_walls_) gp_.wm_bottom = gp_.wm_top = gp_.wm_south = gp_.wm_north = false;

  // ---- physics parameters ----
  pp_.nu_mol = cfg_.molecular_viscosity;
  pp_.sgs = int(cfg_.sgs);
  {
    const real filter_ratio = cfg_.filtertype == 1 ? real(2) : real(1);  // filters.f90 filter_ratios
    const real width = filter_ratio * std::pow(gp_.dx * gp_.dy * gp_.dz, real(1) / real(3));
    switch (cfg_.sgs) {
      case SgsModel::Sigma: pp_.sgs_C = (cfg_.C_sigma * width) * (cfg_.C_sigma * width); break;
      case SgsModel::Smagorinsky: pp_.sgs_C = (width * cfg_.C_smagorinsky) * (width * cfg_.C_smagorinsky); break;
      case SgsModel::Vreman: pp_.sgs_C = cfg_.C_vreman * (filter_ratio * filter_ratio); break;
      case SgsModel::SigmaStability:  // C_StabSubgrid = 1.04; the stability correction never applies
        pp_.sgs_C = (real(1.04) * width) * (real(1.04) * width);
        pp_.pr_sgs = real(0.5);
        break;
      case SgsModel::WALE: pp_.sgs_C = (cfg_.C_wale * width) * (cfg_.C_wale * width); break;
      case SgsModel::MTS: {
        pp_.sgs_C = cfg_.C_mts;
        pp_.mts_rec_width = real(1) / std::pow(gp_.dx * gp_.dy * gp_.dz, real(1) / real(3));
        // FilterTopHat_no_Utype: the box of each component steps back from no-slip / Dirichlet sides
        const auto wall = [&](int side) {
          return cfg_.btype[side] == BcType::Noslip || cfg_.btype[side] == BcType::Dirichlet;
        };
        const int* n[3] = {gp_.Un, gp_.Vn, gp_.Wn};
        for (int c = 0; c < 3; ++c)
          for (int a = 0; a < 3; ++a) {
            pp_.mts_lo[c][a] = 1 + (wall(2 * a) ? 1 : 0);
            pp_.mts_hi[c][a] = n[c][a] - (wall(2 * a + 1) ? 1 : 0);
          }
        break;
      }
      default: break;
    }
  }
  pp_.filter = cfg_.filtertype;
  pp_.advection = cfg_.advection_method;
  pp_.coriolis = cfg_.coriolis;
  pp_.pr_grad_x = cfg_.pr_gradient_x;
  pp_.pr_grad_y = cfg_.pr_gradient_y;
  // wall distance of the first U/V point: |zW(0) - zPr(1)| and |zW(Wnz+1) - zPr(Prnz)|
  pp_.wm_dist_uv_bottom = std::abs(grid_.zW(0) - grid_.zPr(1));
  pp_.wm_dist_uv_top = std::abs(grid_.zW(gp_.Wn[2] + 1) - grid_.zPr(gp_.nz));
  // y walls (GetOutsideBoundariesWM_UVW): yV(0) - y(1) and yV(Vny+1) - y(ny) of each component
  pp_.wm_dist_uw_south = std::abs(grid_.yV(0) - grid_.yPr(1));
  pp_.wm_dist_uw_north = std::abs(grid_.yV(gp_.Vn[1] + 1) - grid_.yPr(gp_.ny));
  pp_.wm_dist_v_south = std::abs(grid_.yV(0) - grid_.yV(1));
  pp_.wm_dist_v_north = std::abs(grid_.yV(gp_.Vn[1] + 1) - grid_.yV(gp_.Vn[1]));
  pp_.wm_z0_south = cfg_.z0_side[South];
  pp_.wm_z0_north = cfg_.z0_side[North];
  pp_.wm_z0_bottom = cfg_.z0_side[Bottom];
  pp_.wm_z0_top = cfg_.z0_side[Top];
  // Surface temperature flux of the wall points (GetOutsideBoundariesWM): the
  // constant-flux condition of the temperature, pointing into the domain.
  if (cfg_.enable_buoyancy) {
    if (cfg_.temperature.btype[Bottom] == int(BcType::ConstFlux)) pp_.wm_tflux_bottom = cfg_.temperature.side[Bottom];
    if (cfg_.temperature.btype[Top] == int(BcType::ConstFlux)) pp_.wm_tflux_top = -cfg_.temperature.side[Top];
  }
  pp_.buoyancy = cfg_.enable_buoyancy ? (cfg_.enable_moisture ? 2 : 1) : 0;
  pp_.grav_acc = cfg_.grav_acc;
  pp_.temperature_ref = cfg_.temperature_ref;
  pp_.diff_mol = cfg_.molecular_diffusivity;

  setup_scalars();
  pp_.n_scalars = n_scalars_;
  // TimeStepEuler / dynamics: ComputeTDiff runs only with buoyancy; otherwise the
  // diffusivity keeps its value from InitialConditions
  tdiff_dynamic_ = cfg_.enable_buoyancy;
  profiles_ = cfg_.profiles.enabled;
  pp_.scalar_wall = (gp_.wm_bottom || gp_.wm_top) && (n_scalars_ > 0 || profiles_);

  poisson_ = std::make_unique<PoissonSolver>(cfg_, gp_);
  out_ = std::make_unique<OutputWriter>(cfg_, grid_, opt_.output_dir, opt_.write_outputs);
  {  // GroundTFlux / GroundMFlux: fluxes of the bottom wall points (before the area factor)
    real tf = 0, mf = 0;
    if (gp_.wm_bottom) {
      tf = pp_.wm_tflux_bottom;
      if (cfg_.enable_moisture && cfg_.moisture.btype[Bottom] == int(BcType::ConstFlux))
        mf = cfg_.moisture.side[Bottom];
    }
    out_->set_ground_fluxes(tf, mf);
  }
  allocate();
}

// Scalar boundary conditions and wall-model surface fluxes
// (CommonBase, GetOutsideBoundariesWM_Pr, TemperatureExtra/MoistureExtra).
void Simulation::setup_scalars() {
  scalar_kind_.clear();
  if (cfg_.enable_buoyancy) scalar_kind_.push_back(0);
  if (cfg_.enable_moisture) scalar_kind_.push_back(1);
  for (int l = 0; l < cfg_.num_scalars; ++l) scalar_kind_.push_back(2 + l);
  n_scalars_ = int(scalar_kind_.size());
  sf_ = ScalarFields{};
  sf_.n = n_scalars_;
  sf_.spec.resize(std::size_t(n_scalars_));
  // ComputeAreaFactor for a wall-normal z distance: (sqrt(dx dy))^2 / (dx dy dz)
  const real d = std::sqrt(gp_.dx * gp_.dy);
  const real area_factor = (d * (d / real(1))) / (gp_.dx * gp_.dy * gp_.dz);
  const auto& zPr = grid_.zPr;
  const int nz = gp_.nz;
  real stale_moisture_flux = 0;  // the WMPoint template ELMM reuses from the bottom to the top
  for (int c = 0; c < n_scalars_; ++c) {
    const int kind = scalar_kind_[std::size_t(c)];
    const bool moisture = kind == 1;
    const ScalarFieldConfig& sc = kind == 0 ? cfg_.temperature : (moisture ? cfg_.moisture : cfg_.passive);
    ScalarSpec& sp = sf_.spec[std::size_t(c)];
    // x and y sides (uniform spacing h: dxmin, dxU(0) = dxU(nx) = dxmin)
    for (int side = West; side <= North; ++side) {
      ScalarSide& ss = side == West ? sp.west : side == East ? sp.east : side == South ? sp.south : sp.north;
      const real h = side <= East ? gp_.dx : gp_.dy;
      ss.type = sc.btype[side];
      ss.value = sc.side[side];
      ss.d[0] = h;
      ss.d[1] = 2 * h;
      ss.d[2] = 3 * h;
      if (side == East) ss.flux_f2 = 2;
    }
    if (kind < 2 && cfg_.btype[West] == BcType::TurbulentInlet && sc.btype[West] == int(BcType::Dirichlet)) {
      sc_inlet_profile_[kind].allocate(std::size_t(nz));  // filled with the initial conditions
      sp.inlet_profile = sc_inlet_profile_[kind].get();
    }
    for (const int side : {int(Bottom), int(Top)}) {
      const bool bottom = side == Bottom;
      ScalarSide& ss = bottom ? sp.bottom : sp.top;
      ss.type = sc.btype[side];
      ss.value = sc.side[side];
      if (bottom) {
        ss.d[0] = zPr(1) - zPr(0);  // dzW(0)
        ss.d[1] = zPr(1) - zPr(-1);
        ss.d[2] = zPr(1) - zPr(-2);
        if (ss.type == int(BcType::ConstFlux)) ss.d[0] = zPr(1) - zPr(0);
      } else {
        ss.d[0] = zPr(nz + 2) - zPr(nz + 1);  // dzW(nz+1)
        ss.d[1] = zPr(nz + 2) - zPr(nz);
        ss.d[2] = zPr(nz + 3) - zPr(nz);
        if (ss.type == int(BcType::ConstFlux)) ss.d[0] = zPr(nz + 1) - zPr(nz);  // dzW(nz)
      }
      const bool wall_points = cfg_.btype[side] == BcType::Noslip && cfg_.wallmodeltype > 0;
      ss.wall_points = wall_points;
      if (!wall_points || kind >= 2) continue;  // ScalarExtra adds no surface flux to passive scalars
      real flux = 0;
      if (ss.type == int(BcType::ConstFlux)) flux = bottom ? ss.value : -ss.value;
      else if (moisture && !bottom) flux = stale_moisture_flux;
      if (moisture && bottom) stale_moisture_flux = flux;
      // the wall model takes over the flux: the ghost cells become a plain mirror
      if (ss.type == int(BcType::ConstFlux)) ss.type = 0;
      ss.wall_flux = flux * area_factor;
    }
  }
}

real* Simulation::scalar(int buffer, int kind) const {
  for (int c = 0; c < n_scalars_; ++c)
    if (scalar_kind_[std::size_t(c)] == kind) return sc_[buffer][std::size_t(c)].get();
  return nullptr;
}

ScalarFields Simulation::scalars(int in_buffer) const {
  ScalarFields f = sf_;
  f.in.clear();
  f.out.clear();
  f.tend.clear();
  for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c) {
    f.in.push_back(sc_[in_buffer][c].get());
    f.out.push_back(sc_[1 - in_buffer][c].get());
    f.tend.push_back(sc_tend_[c].get());
  }
  f.tdiff = tdiff_.get();
  return f;
}

Simulation::~Simulation() {
  for (auto& g : graph_)
    if (g) cudaGraphExecDestroy(g);
}

void Simulation::allocate() {
  if (general_walls_) setup_obstacles();  // also provides the cell types for the area sources
  if (cfg_.btype[West] == BcType::TurbulentInlet && !utype_[0].empty()) {
    // PrePoisson zeroes the boundary velocities inside solid bodies there; not ported
    for (int k = 1; k <= gp_.Un[2]; ++k)
      for (int j = 1; j <= gp_.Un[1]; ++j)
        if (utype_[0][std::size_t(gp_.L(0, j, k))] > 0 || utype_[0][std::size_t(gp_.L(gp_.nx, j, k))] > 0)
          throw std::runtime_error(
              "Unsupported configuration: an obstacle that touches the inlet or the outflow "
              "plane (see README.md, 'Supported configuration subset')");
  }
  const auto n = std::size_t(gp_.L.size);
  const auto alloc = [&](DeviceBuffer<real>& b) {
    b.allocate(n);
    b.zero();  // also establishes the zero wall-face planes of W-like fields
  };
  for (auto& buf : u_)
    for (auto& c : buf) alloc(c);
  const bool averaging = cfg_.averaging();
  for (int c = 0; c < 3; ++c) {
    alloc(tend_[c]);
    alloc(adv_[c]);
    if (pp_.filter) alloc(advf_[c]);  // read by the momentum kernel only with the filter
    if (averaging) alloc(avg_[c]);
  }
  if (averaging) alloc(pr_avg_);
  alloc(pr_);
  alloc(phi_);
  alloc(rhs_);
  alloc(nu_);
  const auto ns = std::size_t(n_scalars_);
  for (const auto& v : {&sc_[0], &sc_[1], &sc_tend_, &sc_avg_, &sc_var_, &area_src_}) v->resize(ns);
  sc_fl_.resize(3 * ns);
  for (std::size_t c = 0; c < ns; ++c) {
    alloc(sc_[0][c]);
    alloc(sc_[1][c]);
    alloc(sc_tend_[c]);
    const int kind = scalar_kind_[c];
    const bool avg = kind == 0 ? cfg_.out.avg_temperature : kind == 1 ? cfg_.out.avg_moisture : cfg_.out.scalars_avg;
    if (averaging && avg) alloc(sc_avg_[c]);
    if (averaging && kind >= 2 && cfg_.out.scalars_variance) alloc(sc_var_[c]);
    if (averaging && kind >= 2 && cfg_.out.avg_flux_scalar)
      for (int a = 0; a < 3; ++a) alloc(sc_fl_[3 * c + std::size_t(a)]);
  }
  if (n_scalars_ > 0) alloc(tdiff_);
  scalar_stats_ = averaging && cfg_.num_scalars > 0 &&
                  (cfg_.out.scalars_avg || cfg_.out.scalars_variance || cfg_.out.avg_flux_scalar);

  // ---- area sources (InitAreaSources): the first fluid cell above the floor in each
  // column whose centre lies in the circle; the total release is spread over their volume ----
  {
    std::vector<std::vector<real>> maps(ns);
    // level of the source cell of each column: the first fluid cell from below; none (0) if
    // the top cell of the column is solid
    std::vector<int> first_k(std::size_t(gp_.nx) * gp_.ny, 1);
    if (!prtype_.empty())
      for (int j = 1; j <= gp_.ny; ++j)
        for (int i = 1; i <= gp_.nx; ++i) {
          int k = 0;
          if (prtype_[std::size_t(gp_.L(i, j, gp_.nz))] <= 0)
            for (k = 1; k <= gp_.nz && prtype_[std::size_t(gp_.L(i, j, k))] > 0; ++k) {}
          first_k[std::size_t(i - 1) + std::size_t(j - 1) * std::size_t(gp_.nx)] = k;
        }
    for (const AreaSourceConfig& a : cfg_.area_sources) {
      const auto it = std::ranges::find(scalar_kind_, 2 + a.scalar - 1);
      const std::size_t c = std::size_t(it - scalar_kind_.begin());
      std::vector<int> cells;
      real total_volume = 0;
      for (int j = 1; j <= gp_.ny; ++j)
        for (int i = 1; i <= gp_.nx; ++i) {
          const real x = grid_.xPr(i), y = grid_.yPr(j);
          if ((a.xc - x) * (a.xc - x) + (a.yc - y) * (a.yc - y) <= a.r * a.r) {
            if (first_k[std::size_t(i - 1) + std::size_t(j - 1) * std::size_t(gp_.nx)] == 0) continue;
            total_volume = total_volume + gp_.dx * gp_.dy * gp_.dz;
            cells.push_back((i - 1) + (j - 1) * gp_.nx);
          }
        }
      if (cells.empty())
        std::printf(" note: an area source of scalar %d contains no cell centre (radius %g); it releases nothing\n",
                    a.scalar, double(a.r));
      const real f = total_volume > 0 ? a.flux / total_volume : a.flux;
      if (maps[c].empty()) maps[c].assign(std::size_t(gp_.nx) * gp_.ny, real(0));
      for (const int t : cells) maps[c][std::size_t(t)] += f;  // overlapping sources: summed before adding
    }
    if (!cfg_.area_sources.empty()) {
      area_k_.allocate(first_k.size());
      area_k_.upload(first_k.data(), first_k.size());
    }
    for (std::size_t c = 0; c < ns; ++c) {
      if (maps[c].empty()) continue;
      area_src_[c].allocate(maps[c].size());
      area_src_[c].upload(maps[c].data(), maps[c].size());
      sf_.spec[c].area_source = area_src_[c].get();
      sf_.spec[c].area_k = area_k_.get();
    }
  }

  // ---- avg_UU_prime: <uu>, <vv>, <ww>, <uv>, <uw>, <vw> and their subgrid parts, subgrid TKE ----
  if (averaging && cfg_.out.avg_UU_prime > 0) {
    stress_buf_.resize(13);
    for (auto& b : stress_buf_) alloc(b);
    real** dst[13] = {&stress_.uu,     &stress_.vv,     &stress_.ww,     &stress_.uv,     &stress_.uw,
                      &stress_.vw,     &stress_.uu_sgs, &stress_.vv_sgs, &stress_.ww_sgs, &stress_.uv_sgs,
                      &stress_.uw_sgs, &stress_.vw_sgs, &stress_.tke_sgs};
    for (int q = 0; q < 13; ++q) *dst[q] = stress_buf_[std::size_t(q)].get();
    const real filter_ratio = cfg_.filtertype == 1 ? real(2) : real(1);
    // Ck = 0.1 is a single-precision literal in AddSubgridStresses
    stress_.tke_width = real(0.1f) * (filter_ratio * std::pow(gp_.dx * gp_.dy * gp_.dz, real(1) / real(3)));
  }

  // ---- imposed pressure-gradient profiles (get_pressure_gradient, get_geostrophic_wind) ----
  {
    const bool geo = !cfg_.geostrophic_profile.empty();
    const auto& rows = geo ? cfg_.geostrophic_profile : cfg_.pr_gradient_profile;
    if (rows.size() == 1) {
      pp_.pr_grad_x = geo ? cfg_.coriolis * rows[0][2] : rows[0][1];
      pp_.pr_grad_y = geo ? -cfg_.coriolis * rows[0][1] : rows[0][2];
    } else if (rows.size() > 1) {
      for (int a = 0; a < 2; ++a) {
        std::vector<real> prof(std::size_t(gp_.nz));
        bool any = false;
        for (int k = 1; k <= gp_.nz; ++k) {
          const real z = grid_.zPr(k);
          // linear_interpolation_eval: constant outside the table
          std::size_t i = 0;
          const int col = geo ? 2 - a : 1 + a;  // geostrophic: dp/dx = f vg, dp/dy = -f ug
          real v = 0;
          if (z < rows.front()[0]) {
            v = rows.front()[col];
          } else if (z > rows.back()[0]) {
            v = rows.back()[col];
          } else {
            while (i + 2 < rows.size() && z > rows[i + 1][0]) ++i;
            if (rows[i + 1][0] == rows[i][0]) v = rows[i][col];  // a jump in the table (NaN in ELMM)
            else
              v = rows[i][col] + (z - rows[i][0]) * ((rows[i + 1][col] - rows[i][col]) / (rows[i + 1][0] - rows[i][0]));
          }
          if (geo) v = a == 0 ? cfg_.coriolis * v : -cfg_.coriolis * v;
          prof[std::size_t(k - 1)] = v;
          any |= v != 0;
        }
        if (!any) continue;
        pr_grad_prof_[a].allocate(prof.size());
        pr_grad_prof_[a].upload(prof.data(), prof.size());
        (a == 0 ? pp_.pr_grad_profile_x : pp_.pr_grad_profile_y) = pr_grad_prof_[a].get();
      }
    }
  }

  const int nxy = gp_.nx * gp_.ny;
  wm_ustar_.allocate(6 * std::size_t(nxy));
  wm_flux_.allocate(4 * std::size_t(nxy));
  wm_flux_.zero();
  {
    std::vector<real> ones(6 * std::size_t(nxy), real(1));  // WMPoint(UVW)%ustar default = 1
    wm_ustar_.upload(ones.data(), ones.size());
  }
  wm_ = WallModel{.ustar = wm_ustar_.get(), .flux = wm_flux_.get(), .nxy = nxy};
  if (gp_.wm_south || gp_.wm_north) {
    const int nxz = gp_.nx * gp_.nz;
    wm_ustar_y_.allocate(6 * std::size_t(nxz));
    std::vector<real> ones(6 * std::size_t(nxz), real(1));
    wm_ustar_y_.upload(ones.data(), ones.size());
    wm_flux_y_.allocate(6 * std::size_t(nxz));
    wm_flux_y_.zero();
    wm_.ustar_y = wm_ustar_y_.get();
    wm_.flux_y = wm_flux_y_.get();
    wm_.nxz = nxz;
  }

  st_.allocate(1);
  st_host_.allocate(1);
  ts_cap_ = opt_.batch + 2;
  ts_.allocate(std::size_t(ts_cap_));
  ts_host_.allocate(std::size_t(ts_cap_));
  if (cfg_.out.scalsum_time && cfg_.num_scalars > 0) {
    const auto n = std::size_t(cfg_.num_scalars);
    scalsum_partial_.allocate(n * kScalarSumBlocks);
    scalsum_ring_.allocate(n * std::size_t(ts_cap_));
    scalsum_host_.allocate(n * std::size_t(ts_cap_));
  }

  frames_.n = int(cfg_.frames.size());
  for (int f = 0; f < frames_.n; ++f) {
    // Ring capacity = most frames one batch can produce: one per step, and no
    // more than the frame times crossed while time advances by batch * dt_max.
    const auto& fr = cfg_.frames[f];
    // A run that starts after the first frame times catches up with one frame per step.
    long fcap = opt_.batch + 1;
    if (fr.nframes > 1 && fr.end > fr.start && cfg_.ts.dt_max > 0) {
      const double interval = (fr.end - fr.start) / double(fr.nframes - 1);
      const double behind = std::max(0.0, (cfg_.ts.start_time - fr.start) / interval + 1.0);
      const double bound = opt_.batch * double(cfg_.ts.dt_max) / interval + 2.0 + behind;
      if (bound < double(fcap)) fcap = long(bound);
    }
    const auto np = std::size_t(out_->frame_plane_size(f));
    const bool ft = cfg_.enable_buoyancy && fr.flags.temperature, fq = cfg_.enable_moisture && fr.flags.moisture;
    const int ns = out_->frame_scalars(f);
    const int nv = 4 + ns + int(ft) + int(fq);
    frame_data_.emplace_back(std::size_t(fcap) * nv * np);
    frame_times_.emplace_back(std::size_t(fcap));
    frame_host_.emplace_back(std::size_t(fcap) * nv * np);
    frame_times_host_.emplace_back(std::size_t(fcap));
    frames_.f[f] = FrameDesc{.direction = fr.direction,
                             .index = out_->frame_index(f),
                             .capacity = int(fcap),
                             .nvalues = nv,
                             .nscal = ns,
                             .sum = fr.flags.scalars != 1,
                             .temperature = ft,
                             .moisture = fq,
                             .data = frame_data_.back().get(),
                             .times = frame_times_.back().get()};
  }
  frames_.temperature_ref = cfg_.temperature_ref;
  frames_.moisture_ref = cfg_.moisture_ref;
  if (frames_.n > 0 && !prtype_.empty()) {  // obstacles
    std::vector<unsigned char> solid(prtype_.size());
    for (std::size_t q = 0; q < solid.size(); ++q) solid[q] = prtype_[q] > 0;
    frame_solid_.allocate(solid.size());
    frame_solid_.upload(solid.data(), solid.size());
    frames_.solid = frame_solid_.get();
  }
  frames_written_.assign(frames_.n, -1);
  frame_time_log_.assign(frames_.n, {});
  if (profiles_) setup_profiles();
}

// Immersed boundaries and wall-model points of the obstacles (GetSolidBodiesBC,
// GetOutsideBoundariesWM, SetNullifiedPoints), uploaded for the kernels.
void Simulation::setup_obstacles() {
  const auto t0 = Clock::now();
  const ObstacleSetup os = build_obstacles(cfg_, grid_);
  const Layout& L = gp_.L;
  prtype_ = os.Prtype;
  utype_[0] = os.Utype;
  utype_[1] = os.Vtype;
  utype_[2] = os.Wtype;
  const auto conv = [&](const InterpStencil& st, int comp) {
    IBPointDev p{};
    p.id = L(st.i, st.j, st.k);
    p.comp = comp;
    p.i = st.i;
    p.j = st.j;
    p.k = st.k;
    p.n = st.n;
    for (int m = 0; m < st.n; ++m) {
      p.src[m] = L(st.pi[m], st.pj[m], st.pk[m]);
      p.coef[m] = st.coef[m];
    }
    return p;
  };
  // forcing points, then the nulled interior points (a stencil of no points sets zero)
  std::vector<IBPointDev> ib;
  for (int c = 0; c < 3; ++c)
    for (const auto& st : os.ib[c]) ib.push_back(conv(st, c));
  ob_.n_ib = int(ib.size());
  for (int c = 0; c < 3; ++c)
    for (const auto& st : os.nulled[c]) ib.push_back(conv(st, c));
  ob_.n_ib_all = int(ib.size());
  if (!ib.empty()) {
    ob_ib_.allocate(ib.size());
    ob_ib_.upload(ib.data(), ib.size());
    ob_.ib = ob_ib_.get();
    ob_ib_val_.allocate(std::size_t(std::max(ob_.n_ib, 1)));
    ob_.ib_val = ob_ib_val_.get();
  }

  // Viscosity of the scalar IB points: ELMM updates them in list order, in place. A
  // stencil point that is itself such a point must be read after its update if it
  // comes earlier in the list, before it if later. These constraints only point
  // to higher list positions, so dependency levels in list order reproduce the loop.
  {
    const std::size_t ns = os.scalfl.size();
    std::vector<int> pos(std::size_t(L.size), -1), level(ns, 0);
    std::vector<IBPointDev> pts(ns);
    for (std::size_t q = 0; q < ns; ++q) {
      pts[q] = conv(os.scalfl[q], -1);
      pos[std::size_t(pts[q].id)] = int(q);
    }
    for (std::size_t q = 0; q < ns; ++q) {
      for (int m = 0; m < pts[q].n; ++m) {  // reads the updated value of an earlier point
        const int r = pos[std::size_t(pts[q].src[m])];
        if (r >= 0 && std::cmp_less(r, q)) level[q] = std::max(level[q], level[std::size_t(r)] + 1);
      }
      for (int m = 0; m < pts[q].n; ++m) {  // reads the old value of a later point
        const int r = pos[std::size_t(pts[q].src[m])];
        if (r >= 0 && std::cmp_greater(r, q)) level[std::size_t(r)] = std::max(level[std::size_t(r)], level[q] + 1);
      }
    }
    const int nlev = ns ? *std::ranges::max_element(level) + 1 : 0;
    if (nlev > 8) throw std::runtime_error("obstacles: too many dependency levels of the scalar IB points");
    std::vector<IBPointDev> sorted;
    ob_.n_scalfl_levels = nlev;
    for (int l = 0; l < nlev; ++l) {
      ob_.scalfl_off[l] = int(sorted.size());
      for (std::size_t q = 0; q < ns; ++q)
        if (level[q] == l) sorted.push_back(pts[q]);
    }
    ob_.scalfl_off[nlev] = int(sorted.size());
    if (!sorted.empty()) {
      ob_scalfl_.allocate(sorted.size());
      ob_scalfl_.upload(sorted.data(), sorted.size());
      ob_.scalfl = ob_scalfl_.get();
    }
  }

  // IBMassSources: which faces of each cell are forcing points
  {
    std::vector<unsigned char> faces(std::size_t(L.size), 0);
    // Bound_Q folds the source of the cell behind a periodic side into the first cell (the
    // face is then the ghost image of the forcing point)
    const bool per[3] = {cfg_.btype[East] == BcType::Periodic, cfg_.btype[North] == BcType::Periodic,
                         cfg_.btype[Top] == BcType::Periodic};
    const auto mark = [&](int i, int j, int k, unsigned bit) {
      if (i == gp_.nx + 1 && per[0]) i = 1;
      if (j == gp_.ny + 1 && per[1]) j = 1;
      if (k == gp_.nz + 1 && per[2]) k = 1;
      if (i >= 1 && i <= gp_.nx && j >= 1 && j <= gp_.ny && k >= 1 && k <= gp_.nz)
        faces[std::size_t(L(i, j, k))] |= bit;
    };
    for (const auto& st : os.ib[0]) {
      mark(st.i, st.j, st.k, 2u);
      mark(st.i + 1, st.j, st.k, 1u);
    }
    for (const auto& st : os.ib[1]) {
      mark(st.i, st.j, st.k, 8u);
      mark(st.i, st.j + 1, st.k, 4u);
    }
    for (const auto& st : os.ib[2]) {
      mark(st.i, st.j, st.k, 32u);
      mark(st.i, st.j, st.k + 1, 16u);
    }
    if (ob_.n_ib > 0) {
      ob_ib_faces_.allocate(faces.size());
      ob_ib_faces_.upload(faces.data(), faces.size());
      ob_.ib_faces = ob_ib_faces_.get();
    }
  }

  // wall-model points, the per-point records the momentum kernel reads, the ground points
  {
    std::vector<WallPointDev> wp;
    std::vector<int> map[3];
    for (auto& m : map) m.assign(std::size_t(L.size), -1);
    std::vector<WallRec> recs;
    std::vector<int> ground;
    for (const WallPoint& w : os.wall) {
      WallPointDev d{};
      d.id = L(w.i, w.j, w.k);
      d.comp = w.comp;
      d.dir = w.dir;
      d.i = w.i;
      d.j = w.j;
      d.k = w.k;
      for (int a = 0; a < 3; ++a) d.dist[a] = w.dist[a];
      d.z0 = w.z0;
      d.tflux = w.tflux;
      const int t = int(wp.size());
      wp.push_back(d);
      int& r = map[w.comp][std::size_t(d.id)];
      if (r < 0) {
        r = int(recs.size());
        WallRec rec{};
        for (int& q : rec.pt) q = -1;
        recs.push_back(rec);
      }
      if (recs[std::size_t(r)].mask & (1 << w.dir)) throw std::runtime_error("obstacles: duplicate wall-model point");
      recs[std::size_t(r)].mask |= 1 << w.dir;
      recs[std::size_t(r)].pt[w.dir] = t;
      if (w.comp < 2 && w.k == 1) ground.push_back(t);  // GroundUstarUVW
    }
    // MomentumDiffusion_nobranch applies each wall flux to both points of the face: the
    // point behind the wall (solid) loses the viscous flux as well and gets the opposite
    // wall flux. Forcing points on a wall read their own ghost images, so their
    // tendencies matter.
    {
      static const int nb[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
      const int* comp_n[3] = {gp_.Un, gp_.Vn, gp_.Wn};
      for (std::size_t t = 0; t < os.wall.size(); ++t) {
        const WallPoint& w = os.wall[t];
        const int i = w.i + nb[w.dir][0], j = w.j + nb[w.dir][1], k = w.k + nb[w.dir][2];
        const int* n = comp_n[w.comp];
        if (i < 1 || i > n[0] || j < 1 || j > n[1] || k < 1 || k > n[2]) continue;
        const int back = w.dir ^ 1;
        int& r = map[w.comp][std::size_t(L(i, j, k))];
        if (r < 0) {
          r = int(recs.size());
          WallRec rec{};
          for (int& q : rec.pt) q = -1;
          recs.push_back(rec);
        }
        if (recs[std::size_t(r)].mask & (1 << back))
          throw std::runtime_error("obstacles: two wall-model points share a face");
        recs[std::size_t(r)].mask |= 1 << back;
        recs[std::size_t(r)].pt[back] = int(t);
      }
    }
    // The scalar wall points (cells) follow the velocity points: their u* serves the
    // surface outputs (GroundUstar), their fluxes and divergence the scalar update.
    std::vector<int> ground_pr;
    if (n_scalars_ > 0) {
      std::vector<int> cell_wall(std::size_t(L.size), -1);
      std::vector<real> ft, fq;
      real sum_t = 0, sum_q = 0;
      for (std::size_t q = 0; q < os.scalar_wall.size(); ++q) {
        const ScalarWallPoint& w = os.scalar_wall[q];
        WallPointDev d{};
        d.id = L(w.i, w.j, w.k);
        d.comp = 3;
        d.i = w.i;
        d.j = w.j;
        d.k = w.k;
        for (int a = 0; a < 3; ++a) d.dist[a] = w.dist[a];
        d.z0 = w.z0;
        d.tflux = w.tflux;
        if (w.k == 1) {
          ground_pr.push_back(int(wp.size()));
          sum_t += w.tflux;  // GroundTFlux, GroundMFlux: means over the first level
          sum_q += w.mflux;
        }
        wp.push_back(d);
        cell_wall[std::size_t(d.id)] = int(q);
        ft.push_back(w.tflux * w.area_factor);  // TemperatureExtra: flux * area_factor
        fq.push_back(w.mflux * w.area_factor);
      }
      // ELMM quirk 23 (README): such a point turns the temperature into NaN in the first step
      const long n_bad_area = std::count_if(os.scalar_wall.begin(), os.scalar_wall.end(),
                                            [](const ScalarWallPoint& w) { return !std::isfinite(w.area_factor); });
      if (n_bad_area > 0 && (cfg_.enable_buoyancy || cfg_.enable_moisture))
        std::printf(
            " warning: %ld scalar wall points have an infinite area factor (walls at 45 degrees to the grid);"
            " as in ELMM, temperature and moisture become NaN there\n",
            n_bad_area);
      if (!ground_pr.empty())
        out_->set_ground_fluxes(sum_t / real(ground_pr.size()),
                                cfg_.enable_moisture ? sum_q / real(ground_pr.size()) : real(0));
      else out_->set_ground_fluxes(0, 0);
      sc_mask_.allocate(os.scalar_mask.size());
      sc_mask_.upload(os.scalar_mask.data(), os.scalar_mask.size());
      sc_wall_.allocate(cell_wall.size());
      sc_wall_.upload(cell_wall.data(), cell_wall.size());
      sf_.mask = sc_mask_.get();
      sf_.wall = sc_wall_.get();
      if (!ft.empty()) {
        sc_wall_tflux_.allocate(ft.size());
        sc_wall_tflux_.upload(ft.data(), ft.size());
        sc_wall_mflux_.allocate(fq.size());
        sc_wall_mflux_.upload(fq.data(), fq.size());
      }
      for (int c = 0; c < n_scalars_; ++c) {
        const int kind = scalar_kind_[std::size_t(c)];
        sf_.spec[std::size_t(c)].wall_flux = kind == 0 ? sc_wall_tflux_.get()
                                                       : (kind == 1 ? sc_wall_mflux_.get() : nullptr);
      }
      // interior solid cells: temperature and moisture are reset there after every stage
      std::vector<int> solids;
      for (int k = 1; k <= gp_.nz; ++k)
        for (int j = 1; j <= gp_.ny; ++j)
          for (int i = 1; i <= gp_.nx; ++i)
            if (os.Prtype[std::size_t(L(i, j, k))] > 0) solids.push_back(L(i, j, k));
      n_solids_ = int(solids.size());
      if (n_solids_ > 0) {
        sc_solids_.allocate(solids.size());
        sc_solids_.upload(solids.data(), solids.size());
      }
    }
    ob_.n_wall = int(wp.size());
    if (!wp.empty()) {
      ob_wall_.allocate(wp.size());
      ob_wall_.upload(wp.data(), wp.size());
      ob_.wall = ob_wall_.get();
      std::vector<real> ones(wp.size(), real(1));  // WMPointUVW%ustar = 1
      ob_wall_ustar_.allocate(wp.size());
      ob_wall_ustar_.upload(ones.data(), ones.size());
      ob_wall_flux_.allocate(wp.size());
      ob_wall_flux_.zero();
      ob_.wall_ustar = ob_wall_ustar_.get();
      ob_.wall_flux = ob_wall_flux_.get();
      ob_wall_rec_.allocate(recs.size());
      ob_wall_rec_.upload(recs.data(), recs.size());
      ob_.wall_rec = ob_wall_rec_.get();
    }
    for (int c = 0; c < 3; ++c) {
      ob_wall_map_[c].allocate(map[c].size());
      ob_wall_map_[c].upload(map[c].data(), map[c].size());
      ob_.wall_map[c] = ob_wall_map_[c].get();
    }
    if (!ground.empty()) {
      ob_ground_.allocate(ground.size());
      ob_ground_.upload(ground.data(), ground.size());
      ob_.ground = ob_ground_.get();
      ob_.n_ground = int(ground.size());
    }
    if (!ground_pr.empty()) {
      ob_ground_pr_.allocate(ground_pr.size());
      ob_ground_pr_.upload(ground_pr.data(), ground_pr.size());
      ob_.ground_pr = ob_ground_pr_.get();
      ob_.n_ground_pr = int(ground_pr.size());
    }
  }
  // point types for the near-obstacle form of CD4div (only needed with solid bodies)
  for (int c = 0; c < 3 && !cfg_.obstacles.empty(); ++c) {
    std::vector<signed char> t(utype_[c].size());
    for (std::size_t q = 0; q < t.size(); ++q)
      t[q] = static_cast<signed char>(utype_[c][q] > 0 ? 1 : (utype_[c][q] < 0 ? -1 : 0));
    ob_adv_type_[c].allocate(t.size());
    ob_adv_type_[c].upload(t.data(), t.size());
    pp_.adv_type[c] = ob_adv_type_[c].get();
  }
  ob_.enabled = true;
  if (!cfg_.obstacles.empty()) out_->set_ptype(prtype_);
  std::printf(
      " obstacles: %d IB points, %d nulled points, %zu scalar IB points (%d levels), %d wall-model points"
      " (%.2f s)\n",
      ob_.n_ib, ob_.n_ib_all - ob_.n_ib, os.scalfl.size(), ob_.n_scalfl_levels, ob_.n_wall, seconds_since(t0));
}

// AllocateOutputs: the averaging windows and the instantaneous profiles.
void Simulation::setup_profiles() {
  const auto& pc = cfg_.profiles;
  const real t0 = real(cfg_.ts.start_time), t1 = real(cfg_.ts.end_time);
  const real avg_end = std::min(pc.average_end, t1), run_end = std::min(pc.running_end, t1);
  const real inst_end = std::min(pc.instant_end, t1);
  const real avg_start = std::max(pc.average_start, t0), run_start = std::max(pc.running_start, t0);
  const real inst_start = std::max(pc.instant_start, t0);
  std::vector<double> ws, we;
  const std::string dir = opt_.output_dir + (opt_.output_dir.empty() || opt_.output_dir.back() == '/' ? "" : "/");
  if (avg_end > avg_start) {
    prof_windows_.push_back({.dir = dir + "average_profiles/", .end = avg_end});
    ws.push_back(avg_start);
    we.push_back(avg_end);
  }
  if (run_end > run_start && pc.running_interval > 0) {
    const long n = long(std::ceil((run_end - run_start) / pc.running_interval));
    for (long k = 1; k <= n; ++k) {
      const real a = run_start + real(k - 1) * pc.running_interval, b = run_start + real(k) * pc.running_interval;
      prof_windows_.push_back({.dir = dir + "average_profiles-" + std::to_string(k) + "/", .end = b});
      ws.push_back(a);
      we.push_back(b);
    }
  }
  const bool inst = inst_end > inst_start;
  if (inst) prof_inst_dir_ = dir + "instant_profiles/";
  if (opt_.write_outputs) {
    for (const auto& w : prof_windows_) std::filesystem::create_directories(w.dir);
    if (inst) std::filesystem::create_directories(prof_inst_dir_);
  }

  ProfileBuffers& pb = pb_;
  pb.nlev = gp_.nz + 2;
  const std::size_t n = std::size_t(kNumProfileQuantities) * std::size_t(pb.nlev);
  prof_cur_.allocate(n);
  prof_cur_.zero();
  pb.cur = prof_cur_.get();
  {  // about 16 blocks of the column sums per multiprocessor, at least 256 columns each
    int device = 0, sms = 1;
    cuda_check(cudaGetDevice(&device));
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const int ncol = gp_.nx * gp_.ny;
    pb.chunks = std::clamp(div_up(16L * sms, pb.nlev), 1, std::max(1, ncol / 256));
    prof_part_.allocate(n * std::size_t(pb.chunks));
    pb.part = prof_part_.get();
  }
  if (n_scalars_) {  // temperature (0) and moisture (1); passive scalars have no profiles here
    prof_flux_.allocate(2 * std::size_t(pb.nlev));
    prof_flux_.zero();
    pb.adv_flux = prof_flux_.get();
    sf_.flux_profile = pb.adv_flux;
    const std::size_t np = scalar_flux_partial_size(gp_);
    prof_flux_part_.allocate(2 * np);
    for (int c = 0; c < n_scalars_; ++c)
      if (!passive(c)) {
        const auto kind = static_cast<std::size_t>(scalar_kind_[std::size_t(c)]);
        sf_.spec[std::size_t(c)].flux_profile = pb.adv_flux + std::ptrdiff_t(kind) * pb.nlev;
        sf_.spec[std::size_t(c)].flux_partial = prof_flux_part_.get() + kind * np;
      }
  }
  const real filter_ratio = cfg_.filtertype == 1 ? real(2) : real(1);
  // Ck = 0.1 is a single-precision literal in StressProfiles
  pb.tke_width = real(0.1f) * (filter_ratio * std::pow(gp_.dx * gp_.dy * gp_.dz, real(1) / real(3)));
  // the flux of every bottom wall point, summed in ELMM's order (not n * flux in floating point)
  const auto ground_sum = [&](real flux) {
    real sum = 0;
    if (gp_.wm_bottom)
      for (long q = 0; q < long(gp_.nx) * gp_.ny; ++q) sum = sum + flux;
    return sum;
  };
  pb.ground_tflux = ground_sum(pp_.wm_tflux_bottom);
  pb.ground_mflux = 0;
  if (cfg_.enable_moisture && cfg_.moisture.btype[Bottom] == int(BcType::ConstFlux))
    pb.ground_mflux = ground_sum(cfg_.moisture.side[Bottom]);
  pb.n_windows = int(prof_windows_.size());
  if (pb.n_windows) {
    prof_win_.allocate(n * prof_windows_.size());
    prof_win_.zero();
    prof_win_start_.allocate(ws.size());
    prof_win_end_.allocate(we.size());
    prof_win_start_.upload(ws.data(), ws.size());
    prof_win_end_.upload(we.data(), we.size());
    pb.win = prof_win_.get();
    pb.win_start = prof_win_start_.get();
    pb.win_end = prof_win_end_.get();
  }
  pb.inst_capacity = opt_.batch + 2;
  prof_ring_.allocate(n * std::size_t(pb.inst_capacity));
  pb.inst_ring = prof_ring_.get();

  prof_inst_ = {.enabled = inst, .start = inst_start, .end = inst_end, .interval = pc.instant_interval};
}

// OutTStep, before the time series: with profiles, ComputeViscsWM on the
// end-of-step velocity, the scalar ghost cells, then the profile sums.
void Simulation::end_of_step_outputs(CVel u, int sc_buffer, cudaStream_t s) {
  if (!profiles_) return;
  StepState* st = st_.get();
  launch_profile_sums(gp_, pp_, u, nu_.get(), n_scalars_ ? tdiff_.get() : nullptr, scalar(sc_buffer, 0),
                      scalar(sc_buffer, 1), pb_, st, s);
  launch_profile_accumulate(pb_, st, s);
}

void Simulation::drain_profiles(bool final) {
  if (!profiles_ || !opt_.write_outputs) return;
  const std::size_t n = std::size_t(kNumProfileQuantities) * std::size_t(pb_.nlev);
  std::vector<real> buf(n);
  const StepState& s = st_host_[0];
  for (long k = prof_inst_written_ + 1; k <= s.prof_inst_number; ++k) {
    const long slot = k % pb_.inst_capacity;
    cuda_check(cudaMemcpy(buf.data(), pb_.inst_ring + slot * long(n), n * sizeof(real), cudaMemcpyDeviceToHost));
    save_profiles(cfg_, grid_, buf, prof_inst_dir_, k + 1);
  }
  prof_inst_written_ = s.prof_inst_number;
  for (std::size_t w = 0; w < prof_windows_.size(); ++w) {
    auto& win = prof_windows_[w];
    // no later step can add to a window that ended before the current time
    if (win.saved || !(final || real(s.time) > win.end)) continue;
    cuda_check(cudaMemcpy(buf.data(), pb_.win + w * n, n * sizeof(real), cudaMemcpyDeviceToHost));
    save_profiles(cfg_, grid_, buf, win.dir, 0);
    win.saved = true;
  }
}

void Simulation::upload_state() { cuda_check(cudaMemcpy(st_.get(), &st0_, sizeof(StepState), cudaMemcpyHostToDevice)); }

StepState Simulation::state() const {
  StepState s{};
  cuda_check(cudaMemcpy(&s, st_.get(), sizeof(StepState), cudaMemcpyDeviceToHost));
  return s;
}

void Simulation::initialize() {
  const auto t0 = Clock::now();
  // ---- device step state ----
  StepState& s = st0_;
  s = StepState{};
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
  s.prof_inst = prof_inst_.enabled ? 1 : 0;
  s.prof_inst_number = -1;
  s.prof_inst_start = prof_inst_.start;
  s.prof_inst_end = prof_inst_.end;
  s.prof_inst_interval = prof_inst_.interval;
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
    const bool due = fr.nframes > 1 && t >= fr.start && t <= fr.end + interval;  // never with one frame, as in ELMM
    s.frame_trigger[f] = due ? 1 : 0;
    if (due) {
      s.frame_number[f] = 0;
      cuda_check(cudaMemcpy(frame_times_[f].get(), &t, sizeof(double), cudaMemcpyHostToDevice));
    }
  }
  TimeSeriesSample s0{.step = 0, .time = t, .time0 = t, .dt = 0, .ustar = 0, .ustar_pr = 0};
  cuda_check(cudaMemcpy(ts_.get(), &s0, sizeof s0, cudaMemcpyHostToDevice));
  s.step_dt = 1;  // InitialConditions' placeholder dt: only its sign matters for the outputs at t = start
  upload_state();
  const Vel u = vel(0);
  if (profiles_) {
    launch_scalar_wall_points(gp_, pp_, u, nu_.get(), wm_, false, st_.get(), stream_.get());
    launch_scalar_bounds(gp_, scalars(0), st_.get(), stream_.get());
  }
  launch_end_step(gp_, pr_.get(), wm_, st_.get(), ts_.get(), ts_cap_, frames_, false, stream_.get(), &ob_);
  enqueue_scalar_sums(0, stream_.get());
  launch_frames(gp_, u, pr_.get(), scalar(0, 0), scalar(0, 1), frames_, st_.get(), stream_.get());
  for (int l = 0; l < cfg_.num_scalars; ++l)
    launch_frame_scalar(gp_, scalar(0, 2 + l), l, frames_, st_.get(), stream_.get());
  end_of_step_outputs(u, 0, stream_.get());
  // TMarchRK3, first call: BoundUVW(U, V, W) (IBMomentum follows in run())
  launch_fill_velocity_ghosts(gp_, u, stream_.get());
  stream_.sync();
  drain(false);

  if (opt_.profile) prof_ = std::make_unique<StepProfiler>();
  if (opt_.use_graphs) build_graphs();
  stats_.init_seconds = seconds_since(t0);
}

void Simulation::initial_conditions() {
  const bool inlet = cfg_.btype[West] == BcType::TurbulentInlet;
  InitialFields iv = make_initial_fields(cfg_, grid_, opt_.rng_threads, opt_.stg_dt_aliased, inlet ? &stg_ : nullptr);
  const auto n = std::size_t(gp_.L.size);
  if (inlet) setup_inlet(iv.stg_dt);
  if (sc_inlet_profile_[0].get()) sc_inlet_profile_[0].upload(iv.T_inlet.data(), iv.T_inlet.size());
  if (sc_inlet_profile_[1].get()) sc_inlet_profile_[1].upload(iv.Q_inlet.data(), iv.Q_inlet.size());
  if (!cfg_.obstacles.empty()) {  // InitialConditions sets the inlet profile only where Utype <= 0, zero elsewhere
    std::vector<real>* f[3] = {&iv.U, &iv.V, &iv.W};
    const int* cn[3] = {gp_.Un, gp_.Vn, gp_.Wn};
    for (int c = 0; c < 3; ++c)
      for (int k = 1; k <= cn[c][2]; ++k)
        for (int j = 1; j <= cn[c][1]; ++j)
          for (int i = 1; i <= cn[c][0]; ++i) {
            const auto id = std::size_t(gp_.L(i, j, k));
            if (utype_[c][id] > 0) (*f[c])[id] = 0;
          }
  }
  u_[0][0].upload(iv.U.data(), n);
  u_[0][1].upload(iv.V.data(), n);
  u_[0][2].upload(iv.W.data(), n);
  for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c) {  // passive scalars start at zero
    if (scalar_kind_[c] >= 2) continue;
    const auto& f = scalar_kind_[c] == 0 ? iv.T : iv.Q;
    sc_[0][c].upload(f.data(), n);
  }
  if (!iv.Pr.empty()) {
    pr_.upload(iv.Pr.data(), n);
    std::printf(" top_pressure: %.15g\n", iv.top_pressure);
  }
  launch_fill_scalar(nu_.get(), gp_.L.size, pp_.nu_mol, stream_.get());
  if (n_scalars_ > 0) launch_fill_scalar(tdiff_.get(), gp_.L.size, pp_.diff_mol, stream_.get());

  const Vel u = vel(0);
  StepState* st = st_.get();
  // BoundUVW + PressureCorrection(U, V, W, Pr, Q, 1): projection with dt2 = 1.
  // Velocity ghosts are *not* refreshed afterwards (as in ELMM, where the
  // following SubgridModel / ComputeUVWFluxesWM see the pre-projection ghosts).
  launch_fill_velocity_ghosts(gp_, u, stream_.get());  // with the mean inlet velocity
  launch_boundary_flux_correction(gp_, u, inlet_partial_.get(), cfg_.correct_mass_flux[West],
                                  cfg_.correct_mass_flux[East], st, stream_.get());
  launch_divergence(gp_, u, rhs_.get(), 0, st, stream_.get());
  poisson_->solve(phi_.get(), rhs_.get(), stream_.get());
  launch_projection(gp_, u, pr_.get(), phi_.get(), 0, false, st, stream_.get());
  // SubgridModel, the subgrid diffusivity, ComputeViscsWM and ComputeUVWFluxesWM
  PhysicsParams pp0 = pp_;
  pp0.pr_sgs = real(0.6f);  // InitialConditions uses constPr_sgs for every model
  if (profiles_) pp0.scalar_wall = 0;  // done below, with the wall viscosity the profiles see
  launch_stage_prologue(gp_, pp0, u, tmp3(adv_), nu_.get(), n_scalars_ ? tdiff_.get() : nullptr, wm_, false, false, st,
                        stream_.get());
  if (profiles_) launch_scalar_wall_points(gp_, pp_, u, nu_.get(), wm_, true, st, stream_.get());
  if (ob_.enabled) launch_wall_points(gp_, pp_, u, ob_, st, stream_.get());  // ComputeUVWFluxesWM
  stream_.sync();
}

void Simulation::enqueue_step(int parity, cudaStream_t s) {
  StepState* st = st_.get();
  Vel in = vel(parity), out = vel(1 - parity);
  const Vel adv = tmp3(adv_), advf = tmp3(advf_), tend = tmp3(tend_);
  const auto mark = [&](const char* label) {
    if (prof_) prof_->mark(label, s);
  };

  int sc_in = parity;  // scalar ping-pong buffers swap with the velocity
  launch_begin_step(st, s);
  // step_xc before TimeStepLength: the inlet planes of this step, from the previous step's length
  launch_inlet_step(inlet_, st, s);
  mark("begin_step");
  for (int stage = 1; stage <= 3; ++stage) {
    const ScalarFields sf = scalars(sc_in);
    // SubgridStresses + advection (+ TimeStepLength before the first stage)
    launch_stage_prologue(gp_, pp_, in, adv, nu_.get(), tdiff_dynamic_ ? tdiff_.get() : nullptr, wm_, true, stage == 1,
                          st, s);
    mark("prologue");
    if (ob_.enabled) {
      // after BoundViscosity, as in SubgridStresses
      launch_ib_viscosity(gp_, pp_, nu_.get(), tdiff_dynamic_ ? tdiff_.get() : nullptr, ob_, st, s);
      launch_wall_points(gp_, pp_, in, ob_, st, s);
      mark("ib_wall");
    }
    if (n_scalars_) {
      launch_scalar_bounds(gp_, sf, st, s);  // BoundTemperature / BoundMoisture at the start of ScalarRK3
      mark("scalar_bounds");
    }
    // Convection (explicit filter) + OtherTerms
    if (pp_.filter) {
      launch_replicate_ghosts(gp_, adv, st, s);  // BoundUVW(regime=2) on free-slip walls
      launch_filter_xy(gp_, adv, advf, st, s);
      mark("filter_xy");
    }
    MomentumArgs m{};
    m.u = in;
    m.temperature = scalar(sc_in, 0);
    m.moisture = scalar(sc_in, 1);
    m.adv = adv;
    m.adv_xy = advf;
    m.nu = nu_.get();
    m.pr = pr_.get();
    m.wm = wm_;
    m.ob = &ob_;
    m.tend = tend;
    m.u_new = out;
    launch_momentum(gp_, pp_, m, stage, st, s);
    mark("momentum");
    if (n_scalars_) {
      launch_scalar_update(gp_, in, sf, stage, st, s);  // ScalarRK3
      mark("scalars");
    }
    // BoundUVW(U2): the forcing-point stencils may read any ghost layer; the inlet's ghost cells
    if (ob_.enabled || inlet_.enabled) launch_replicate_ghosts(gp_, out, st, s);
    if (ob_.enabled) {
      launch_ib_apply(gp_, out, ob_, true, st, s);  // IBMomentum(U2), BoundUVW(U2)
      if (inlet_.enabled) launch_replicate_ghosts(gp_, out, st, s);
      mark("ib_apply");
    }
    launch_boundary_flux_correction(gp_, out, inlet_partial_.get(), cfg_.correct_mass_flux[West],
                                    cfg_.correct_mass_flux[East], st, s);
    // PressureCorrection (with IBMassSources)
    launch_divergence(gp_, out, rhs_.get(), stage, st, s, ob_.enabled ? ob_.ib_faces : nullptr);
    mark("divergence");
    poisson_->solve(phi_.get(), rhs_.get(), s);
    mark("poisson");
    launch_projection(gp_, out, pr_.get(), phi_.get(), stage, true, st, s);
    launch_replicate_ghosts(gp_, out, st, s);
    mark("projection");
    std::swap(in, out);  // exchange_alloc(U, U2)
    sc_in = 1 - sc_in;
    if (ob_.enabled) {
      launch_ib_null(gp_, in, ob_, st, s);  // NullInterior, BoundUVW, IBMomentum, BoundUVW
      launch_replicate_ghosts(gp_, in, st, s);
      launch_ib_apply(gp_, in, ob_, true, st, s);
      launch_replicate_ghosts(gp_, in, st, s);
      mark("ib_apply");
    }
    if (n_solids_ > 0 && (scalar(sc_in, 0) || scalar(sc_in, 1))) {
      // ScalarRK3 after the stage: temperature of solid cells from their fluid neighbours (which
      // may be ghost cells of the updated field), moisture_ref in solid cells
      const ScalarFields upd = scalars(sc_in);
      launch_scalar_bounds(gp_, upd, st, s);
      if (real* T = scalar(sc_in, 0))
        launch_scalar_solids(gp_, T, sf_.mask, sc_solids_.get(), n_solids_, 0, real(0), st, s);
      if (real* Q = scalar(sc_in, 1))
        launch_scalar_solids(gp_, Q, sf_.mask, sc_solids_.get(), n_solids_, 1, cfg_.moisture_ref, st, s);
      mark("scalar_solids");
    }
  }
  // time advance + OutTStep
  if (profiles_) launch_scalar_wall_points(gp_, pp_, in, nu_.get(), wm_, false, st, s);
  if (n_scalars_ && (profiles_ || scalar_stats_)) {
    // the end of ScalarRK3 refreshes the ghosts with the diffusivity of the last stage
    const ScalarFields fin = scalars(sc_in);
    launch_scalar_bounds(gp_, fin, st, s);
  }
  launch_end_step(gp_, pr_.get(), wm_, st, ts_.get(), ts_cap_, frames_, true, s, &ob_);
  enqueue_scalar_sums(sc_in, s);
  if (cfg_.averaging()) {
    const real* sc[2] = {nullptr, nullptr};
    real* sca[2] = {nullptr, nullptr};
    for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c) {
      const int kind = scalar_kind_[c];
      if (kind < 2 && sc_avg_[c].get()) {
        sc[kind] = sc_[sc_in][c].get();
        sca[kind] = sc_avg_[c].get();
      }
    }
    launch_accumulate_averages(gp_, in, pr_.get(), sc, tmp3(avg_), pr_avg_.get(), sca, st, s);
    if (stress_.uu) launch_accumulate_stresses(gp_, in, nu_.get(), pp_.nu_mol, stress_, st, s);
    for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c) {
      if (scalar_kind_[c] < 2) continue;
      ScalarStats ss;
      ss.s = sc_[sc_in][c].get();
      ss.avg = sc_avg_[c].get();
      ss.var = sc_var_[c].get();
      for (int a = 0; a < 3; ++a) ss.fl[a] = sc_fl_[3 * c + std::size_t(a)].get();
      if (ss.avg || ss.var || ss.fl[0]) launch_accumulate_scalar_stats(gp_, in, tdiff_.get(), ss, st, s);
    }
  }
  launch_frames(gp_, in, pr_.get(), scalar(sc_in, 0), scalar(sc_in, 1), frames_, st, s);
  for (int l = 0; l < cfg_.num_scalars; ++l) launch_frame_scalar(gp_, scalar(sc_in, 2 + l), l, frames_, st, s);
  end_of_step_outputs(in, sc_in, s);
  mark("step_end");
}

void Simulation::enqueue_scalar_sums(int sc_buffer, cudaStream_t s) {
  if (!scalsum_ring_.get()) return;
  std::vector<const real*> f;
  for (int c = 0; c < n_scalars_; ++c)
    if (passive(c)) f.push_back(sc_[sc_buffer][std::size_t(c)].get());
  launch_scalar_sums(gp_, f, scalsum_partial_.get(), scalsum_ring_.get(), ts_cap_, st_.get(), s);
}

void Simulation::build_graphs() {
  struct GraphDeleter {
    void operator()(cudaGraph_t g) const { cudaGraphDestroy(g); }
  };
  using Graph = std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, GraphDeleter>;
  for (int parity = 0; parity < 2; ++parity) {
    cuda_check(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
    cudaGraph_t captured = nullptr;
    try {
      if (prof_) prof_->begin(stream_.get());
      enqueue_step(parity, stream_.get());
    } catch (...) {
      cudaStreamEndCapture(stream_.get(), &captured);  // leaves the stream usable
      const Graph discarded(captured);
      throw;
    }
    cuda_check(cudaStreamEndCapture(stream_.get(), &captured));
    const Graph g(captured);
    cuda_check(cudaGraphInstantiate(&graph_[parity], g.get(), 0));
  }
}

// The device generator of the turbulent inlet: its state after the initial conditions, the
// inlet planes reset to the mean profile (Uin_reset), and the length of ELMM's time step
// variable when the first step calls the generator.
void Simulation::setup_inlet(real first_dt) {
  const SyntheticTurbulenceGenerator::State g = stg_->state();
  const std::size_t np = std::size_t(g.ny) * g.nz, nr = stg_->random_size();
  inlet_.enabled = true;
  inlet_.ny = g.ny;
  inlet_.nz = g.nz;
  inlet_.big_ny = g.big_ny;
  inlet_.big_nz = g.big_nz;
  inlet_.nu_y = g.nu_y;
  inlet_.nu_z = g.nu_z;
  inlet_.compat = g.compat;
  inlet_.t_lag = g.t_lag;
  inlet_.ring = std::max(opt_.batch, 1);
  inlet_random_.allocate(std::size_t(inlet_.ring) * 3 * nr);
  inlet_partial_.allocate(std::size_t(inlet_partial_size(g.ny, g.nz)));
  inlet_filter_.allocate(g.filter.size());
  inlet_filter_.upload(g.filter.data(), g.filter.size());
  inlet_avg_.allocate(3 * np);
  inlet_avg_.upload(g.avg.data(), 3 * np);
  inlet_tt_.allocate(g.tt.size());
  inlet_tt_.upload(g.tt.data(), g.tt.size());
  inlet_psi_.allocate(3 * np);
  inlet_psi_.upload(g.psi.data(), 3 * np);
  inlet_uin_.allocate(3 * np);
  inlet_uin_.upload(g.avg.data(), 3 * np);
  inlet_.random = inlet_random_.get();
  inlet_.filter = inlet_filter_.get();
  inlet_.avg = inlet_avg_.get();
  inlet_.tt = inlet_tt_.get();
  inlet_.psi = inlet_psi_.get();
  inlet_.uin = inlet_uin_.get();
  inlet_.partial = inlet_partial_.get();
  for (int c = 0; c < 3; ++c) gp_.inlet[c] = inlet_uin_.get() + std::size_t(c) * np;
  inlet_host_.resize(3 * nr);
  st0_.dt = first_dt;
  upload_state();
}

void Simulation::launch_batch(int n) {
  long step = st_host_[0].step;  // buffer parity = completed steps (mod 2)
  if (inlet_.enabled) {  // the normals of these steps, drawn in ELMM's order
    const std::size_t set = inlet_host_.size();
    for (long q = step; q < step + n; ++q) {
      stg_->next_random(inlet_host_.data());
      cuda_check(cudaMemcpy(inlet_random_.get() + std::size_t(q % inlet_.ring) * set, inlet_host_.data(),
                            set * sizeof(real), cudaMemcpyHostToDevice));
    }
  }
  for (int b = 0; b < n; ++b, ++step) {
    const int parity = int(step % 2);
    if (opt_.use_graphs) cuda_check(cudaGraphLaunch(graph_[parity], stream_.get()));
    else enqueue_step(parity, stream_.get());
  }
}

void Simulation::print_profile() const {
  if (prof_) prof_->print(double(gp_.L.size) * sizeof(real) / 1e6);
}

void Simulation::drain(bool print) {
  // 1) small state + time-series ring
  cuda_check(cudaMemcpyAsync(st_host_.get(), st_.get(), sizeof(StepState), cudaMemcpyDeviceToHost, stream_.get()));
  cuda_check(cudaMemcpyAsync(ts_host_.get(), ts_.get(), sizeof(TimeSeriesSample) * ts_cap_, cudaMemcpyDeviceToHost,
                             stream_.get()));
  const auto nsum = std::size_t(cfg_.num_scalars);
  if (scalsum_ring_.get())
    cuda_check(cudaMemcpyAsync(scalsum_host_.get(), scalsum_ring_.get(), sizeof(real) * nsum * std::size_t(ts_cap_),
                               cudaMemcpyDeviceToHost, stream_.get()));
  stream_.sync();
  // 2) only the frame slots written since the last drain
  bool copied = false;
  for (int f = 0; f < frames_.n; ++f) {
    const int cap = frames_.f[f].capacity;
    const std::size_t slot_size = std::size_t(frames_.f[f].nvalues) * std::size_t(out_->frame_plane_size(f));
    for (long n = frames_written_[f] + 1; n <= st_host_[0].frame_number[f]; ++n) {
      const long slot = n % cap;
      cuda_check(cudaMemcpyAsync(frame_host_[f].get() + slot * slot_size, frame_data_[f].get() + slot * slot_size,
                                 slot_size * sizeof(real), cudaMemcpyDeviceToHost, stream_.get()));
      cuda_check(cudaMemcpyAsync(frame_times_host_[f].get() + slot, frame_times_[f].get() + slot, sizeof(double),
                                 cudaMemcpyDeviceToHost, stream_.get()));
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
    if (scalsum_ring_.get()) {
      const real* row = scalsum_host_.get() + std::size_t(i % ts_cap_) * nsum;
      scalsum_series_.insert(scalsum_series_.end(), row, row + nsum);
    }
  }
  ts_drained_ = s.ts_count;

  for (int f = 0; f < frames_.n; ++f) {
    const int cap = frames_.f[f].capacity;
    const std::size_t slot_size = std::size_t(frames_.f[f].nvalues) * std::size_t(out_->frame_plane_size(f));
    for (long n = frames_written_[f] + 1; n <= s.frame_number[f]; ++n) {
      const long slot = n % cap;
      if (opt_.write_outputs) out_->write_frame(f, n, frame_host_[f].get() + slot * slot_size);
      frame_time_log_[f].push_back(frame_times_host_[f][std::size_t(slot)]);
    }
    frames_written_[f] = s.frame_number[f];
  }
  drain_profiles(false);
  constexpr std::size_t kSeriesChunk = 10000;  // like ELMM's time_series_max_length
  if (opt_.write_outputs && series_.size() >= kSeriesChunk) {
    out_->append_time_series(series_);
    series_.clear();
    out_->append_scalar_sums(scalsum_series_);
    scalsum_series_.clear();
  } else if (!opt_.write_outputs && series_.size() >= 2 * kSeriesChunk) {
    // nothing is written: keep the initial sample and the latest ones, so that memory stays bounded
    const auto drop = static_cast<std::ptrdiff_t>(series_.size() - kSeriesChunk - 1);
    series_.erase(series_.begin() + 1, series_.begin() + 1 + drop);
    const auto per = static_cast<std::ptrdiff_t>(cfg_.num_scalars);
    if (per > 0 && std::ssize(scalsum_series_) >= per * (drop + 1))
      scalsum_series_.erase(scalsum_series_.begin() + per, scalsum_series_.begin() + per * (1 + drop));
  }
}

void Simulation::run() {
  // TMarchRK3, first call: IBMomentum(U, V, W) before the first time step (not
  // part of the initial state, which is output when no step is taken)
  if (ob_.enabled && !st_host_[0].stop && st_host_[0].step == 0) {
    launch_ib_apply(gp_, vel(0), ob_, false, st_.get(), stream_.get());  // no BoundUVW follows in ELMM
  }
  stream_.sync();
  const auto t0 = Clock::now();
  while (!st_host_[0].stop) {
    // Steps launched after the run has stopped are skipped on the device, but
    // their Poisson solves (library kernels) still execute; avoid most of them
    // by not launching beyond the step limit / the estimated end of the run.
    const StepState& s = st_host_[0];
    long n = std::min<long>(opt_.batch, s.max_steps - s.step);
    if (s.step > 0 && s.dt > 0) {
      const double left = (s.end_time - s.time) / double(s.dt) + 2;
      if (left < double(n)) n = long(left);
    }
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

HostField Simulation::download_scalar(int kind) const {
  for (int c = 0; c < n_scalars_; ++c)
    if (scalar_kind_[std::size_t(c)] == kind) return download(sc_[st_host_[0].step % 2][std::size_t(c)]);
  throw std::runtime_error("download_scalar: scalar not enabled");
}

void Simulation::finalize() {
  stream_.sync();
  if (!opt_.write_outputs) return;
  const int cur = int(st_host_[0].step % 2);
  const HostField U = download(u_[cur][0]), V = download(u_[cur][1]), W = download(u_[cur][2]);
  HostField P = download(pr_);  // shifted by the reference pressure below
  OutputScalars sc;
  HostField T, Q, Nu;
  if (cfg_.enable_buoyancy) sc.T = &(T = download_scalar(0));
  if (cfg_.enable_moisture) sc.Q = &(Q = download_scalar(1));
  if (cfg_.out.out_viscosity) sc.visc = &(Nu = download(nu_));
  {  // FixPressureToReference: zero mean over the top layer (applied lazily, see projection kernel)
    double sum = 0;
    for (int j = 1; j <= gp_.ny; ++j)
      for (int i = 1; i <= gp_.nx; ++i) sum += P(i, j, gp_.nz);
    const real ref = real(sum / (double(gp_.nx) * gp_.ny));
    for (auto& x : P.v) x -= ref;
  }
  out_->write_final_fields(U, V, W, P, sc);
  std::vector<HostField> passive_now;
  for (int c = 0; c < n_scalars_; ++c)
    if (passive(c)) passive_now.push_back(download(sc_[std::size_t(cur)][std::size_t(c)]));
  if (cfg_.num_scalars > 0 && cfg_.out.scalars) out_->write_scalars(passive_now);
  out_->append_time_series(series_);
  series_.clear();
  out_->append_scalar_sums(scalsum_series_);
  scalsum_series_.clear();
  const double t = st_host_[0].time;
  if (cfg_.averaging() && t > cfg_.timeavg1) {
    HostField Ua = download(avg_[0]), Va = download(avg_[1]), Wa = download(avg_[2]), Pa = download(pr_avg_);
    OutputScalars sa;
    HostField Ta, Qa;
    std::vector<HostField*> fields{&Ua, &Va, &Wa, &Pa};
    std::vector<HostField> s_avg, s_var, s_fl;  // passive scalars
    for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c) {
      const int kind = scalar_kind_[c];
      if (kind == 0 && sc_avg_[c].get()) {
        Ta = download(sc_avg_[c]);
        fields.push_back(&Ta);
        sa.T = &Ta;
      }
      if (kind == 1 && sc_avg_[c].get()) {
        Qa = download(sc_avg_[c]);
        fields.push_back(&Qa);
        sa.Q = &Qa;
      }
      if (kind >= 2 && sc_avg_[c].get()) s_avg.push_back(download(sc_avg_[c]));
      if (kind >= 2 && sc_var_[c].get()) s_var.push_back(download(sc_var_[c]));
      if (kind >= 2 && sc_fl_[3 * c].get())
        for (std::size_t a = 0; a < 3; ++a) s_fl.push_back(download(sc_fl_[3 * c + a]));
    }
    std::unique_ptr<StressFields> stress;
    if (stress_.uu) {
      stress = std::make_unique<StressFields>();
      HostField* dst[13] = {&stress->uu,     &stress->vv,     &stress->ww,     &stress->uv,     &stress->uw,
                            &stress->vw,     &stress->uu_sgs, &stress->vv_sgs, &stress->ww_sgs, &stress->uv_sgs,
                            &stress->uw_sgs, &stress->vw_sgs, &stress->tke_sgs};
      for (std::size_t q = 0; q < 13; ++q) {
        *dst[q] = download(stress_buf_[q]);
        fields.push_back(dst[q]);
      }
    }
    for (auto& f : s_avg) fields.push_back(&f);
    for (auto& f : s_var) fields.push_back(&f);
    for (auto& f : s_fl) fields.push_back(&f);
    if (t < cfg_.timeavg2) {  // OutputAvg, OutputScalarStats, OutputAvgFluxes: rescale an unfinished window
      const real factor = real((cfg_.timeavg2 - cfg_.timeavg1) / (t - cfg_.timeavg1));
      for (auto* f : fields)
        for (auto& x : f->v) x *= factor;
    }
    out_->write_averages(Ua, Va, Wa, Pa, sa, stress.get());
    if (!s_avg.empty()) out_->write_scalar_stats(s_avg, s_var.empty() ? nullptr : &s_var);
    if (!s_fl.empty()) out_->write_scalar_fluxes(s_fl, s_avg, Ua, Va, Wa);
  }
  for (int f = 0; f < frames_.n; ++f) out_->write_frame_times(f, frame_time_log_[f]);
  drain_profiles(true);  // OutputProfiles: ForceSave of the averaging windows
}

}  // namespace elmm
