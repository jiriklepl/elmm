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
#include "physics/step_clock.hpp"
#include "solver/effective_config.hpp"
#include "solver/output_pipeline.hpp"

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

Simulation::Simulation(const Config& c, const RunOptions& o) : Simulation(EffectiveConfig::derive(c, o), o) {}

Simulation::Simulation(EffectiveConfig e, RunOptions o) : e_(std::move(e)), opt_(std::move(o)) {
  opt_.batch = e_.batch;
  if (opt_.profile && !opt_.use_graphs)
    std::printf(" --profile records into the CUDA graphs; --no-graphs is ignored\n");
  if (opt_.profile) opt_.use_graphs = true;

  gp_ = grid_.p;
  general_walls_ = e_.general_walls;
  pp_ = e_.physics;
  scalar_kind_ = e_.scalar_kind;
  n_scalars_ = int(scalar_kind_.size());
  sf_ = ScalarFields{};
  sf_.n = n_scalars_;
  sf_.spec = e_.scalar_spec;
  for (std::size_t c = 0; std::cmp_less(c, n_scalars_); ++c)
    if (e_.scalar_inlet_profile[c]) {
      DeviceBuffer<real>& b = sc_inlet_profile_[scalar_kind_[c]];
      b.allocate(std::size_t(gp_.nz));  // filled with the initial conditions
      sf_.spec[c].inlet_profile = b.get();
    }
  tdiff_dynamic_ = e_.tdiff_dynamic;
  profiles_ = e_.profiles;

  poisson_ = std::make_unique<PoissonSolver>(cfg_, gp_);
  allocate();
  outputs_ = std::make_unique<OutputPipeline>(e_, opt_, gp_, pp_, sf_);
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
  const auto n = std::size_t(gp_.L.size);
  const auto alloc = [&](DeviceBuffer<real>& b) {
    b.allocate(n);
    b.zero();  // also establishes the zero wall-face planes of W-like fields
  };
  for (auto& buf : u_)
    for (auto& c : buf) alloc(c);
  for (int c = 0; c < 3; ++c) {
    alloc(tend_[c]);
    alloc(adv_[c]);
    if (pp_.filter) alloc(advf_[c]);  // read by the momentum kernel only with the filter
  }
  alloc(pr_);
  alloc(phi_);
  alloc(rhs_);
  alloc(nu_);
  const auto ns = std::size_t(n_scalars_);
  for (const auto& v : {&sc_[0], &sc_[1], &sc_tend_, &area_src_}) v->resize(ns);
  for (std::size_t c = 0; c < ns; ++c) {
    alloc(sc_[0][c]);
    alloc(sc_[1][c]);
    alloc(sc_tend_[c]);
  }
  if (n_scalars_ > 0) alloc(tdiff_);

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

  // ---- imposed pressure gradient: the profiles of the axes that have one ----
  {
    for (std::size_t a = 0; a < 2; ++a) {
      const std::vector<real>& prof = e_.pressure_gradient.profile[a];
      if (prof.empty()) continue;
      pr_grad_prof_[a].allocate(prof.size());
      pr_grad_prof_[a].upload(prof.data(), prof.size());
      (a == 0 ? pp_.pr_grad_profile_x : pp_.pr_grad_profile_y) = pr_grad_prof_[a].get();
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
}

// Immersed boundaries and wall-model points of the obstacles (GetSolidBodiesBC,
// GetOutsideBoundariesWM, SetNullifiedPoints), uploaded for the kernels.
void Simulation::setup_obstacles() {
  const auto t0 = Clock::now();
  const ObstacleSetup& os = e_.obstacles;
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
        if (w.k == 1) ground_pr.push_back(int(wp.size()));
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
  std::printf(
      " obstacles: %d IB points, %d nulled points, %zu scalar IB points (%d levels), %d wall-model points"
      " (%.2f s)\n",
      ob_.n_ib, ob_.n_ib_all - ob_.n_ib, os.scalfl.size(), ob_.n_scalfl_levels, ob_.n_wall,
      e_.obstacle_seconds + seconds_since(t0));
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
  s.time = e_.ts.start_time;
  s.end_time = e_.ts.end_time;
  s.dt = e_.ts.dt_min;
  s.dt_max = e_.ts.dt_max;
  s.dt_min = e_.ts.dt_min;
  s.CFL = e_.ts.CFL;
  s.max_steps = e_.ts.max_steps;
  s.active = 1;
  outputs_->schedule(s);
  upload_state();

  initial_conditions();

  // ---- outputs at the start time (OutTStep before the time loop) ----
  step_clock::start(s, 1);  // InitialConditions' placeholder dt: only its sign matters for the outputs at t = start
  outputs_->start(s);
  upload_state();
  outputs_->enqueue_end_of_step(solution(vel(0), 0), true, st_.get(), stream_.get());
  // TMarchRK3, first call: BoundUVW(U, V, W) (IBMomentum follows in run())
  launch_fill_velocity_ghosts(gp_, vel(0), stream_.get());
  stream_.sync();
  drain(false);

  if (opt_.profile) prof_ = std::make_unique<StepProfiler>();
  if (opt_.use_graphs) build_graphs();
  stats_.init_seconds = seconds_since(t0);
}

void Simulation::initial_conditions() {
  const bool inlet = cfg_.btype[West] == BcType::TurbulentInlet;
  InitialFields iv = make_initial_fields(e_, opt_.rng_threads, opt_.stg_dt_aliased, inlet ? &stg_ : nullptr);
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
  outputs_->enqueue_end_of_step(solution(in, sc_in), false, st, s);  // time advance + OutTStep
  mark("step_end");
}

StepSolution Simulation::solution(CVel u, int sc_buffer) const {
  return StepSolution{.u = u,
                      .pr = pr_.get(),
                      .nu = nu_.get(),
                      .tdiff = tdiff_.get(),
                      .scalars = scalars(sc_buffer),
                      .wm = wm_,
                      .ob = &ob_};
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

void Simulation::drain(bool print) { outputs_->drain(st_.get(), st_host_.get(), print, stream_.get()); }

void Simulation::run() {
  // TMarchRK3, first call: IBMomentum(U, V, W) before the first time step (not
  // part of the initial state, which is output when no step is taken)
  if (ob_.enabled && !st_host_[0].stop && st_host_[0].step == 0) {
    launch_ib_apply(gp_, vel(0), ob_, false, st_.get(), stream_.get());  // no BoundUVW follows in ELMM
  }
  stream_.sync();
  const auto t0 = Clock::now();
  // main.f90: every check_period steps, stop when the time steps took longer than clock_time_limit
  const bool clock_limit = std::isfinite(e_.ts.clock_time_limit);
  const long period = e_.ts.check_period;
  bool clock_stop = false;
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
    if (clock_limit) n = std::min(n, period - s.step % period);  // a batch ends at every check
    launch_batch(int(std::max<long>(n, 1)));
    drain(true);
    // the events hold the timestamps of the last step of the batch
    if (prof_) prof_->collect(s.step > StepProfiler::kBatch && !s.stop);
    if (clock_limit && !s.stop && s.step % period == 0 && seconds_since(t0) > e_.ts.clock_time_limit) {
      clock_stop = true;
      break;
    }
  }
  stats_.wall_seconds = seconds_since(t0);
  stats_.steps = st_host_[0].step;
  stats_.time = st_host_[0].time;
  stats_.status = clock_stop ? 4 : st_host_[0].status;
  if (stats_.status == 1) std::printf(" Time limit reached.\n");
  if (stats_.status == 3) std::printf(" Solution diverged. 1\n");
  if (stats_.status == 4) std::printf(" Maximum clock time exceeded.\n");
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
  const int cur = int(st_host_[0].step % 2);
  outputs_->finish(solution(vel(cur), cur), st_host_[0]);
}

}  // namespace elmm
