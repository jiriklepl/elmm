#include "solver/effective_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "geometry/obstacles.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "solver/forcing.hpp"

namespace elmm {

namespace {

// initial.f90 get_time_stepping/init: dt_min and dt_max, unless given, follow from CFL,
// U_max, U_min and the cell sizes.
void derive_time_step_bounds(const Config& c, TimeSteppingConfig& t) {
  if (!t.variable) return;  // constant time steps are rejected by Config::load
  const real dx = c.lx / real(c.nx), dy = c.ly / real(c.ny), dz = c.lz / real(c.nz);
  if (t.dt_min <= 0) t.dt_min = t.CFL / (t.U_max[0] / dx + t.U_max[1] / dy + t.U_max[2] / dz);
  if (t.dt_max <= 0) t.dt_max = t.CFL / (t.U_min[0] / dx + t.U_min[1] / dy + t.U_min[2] / dz);
  for (const real b : {t.dt_min, t.dt_max})
    if (!std::isnormal(b) || b < 0)
      throw std::runtime_error(std::format(
          "time_stepping: dt_min and dt_max (given, or derived from CFL, U_max, U_min and the grid) must be positive "
          "and finite in the working precision; they are {} and {}",
          t.dt_min, t.dt_max));
  // every step's dt is at most dt_max, so from the third step on the run would count as diverged
  if (t.dt_min > t.dt_max)
    throw std::runtime_error(std::format("time_stepping: dt_min ({}) exceeds dt_max ({})", t.dt_min, t.dt_max));
}

// SGS constants and the other physics parameters that do not depend on the scalars.
PhysicsParams physics_params(const Config& c, const HostGrid& grid, real filter_ratio, real width) {
  const GridParams& gp = grid.p;
  PhysicsParams pp;
  pp.nu_mol = c.molecular_viscosity;
  pp.sgs = int(c.sgs);
  switch (c.sgs) {
    case SgsModel::Sigma: pp.sgs_C = (c.C_sigma * width) * (c.C_sigma * width); break;
    case SgsModel::Smagorinsky: pp.sgs_C = (width * c.C_smagorinsky) * (width * c.C_smagorinsky); break;
    case SgsModel::Vreman: pp.sgs_C = c.C_vreman * (filter_ratio * filter_ratio); break;
    case SgsModel::SigmaStability:  // C_StabSubgrid = 1.04; the stability correction never applies (README quirk 21)
      pp.sgs_C = (real(1.04) * width) * (real(1.04) * width);
      pp.pr_sgs = real(0.5);
      break;
    case SgsModel::WALE: pp.sgs_C = (c.C_wale * width) * (c.C_wale * width); break;
    case SgsModel::MTS: {
      pp.sgs_C = c.C_mts;
      pp.mts_rec_width = real(1) / std::pow(gp.dx * gp.dy * gp.dz, real(1) / real(3));
      // FilterTopHat_no_Utype: the box of each component steps back from no-slip / Dirichlet sides
      const auto wall = [&](int side) { return c.btype[side] == BcType::Noslip || c.btype[side] == BcType::Dirichlet; };
      const int* n[3] = {gp.Un, gp.Vn, gp.Wn};
      for (int comp = 0; comp < 3; ++comp)
        for (int a = 0; a < 3; ++a) {
          pp.mts_lo[comp][a] = 1 + (wall(2 * a) ? 1 : 0);
          pp.mts_hi[comp][a] = n[comp][a] - (wall(2 * a + 1) ? 1 : 0);
        }
      break;
    }
    default: break;
  }
  pp.filter = c.filtertype;
  pp.advection = c.advection_method;
  pp.coriolis = c.coriolis;
  // wall distance of the first U/V point: |zW(0) - zPr(1)| and |zW(Wnz+1) - zPr(Prnz)|
  pp.wm_dist_uv_bottom = std::abs(grid.zW(0) - grid.zPr(1));
  pp.wm_dist_uv_top = std::abs(grid.zW(gp.Wn[2] + 1) - grid.zPr(gp.nz));
  // y walls (GetOutsideBoundariesWM_UVW): yV(0) - y(1) and yV(Vny+1) - y(ny) of each component
  pp.wm_dist_uw_south = std::abs(grid.yV(0) - grid.yPr(1));
  pp.wm_dist_uw_north = std::abs(grid.yV(gp.Vn[1] + 1) - grid.yPr(gp.ny));
  pp.wm_dist_v_south = std::abs(grid.yV(0) - grid.yV(1));
  pp.wm_dist_v_north = std::abs(grid.yV(gp.Vn[1] + 1) - grid.yV(gp.Vn[1]));
  pp.wm_z0_south = c.z0_side[South];
  pp.wm_z0_north = c.z0_side[North];
  pp.wm_z0_bottom = c.z0_side[Bottom];
  pp.wm_z0_top = c.z0_side[Top];
  // Surface temperature flux of the wall points (GetOutsideBoundariesWM): the
  // constant-flux condition of the temperature, pointing into the domain.
  if (c.enable_buoyancy) {
    if (c.temperature.btype[Bottom] == int(BcType::ConstFlux)) pp.wm_tflux_bottom = c.temperature.side[Bottom];
    if (c.temperature.btype[Top] == int(BcType::ConstFlux)) pp.wm_tflux_top = -c.temperature.side[Top];
  }
  pp.buoyancy = c.enable_buoyancy ? (c.enable_moisture ? 2 : 1) : 0;
  pp.grav_acc = c.grav_acc;
  pp.temperature_ref = c.temperature_ref;
  pp.diff_mol = c.molecular_diffusivity;
  return pp;
}

// Scalar boundary conditions and wall-model surface fluxes
// (CommonBase, GetOutsideBoundariesWM_Pr, TemperatureExtra/MoistureExtra).
void scalar_specs(EffectiveConfig& e) {
  const Config& c = e.c;
  const GridParams& gp = e.grid.p;
  e.scalar_kind.clear();
  if (c.enable_buoyancy) e.scalar_kind.push_back(0);
  if (c.enable_moisture) e.scalar_kind.push_back(1);
  for (int l = 0; l < c.num_scalars; ++l) e.scalar_kind.push_back(2 + l);
  const std::size_t n = e.scalar_kind.size();
  e.scalar_spec.assign(n, ScalarSpec{});
  e.scalar_inlet_profile.assign(n, false);
  // ComputeAreaFactor for a wall-normal z distance: (sqrt(dx dy))^2 / (dx dy dz)
  const real d = std::sqrt(gp.dx * gp.dy);
  const real area_factor = (d * (d / real(1))) / (gp.dx * gp.dy * gp.dz);
  const auto& zPr = e.grid.zPr;
  const int nz = gp.nz;
  real stale_moisture_flux = 0;  // the WMPoint template ELMM reuses from the bottom to the top (README quirk 6)
  for (std::size_t q = 0; q < n; ++q) {
    const int kind = e.scalar_kind[q];
    const bool moisture = kind == 1;
    const ScalarFieldConfig& sc = kind == 0 ? c.temperature : (moisture ? c.moisture : c.passive);
    ScalarSpec& sp = e.scalar_spec[q];
    // x and y sides (uniform spacing h: dxmin, dxU(0) = dxU(nx) = dxmin)
    for (int side = West; side <= North; ++side) {
      ScalarSide& ss = side == West ? sp.west : side == East ? sp.east : side == South ? sp.south : sp.north;
      const real h = side <= East ? gp.dx : gp.dy;
      ss.type = sc.btype[side];
      ss.value = sc.side[side];
      ss.d[0] = h;
      ss.d[1] = 2 * h;
      ss.d[2] = 3 * h;
      if (side == East) ss.flux_f2 = 2;  // README quirk 13
    }
    e.scalar_inlet_profile[q] = kind < 2 && c.btype[West] == BcType::TurbulentInlet &&
                                sc.btype[West] == int(BcType::Dirichlet);
    for (const int side : {int(Bottom), int(Top)}) {
      const bool bottom = side == Bottom;
      ScalarSide& ss = bottom ? sp.bottom : sp.top;
      ss.type = sc.btype[side];
      ss.value = sc.side[side];
      if (bottom) {
        ss.d[0] = zPr(1) - zPr(0);  // dzW(0)
        ss.d[1] = zPr(1) - zPr(-1);
        ss.d[2] = zPr(1) - zPr(-2);
      } else {
        ss.d[0] = zPr(nz + 2) - zPr(nz + 1);  // dzW(nz+1)
        ss.d[1] = zPr(nz + 2) - zPr(nz);
        ss.d[2] = zPr(nz + 3) - zPr(nz);
        if (ss.type == int(BcType::ConstFlux)) ss.d[0] = zPr(nz + 1) - zPr(nz);  // dzW(nz)
      }
      const bool wall_points = c.btype[side] == BcType::Noslip && c.wallmodeltype > 0;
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

// GroundTFlux, GroundMFlux: the mean surface fluxes of the bottom wall points.
GroundFluxes mean_ground_fluxes(const EffectiveConfig& e) {
  GroundFluxes g;
  const Config& c = e.c;
  if (!e.general_walls) {
    if (e.grid.p.wm_bottom) {
      g.tflux = e.physics.wm_tflux_bottom;
      if (c.enable_moisture && c.moisture.btype[Bottom] == int(BcType::ConstFlux)) g.mflux = c.moisture.side[Bottom];
    }
    return g;
  }
  // general walls: the scalar wall points of the first level (only set up with scalars)
  if (e.scalar_kind.empty()) return g;
  real sum_t = 0, sum_q = 0;
  long n = 0;
  for (const ScalarWallPoint& w : e.obstacles.scalar_wall)
    if (w.k == 1) {
      sum_t += w.tflux;
      sum_q += w.mflux;
      ++n;
    }
  if (n > 0) {
    g.tflux = sum_t / real(n);
    g.mflux = c.enable_moisture ? sum_q / real(n) : real(0);
  }
  return g;
}

// The same fluxes summed over every bottom wall point, in ELMM's order (not n * flux in
// floating point), as the profiles report them.
GroundFluxes summed_ground_fluxes(const EffectiveConfig& e) {
  const auto sum = [&](real flux) {
    real s = 0;
    if (e.grid.p.wm_bottom)
      for (long q = 0; q < long(e.grid.p.nx) * e.grid.p.ny; ++q) s = s + flux;
    return s;
  };
  GroundFluxes g;
  g.tflux = sum(e.physics.wm_tflux_bottom);
  if (e.c.enable_moisture && e.c.moisture.btype[Bottom] == int(BcType::ConstFlux))
    g.mflux = sum(e.c.moisture.side[Bottom]);
  return g;
}

// Most frames one batch can produce: one per step, and no more than the frame times
// crossed while time advances by batch * dt_max.
int frames_per_batch(const FrameDomainConfig& fr, const TimeSteppingConfig& ts, int batch) {
  // A run that starts after the first frame times catches up with one frame per step
  // (TFrameBase_Save, README quirk 26).
  long cap = batch + 1;
  if (fr.nframes > 1 && fr.end > fr.start && ts.dt_max > 0) {
    const double interval = (fr.end - fr.start) / double(fr.nframes - 1);
    const double behind = std::max(0.0, (ts.start_time - fr.start) / interval + 1.0);
    const double bound = batch * double(ts.dt_max) / interval + 2.0 + behind;
    if (bound < double(cap)) cap = long(bound);
  }
  return int(cap);
}

// ImBoundaries' ScalFlIBPoints in dependency levels (README quirk 19). ELMM updates them in
// list order, in place: a stencil point that is itself such a point must be read after its update if it
// comes earlier in the list, before it if later. These constraints only point to higher list
// positions, so levels in list order reproduce the loop.
void assign_scalar_ib_levels(EffectiveConfig& e) {
  const Layout& L = e.grid.p.L;
  const std::vector<InterpStencil>& pts = e.obstacles.scalfl;
  const std::size_t ns = pts.size();
  std::vector<int> pos(std::size_t(L.size), -1);
  std::vector<int>& level = e.scalar_ib_level;
  level.assign(ns, 0);
  for (std::size_t q = 0; q < ns; ++q) pos[std::size_t(L(pts[q].i, pts[q].j, pts[q].k))] = int(q);
  for (std::size_t q = 0; q < ns; ++q) {
    const InterpStencil& p = pts[q];
    for (int m = 0; m < p.n; ++m) {  // reads the updated value of an earlier point
      const int r = pos[std::size_t(L(p.pi[m], p.pj[m], p.pk[m]))];
      if (r >= 0 && std::cmp_less(r, q)) level[q] = std::max(level[q], level[std::size_t(r)] + 1);
    }
    for (int m = 0; m < p.n; ++m) {  // reads the old value of a later point
      const int r = pos[std::size_t(L(p.pi[m], p.pj[m], p.pk[m]))];
      if (r >= 0 && std::cmp_greater(r, q)) level[std::size_t(r)] = std::max(level[std::size_t(r)], level[q] + 1);
    }
  }
  e.n_scalar_ib_levels = ns ? *std::ranges::max_element(level) + 1 : 0;
  if (e.n_scalar_ib_levels > kMaxScalarIbLevels)
    throw std::runtime_error(std::format(
        "Unsupported configuration: the viscosity of the solid cells next to the obstacles depends on more than {} "
        "levels of their neighbours (see README.md, 'Supported configuration subset')",
        kMaxScalarIbLevels));
}

// InitAreaSources: the first fluid cell above the floor in each column whose centre lies in
// the circle; the total release is spread over their volume.
void derive_area_sources(EffectiveConfig& e) {
  const Config& c = e.c;
  const GridParams& gp = e.grid.p;
  const std::size_t ncol = std::size_t(gp.nx) * std::size_t(gp.ny);
  e.area_source.assign(e.scalar_kind.size(), {});
  if (c.area_sources.empty()) return;
  // level of the source cell of each column: the first fluid cell from below; none (0) if
  // the top cell of the column is solid
  std::vector<int>& first_k = e.area_source_level;
  first_k.assign(ncol, 1);
  const std::vector<int>& prtype = e.obstacles.Prtype;
  if (!prtype.empty())
    for (int j = 1; j <= gp.ny; ++j)
      for (int i = 1; i <= gp.nx; ++i) {
        int k = 0;
        if (prtype[std::size_t(gp.L(i, j, gp.nz))] <= 0)
          for (k = 1; k <= gp.nz && prtype[std::size_t(gp.L(i, j, k))] > 0; ++k) {}
        first_k[std::size_t(i - 1) + std::size_t(j - 1) * std::size_t(gp.nx)] = k;
      }
  for (std::size_t s = 0; s < c.area_sources.size(); ++s) {
    const AreaSourceConfig& a = c.area_sources[s];
    const auto q = std::size_t(e.scalar_index(2 + a.scalar - 1));
    std::vector<int> cells;
    real total_volume = 0;
    for (int j = 1; j <= gp.ny; ++j)
      for (int i = 1; i <= gp.nx; ++i) {
        const real x = e.grid.xPr(i), y = e.grid.yPr(j);
        if ((a.xc - x) * (a.xc - x) + (a.yc - y) * (a.yc - y) <= a.r * a.r) {
          if (first_k[std::size_t(i - 1) + std::size_t(j - 1) * std::size_t(gp.nx)] == 0) continue;
          total_volume = total_volume + gp.dx * gp.dy * gp.dz;
          cells.push_back((i - 1) + (j - 1) * gp.nx);
        }
      }
    if (cells.empty()) e.empty_area_sources.push_back(int(s));
    const real f = total_volume > 0 ? a.flux / total_volume : a.flux;
    std::vector<real>& map = e.area_source[q];
    if (map.empty()) map.assign(ncol, real(0));
    for (const int t : cells) map[std::size_t(t)] += f;  // overlapping sources: summed before adding
  }
}

// AllocateOutputs: the averaging windows of the profiles and the schedule of the
// instantaneous profiles, clipped to the run.
void profile_schedule(EffectiveConfig& e) {
  if (!e.profiles) return;
  const ProfilesConfig& pc = e.c.profiles;
  const real t0 = e.ts.start_time, t1 = e.ts.end_time;
  const real avg_end = std::min(pc.average_end, t1), run_end = std::min(pc.running_end, t1);
  const real inst_end = std::min(pc.instant_end, t1);
  const real avg_start = std::max(pc.average_start, t0), run_start = std::max(pc.running_start, t0);
  const real inst_start = std::max(pc.instant_start, t0);
  if (avg_end > avg_start) e.profile_windows.push_back({.start = avg_start, .end = avg_end, .running = 0});
  if (run_end > run_start && pc.running_interval > 0) {
    const long n = long(std::ceil((run_end - run_start) / pc.running_interval));
    for (long k = 1; k <= n; ++k)
      e.profile_windows.push_back({.start = run_start + real(k - 1) * pc.running_interval,
                                   .end = run_start + real(k) * pc.running_interval,
                                   .running = int(k)});
  }
  e.instant_profiles.enabled = inst_end > inst_start;
  e.instant_profiles.start = inst_start;
  e.instant_profiles.end = inst_end;
  e.instant_profiles.interval = pc.instant_interval;
}

}  // namespace

EffectiveConfig EffectiveConfig::derive(Config c, const RunOptions& o) {
  EffectiveConfig e;
  e.c = std::move(c);
  const Config& cfg = e.c;
  e.ts = cfg.ts;
  if (o.max_steps >= 0) e.ts.max_steps = o.max_steps;
  if (o.end_time >= 0) e.ts.end_time = real(o.end_time);
  derive_time_step_bounds(cfg, e.ts);
  e.batch = std::max(1, o.batch);
  if (int(cfg.frames.size()) > kMaxFrameDomains)
    throw std::runtime_error(std::format(
        "Unsupported configuration: more than {} frame domains (see README.md, 'Supported configuration subset')",
        kMaxFrameDomains));

  e.grid = HostGrid::make(cfg);
  GridParams& gp = e.grid.p;
  const bool x_walls = cfg.btype[West] == BcType::Noslip || cfg.btype[East] == BcType::Noslip;
  const bool y_walls = cfg.btype[South] == BcType::Noslip || cfg.btype[North] == BcType::Noslip;
  e.general_walls = !cfg.obstacles.empty() || (cfg.wallmodeltype > 0 && (x_walls || (y_walls && cfg.has_scalars())));
  if (e.general_walls) gp.wm_bottom = gp.wm_top = gp.wm_south = gp.wm_north = false;

  if (e.general_walls) {
    const auto t0 = std::chrono::steady_clock::now();
    e.obstacles = build_obstacles(cfg, e.grid);
    e.obstacle_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    assign_scalar_ib_levels(e);
  }
  if (cfg.btype[West] == BcType::TurbulentInlet && !e.obstacles.Utype.empty()) {
    // PrePoisson zeroes the boundary velocities inside solid bodies there; not ported
    const auto& utype = e.obstacles.Utype;
    for (int k = 1; k <= gp.Un[2]; ++k)
      for (int j = 1; j <= gp.Un[1]; ++j)
        if (utype[std::size_t(gp.L(0, j, k))] > 0 || utype[std::size_t(gp.L(gp.nx, j, k))] > 0)
          throw std::runtime_error(
              "Unsupported configuration: an obstacle that touches the inlet or the outflow "
              "plane (see README.md, 'Supported configuration subset')");
  }

  // filters.f90 filter_ratios: the explicit filter doubles the width (README quirk 1: wall_model()
  // switches it on)
  const real filter_ratio = cfg.filtertype == 1 ? real(2) : real(1);
  e.filter_width = filter_ratio * std::pow(gp.dx * gp.dy * gp.dz, real(1) / real(3));
  e.physics = physics_params(cfg, e.grid, filter_ratio, e.filter_width);
  scalar_specs(e);
  derive_area_sources(e);
  e.physics.n_scalars = int(e.scalar_kind.size());
  e.tdiff_dynamic = cfg.enable_buoyancy;  // README quirk 11
  e.profiles = cfg.profiles.enabled;
  e.physics.scalar_wall = (gp.wm_bottom || gp.wm_top) && (!e.scalar_kind.empty() || e.profiles);
  e.pressure_gradient = resolve_pressure_gradient(cfg, e.grid);
  e.physics.pr_grad_x = e.pressure_gradient.uniform[0];
  e.physics.pr_grad_y = e.pressure_gradient.uniform[1];

  e.averaging = cfg.averaging();
  e.scalar_stats = e.averaging && cfg.num_scalars > 0 &&
                   (cfg.out.scalars_avg || cfg.out.scalars_variance || cfg.out.avg_flux_scalar);
  e.stresses = e.averaging && cfg.out.avg_UU_prime > 0;
  e.scalar_sums = cfg.out.scalsum_time && cfg.num_scalars > 0;
  for (const int kind : e.scalar_kind) {
    const bool avg = kind == 0 ? cfg.out.avg_temperature : kind == 1 ? cfg.out.avg_moisture : cfg.out.scalars_avg;
    e.scalar_average.push_back(e.averaging && avg);
    e.scalar_variance.push_back(e.averaging && kind >= 2 && cfg.out.scalars_variance);
    e.scalar_fluxes.push_back(e.averaging && kind >= 2 && cfg.out.avg_flux_scalar);
  }
  profile_schedule(e);
  // Ck = 0.1 is a single-precision literal in AddSubgridStresses and StressProfiles (README quirk 15)
  e.tke_width = real(0.1f) * e.filter_width;
  e.ground_mean = mean_ground_fluxes(e);
  e.ground_sum = summed_ground_fluxes(e);
  e.series_capacity = e.batch + 2;
  e.profile_capacity = e.batch + 2;
  for (const FrameDomainConfig& fr : cfg.frames) e.frame_capacity.push_back(frames_per_batch(fr, e.ts, e.batch));
  e.inlet_capacity = e.batch;
  return e;
}

void EffectiveConfig::print_summary() const {
  c.print_summary();
  std::printf(" time: %g .. %g, CFL %g, dt_min %g, dt_max %g\n", double(ts.start_time), double(ts.end_time),
              double(ts.CFL), double(ts.dt_min), double(ts.dt_max));
}

}  // namespace elmm
