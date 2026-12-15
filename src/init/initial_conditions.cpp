#include "init/initial_conditions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "init/rng.hpp"
#include "init/stg.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

namespace {

// linear_interpolation_eval (interpolation.f90): piecewise linear, constant outside. A table
// with two rows at the same height (a jump) reaches the empty segment between them only at
// that height, where ELMM's slope is infinite (NaN); the lower row's value is used there.
real interpolate(const std::vector<std::array<real, 3>>& rows, int column, real x) {
  const std::size_t n = rows.size();
  if (x < rows[0][0]) return rows[0][column];
  if (x > rows[n - 1][0]) return rows[n - 1][column];
  std::size_t i = 0;
  while (i + 2 < n && x > rows[i + 1][0]) ++i;
  if (rows[i + 1][0] == rows[i][0]) return rows[i][column];
  const real slope = (rows[i + 1][column] - rows[i][column]) / (rows[i + 1][0] - rows[i][0]);
  return rows[i][column] + (x - rows[i][0]) * slope;
}

// InitScalarProfile: value of the piecewise-linear profile at each level k = -1..nz+2.
std::vector<real> scalar_profile(ScalarProfileConfig p, const HostGrid& g, real default_value) {
  const int nz = g.p.nz;
  std::vector<real> prof(std::size_t(nz + 4));  // index k + 1
  auto& sec = p.sections;
  const int ns = int(sec.size());
  std::vector<real> height(static_cast<std::size_t>(ns));
  std::vector<int> use(std::size_t(nz + 4), 0);
  if (ns > 0) {
    if (sec[0].jump <= 0) sec[0].jump = default_value;
    height[0] = sec[0].top;
    for (int i = 1; i < ns; ++i) {
      sec[i].top = std::max(sec[i].top, sec[i - 1].top);
      height[i] = sec[i].top - sec[i - 1].top;
    }
    sec[ns - 1].top = std::max(sec[ns - 1].top, g.zW(nz + 2));
    int s = 0;
    for (std::size_t q = 0; q < use.size(); ++q) {  // level k = q - 1
      while (g.zPr(int(q) - 1) > sec[s].top) ++s;    // the last top is above all levels
      use[q] = s + 1;
    }
  }
  for (std::size_t q = 0; q < prof.size(); ++q) {
    const int k = int(q) - 1;
    const int s = use[q];
    real t = default_value;
    if (s > 0) {
      t = 0;
      for (int i = 0; i < s - 1; ++i) {
        t = t + sec[i].jump;
        t = t + height[i] * sec[i].gradient;
      }
      t = t + sec[s - 1].jump;
      if (s > 1) t = t + (g.zPr(k) - sec[s - 2].top) * sec[s - 1].gradient;
      else t = t + g.zPr(k) * sec[s - 1].gradient;
    }
    prof[q] = t;
  }
  return prof;
}

// InitScalar: the profile plus uniform random perturbations below randomize_top,
// drawn per OpenMP thread over a static schedule of k = 0..nz+1.
std::vector<real> init_scalar(const ScalarProfileConfig& p, const std::vector<real>& prof, const HostGrid& g,
                              std::vector<rng::Xoroshiro128Plus>& streams) {
  const GridParams& gp = g.p;
  const Layout& L = gp.L;
  std::vector<real> f(std::size_t(L.size), real(0));
  const int nt = int(streams.size());
  for (int t = 0; t < nt; ++t) {
    long kb = 0, ke = 0;
    if (p.randomize) rng::static_chunk(gp.nz + 2, nt, t, kb, ke);
    else if (t == 0) kb = 0, ke = gp.nz + 2;
    else break;
    for (long kk = kb; kk < ke; ++kk) {
      const int k = int(kk);
      for (int j = 0; j <= gp.ny + 1; ++j)
        for (int i = 0; i <= gp.nx + 1; ++i) {
          real r = 0;
          if (p.randomize && g.zPr(k) <= p.randomize_top) {
            if constexpr (sizeof(real) == 4) r = real(streams[std::size_t(t)].next_uniform32());
            else r = real(streams[std::size_t(t)].next_uniform());
            r = r - real(0.5);
          }
          const real base = prof[std::size_t(k) + 1];  // k >= 0
          f[std::size_t(L(i, j, k))] = p.randomize ? base + p.randomize_amplitude * real(2) * r : base;
        }
    }
  }
  return f;
}

}  // namespace

InitialFields make_initial_fields(const EffectiveConfig& e, int rng_threads, bool dt_aliased,
                                  std::unique_ptr<SyntheticTurbulenceGenerator>* keep) {
  const Config& c = e.c;
  const HostGrid& g = e.grid;
  const TimeSteppingConfig& ts = e.ts;  // with the derived dt_min
  const GridParams& p = g.p;
  const Layout& L = p.L;
  InitialFields iv;
  iv.U.assign(std::size_t(L.size), real(0));
  iv.V.assign(std::size_t(L.size), real(0));
  iv.W.assign(std::size_t(L.size), real(0));
  std::vector<rng::Xoroshiro128Plus> streams;
  std::unique_ptr<SyntheticTurbulenceGenerator> generator;
  // the "initial dummy value" assigned to dt at the top of InitialConditions, from the module's
  // Uinlet, else from U_min, else dxmin
  const auto dummy_dt = [&](real uin) {
    real dummy = p.dx;
    const real umin = std::max({std::fabs(ts.U_min[0]), std::fabs(ts.U_min[1]), std::fabs(ts.U_min[2])});
    if (std::fabs(uin) > 0) dummy = std::min({std::fabs(p.dx / uin), std::fabs(p.dy / uin), std::fabs(p.dz / uin)});
    else if (umin > 0)
      dummy = std::min({std::fabs(p.dx / ts.U_min[0]), std::fabs(p.dy / ts.U_min[1]), std::fabs(p.dz / ts.U_min[2])});
    return dummy;
  };
  // time_stepping%dt after InitialConditions (README quirk 3): the dummy value, unless the
  // turbulent branch below changes it. The dummy argument dt is intent(out): without the
  // aliasing, its final value is copied back on return.
  iv.dt = dummy_dt(c.Uinlet);

  if (c.inlet_type == InletType::Turbulent) {
    generator = std::make_unique<SyntheticTurbulenceGenerator>(c, g, rng_threads);
    SyntheticTurbulenceGenerator& stg = *generator;

    // InitBoundaryConditions: one generator step with time_stepping%dt (= dt_min
    // for variable time steps at that point).
    real ts_dt = ts.dt_min;
    stg.step(ts_dt);

    // InitialConditions, turbulent branch
    real U_scale = std::hypot(stg.uin().maxval(), stg.vin().maxval());
    if (ts.variable) U_scale = std::max({U_scale, ts.U_min[0], ts.U_min[1], ts.U_min[2]});
    const real dt = std::hypot(p.dx, p.dy) / U_scale;
    if (dt_aliased) {
      // README quirk 3: dt and time_stepping%dt are the same storage. gfortran keeps the new
      // dt in a register while `dt = min(dt, time_stepping%dt)` reads the storage, which still
      // holds the "initial dummy value" assigned at the top of InitialConditions. The
      // module's Uinlet is c.stg.Uinlet in this branch: -1 unless given with the generator.
      const real dummy = dummy_dt(c.stg.Uinlet);
      ts_dt = ts.variable ? std::min(dt, dummy) : dt;
      iv.dt = ts_dt;
    } else {
      // `dt = min(dt, time_stepping%dt)` changes only the copy, against the unchanged dt_min;
      // the generator goes on with dt_min, and the copy goes back to time_stepping%dt on return
      iv.dt = ts.variable ? std::min(dt, ts.dt_min) : dt;
    }
    iv.stg_dt = ts_dt;

    for (int i = 1; i <= p.nx; ++i) {
      stg.step(ts_dt);
      for (int k = 1; k <= p.Un[2]; ++k)
        for (int j = 1; j <= p.Un[1]; ++j)
          if (i <= p.Un[0]) iv.U[std::size_t(L(i, j, k))] = stg.uin()(j, k);
      for (int k = 1; k <= p.Vn[2]; ++k)
        for (int j = 1; j <= p.Vn[1]; ++j)
          if (i <= p.Vn[0]) iv.V[std::size_t(L(i, j, k))] = stg.vin()(j, k);
      for (int k = 1; k <= p.Wn[2]; ++k)
        for (int j = 1; j <= p.Wn[1]; ++j)
          if (i <= p.Wn[0]) iv.W[std::size_t(L(i, j, k))] = stg.win()(j, k);
    }
    streams = stg.streams();
  } else {
    streams = rng::make_thread_streams(std::max(1, rng_threads));
    // Inlet profiles (boundaries.f90 ConstantInlet, ShearInlet, ParabolicInlet;
    // GeostrophicWindInlet), uniform in x and y.
    const real pi = std::acos(real(-1));
    const auto uin = [&](int k) -> real {
      switch (c.inlet_type) {
        case InletType::Constant: return c.Uinlet * std::cos(c.windangle / real(180) * pi);
        case InletType::Parabolic: {
          const real lz = g.zW(p.nz) - g.zW(0);
          const real r = (lz / real(2) - (g.zPr(k) - g.zW(0))) / (lz / real(2));
          return real(1.5) * c.Uinlet * (real(1) - r * r);
        }
        case InletType::Geostrophic: return interpolate(c.geostrophic_profile, 1, g.zPr(k));
        default: return real(0);  // zero; shear with the (unsettable) zero coefficient
      }
    };
    const auto vin = [&](int k) -> real {
      switch (c.inlet_type) {
        case InletType::Constant: return c.Uinlet * std::sin(c.windangle / real(180) * pi);
        case InletType::Geostrophic: return interpolate(c.geostrophic_profile, 2, g.zPr(k));
        default: return real(0);
      }
    };
    for (int k = 1; k <= p.Un[2]; ++k)
      for (int j = 1; j <= p.Un[1]; ++j)
        for (int i = 1; i <= p.Un[0]; ++i) iv.U[std::size_t(L(i, j, k))] = uin(k);
    for (int k = 1; k <= p.Vn[2]; ++k)
      for (int j = 1; j <= p.Vn[1]; ++j)
        for (int i = 1; i <= p.Vn[0]; ++i) iv.V[std::size_t(L(i, j, k))] = vin(k);
  }

  // ---- scalars --------------------------------------------------------------
  std::vector<real> t_prof, q_prof;
  if (c.enable_buoyancy) {
    t_prof = scalar_profile(c.temperature.profile, g, c.temperature_ref);
    iv.T = init_scalar(c.temperature.profile, t_prof, g, streams);
    iv.T_inlet.assign(t_prof.begin() + 2, t_prof.begin() + 2 + p.nz);
  }
  if (c.enable_moisture) {
    q_prof = scalar_profile(c.moisture.profile, g, c.moisture_ref);
    iv.Q = init_scalar(c.moisture.profile, q_prof, g, streams);
    iv.Q_inlet.assign(q_prof.begin() + 2, q_prof.begin() + 2 + p.nz);
  }

  // ---- InitHydrostaticPressure ------------------------------------------------
  if (c.enable_buoyancy) {
    const real rho_air_ref = real(1.196);
    const real g_acc = c.grav_acc, tref = c.temperature_ref;
    real pres = c.bottom_pressure;
    for (int k = 1; k <= p.nz; ++k) {
      real tv = t_prof[std::size_t(k) + 1];  // the profile is uniform in y
      if (c.enable_moisture) tv = tv * (real(1) + real(0.61) * q_prof[std::size_t(k) + 1]);
      const real dzPr = g.zW(k) - g.zW(k - 1);
      pres = pres - rho_air_ref * g_acc * dzPr * (real(1) - (tv - tref) / tref);
    }
    iv.top_pressure = pres;

    iv.Pr.assign(std::size_t(L.size), real(0));
    const auto theta_v = [&](int i, int j, int k) {
      const auto id = std::size_t(L(i, j, k));
      return c.enable_moisture ? iv.T[id] * (real(1) + real(0.61) * iv.Q[id]) : iv.T[id];
    };
    const int nz = p.nz;
    for (int j = 1; j <= p.ny; ++j)
      for (int i = 1; i <= p.nx; ++i) {
        real tv_prev = theta_v(i, j, nz);
        iv.Pr[std::size_t(L(i, j, nz))] = -g_acc * (g.zW(nz) - g.zPr(nz)) * (tv_prev - tref) / tref;
        for (int k = nz - 1; k >= 1; --k) {
          const real tv = theta_v(i, j, k);
          const real dzW = g.zPr(k + 1) - g.zPr(k);
          iv.Pr[std::size_t(L(i, j, k))] = iv.Pr[std::size_t(L(i, j, k + 1))] -
                                           g_acc * dzW * ((tv + tv_prev) / real(2) - tref) / tref;
          tv_prev = tv;
        }
      }
  }
  if (keep && generator) {  // the inlet boundary goes on with the generator and the random streams
    generator->streams() = std::move(streams);
    *keep = std::move(generator);
  }
  return iv;
}

}  // namespace elmm
