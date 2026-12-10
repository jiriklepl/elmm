#include "init/initial_conditions.hpp"

#include <algorithm>
#include <cmath>

#include "init/stg.hpp"

namespace elmm {

InitialVelocity make_initial_velocity(const Config& c, const HostGrid& g, int rng_threads, bool dt_aliased) {
  const GridParams& p = g.p;
  const Layout& L = p.L;
  InitialVelocity iv;
  iv.U.assign(std::size_t(L.size), real(0));
  iv.V.assign(std::size_t(L.size), real(0));
  iv.W.assign(std::size_t(L.size), real(0));

  SyntheticTurbulenceGenerator stg(c, g, rng_threads);

  // InitBoundaryConditions: one generator step with time_stepping%dt (= dt_min
  // for variable time steps at that point).
  real ts_dt = c.ts.dt_min;
  stg.step(ts_dt);

  // InitialConditions, turbulent branch
  real U_scale = std::hypot(stg.Uin.maxval(), stg.Vin.maxval());
  if (c.ts.variable) U_scale = std::max(U_scale, std::max({c.ts.U_min[0], c.ts.U_min[1], c.ts.U_min[2]}));
  real dt = std::hypot(p.dx, p.dy) / U_scale;
  if (dt_aliased) {
    ts_dt = dt;  // dt and time_stepping%dt are the same storage
  } else {
    dt = std::min(dt, ts_dt);  // local copy only; the generator keeps using time_stepping%dt
  }
  iv.stg_dt = ts_dt;

  for (int i = 1; i <= p.nx; ++i) {
    stg.step(ts_dt);
    for (int k = 1; k <= p.Un[2]; ++k)
      for (int j = 1; j <= p.Un[1]; ++j)
        if (i <= p.Un[0]) iv.U[std::size_t(L(i, j, k))] = stg.Uin(j, k);
    for (int k = 1; k <= p.Vn[2]; ++k)
      for (int j = 1; j <= p.Vn[1]; ++j)
        if (i <= p.Vn[0]) iv.V[std::size_t(L(i, j, k))] = stg.Vin(j, k);
    for (int k = 1; k <= p.Wn[2]; ++k)
      for (int j = 1; j <= p.Wn[1]; ++j)
        if (i <= p.Wn[0]) iv.W[std::size_t(L(i, j, k))] = stg.Win(j, k);
  }
  return iv;
}

}  // namespace elmm
