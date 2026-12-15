#include "solver/forcing.hpp"

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"

namespace elmm {

namespace {

using Table = std::vector<std::array<real, 3>>;

// linear_interpolation_eval: linear between the rows, constant outside the table
real interpolate(const Table& rows, int col, real z) {
  const auto c = std::size_t(col);
  if (z < rows.front()[0]) return rows.front()[c];
  if (z > rows.back()[0]) return rows.back()[c];
  std::size_t i = 0;
  while (i + 2 < rows.size() && z > rows[i + 1][0]) ++i;
  if (rows[i + 1][0] == rows[i][0]) return rows[i][c];  // a jump in the table (NaN in ELMM)
  return rows[i][c] + (z - rows[i][0]) * ((rows[i + 1][c] - rows[i][c]) / (rows[i + 1][0] - rows[i][0]));
}

}  // namespace

PressureGradient resolve_pressure_gradient(const Config& c, const HostGrid& g) {
  PressureGradient r;
  r.uniform = {c.pr_gradient_x, c.pr_gradient_y};  // large_scale.conf
  // Each table changes only what it holds: one row sets both uniform values, more rows set
  // the profile of each axis on which it is not zero everywhere. On an axis with a profile
  // the uniform value is not applied.
  const auto apply = [&](const Table& rows, bool geostrophic) {
    if (rows.size() == 1) {
      r.uniform[0] = geostrophic ? c.coriolis * rows[0][2] : rows[0][1];
      r.uniform[1] = geostrophic ? -c.coriolis * rows[0][1] : rows[0][2];
      return;
    }
    if (rows.size() < 2) return;
    for (int a = 0; a < 2; ++a) {
      const int col = geostrophic ? 2 - a : 1 + a;  // geostrophic: dp/dx = f vg, dp/dy = -f ug
      std::vector<real> prof(std::size_t(g.p.nz));
      bool any = false;
      for (int k = 1; k <= g.p.nz; ++k) {
        real v = interpolate(rows, col, g.zPr(k));
        if (geostrophic) v = a == 0 ? c.coriolis * v : -c.coriolis * v;
        prof[std::size_t(k - 1)] = v;
        any |= v != 0;
      }
      // enable_pr_gradient_*_profile = any(pr_gradient_profile_* /= 0)
      r.profile[std::size_t(a)] = any ? std::move(prof) : std::vector<real>{};
    }
  };
  apply(c.pr_gradient_profile, false);
  apply(c.geostrophic_profile, true);
  return r;
}

}  // namespace elmm
