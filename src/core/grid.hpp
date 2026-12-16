#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "config/config.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"

namespace elmm {

// 1D coordinate array with Fortran-style lower bound.
struct Coord1D {
  int lo = 0;
  std::vector<real> v;
  real operator()(int i) const { return v[static_cast<std::size_t>(i - lo)]; }
};

// Everything the kernels need to know about the grid, passed by value to kernels.
struct GridParams {
  Layout L;
  int nx = 0, ny = 0, nz = 0;                // pressure grid interior
  int Un[3] = {}, Vn[3] = {}, Wn[3] = {};    // staggered interior extents (x,y,z) of U, V, W
  real dx = 0, dy = 0, dz = 0;
  bool periodic[3] = {};
  bool wall_bottom = false, wall_top = false;  // no-slip walls at z faces 0 / nz
  bool wm_bottom = false, wm_top = false;      // wall model active on these walls (no-slip + wall model)
  bool wm_south = false, wm_north = false;     // wall model on no-slip walls at the y faces 0 / ny
  GhostSpec ghost_vel[3];      // U, V, W
  GhostSpec ghost_nu;          // viscosity: 1 layer, periodic / Neumann copy
  GhostSpec ghost_p;           // pressure: periodic images only (see projection kernel)
  // Turbulent inlet on the western side: the planes Uin, Vin, Win, indexed (j-1) + (k-1)*ny
  // (device memory, set by the solver; nullptr without an inlet).
  const real* inlet[3] = {nullptr, nullptr, nullptr};
};

// Host-side grid description with coordinate arrays (computed in `real` precision
// exactly as ELMM's InitBoundaryConditions does for uniform grids).
struct HostGrid {
  GridParams p;
  real x0 = 0, y0 = 0, z0 = 0;
  Coord1D xU, yV, zW;    // face coordinates, index range -3..n+3
  Coord1D xPr, yPr, zPr; // cell-centre coordinates, index range -2..n+3

  static HostGrid make(const Config& c, int ghosts = 3);
};

inline HostGrid HostGrid::make(const Config& c, int ghosts) {
  HostGrid g;
  GridParams& p = g.p;
  p.nx = c.nx;
  p.ny = c.ny;
  p.nz = c.nz;
  if (ghosts < 1 || ghosts > 3) throw std::runtime_error("HostGrid: 1 to 3 ghost layers are supported");
  p.L = Layout::make(c.nx, c.ny, c.nz, ghosts);
  p.dx = c.lx / real(c.nx);
  p.dy = c.ly / real(c.ny);
  p.dz = c.lz / real(c.nz);
  for (int a = 0; a < 3; ++a) p.periodic[a] = c.btype[2 * a + 1] == BcType::Periodic;
  p.wall_bottom = c.btype[Bottom] == BcType::Noslip;
  p.wall_top = c.btype[Top] == BcType::Noslip;
  p.wm_bottom = p.wall_bottom && c.wallmodeltype > 0;
  p.wm_top = p.wall_top && c.wallmodeltype > 0;
  p.wm_south = c.btype[South] == BcType::Noslip && c.wallmodeltype > 0;
  p.wm_north = c.btype[North] == BcType::Noslip && c.wallmodeltype > 0;
  const int n[3] = {c.nx, c.ny, c.nz};
  // Unx = Prnx if East is periodic else Prnx-1 (initial.f90); same for Vny, Wnz.
  for (int a = 0; a < 3; ++a) {
    p.Un[a] = n[a];
    p.Vn[a] = n[a];
    p.Wn[a] = n[a];
  }
  if (!p.periodic[0]) p.Un[0] = n[0] - 1;
  if (!p.periodic[1]) p.Vn[1] = n[1] - 1;
  if (!p.periodic[2]) p.Wn[2] = n[2] - 1;

  // BoundUVW_do_BC: no-slip mirrors all components (the normal one about the
  // face); free-slip mirrors the normal component and replicates the others.
  const int* comp_n[3] = {p.Un, p.Vn, p.Wn};
  const auto vel_rule = [&](int side, int comp) {
    const int a = side / 2;
    switch (c.btype[side]) {
      case BcType::Periodic: return AxisRule::Periodic;
      case BcType::Noslip: return a == comp ? AxisRule::MirrorFace : AxisRule::MirrorCell;
      case BcType::Freeslip: return a == comp ? AxisRule::MirrorFace : AxisRule::CopyEdge;
      case BcType::Neumann: return AxisRule::CopyEdge;        // outflow: all ghost layers copy the last point
      case BcType::TurbulentInlet: return AxisRule::Open;     // from the inlet planes
      default: throw std::runtime_error("HostGrid: unsupported velocity boundary condition");
    }
  };
  for (int c3 = 0; c3 < 3; ++c3)
    for (int a = 0; a < 3; ++a)
      p.ghost_vel[c3].ax[a] = {
          .n = comp_n[c3][a], .lo = vel_rule(2 * a, c3), .hi = vel_rule(2 * a + 1, c3), .ghost = ghosts};
  for (int a = 0; a < 3; ++a) {
    const AxisRule nu_rule = p.periodic[a] ? AxisRule::Periodic : AxisRule::CopyCell;
    p.ghost_nu.ax[a] = {.n = n[a], .lo = nu_rule, .hi = nu_rule, .ghost = 1};
    // Pressure: Bound_Pr periodic copies (2 layers); non-periodic sides use an
    // extrapolation that the 2nd-order scheme never reads, so no images there.
    p.ghost_p.ax[a] = {.n = n[a], .lo = AxisRule::Periodic, .hi = AxisRule::Periodic, .ghost = p.periodic[a] ? 2 : 0};
  }

  g.x0 = c.x0;
  g.y0 = c.y0;
  g.z0 = c.z0;
  const auto faces = [](real origin, real d, int nn) {
    Coord1D f;
    f.lo = -3;
    for (int i = -3; i <= nn + 3; ++i) f.v.push_back(real(i) * d + origin);
    return f;
  };
  const auto centres = [](const Coord1D& f, int nn) {
    Coord1D cc;
    cc.lo = -2;
    for (int i = -2; i <= nn + 3; ++i) cc.v.push_back((f(i - 1) + f(i)) / real(2));
    return cc;
  };
  g.xU = faces(c.x0, p.dx, c.nx);
  g.yV = faces(c.y0, p.dy, c.ny);
  g.zW = faces(c.z0, p.dz, c.nz);
  g.xPr = centres(g.xU, c.nx);
  g.yPr = centres(g.yV, c.ny);
  g.zPr = centres(g.zW, c.nz);
  return g;
}

}  // namespace elmm
