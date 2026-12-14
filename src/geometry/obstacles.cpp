#include "geometry/obstacles.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "geometry/polyhedron.hpp"
#include "io/out_file.hpp"

namespace elmm {

namespace {

real norm3(real a, real b, real c) { return std::sqrt(a * a + b * b + c * c); }

// One solid body: a Polyhedron shape (geometricshapes.f90) inside a Body (Body_class).
class SolidBodyGeom {
 public:
  SolidBodyGeom(const std::string& file, const Config& c, const HostGrid& g) : surf_(file), c_(c), g_(g) {
    // Polyhedron_InitBbox: the CGAL box in working precision, clipped to the domain
    Point3 lo, hi;
    surf_.bbox(lo, hi);
    const GridParams& p = g.p;
    bb_[0] = std::max(real(lo[0]), g.xU(-2));
    bb_[1] = std::max(real(lo[1]), g.yV(-2));
    bb_[2] = std::max(real(lo[2]), g.zW(-2));
    bb_[3] = std::min(real(hi[0]), g.xU(p.nx + 2));
    bb_[4] = std::min(real(hi[1]), g.yV(p.ny + 2));
    bb_[5] = std::min(real(hi[2]), g.zW(p.nz + 2));
    // the reference point of the inside test lies above the domain: gzmax + (gzmax - gzmin) / 10
    const real gzmin = c.z0, gzmax = c.z0 + c.lz;
    zref_ = gzmax + (gzmax - gzmin) / real(10);
  }

  // Body%Inside (CInside): periodic images, then Polyhedron_Inside
  [[nodiscard]] bool inside(real x, real y, real z, real eps) const {
    const GridParams& p = g_.p;
    real x2 = x, y2 = y, z2 = z;
    const real lx = g_.xU(p.nx) - g_.xU(0), ly = g_.yV(p.ny) - g_.yV(0), lz = g_.zW(p.nz) - g_.zW(0);
    const auto per = [&](int side) { return c_.btype[side] == BcType::Periodic; };
    if (per(East) && x2 > g_.xU(p.nx + 1)) x2 = x2 - lx;
    if (per(North) && y2 > g_.yV(p.ny + 1)) y2 = y2 - ly;
    if (per(Top) && z2 > g_.zW(p.nz + 1)) z2 = z2 - lz;
    if (per(West) && x2 < g_.xU(0)) x2 = x2 + lx;
    if (per(South) && y2 < g_.yV(0)) y2 = y2 + ly;
    if (per(Bottom) && z2 < g_.zW(0)) z2 = z2 + lz;
    return polyhedron_inside(x2, y2, z2, eps);
  }

  // Polyhedron_Closest (the result in working precision)
  void closest(real& xn, real& yn, real& zn, real x, real y, real z) const {
    const Point3 c = surf_.closest({double(x), double(y), double(z)});
    xn = real(c[0]);
    yn = real(c[1]);
    zn = real(c[2]);
  }

  // Body%ClosestOnLineOut: t such that x + (x2 - x) t lies on the surface (x inside)
  [[nodiscard]] real closest_on_line_out(real x, real y, real z, real x2, real y2, real z2) const {
    const GridParams& p = g_.p;
    real t1 = 0, t2 = 1;
    if (inside(x2, y2, z2, 0)) {
      t1 = 1;
      while (true) {
        t2 = t2 * real(1.1);
        if (!inside(x + (x2 - x) * t2, y + (y2 - y) * t2, z + (z2 - z) * t2, 0)) break;
        if (t2 >= 2) return 10;
      }
    }
    real t = (t1 + t2) / real(2);
    const real tol = std::min({p.dx / real(1000), p.dy / real(1000), p.dz / real(1000)});
    for (int i = 1; i <= 20; ++i) {
      if (inside(x + (x2 - x) * t, y + (y2 - y) * t, z + (z2 - z) * t, 0)) t1 = t;
      else t2 = t;
      t = (t1 + t2) / real(2);
      if (std::abs(t1 - t2) < tol) break;
    }
    return t;
  }

 private:
  [[nodiscard]] bool in_bbox(real x, real y, real z, real eps) const {
    return (x + eps >= bb_[0]) && (x - eps <= bb_[3]) && (y + eps >= bb_[1]) && (y - eps <= bb_[4]) &&
           (z + eps >= bb_[2]) && (z - eps <= bb_[5]);
  }
  [[nodiscard]] bool seg(real x, real y, real z, real xr, real yr) const {
    return surf_.inside({double(x), double(y), double(z)}, {double(xr), double(yr), double(zref_)});
  }
  [[nodiscard]] bool polyhedron_inside(real x, real y, real z, real eps) const {
    if (!in_bbox(x, y, z, eps)) return false;
    bool ins = seg(x, y, z, x, y);
    if (eps > 0) {
      if (!ins) {
        real xn = 0, yn = 0, zn = 0;
        closest(xn, yn, zn, x, y, z);
        ins = norm3(xn - x, yn - y, zn - z) < eps;
      }
      if (!ins) ins = seg(x - eps, y, z, x, y);
      if (!ins) ins = seg(x + eps, y, z, x, y);
      if (!ins) ins = seg(x, y - eps, z, x, y);
      if (!ins) ins = seg(x, y - eps, z, x, y);  // sic: ELMM tests y - eps twice and never y + eps
      if (!ins) ins = seg(x, y, z - eps, x, y);
      if (!ins) ins = seg(x, y, z + eps, x, y);
    }
    return ins;
  }

  PolyhedronSurface surf_;
  const Config& c_;
  const HostGrid& g_;
  real bb_[6];
  real zref_;
};

// Coordinates and extents of one staggered component (or of the cell centres, comp = -1).
struct CompGrid {
  const Coord1D *x, *y, *z;
  int n[3];
};

CompGrid comp_grid(const HostGrid& g, int comp) {
  const GridParams& p = g.p;
  switch (comp) {
    case 0: return {.x = &g.xU, .y = &g.yPr, .z = &g.zPr, .n = {p.Un[0], p.Un[1], p.Un[2]}};
    case 1: return {.x = &g.xPr, .y = &g.yV, .z = &g.zPr, .n = {p.Vn[0], p.Vn[1], p.Vn[2]}};
    case 2: return {.x = &g.xPr, .y = &g.yPr, .z = &g.zW, .n = {p.Wn[0], p.Wn[1], p.Wn[2]}};
    default: return {.x = &g.xPr, .y = &g.yPr, .z = &g.zPr, .n = {p.nx, p.ny, p.nz}};
  }
}

class Builder {
 public:
  Builder(const Config& c, const HostGrid& g) : c_(c), g_(g), L_(g.p.L) {
    for (const ObstacleConfig& o : c.obstacles) bodies_.push_back(std::make_unique<SolidBodyGeom>(o.file, c, g));
  }

  ObstacleSetup run() {
    ObstacleSetup s;
    const auto n = std::size_t(L_.size);
    for (auto* t : {&s.Prtype, &s.Utype, &s.Vtype, &s.Wtype}) t->assign(n, 0);
    types_[0] = &s.Utype;
    types_[1] = &s.Vtype;
    types_[2] = &s.Wtype;
    types_[3] = &s.Prtype;
    find_inside_cells();
    for (int t = 0; t < 4; ++t) aux_neighbours(t);
    for (int comp = 0; comp < 3; ++comp) ib_points(comp, s.ib[comp]);
    scalfl_points(s.scalfl);
    for (int comp = 0; comp < 3; ++comp) wall_points_bodies(comp, s.wall);
    for (int comp = 0; comp < 3; ++comp) wall_points_domain(comp, s.wall);
    for (int comp = 0; comp < 3; ++comp) nulled_points(comp, s.nulled[comp]);
    scalar_wall_points(s.scalar_wall);
    scalar_masks(s.scalar_mask);
    return s;
  }

 private:
  // type of grid kind t (0..2 velocity components, 3 cells); every caller passes one of these
  int& T(int t, int i, int j, int k) {
    return (*types_[t])[std::size_t(L_(i, j, k))];  // NOLINT(clang-analyzer-security.ArrayBound)
  }
  [[nodiscard]] const SolidBodyGeom& body(int nb) const { return *bodies_[std::size_t(nb - 1)]; }

  // FindInsideCells. Every point is classified independently (the queries only read
  // the CGAL trees), so the planes are spread over host threads.
  void find_inside_cells() {
    const GridParams& p = g_.p;
    const real delta = std::pow(p.dx * p.dy * p.dz, real(1) / real(3)) / real(20);
    const auto& bb = c_.obstacles_bbox;  // W, E, S, N, B, T
    const int nthreads = int(std::max(1u, std::min(std::thread::hardware_concurrency(), 32u)));
    for (int nb = 1; std::cmp_less_equal(nb, bodies_.size()); ++nb)
      for (int t : {3, 0, 1, 2}) {  // SetPrtype, SetUtype, SetVtype, SetWtype
        const CompGrid cg = comp_grid(g_, t == 3 ? -1 : t);
        std::atomic<int> next{-2};
        std::exception_ptr error;  // the first exception of a worker, rethrown after the join
        std::mutex error_mutex;
        auto planes = [&] {
          for (int k = next++; k <= cg.n[2] + 3; k = next++) {
            const real z = (*cg.z)(k);
            if (z > bb[Top] || z < bb[Bottom]) continue;
            for (int j = -2; j <= cg.n[1] + 3; ++j) {
              const real y = (*cg.y)(j);
              if (y > bb[North] || y < bb[South]) continue;
              for (int i = -2; i <= cg.n[0] + 3; ++i) {
                const real x = (*cg.x)(i);
                if (x > bb[East] || x < bb[West]) continue;
                if (body(nb).inside(x, y, z, delta)) T(t, i, j, k) = nb;
              }
            }
          }
        };
        const auto work = [&] {
          try {
            planes();
          } catch (...) {
            const std::scoped_lock lock(error_mutex);
            if (!error) error = std::current_exception();
            next = cg.n[2] + 4;  // the other workers stop at their next plane
          }
        };
        std::vector<std::thread> pool;
        for (int n = 1; n < nthreads; ++n) pool.emplace_back(work);
        work();
        for (auto& th : pool) th.join();
        if (error) std::rethrow_exception(error);
      }
  }

  void aux_neighbours(int t) {  // AuxNeighbours: 27-neighbourhood
    const CompGrid cg = comp_grid(g_, t == 3 ? -1 : t);
    for (int k = -1; k <= cg.n[2] + 2; ++k)
      for (int j = -1; j <= cg.n[1] + 2; ++j)
        for (int i = -1; i <= cg.n[0] + 2; ++i) {
          if (T(t, i, j, k) != 0) continue;
          bool any = false;
          for (int c = -1; c <= 1 && !any; ++c)
            for (int b = -1; b <= 1 && !any; ++b)
              for (int a = -1; a <= 1 && !any; ++a) any = T(t, i + a, j + b, k + c) > 0;
          if (any) T(t, i, j, k) = -1;
        }
  }

  bool has_free_neighbour(int t, int i, int j, int k) {
    return T(t, i + 1, j, k) <= 0 || T(t, i - 1, j, k) <= 0 || T(t, i, j + 1, k) <= 0 || T(t, i, j - 1, k) <= 0 ||
           T(t, i, j, k + 1) <= 0 || T(t, i, j, k - 1) <= 0;
  }

  // InitImBoundaries / TVelIBPoint_Create / InterpolationPoints (n_ls = 2, 1st-order coefficients)
  void ib_points(int comp, std::vector<InterpStencil>& out) {
    const CompGrid cg = comp_grid(g_, comp);
    const GridParams& p = g_.p;
    const Coord1D &X = *cg.x, &Y = *cg.y, &Z = *cg.z;
    constexpr int nls = 2;
    for (int k = 1; k <= cg.n[2]; ++k)
      for (int j = 1; j <= cg.n[1]; ++j)
        for (int i = 1; i <= cg.n[0]; ++i) {
          if (T(comp, i, j, k) <= 0 || !has_free_neighbour(comp, i, j, k)) continue;
          InterpStencil ib;
          ib.i = i;
          ib.j = j;
          ib.k = k;
          out.push_back(ib);
          InterpStencil& s = out.back();
          const SolidBodyGeom& SB = body(T(comp, i, j, k));
          const real x = X(i), y = Y(j), z = Z(k);
          if (!SB.inside(x, y, z, 0)) continue;  // null point
          real xn = 0, yn = 0, zn = 0;
          SB.closest(xn, yn, zn, x, y, z);
          if (norm3(x - xn, y - yn, z - zn) <= real(0.1) * std::pow(p.dx * p.dy * p.dz, real(1) / real(3))) continue;
          const auto free_all = [&](int di, int dj, int dk) {
            for (int m = 1; m <= nls; ++m)
              if (T(comp, i + m * di, j + m * dj, k + m * dk) > 0) return false;
            return true;
          };
          const bool fxm = free_all(-1, 0, 0), fym = free_all(0, -1, 0), fzm = free_all(0, 0, -1);
          const bool fxp = free_all(1, 0, 0), fyp = free_all(0, 1, 0), fzp = free_all(0, 0, 1);
          const bool f1xm = T(comp, i - 1, j, k) <= 0, f1ym = T(comp, i, j - 1, k) <= 0,
                     f1zm = T(comp, i, j, k - 1) <= 0;
          const bool f1xp = T(comp, i + 1, j, k) <= 0, f1yp = T(comp, i, j + 1, k) <= 0,
                     f1zp = T(comp, i, j, k + 1) <= 0;
          if ((f1xm && !fxm) || (f1ym && !fym) || (f1zm && !fzm) || (f1xp && !fxp) || (f1yp && !fyp) || (f1zp && !fzp))
            continue;
          int solid = 0;
          for (int c = -1; c <= 1; ++c)
            for (int b = -1; b <= 1; ++b)
              for (int a = -1; a <= 1; ++a) solid += T(comp, i + a, j + b, k + c) > 0;
          if (solid > 21) continue;
          if ((f1xm && f1xp) || (f1ym && f1yp) || (f1zm && f1zp)) continue;
          const auto dir_of = [](bool fm, bool fp) { return (!fm && !fp) ? 0 : (fm ? -1 : 1); };
          int dir[3] = {dir_of(fxm, fxp), dir_of(fym, fyp), dir_of(fzm, fzp)};
          real dist[3] = {0, 0, 0};
          const Coord1D* C[3] = {&X, &Y, &Z};
          const int idx[3] = {i, j, k};
          for (int a = 0; a < 3; ++a) {
            if (dir[a] == 0) continue;
            real q[3] = {x, y, z};
            q[a] = (*C[a])(idx[a] + dir[a]);
            real t = SB.closest_on_line_out(x, y, z, q[0], q[1], q[2]);
            if (t > 1 || t < real(0.05)) {
              dir[a] = 0;
              t = 0;
            }
            dist[a] = t * ((*C[a])(idx[a] + dir[a]) - (*C[a])(idx[a]));
          }
          if (dir[0] == 0 && dir[1] == 0 && dir[2] == 0) continue;
          // InterpolationPoints: 1st-order extrapolation to zero at the wall along each free
          // direction, weighted by beta_a = prod(d) / d_a^2 (Peller et al. 2006)
          real coefs[3][nls] = {};
          real d[3] = {1, 1, 1};
          for (int a = 0; a < 3; ++a) {
            if (dir[a] == 0) continue;
            const real xr = (*C[a])(idx[a]) + dist[a];
            real xs[nls + 1];
            for (int m = 0; m <= nls; ++m) xs[m] = (*C[a])(idx[a] + m * dir[a]);
            real A = 0;
            for (int m = 1; m <= nls; ++m) A = A + (xs[m] - xr) * (xs[m] - xr);
            for (int m = 1; m <= nls; ++m) coefs[a][m - 1] = (xs[m] - xr) * (xs[0] - xr) / A;
            d[a] = std::abs(xs[0] - xr);
          }
          real b[3] = {0, 0, 0};
          const real prod = d[0] * d[1] * d[2];
          for (int a = 0; a < 3; ++a)
            if (dir[a] != 0) b[a] = prod / (d[a] * d[a]);
          const real csum = b[0] + b[1] + b[2];
          for (int a = 0; a < 3; ++a) {
            if (dir[a] == 0) continue;
            for (int m = 1; m <= nls; ++m) {
              const int q = s.n++;
              s.pi[q] = i + (a == 0 ? m * dir[a] : 0);
              s.pj[q] = j + (a == 1 ? m * dir[a] : 0);
              s.pk[q] = k + (a == 2 ? m * dir[a] : 0);
              s.coef[q] = coefs[a][m - 1] * b[a] / csum;
            }
          }
        }
  }

  // TScalFlIBPoint_Create (cell-centred points; their viscosity is interpolated)
  void scalfl_points(std::vector<InterpStencil>& out) {
    const GridParams& p = g_.p;
    const Coord1D &xPr = g_.xPr, &yPr = g_.yPr, &zPr = g_.zPr, &zW = g_.zW;
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) {
          if (T(3, i, j, k) <= 0 || !has_free_neighbour(3, i, j, k)) continue;
          InterpStencil s;
          s.i = i;
          s.j = j;
          s.k = k;
          const SolidBodyGeom& SB = body(T(3, i, j, k));
          const real x = xPr(i), y = yPr(j), z = zPr(k);
          real xn = 0, yn = 0, zn = 0;
          SB.closest(xn, yn, zn, x, y, z);
          real distx = xn - x, disty = yn - y, distz = zn - z;
          int dirx = int(std::lround(std::copysign(real(1), distx)));
          int diry = int(std::lround(std::copysign(real(1), disty)));
          int dirz = int(std::lround(std::copysign(real(1), distz)));
          if (std::abs(distx) < (xPr(i + 1) - xPr(i - 1)) / real(100)) distx = 0, dirx = 0;
          if (std::abs(disty) < (yPr(j + 1) - yPr(j - 1)) / real(100)) disty = 0, diry = 0;
          if (std::abs(distz) < (zW(k + 1) - zW(k - 1)) / real(100)) distz = 0, dirz = 0;
          const bool fp00 = T(3, i + 1, j, k) <= 0, fm00 = T(3, i - 1, j, k) <= 0;
          const bool f0p0 = T(3, i, j + 1, k) <= 0, f0m0 = T(3, i, j - 1, k) <= 0;
          const bool f00p = T(3, i, j, k + 1) <= 0, f00m = T(3, i, j, k - 1) <= 0;
          if (!(fp00 || fm00)) dirx = 0, distx = 0;
          if (!(f0p0 || f0m0)) diry = 0, disty = 0;
          if (!(f00p || f00m)) dirz = 0, distz = 0;
          const int nfree = int(fp00) + int(f0p0) + int(f00p) + int(fm00) + int(f0m0) + int(f00m);
          const int ndirs = int(dirx != 0) + int(diry != 0) + int(dirz != 0);
          if (nfree > ndirs || (fp00 && fm00) || (f0p0 && f0m0) || (f00p && f00m)) {
            distx = disty = distz = 0;
            dirx = diry = dirz = 0;
          }
          auto add = [&](int a, int b2, int c2, real coef) {
            const int q = s.n++;
            s.pi[q] = a;
            s.pj[q] = b2;
            s.pk[q] = c2;
            s.coef[q] = coef;
          };
          if (dirx == 0 && diry == 0 && dirz == 0) {
            int dx2 = 0, dy2 = 0, dz2 = 0;
            if (fp00) dx2 += 1;
            if (fm00) dx2 -= 1;
            if (f0p0) dy2 += 1;
            if (f0m0) dy2 -= 1;
            if (f00p) dz2 += 1;
            if (f00m) dz2 -= 1;
            if (dx2 == 0 && dy2 == 0 && dz2 == 0) {  // a very thin body: average of the free neighbours
              const real w = real(1) / real(nfree);
              if (fp00) add(i + 1, j, k, w);
              if (fm00) add(i - 1, j, k, w);
              if (f0p0) add(i, j + 1, k, w);
              if (f0m0) add(i, j - 1, k, w);
              if (f00p) add(i, j, k + 1, w);
              if (f00m) add(i, j, k - 1, w);
            } else {  // some edge
              add(i + dx2, j + dy2, k + dz2, real(1));
            }
          } else if (nfree == 1 || ndirs == 1) {
            add(i + dirx, j + diry, k + dirz, real(1));
          } else if (nfree == 2 || ndirs == 2) {  // bilinear interpolation in the plane of the two directions
            if (dirx == 0) {  // plane yz
              if (std::abs(disty / distz) < std::abs(yPr(j + diry) - y) / std::abs(zPr(k + dirz) - z)) {
                const real t = (zPr(k + dirz) - z) / distz;
                const real c1 = std::abs(disty * t) / std::abs(yPr(j + diry) - yPr(j));
                add(i, j + diry, k + dirz, c1);
                add(i, j, k + dirz, 1 - c1);
              } else {
                const real t = (yPr(j + diry) - y) / disty;
                const real c1 = std::abs(distz * t) / std::abs(zPr(k + dirz) - zPr(k));
                add(i, j + diry, k + dirz, c1);
                add(i, j + diry, k, 1 - c1);
              }
            } else if (diry == 0) {  // plane xz
              if (std::abs(distx / distz) < std::abs(xPr(i + dirx) - x) / std::abs(zPr(k + dirz) - z)) {
                const real t = (zPr(k + dirz) - z) / distz;
                const real c1 = std::abs(distx * t) / std::abs(xPr(i + dirx) - xPr(i));
                add(i + dirx, j, k + dirz, c1);
                add(i, j, k + dirz, 1 - c1);
              } else {
                const real t = (xPr(i + dirx) - x) / distx;
                const real c1 = std::abs(distz * t) / std::abs(zPr(k + dirz) - zPr(k));
                add(i + dirx, j, k + dirz, c1);
                add(i + dirx, j, k, 1 - c1);
              }
            } else {  // plane xy
              if (std::abs(distx / disty) < std::abs(xPr(i + dirx) - x) / std::abs(yPr(j + diry) - y)) {
                const real t = (yPr(j + diry) - y) / disty;
                const real c1 = std::abs(distx * t) / std::abs(xPr(i + dirx) - xPr(i));
                add(i + dirx, j + diry, k, c1);
                add(i, j + diry, k, 1 - c1);
              } else {
                const real t = (xPr(i + dirx) - x) / distx;
                const real c1 = std::abs(disty * t) / std::abs(yPr(j + diry) - yPr(j));
                add(i + dirx, j + diry, k, c1);
                add(i + dirx, j, k, 1 - c1);
              }
            }
          } else {  // three directions: trilinear in the plane the line to the wall crosses first
            const real tx = (xPr(i + dirx) - x) / distx, ty = (yPr(j + diry) - y) / disty,
                       tz = (zPr(k + dirz) - z) / distz;
            const real ax = std::abs(xPr(i + dirx) - x), ay = std::abs(yPr(j + diry) - y),
                       az = std::abs(zPr(k + dirz) - z);
            // coefficients evaluated left to right as in the Fortran expressions
            const auto tri = [&](real a, real aa, real b, real bb, int i1, int j1, int k1, int i2, int j2, int k2,
                                 int i3, int j3, int k3, int i4, int j4, int k4) {
              add(i1, j1, k1, a / aa * b / bb);
              add(i2, j2, k2, (1 - a / aa) * b / bb);
              add(i3, j3, k3, a / aa * (1 - b / bb));
              add(i4, j4, k4, (1 - a / aa) * (1 - b / bb));
            };
            if (tx <= ty && tx <= tz) {
              tri(std::abs(disty * tx), ay, std::abs(distz * tx), az, i + dirx, j + diry, k + dirz, i + dirx, j,
                  k + dirz, i + dirx, j + diry, k, i + dirx, j, k);
            } else if (ty <= tx && ty <= tz) {
              tri(std::abs(distx * ty), ax, std::abs(distz * ty), az, i + dirx, j + diry, k + dirz, i, j + diry,
                  k + dirz, i + dirx, j + diry, k, i, j + diry, k);
            } else {
              tri(std::abs(distx * tz), ax, std::abs(disty * tz), ay, i + dirx, j + diry, k + dirz, i, j + diry,
                  k + dirz, i + dirx, j, k + dirz, i, j, k + dirz);
            }
          }
          out.push_back(s);
        }
  }

  // GetSolidBodiesWM_UVW: fluid points next to a solid get a wall-model point towards it
  void wall_points_bodies(int comp, std::vector<WallPoint>& out) {
    if (c_.wallmodeltype == 0) return;
    const GridParams& p = g_.p;
    const CompGrid cg = comp_grid(g_, comp);
    const Coord1D &X = *cg.x, &Y = *cg.y, &Z = *cg.z;
    const real min_wall_distance = std::pow(p.dx * p.dy * p.dz, real(1) / real(3)) / real(20);
    static const int nb[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int k = 1; k <= cg.n[2]; ++k)
      for (int j = 1; j <= cg.n[1]; ++j)
        for (int i = 1; i <= cg.n[0]; ++i) {
          if (T(comp, i, j, k) >= 0) continue;
          for (int dir = 0; dir < 6; ++dir) {
            const int m = nb[dir][0], n = nb[dir][1], o = nb[dir][2];
            const int nt = T(comp, i + m, j + n, k + o);
            if (nt <= 0) continue;
            const SolidBodyGeom& SB = body(nt);
            real xn = 0, yn = 0, zn = 0;
            SB.closest(xn, yn, zn, X(i), Y(j), Z(k));
            real dv[3] = {xn - X(i), yn - Y(j), zn - Z(k)};
            const real dist = norm3(dv[0], dv[1], dv[2]);
            const real dirv[3] = {real(m), real(n), real(o)};
            // right_direction: angle with the grid direction small enough
            const real dot = dv[0] * dirv[0] + dv[1] * dirv[1] + dv[2] * dirv[2];
            if (!(dot / (dist * norm3(dirv[0], dirv[1], dirv[2])) > real(0.4))) {
              const real t = SB.closest_on_line_out(X(i + m), Y(j + n), Z(k + o), X(i), Y(j), Z(k));
              xn = X(i + m) + t * (X(i) - X(i + m));
              yn = Y(j + n) + t * (Y(j) - Y(j + n));
              zn = Z(k + o) + t * (Z(k) - Z(k + o));
              dv[0] = xn - X(i);
              dv[1] = yn - Y(j);
              dv[2] = zn - Z(k);
              const real dl = norm3(dv[0], dv[1], dv[2]);
              if (dl < dist && dl < min_wall_distance) {
                std::fprintf(stderr,
                             " Warning, inconsistent processing of geometry detected in GetSolidBodiesWM_UVW\n");
                SB.closest(xn, yn, zn, X(i), Y(j), Z(k));
                dv[0] = xn - X(i);
                dv[1] = yn - Y(j);
                dv[2] = zn - Z(k);
              }
            }
            if (norm3(dv[0], dv[1], dv[2]) < min_wall_distance)
              throw std::runtime_error("Error, WM point UVW is too close to the wall!");
            WallPoint w;
            w.comp = comp;
            w.dir = dir;
            w.i = i;
            w.j = j;
            w.k = k;
            w.dist[0] = dv[0];
            w.dist[1] = dv[1];
            w.dist[2] = dv[2];
            w.z0 = 0;  // obstacles are smooth (obstacles.conf gives no roughness)
            out.push_back(w);
          }
        }
  }

  // GetOutsideBoundariesWM_UVW: domain walls, only where the point is plain fluid (type 0)
  void wall_points_domain(int comp, std::vector<WallPoint>& out) {
    if (c_.wallmodeltype == 0) return;
    const CompGrid cg = comp_grid(g_, comp);
    const Coord1D &X = *cg.x, &Y = *cg.y, &Z = *cg.z;
    const GridParams& p = g_.p;
    const int nx = cg.n[0], ny = cg.n[1], nz = cg.n[2];
    const auto add = [&](int dir, int i, int j, int k, real dx, real dy, real dz, real z0, real tflux = 0) {
      WallPoint w;
      w.comp = comp;
      w.dir = dir;
      w.i = i;
      w.j = j;
      w.k = k;
      w.dist[0] = dx;
      w.dist[1] = dy;
      w.dist[2] = dz;
      w.z0 = z0;
      w.tflux = tflux;
      out.push_back(w);
    };
    // surface temperature flux of the bottom and top points (constant-flux condition)
    const int cf = int(BcType::ConstFlux);
    const real tf_b = c_.temperature.btype[Bottom] == cf ? c_.temperature.side[Bottom] : real(0);
    const real tf_t = c_.temperature.btype[Top] == cf ? -c_.temperature.side[Top] : real(0);
    const auto noslip = [&](int side) { return c_.btype[side] == BcType::Noslip; };
    if (noslip(West))
      for (int k = 1; k <= nz; ++k)
        for (int j = 1; j <= ny; ++j)
          if (T(comp, 1, j, k) == 0 && T(comp, 0, j, k) <= 0)
            add(kMinusX, 1, j, k, g_.xU(0) - X(1), 0, 0, c_.z0_side[West]);
    if (noslip(East))
      for (int k = 1; k <= nz; ++k)
        for (int j = 1; j <= ny; ++j)
          if (T(comp, nx, j, k) == 0 && T(comp, nx + 1, j, k) <= 0)
            add(kPlusX, nx, j, k, g_.xU(p.Un[0] + 1) - X(nx), 0, 0, c_.z0_side[East]);
    if (noslip(South))
      for (int k = 1; k <= nz; ++k)
        for (int i = 1; i <= nx; ++i)
          if (T(comp, i, 1, k) == 0 && T(comp, i, 0, k) <= 0)
            add(kMinusY, i, 1, k, 0, g_.yV(0) - Y(1), 0, c_.z0_side[South]);
    if (noslip(North))
      for (int k = 1; k <= nz; ++k)
        for (int i = 1; i <= nx; ++i)
          if (T(comp, i, ny, k) == 0 && T(comp, i, ny + 1, k) <= 0)
            add(kPlusY, i, ny, k, 0, g_.yV(p.Vn[1] + 1) - Y(ny), 0, c_.z0_side[North]);
    if (noslip(Bottom))
      for (int j = 1; j <= ny; ++j)
        for (int i = 1; i <= nx; ++i)
          if (T(comp, i, j, 1) == 0 && T(comp, i, j, 0) <= 0)
            add(kMinusZ, i, j, 1, 0, 0, g_.zW(0) - Z(1), c_.z0_side[Bottom], tf_b);
    if (noslip(Top))
      for (int j = 1; j <= ny; ++j)
        for (int i = 1; i <= nx; ++i)
          if (T(comp, i, j, nz) == 0 && T(comp, i, j, nz + 1) <= 0)
            add(kPlusZ, i, j, nz, 0, 0, g_.zW(p.Wn[2] + 1) - Z(nz), c_.z0_side[Top], tf_t);
  }

  // GetSolidBodiesWM, GetOutsideBoundariesWM_Pr, RemoveDuplicateWMPoints, ComputeAreaFactor
  void scalar_wall_points(std::vector<ScalarWallPoint>& out) {
    if (c_.wallmodeltype == 0) return;
    const GridParams& p = g_.p;
    const Coord1D &xPr = g_.xPr, &yPr = g_.yPr, &zPr = g_.zPr;
    std::vector<ScalarWallPoint> pts;
    // fluid cells with a solid 6-neighbour: the wall is the closest point of the nearest body
    static const int nbr[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int k = 1; k <= p.nz; ++k)
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i) {
          if (T(3, i, j, k) > 0) continue;
          real dist = std::numeric_limits<real>::max();
          int nb = 0;
          real xn = 0, yn = 0, zn = 0;  // of the last query, as in ELMM
          for (const auto& d : nbr) {
            const int t = T(3, i + d[0], j + d[1], k + d[2]);
            if (t > 0 && t != nb) {
              body(t).closest(xn, yn, zn, xPr(i), yPr(j), zPr(k));
              const real dd = norm3(xn - xPr(i), yn - yPr(j), zn - zPr(k));
              if (dd < dist) {
                dist = dd;
                nb = t;
              }
            }
          }
          if (nb == 0) continue;
          ScalarWallPoint w;
          w.i = i;
          w.j = j;
          w.k = k;
          w.dist[0] = xn - xPr(i);
          w.dist[1] = yn - yPr(j);
          w.dist[2] = zn - zPr(k);
          const real dl = norm3(w.dist[0], w.dist[1], w.dist[2]);
          if (dl == 0) throw std::runtime_error("zero distance WM point");
          if (dl < std::pow(p.dx * p.dy * p.dz, real(1) / real(3)) / real(20))
            throw std::runtime_error("Error, WM point is too close to the wall!");
          pts.push_back(w);  // smooth, no surface fluxes (obstacles.conf gives none)
        }
    // domain walls, where the cell is plain fluid (type 0). ELMM fills one template
    // point side after side, so a flux that a side does not set keeps its last value.
    ScalarWallPoint tpl;
    const auto add = [&](int i, int j, int k, real dx, real dy, real dz, real z0) {
      tpl.i = i;
      tpl.j = j;
      tpl.k = k;
      tpl.dist[0] = dx;
      tpl.dist[1] = dy;
      tpl.dist[2] = dz;
      tpl.z0 = z0;
      pts.push_back(tpl);
    };
    const auto noslip = [&](int side) { return c_.btype[side] == BcType::Noslip; };
    const int cf = int(BcType::ConstFlux);
    if (noslip(West))
      for (int k = 1; k <= p.nz; ++k)
        for (int j = 1; j <= p.ny; ++j)
          if (T(3, 1, j, k) == 0) add(1, j, k, g_.xU(0) - xPr(1), 0, 0, c_.z0_side[West]);
    if (noslip(East))
      for (int k = 1; k <= p.nz; ++k)
        for (int j = 1; j <= p.ny; ++j)
          if (T(3, p.nx, j, k) == 0) add(p.nx, j, k, g_.xU(p.Un[0] + 1) - xPr(p.nx), 0, 0, c_.z0_side[East]);
    if (noslip(South))
      for (int k = 1; k <= p.nz; ++k)
        for (int i = 1; i <= p.nx; ++i)
          if (T(3, i, 1, k) == 0) add(i, 1, k, 0, g_.yV(0) - yPr(1), 0, c_.z0_side[South]);
    if (noslip(North))
      for (int k = 1; k <= p.nz; ++k)
        for (int i = 1; i <= p.nx; ++i)
          if (T(3, i, p.ny, k) == 0) add(i, p.ny, k, 0, g_.yV(p.Vn[1] + 1) - yPr(p.ny), 0, c_.z0_side[North]);
    if (noslip(Bottom)) {
      tpl.tflux = c_.temperature.btype[Bottom] == cf ? c_.temperature.side[Bottom] : real(0);
      tpl.mflux = c_.moisture.btype[Bottom] == cf ? c_.moisture.side[Bottom] : real(0);
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i)
          if (T(3, i, j, 1) == 0) add(i, j, 1, 0, 0, g_.zW(0) - zPr(1), c_.z0_side[Bottom]);
    }
    if (noslip(Top)) {
      tpl.tflux = c_.temperature.btype[Top] == cf ? -c_.temperature.side[Top] : real(0);
      if (c_.moisture.btype[Top] == cf) tpl.mflux = -c_.moisture.side[Top];  // else: the bottom value stays
      for (int j = 1; j <= p.ny; ++j)
        for (int i = 1; i <= p.nx; ++i)
          if (T(3, i, j, p.nz) == 0) add(i, j, p.nz, 0, 0, g_.zW(p.Wn[2] + 1) - zPr(p.nz), c_.z0_side[Top]);
    }
    // RemoveDuplicateWMPoints: by cell, then by distance; of equal ones the first in the list
    // (glibc's qsort is a stable merge sort here)
    auto cell = [&](const ScalarWallPoint& w) {
      return long(w.i) + long(w.j - 1) * p.nx + long(w.k - 1) * p.nx * p.ny;
    };
    auto d2 = [](const ScalarWallPoint& w) {
      return w.dist[0] * w.dist[0] + w.dist[1] * w.dist[1] + w.dist[2] * w.dist[2];
    };
    std::ranges::stable_sort(pts, [&](const ScalarWallPoint& a, const ScalarWallPoint& b) {
      return cell(a) != cell(b) ? cell(a) < cell(b) : d2(a) < d2(b);
    });
    for (std::size_t q = 0; q < pts.size(); ++q)
      if (q == 0 || cell(pts[q]) != cell(pts[q - 1])) out.push_back(pts[q]);
    // ComputeAreaFactor
    for (ScalarWallPoint& w : out) {
      w.area_factor = 0;
      if (w.dist[0] == 0 && w.dist[1] == 0 && w.dist[2] == 0) continue;
      const real V = p.dx * p.dy * p.dz;
      const real nrm = norm3(w.dist[0], w.dist[1], w.dist[2]);
      const real o1 = std::abs(-w.dist[0] / nrm), o2 = std::abs(-w.dist[1] / nrm), o3 = std::abs(-w.dist[2] / nrm);
      // the largest component of the normal selects the cell face the wall is projected on
      const int face = (o1 > o2 && o1 > o3) ? 0 : ((o2 > o1 && o2 > o3) ? 1 : 2);
      const real o = face == 0 ? o1 : (face == 1 ? o2 : o3);
      const real d = std::sqrt(face == 0 ? p.dy * p.dz : (face == 1 ? p.dx * p.dz : p.dx * p.dy));
      const real l = d / o;
      w.area_factor = (d * l) / V;
    }
  }

  // InitWMMasks (scalar part) and the solid flag
  void scalar_masks(std::vector<unsigned char>& mask) {
    const GridParams& p = g_.p;
    mask.assign(std::size_t(L_.size), 0);
    static const int nb[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int k = 0; k <= p.nz + 1; ++k)
      for (int j = 0; j <= p.ny + 1; ++j)
        for (int i = 0; i <= p.nx + 1; ++i) {
          const bool solid = T(3, i, j, k) > 0;
          unsigned m = solid ? 64u : 0u;
          for (int d = 0; d < 6; ++d) {
            const bool ns = T(3, i + nb[d][0], j + nb[d][1], k + nb[d][2]) > 0;
            // without a wall model ELMM's masks stay open everywhere
            if (c_.wallmodeltype == 0 || ns == solid) m |= 1u << d;
          }
          mask[std::size_t(L_(i, j, k))] = static_cast<unsigned char>(m);
        }
  }

  // SetNullifiedPoints: solid points whose six neighbours are all solid
  void nulled_points(int comp, std::vector<InterpStencil>& out) {
    const CompGrid cg = comp_grid(g_, comp);
    for (int k = 1; k <= cg.n[2]; ++k)
      for (int j = 1; j <= cg.n[1]; ++j)
        for (int i = 1; i <= cg.n[0]; ++i)
          if (T(comp, i, j, k) > 0 && T(comp, i, j, k + 1) > 0 && T(comp, i, j, k - 1) > 0 &&
              T(comp, i, j - 1, k) > 0 && T(comp, i, j + 1, k) > 0 && T(comp, i - 1, j, k) > 0 &&
              T(comp, i + 1, j, k) > 0) {
            InterpStencil s;
            s.i = i;
            s.j = j;
            s.k = k;
            out.push_back(s);
          }
  }

  const Config& c_;
  const HostGrid& g_;
  const Layout& L_;
  std::vector<std::unique_ptr<SolidBodyGeom>> bodies_;
  std::vector<int>* types_[4] = {};
};

}  // namespace

ObstacleSetup build_obstacles(const Config& c, const HostGrid& g) { return Builder(c, g).run(); }

void dump_obstacles(const ObstacleSetup& s, const std::string& file) {
  OutFile f(file, "w");
  f.print("IB {:8}{:8}{:8}\n", s.ib[0].size(), s.ib[1].size(), s.ib[2].size());
  const char* tag[4] = {"U", "V", "W", "S"};
  for (int c = 0; c < 4; ++c)
    for (const InterpStencil& p : c < 3 ? s.ib[c] : s.scalfl) {
      f.print("{}{:6}{:6}{:6}{:6}{:6}", tag[c], p.i, p.j, p.k, p.n, 0);
      for (int m = 0; m < p.n; ++m) f.print("{:5}{:5}{:5}{:25.16E}", p.pi[m], p.pj[m], p.pk[m], double(p.coef[m]));
      f.print("\n");
    }
  for (const ScalarWallPoint& w : s.scalar_wall)
    f.print("P{:6}{:6}{:6}{:25.16E}{:25.16E}{:25.16E}{:25.16E}{:25.16E}{:25.16E}{:25.16E}\n", w.i, w.j, w.k,
            double(w.dist[0]), double(w.dist[1]), double(w.dist[2]), double(w.z0), double(w.tflux), double(w.mflux),
            double(w.area_factor));
  for (int c = 0; c < 3; ++c)
    for (int d = 0; d < 6; ++d)
      for (const WallPoint& w : s.wall)
        if (w.comp == c && w.dir == d)
          f.print("M{:6}{:6}{:6}{:6}{:6}{:25.16E}{:25.16E}{:25.16E}{:25.16E}\n", c + 1, d + 1, w.i, w.j, w.k,
                  double(w.dist[0]), double(w.dist[1]), double(w.dist[2]), double(w.z0));
}

}  // namespace elmm
