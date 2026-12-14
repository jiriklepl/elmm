#pragma once

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "core/precision.hpp"

#ifdef __CUDACC__
#define ELMM_HD __host__ __device__ __forceinline__
#else
#define ELMM_HD inline
#endif

namespace elmm {

// ----------------------------------------------------------------------------
// Memory layout shared by every 3D field.
//
// Fields are dense, first-index-fastest arrays (Fortran order) with `g` ghost
// layers on every side of the *pressure* grid interior [1..nx]x[1..ny]x[1..nz].
// Indices are Fortran-like: interior starts at 1, ghosts are 1-g..0 and n+1..n+g.
// Staggered velocity components use the same allocation (their interior extent
// may be one smaller, e.g. Wnz = nz-1 for walls in z), exactly like ELMM's
// U(-2:Unx+3,...) arrays. A uniform layout lets every kernel share index
// arithmetic and lets the Poisson solver consume the arrays in place.
// ----------------------------------------------------------------------------
struct Layout {
  int nx = 0, ny = 0, nz = 0;  // pressure-grid interior extents
  int g = 0;                   // ghost layers
  int sj = 0, sk = 0;          // strides of j and k (i has stride 1)
  int offset = 0;              // linear index of (i,j,k) = (0,0,0)
  long size = 0;               // total number of elements

  static Layout make(int nx, int ny, int nz, int g) {
    Layout L;
    L.nx = nx;
    L.ny = ny;
    L.nz = nz;
    L.g = g;
    // Indices are 32-bit (cheaper in every kernel): the whole field, ghosts included, must
    // stay below 2^31 elements (about 1280^3 cells).
    const long size = (long(nx) + 2L * g) * (long(ny) + 2L * g) * (long(nz) + 2L * g);
    if (size > long(INT_MAX))
      throw std::runtime_error("grid too large: 32-bit indices need fewer than 2^31 cells including the ghost layers");
    L.sj = nx + 2 * g;
    L.sk = L.sj * (ny + 2 * g);
    L.offset = (g - 1) * (1 + L.sj + L.sk);
    L.size = size;
    return L;
  }

  ELMM_HD int operator()(int i, int j, int k) const { return offset + i + j * sj + k * sk; }
  [[nodiscard]] ELMM_HD int ext_x() const { return nx + 2 * g; }
  [[nodiscard]] ELMM_HD int ext_y() const { return ny + 2 * g; }
  [[nodiscard]] ELMM_HD int ext_z() const { return nz + 2 * g; }
};

// ----------------------------------------------------------------------------
// Ghost-cell rules along one axis.
//
// A boundary condition maps every ghost index to an interior "source" index
// and a sign (or to a fixed zero for wall-normal velocity on the wall face).
// Kernels use these rules to *scatter* each freshly computed interior value to
// its ghost images, which replaces most of ELMM's separate Bound* sweeps.
// For velocity, ELMM applies x, then y, then z BCs; with pure index/sign maps
// the composition is order independent, so scattering reproduces BoundUVW.
// The two sides of an axis may have different rules (e.g. a no-slip bottom and
// a free-slip top).
// ----------------------------------------------------------------------------
enum class AxisRule : int {
  Periodic = 0,     // u(i) = u(i +- n)
  MirrorCell = 1,   // cell-centred (tangential) no-slip: u(0) = -u(1), u(-1) = -u(2), ...
  MirrorFace = 2,   // face-located (normal) no-slip / free-slip: u(0) = 0, u(-1) = -u(1), ...
  CopyCell = 3,     // Neumann copy at cell centres: u(0) = u(1), u(-1) = u(2), ...
  CopyEdge = 4,     // replicate the boundary value: u(0) = u(-1) = u(-2) = u(1) (free-slip tangential, outflow)
  Open = 5,         // no images: the ghost cells depend on other data (inlet), see launch_replicate_ghosts
};

struct AxisMap {
  int n = 0;  // interior extent along the axis
  AxisRule lo = AxisRule::Periodic, hi = AxisRule::Periodic;  // rules of the low / high side
  int ghost = 0;  // number of ghost layers to fill
};

// The (at most one) ghost image of interior index i along an axis (requires
// n >= 2*ghost). Returns false if the point has no image. For CopyEdge only the
// first ghost layer is an image here; launch_replicate_ghosts copies it outwards.
ELMM_HD bool axis_image(const AxisMap& m, int i, int& img, real& sign) {
  const int n = m.n, g = m.ghost;
  if (i <= g) {
    switch (m.lo) {
      case AxisRule::Periodic:
        img = i + n;
        sign = real(1);
        return true;
      case AxisRule::MirrorCell:
        img = 1 - i;
        sign = real(-1);
        return true;
      case AxisRule::CopyCell:
        img = 1 - i;
        sign = real(1);
        return true;
      case AxisRule::MirrorFace:
        if (i <= g - 1) {
          img = -i;
          sign = real(-1);
          return true;
        }
        break;
      case AxisRule::CopyEdge:
        if (i == 1) {
          img = 0;
          sign = real(1);
          return true;
        }
        break;
      case AxisRule::Open: break;
    }
  }
  if (i >= n + 1 - g) {
    switch (m.hi) {
      case AxisRule::Periodic:
        img = i - n;
        sign = real(1);
        return true;
      case AxisRule::MirrorCell:
        img = 2 * n + 1 - i;
        sign = real(-1);
        return true;
      case AxisRule::CopyCell:
        img = 2 * n + 1 - i;
        sign = real(1);
        return true;
      case AxisRule::MirrorFace:
        if (i >= n + 2 - g) {
          img = 2 * (n + 1) - i;
          sign = real(-1);
          return true;
        }
        break;
      case AxisRule::CopyEdge:
        if (i == n) {
          img = n + 1;
          sign = real(1);
          return true;
        }
        break;
      case AxisRule::Open: break;
    }
  }
  return false;
}

// Ghost rules of one field (one AxisMap per axis).
struct GhostSpec {
  AxisMap ax[3];
};

// Writes value v computed at interior point (i,j,k) to the point itself and all
// of its ghost images (faces, edges and corners). Written without arrays so that
// everything stays in registers (no local-memory stack frame).
ELMM_HD void store_with_ghosts(real* __restrict__ f, const Layout& L, const GhostSpec& gs, int i, int j, int k, real v) {
  f[L(i, j, k)] = v;
  int ii = 0, jj = 0, kk = 0;
  real si = 1, sj = 1, sk = 1;
  const bool hi = axis_image(gs.ax[0], i, ii, si);
  const bool hj = axis_image(gs.ax[1], j, jj, sj);
  const bool hk = axis_image(gs.ax[2], k, kk, sk);
  if (!(hi || hj || hk)) return;  // interior point far from the boundaries
  if (hi) f[L(ii, j, k)] = v * si;
  if (hj) f[L(i, jj, k)] = v * sj;
  if (hk) f[L(i, j, kk)] = v * sk;
  if (hi && hj) f[L(ii, jj, k)] = v * (si * sj);
  if (hi && hk) f[L(ii, j, kk)] = v * (si * sk);
  if (hj && hk) f[L(i, jj, kk)] = v * (sj * sk);
  if (hi && hj && hk) f[L(ii, jj, kk)] = v * (si * sj * sk);
}

// Writes v at (i,j,k), where i is a ghost index along x, and its images along y and z
// (BoundUVW fills the x sides first; its y and z passes then cover the ghost columns too).
ELMM_HD void store_with_yz_ghosts(real* __restrict__ f, const Layout& L, const GhostSpec& gs, int i, int j, int k,
                                 real v) {
  f[L(i, j, k)] = v;
  int jj = 0, kk = 0;
  real sj = 1, sk = 1;
  const bool hj = axis_image(gs.ax[1], j, jj, sj), hk = axis_image(gs.ax[2], k, kk, sk);
  if (hj) f[L(i, jj, k)] = v * sj;
  if (hk) f[L(i, j, kk)] = v * sk;
  if (hj && hk) f[L(i, jj, kk)] = v * (sj * sk);
}

// True if some side of the field replicates its boundary value into all ghost
// layers (free slip), which store_with_ghosts leaves to launch_replicate_ghosts.
inline bool has_replicated_ghosts(const GhostSpec& gs) {
  return std::ranges::any_of(gs.ax, [](const AxisMap& m) {
    return m.ghost > 1 && (m.lo == AxisRule::CopyEdge || m.hi == AxisRule::CopyEdge);
  });
}

// Gather form: interior source index of a (possibly ghost) index i along one
// axis. `sign` accumulates the sign of the copy over the axes and becomes 0 for
// wall-face ghosts that are identically zero.
ELMM_HD int axis_source(const AxisMap& m, int i, real& sign) {
  const int n = m.n;
  if (i >= 1 && i <= n) return i;
  const bool low = i < 1;
  switch (low ? m.lo : m.hi) {
    case AxisRule::Periodic: return low ? i + n : i - n;
    case AxisRule::MirrorCell: sign = -sign; return low ? 1 - i : 2 * n + 1 - i;
    case AxisRule::CopyCell: return low ? 1 - i : 2 * n + 1 - i;
    case AxisRule::CopyEdge: return low ? 1 : n;
    case AxisRule::Open: return -1;  // no interior source
    case AxisRule::MirrorFace:
      if (i == 0 || i == n + 1) {
        sign = real(0);
        return 1;
      }
      sign = -sign;
      return low ? -i : 2 * (n + 1) - i;
  }
  return i;
}

}  // namespace elmm
