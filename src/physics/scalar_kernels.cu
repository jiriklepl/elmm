// Transport of temperature and moisture (scalars.f90 ScalarRK3):
//   ghost cells (scalarboundaries.f90 CommonBase), advection with the kappa
//   scheme and flux limiter (scalar_advection.f90 KappaScalar, Hundsdorfer et
//   al. 1995), diffusion (scalar_diffusion.f90 ScalarDiffusion_nobranch), the
//   surface fluxes of the wall-model points and the low-storage RK3 update.

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kappa.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"
#include "physics/state.hpp"
#include "physics/stencil.cuh"

namespace elmm {

namespace {

// Ghost value at ghost level `m` (1..3) beyond a side that is not periodic.
// `a1..a3` are the first three interior values counted from the side, `td`
// the diffusivity at the boundary face (read only for a constant flux).
template <class TD>
__device__ __forceinline__ real scalar_ghost(const ScalarSide& s, bool low, int m, real a1, real a2, real a3, TD td) {
  const real am = m == 1 ? a1 : (m == 2 ? a2 : a3);
  switch (s.type) {
    case 4:  // Dirichlet: reflection about the side value
      return s.value - (am - s.value);
    case 5: {  // Neumann
      const real d = m == 1 ? s.d[0] : (m == 2 ? s.d[1] : s.d[2]);
      return low ? a1 - s.value * d : a1 + s.value * d;
    }
    case 6: {  // constant flux
      const real t = td();
      const real g0 = low ? a1 + s.value * s.d[0] / t : a1 - s.value * s.d[0] / t;
      return m == 1 ? g0 : g0 - (m == 2 ? s.flux_f2 : real(2)) * (a1 - g0);
    }
    default:  // zero-gradient mirror
      return am;
  }
}

// One scalar of a ScalarFields, selected without runtime indexing of the
// kernel parameters (which would copy them to local memory).
struct ScalarOne {
  real* in = nullptr;
  real* out = nullptr;
  real* tend = nullptr;
  ScalarSpec spec;
};

ScalarOne select_scalar(const ScalarFields& sf, int c) {
  return {.in = sf.in[c], .out = sf.out[c], .tend = sf.tend[c], .spec = sf.spec[c]};
}

// CommonBase fills the ghost cells in three passes: x (rows j = 1..ny,
// k = 1..nz), then y (from the x-pass values), then z (from both). Every
// ghost value is thus a function of interior values only, which lets each
// thread compute its cells without synchronisation.

// value after the x pass at (i, j, k); j and k interior
__device__ __forceinline__ real x_pass(const GridParams& gp, const ScalarOne& sc, const real* __restrict__ tdiff, int i,
                                       int j, int k) {
  const Layout& L = gp.L;
  const real* f = sc.in;
  const int nx = gp.nx;
  if (i >= 1 && i <= nx) return f[L(i, j, k)];
  if (i < 1) {
    if (sc.spec.west.type == 3) return f[L(i + nx, j, k)];
    ScalarSide west = sc.spec.west;
    if (sc.spec.inlet_profile && west.type == 4) west.value = sc.spec.inlet_profile[k - 1];
    return scalar_ghost(west, true, 1 - i, f[L(1, j, k)], f[L(2, j, k)], f[L(3, j, k)],
                        [&] { return (tdiff[L(1, j, k)] + tdiff[L(0, j, k)]) / real(2); });
  }
  if (sc.spec.east.type == 3) return f[L(i - nx, j, k)];
  return scalar_ghost(sc.spec.east, false, i - nx, f[L(nx, j, k)], f[L(nx - 1, j, k)], f[L(nx - 2, j, k)],
                      [&] { return (tdiff[L(nx, j, k)] + tdiff[L(nx + 1, j, k)]) / real(2); });
}

// value after the y pass at (i, j, k); k interior
__device__ __forceinline__ real xy_pass(const GridParams& gp, const ScalarOne& sc, const real* __restrict__ tdiff,
                                        int i, int j, int k) {
  const Layout& L = gp.L;
  const int ny = gp.ny;
  if (j >= 1 && j <= ny) return x_pass(gp, sc, tdiff, i, j, k);
  if (j < 1) {
    if (sc.spec.south.type == 3) return x_pass(gp, sc, tdiff, i, j + ny, k);
    return scalar_ghost(sc.spec.south, true, 1 - j, x_pass(gp, sc, tdiff, i, 1, k), x_pass(gp, sc, tdiff, i, 2, k),
                        x_pass(gp, sc, tdiff, i, 3, k),
                        [&] { return (tdiff[L(i, 1, k)] + tdiff[L(i, 0, k)]) / real(2); });
  }
  if (sc.spec.north.type == 3) return x_pass(gp, sc, tdiff, i, j - ny, k);
  return scalar_ghost(sc.spec.north, false, j - ny, x_pass(gp, sc, tdiff, i, ny, k),
                      x_pass(gp, sc, tdiff, i, ny - 1, k), x_pass(gp, sc, tdiff, i, ny - 2, k),
                      [&] { return (tdiff[L(i, ny, k)] + tdiff[L(i, ny + 1, k)]) / real(2); });
}

// Fills all ghost cells of a scalar. One thread per padded (x, y) column.
__global__ void scalar_bounds_kernel(GridParams gp, ScalarOne sc, const real* __restrict__ tdiff, const StepState* st) {
  if (!st->active) return;
  const Layout& L = gp.L;
  const int ii = blockIdx.x * blockDim.x + threadIdx.x, jj = blockIdx.y * blockDim.y + threadIdx.y;
  if (ii >= L.ext_x() || jj >= L.ext_y()) return;
  const int i = ii + 1 - L.g, j = jj + 1 - L.g;
  const bool interior_column = i >= 1 && i <= gp.nx && j >= 1 && j <= gp.ny;
  const int nz = gp.nz;
  real* f = sc.in;
  // x and y passes (they read interior cells only)
  if (!interior_column)
    for (int k = 1; k <= nz; ++k) f[L(i, j, k)] = xy_pass(gp, sc, tdiff, i, j, k);
  // z pass
  const real b1 = xy_pass(gp, sc, tdiff, i, j, 1), b2 = xy_pass(gp, sc, tdiff, i, j, 2),
             b3 = xy_pass(gp, sc, tdiff, i, j, 3);
  const real t1 = xy_pass(gp, sc, tdiff, i, j, nz), t2 = xy_pass(gp, sc, tdiff, i, j, nz - 1),
             t3 = xy_pass(gp, sc, tdiff, i, j, nz - 2);
  for (int m = 1; m <= L.g; ++m) {
    f[L(i, j, 1 - m)] = scalar_ghost(sc.spec.bottom, true, m, b1, b2, b3,
                                     [&] { return (tdiff[L(i, j, 1)] + tdiff[L(i, j, 0)]) / real(2); });
    f[L(i, j, nz + m)] = scalar_ghost(sc.spec.top, false, m, t1, t2, t3,
                                      [&] { return (tdiff[L(i, j, nz)] + tdiff[L(i, j, nz + 1)]) / real(2); });
  }
}

// Tendency and RK3 update of N scalars, with every face flux evaluated once. A block is a
// tile of kTileX-1 by kTileY cells that marches through kSlab levels:
//   x: every thread evaluates the flux through its +x face and leaves it in shared memory
//      for its neighbour; the first thread of a row owns no cell, only the face behind the tile;
//   y: the same, the first row (one warp) also evaluates its -y face;
//   z: the flux through the upper face and the values along z stay in registers for the
//      next level.
// The kernel is bound by its memory traffic, not by the limiter arithmetic, so the scalars
// of a launch share the reads of the velocity and of the diffusivity.
// The terms are added in the order of the cell-wise form (ELMM's), so the results are the same.
constexpr int kTileX = 32, kTileY = 8, kSlab = 16, kMaxScalarsPerLaunch = 4;

struct ScalarUpd {  // what the update needs of one scalar
  const real* in;
  real* out;
  real* tend;
  const real* area_source;
  real* flux_partial;  // per level and block: the sums of the advective z fluxes, or nullptr
  real bottom_flux, top_flux;
  bool bottom_wall, top_wall;
};
template <int N>
struct ScalarSet {
  ScalarUpd s[N];
};

template <int N, bool Prof, bool Diff>
__global__ void scalar_update_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                     const real* __restrict__ W, ScalarSet<N> set, const real* __restrict__ D,
                                     int stage, const StepState* st) {
  if (!st->active) return;
  __shared__ real sfx[2][N][kTileY][kTileX], sfy[2][N][kTileY][kTileX];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int i = blockIdx.x * (kTileX - 1) + tx;
  const int j = blockIdx.y * kTileY + ty + 1;
  const int k0 = blockIdx.z * kSlab + 1;
  const int k1 = min(k0 + kSlab - 1, gp.nz);
  const bool in = i <= gp.nx && j <= gp.ny;
  const bool cell = in && tx > 0;
  const Layout& L = gp.L;
  const int sj = L.sj, sk = L.sk;
  const real Ax = real(1) / gp.dx, Ay = real(1) / gp.dy, Az = real(1) / gp.dz;
  const real Dx = real(1) / (real(2) * gp.dx * gp.dx), Dy = real(1) / (real(2) * gp.dy * gp.dy),
             Dz = real(1) / (real(2) * gp.dz * gp.dz);
  const real dt = st->dt;

  int id = L(i, j, k0);
  real zm1[N], c[N], zp1[N], zp2[N], fzm[N];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    zm1[n] = c[n] = zp1[n] = zp2[n] = fzm[n] = 0;
    if (cell) {
      const real* __restrict__ S = set.s[n].in;
      zm1[n] = S[id - sk];
      c[n] = S[id];
      zp1[n] = S[id + sk];
      zp2[n] = S[id + 2 * sk];
      fzm[n] = kappa_flux(W[id - sk], S[id - 2 * sk], zm1[n], c[n], zp1[n]);
    }
  }
  for (int k = k0; k <= k1; ++k, id += sk) {
    const int p = k & 1;  // the neighbours may still read the buffer of the previous level
    real xm1[N], xp1[N], ym1[N], yp1[N], fxp[N], fyp[N], fym[N], fzp[N];
    // KappaScalar
    real uu = 0, vv = 0, ww = 0, vm = 0;
    if (in) uu = U[id];
    if (cell) {
      vv = V[id];
      ww = W[id];
      if (ty == 0) vm = V[id - sj];
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
      xm1[n] = xp1[n] = ym1[n] = yp1[n] = fxp[n] = fyp[n] = fym[n] = fzp[n] = 0;
      if (in) {
        const real* __restrict__ S = set.s[n].in;
        if (!cell) c[n] = S[id];
        xm1[n] = S[id - 1];
        xp1[n] = S[id + 1];
        fxp[n] = kappa_flux(uu, xm1[n], c[n], xp1[n], S[id + 2]);
        // p is 0 or 1, ty and tx are within the block (kTileY x kTileX)
        sfx[p][n][ty][tx] = fxp[n];  // NOLINT(clang-analyzer-security.ArrayBound)
        if (cell) {
          ym1[n] = S[id - sj];
          yp1[n] = S[id + sj];
          fyp[n] = kappa_flux(vv, ym1[n], c[n], yp1[n], S[id + 2 * sj]);
          sfy[p][n][ty][tx] = fyp[n];
          if (ty == 0) fym[n] = kappa_flux(vm, S[id - 2 * sj], ym1[n], c[n], yp1[n]);
          fzp[n] = kappa_flux(ww, zm1[n], c[n], zp1[n], zp2[n]);
        }
      }
    }
    __syncthreads();
    if (cell) {
      // face diffusivities (times 2); Diff is a constant, D is not read without diffusion
      const real d0 = Diff ? D[id] : real(0);
      const real dxp = Diff ? D[id + 1] + d0 : real(0), dxm = Diff ? d0 + D[id - 1] : real(0);
      const real dyp = Diff ? D[id + sj] + d0 : real(0), dym = Diff ? d0 + D[id - sj] : real(0);
      const real dzp = Diff ? D[id + sk] + d0 : real(0), dzm = Diff ? d0 + D[id - sk] : real(0);
      // DivergenceWM (from the stage velocity), for the cells with a wall-model point
      real div = 0;
      if (k == 1 || k == gp.nz) {
        div = div + uu / gp.dx;
        div = div - U[id - 1] / gp.dx;
        div = div + vv / gp.dy;
        div = div - V[id - sj] / gp.dy;
        div = div + ww / gp.dz;
        div = div - W[id - sk] / gp.dz;
      }
#pragma unroll
      for (int n = 0; n < N; ++n) {
        const ScalarUpd& sc = set.s[n];
        // a cell has tx > 0
        const real fxm = sfx[p][n][ty][tx - 1];  // NOLINT(clang-analyzer-security.ArrayBound)
        if (ty > 0) fym[n] = sfy[p][n][ty - 1][tx];
        real a = 0;  // x faces, then y faces, then z faces (odd/even passes in z)
        a = a + Ax * fxm;
        a = a - Ax * fxp[n];
        a = a + Ay * fym[n];
        a = a - Ay * fyp[n];
        if (k % 2 == 0) a = (a - Az * fzp[n]) + Az * fzm[n];  // face k is in the first (even) pass
        else a = (a + Az * fzm[n]) - Az * fzp[n];

        // ScalarDiffusion_nobranch
        if constexpr (Diff) {
          a = a + dxp * (xp1[n] - c[n]) * Dx;
          a = a - dxm * (c[n] - xm1[n]) * Dx;
          a = a + dyp * (yp1[n] - c[n]) * Dy;
          a = a - dym * (c[n] - ym1[n]) * Dy;
          a = a + dzp * (zp1[n] - c[n]) * Dz;
          a = a - dzm * (c[n] - zm1[n]) * Dz;
        }

        // ScalarVolumeSources: area sources in the first fluid cell above the floor
        if (k == 1 && sc.area_source) a = a + sc.area_source[(i - 1) + (j - 1) * gp.nx];

        // TemperatureExtra / MoistureExtra / ScalarExtra: surface flux of the wall-model
        // points and the divergence correction
        const bool wall = k == 1 ? sc.bottom_wall : (k == gp.nz && sc.top_wall);
        if (wall) {
          a = a + (k == 1 ? sc.bottom_flux : sc.top_flux);
          a = a + div * c[n];
        }

        // RK3: Array2 = rho*dt*adv_old (stage > 1) + beta*dt*adv; Array = Array + Array2
        real s2 = stage > 1 ? sc.tend[id] * (rk_rho(stage) * dt) : real(0);
        s2 = s2 + a * (rk_beta(stage) * dt);
        if (stage < 3) sc.tend[id] = a;
        sc.out[id] = c[n] + s2;
      }
    }
    // temperature_flux_profile of the last stage: face k from every cell, face 0 from the
    // first level. All threads of the block take part in the sums.
    // The block sums are stored and added in a fixed order afterwards (scalar_flux_profile_kernel):
    // atomic additions would make the profile differ from run to run in the last bits.
    if constexpr (Prof) {
      const int nb = int(gridDim.x * gridDim.y), blk = int(blockIdx.x + gridDim.x * blockIdx.y);
#pragma unroll
      for (int n = 0; n < N; ++n) {
        real* part = set.s[n].flux_partial;
        if (!part) continue;
        const real sp = block_reduce_sum(cell ? fzp[n] : real(0));
        const real sm = k == 1 ? block_reduce_sum(cell ? fzm[n] : real(0)) : real(0);
        if (tx == 0 && ty == 0) {
          part[std::ptrdiff_t(k) * nb + blk] = sp;
          if (k == 1) part[blk] = sm;
        }
      }
    }
    if (cell) {
#pragma unroll
      for (int n = 0; n < N; ++n) {
        zm1[n] = c[n];
        c[n] = zp1[n];
        zp1[n] = zp2[n];
        if (k < k1) zp2[n] = set.s[n].in[id + 3 * sk];
        fzm[n] = fzp[n];
      }
    }
  }
}

dim3 update_grid(const GridParams& gp) {
  return {static_cast<unsigned>(div_up(gp.nx, kTileX - 1)), static_cast<unsigned>(div_up(gp.ny, kTileY)),
          static_cast<unsigned>(div_up(gp.nz, kSlab))};
}

// temperature_flux_profile: the block sums of each level (face 0..nz), added in block order.
__global__ void scalar_flux_profile_kernel(const real* __restrict__ part, int nb, int nz, real* __restrict__ prof,
                                           const StepState* st) {
  if (!st->active) return;
  const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (k > nz + 1) return;
  real sum = 0;
  if (k <= nz)
    for (int b = 0; b < nb; ++b) sum = sum + part[std::ptrdiff_t(k) * nb + b];
  prof[k] = sum;
}

template <int N>
void launch_scalar_group(const GridParams& gp, CVel u, const ScalarFields& sf, int first, int stage,
                         const StepState* st, cudaStream_t s) {
  ScalarSet<N> set;
  bool prof = false;
  for (int n = 0; n < N; ++n) {
    const std::size_t c = std::size_t(first) + std::size_t(n);
    const ScalarSpec& sp = sf.spec[c];
    ScalarUpd& d = set.s[n];
    d.in = sf.in[c];
    d.out = sf.out[c];
    d.tend = sf.tend[c];
    d.area_source = sp.area_source;
    d.flux_partial = stage == 3 && sp.flux_profile ? sp.flux_partial : nullptr;
    d.bottom_flux = sp.bottom.wall_flux;
    d.top_flux = sp.top.wall_flux;
    d.bottom_wall = sp.bottom.wall_points;
    d.top_wall = sp.top.wall_points;
    prof |= d.flux_partial != nullptr;
  }
  const dim3 b(kTileX, kTileY), g = update_grid(gp);
  if (prof && sf.tdiff)
    scalar_update_kernel<N, true, true><<<g, b, 0, s>>>(gp, u.u, u.v, u.w, set, sf.tdiff, stage, st);
  else if (prof) scalar_update_kernel<N, true, false><<<g, b, 0, s>>>(gp, u.u, u.v, u.w, set, sf.tdiff, stage, st);
  else if (sf.tdiff) scalar_update_kernel<N, false, true><<<g, b, 0, s>>>(gp, u.u, u.v, u.w, set, sf.tdiff, stage, st);
  else scalar_update_kernel<N, false, false><<<g, b, 0, s>>>(gp, u.u, u.v, u.w, set, sf.tdiff, stage, st);
  cuda_check_launch();
  for (int n = 0; n < N; ++n) {
    if (!set.s[n].flux_partial) continue;
    const ScalarSpec& sp = sf.spec[std::size_t(first) + std::size_t(n)];
    const int levels = gp.nz + 2;
    scalar_flux_profile_kernel<<<div_up(levels, 64), 64, 0, s>>>(sp.flux_partial, int(g.x * g.y), gp.nz,
                                                                 sp.flux_profile, st);
    cuda_check_launch();
  }
}

// The same update in general mode (side walls or obstacles): KappaScalar passes
// a face only between two fluid cells, the tendency of solid cells is cleared
// after the advection, the diffusion skips faces between a fluid and a solid
// cell (ScalarDiffusion_nobranch cancels them), and the surface flux and the
// divergence correction come from the cell's wall point (WMPoints).
__global__ void scalar_update_general_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                             const real* __restrict__ W, ScalarOne sc, const real* __restrict__ tdiff,
                                             const unsigned char* __restrict__ mask, const int* __restrict__ wall,
                                             int stage, const StepState* st) {
  if (!st->active) return;
  const int k = blockIdx.z + 1;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  if (i > gp.nx || j > gp.ny) return;
  const Layout& L = gp.L;
  const int id = L(i, j, k);
  const Acc S(sc.in, L, i, j, k), u(U, L, i, j, k), v(V, L, i, j, k), w(W, L, i, j, k);
  const real Ax = real(1) / gp.dx, Ay = real(1) / gp.dy, Az = real(1) / gp.dz;
  const unsigned m = mask[id];
  const bool solid = (m & 64u) != 0;

  real a = 0;
  if (!solid) {  // for a fluid cell an open face means a fluid neighbour
    if (m & 1u) a = a + Ax * kappa_flux(u(i - 1, j, k), S(i - 2, j, k), S(i - 1, j, k), S(i, j, k), S(i + 1, j, k));
    if (m & 2u) a = a - Ax * kappa_flux(u(i, j, k), S(i - 1, j, k), S(i, j, k), S(i + 1, j, k), S(i + 2, j, k));
    if (m & 4u) a = a + Ay * kappa_flux(v(i, j - 1, k), S(i, j - 2, k), S(i, j - 1, k), S(i, j, k), S(i, j + 1, k));
    if (m & 8u) a = a - Ay * kappa_flux(v(i, j, k), S(i, j - 1, k), S(i, j, k), S(i, j + 1, k), S(i, j + 2, k));
    const real fzm = (m & 16u) ? kappa_flux(w(i, j, k - 1), S(i, j, k - 2), S(i, j, k - 1), S(i, j, k), S(i, j, k + 1))
                               : real(0);
    const real fzp = (m & 32u) ? kappa_flux(w(i, j, k), S(i, j, k - 1), S(i, j, k), S(i, j, k + 1), S(i, j, k + 2))
                               : real(0);
    if (k % 2 == 0) {  // face k is in the first (even) pass
      if (m & 32u) a = a - Az * fzp;
      if (m & 16u) a = a + Az * fzm;
    } else {
      if (m & 16u) a = a + Az * fzm;
      if (m & 32u) a = a - Az * fzp;
    }
  }

  if (tdiff) {
    const Acc D(tdiff, L, i, j, k);
    const real Dx = real(1) / (real(2) * gp.dx * gp.dx), Dy = real(1) / (real(2) * gp.dy * gp.dy),
               Dz = real(1) / (real(2) * gp.dz * gp.dz);
    const real s0 = S(i, j, k), d0 = D(i, j, k);
    if (m & 2u) a = a + (D(i + 1, j, k) + d0) * (S(i + 1, j, k) - s0) * Dx;
    if (m & 1u) a = a - (d0 + D(i - 1, j, k)) * (s0 - S(i - 1, j, k)) * Dx;
    if (m & 8u) a = a + (D(i, j + 1, k) + d0) * (S(i, j + 1, k) - s0) * Dy;
    if (m & 4u) a = a - (d0 + D(i, j - 1, k)) * (s0 - S(i, j - 1, k)) * Dy;
    if (m & 32u) a = a + (D(i, j, k + 1) + d0) * (S(i, j, k + 1) - s0) * Dz;
    if (m & 16u) a = a - (d0 + D(i, j, k - 1)) * (s0 - S(i, j, k - 1)) * Dz;
  }

  if (sc.spec.area_source && k == sc.spec.area_k[(i - 1) + (j - 1) * gp.nx])
    a = a + sc.spec.area_source[(i - 1) + (j - 1) * gp.nx];

  const int wp = wall[id];
  if (wp >= 0) {  // a fluid cell: DivergenceWM counts the faces towards fluid neighbours
    if (sc.spec.wall_flux) a = a + sc.spec.wall_flux[wp];
    real div = 0;
    if (m & 2u) div = div + u(i, j, k) / gp.dx;
    if (m & 1u) div = div - u(i - 1, j, k) / gp.dx;
    if (m & 8u) div = div + v(i, j, k) / gp.dy;
    if (m & 4u) div = div - v(i, j - 1, k) / gp.dy;
    if (m & 32u) div = div + w(i, j, k) / gp.dz;
    if (m & 16u) div = div - w(i, j, k - 1) / gp.dz;
    a = a + div * S(i, j, k);
  }

  const real dt = st->dt;
  real s2 = stage > 1 ? sc.tend[id] * (rk_rho(stage) * dt) : real(0);
  s2 = s2 + a * (rk_beta(stage) * dt);
  if (stage < 3) sc.tend[id] = a;
  sc.out[id] = S(i, j, k) + s2;
}

// ScalarRK3 after a stage: solid cells with a fluid neighbour take the mean of their
// fluid neighbours (temperature), or all solid cells a constant (moisture_ref).
__global__ void scalar_solids_kernel(GridParams gp, real* __restrict__ f, const unsigned char* __restrict__ mask,
                                     const int* __restrict__ ids, int n, int mode, real value, const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int id = ids[t];
  if (mode == 1) {
    f[id] = value;
    return;
  }
  const Layout& L = gp.L;
  const int nb[6] = {id - 1, id + 1, id - L.sj, id + L.sj, id - L.sk, id + L.sk};
  real sum = 0;
  int cnt = 0;
#pragma unroll
  for (const int d : nb)
    if (!(mask[d] & 64u)) {
      sum = sum + f[d];
      cnt += 1;
    }
  if (cnt > 0) f[id] = sum / real(cnt);
}

}  // namespace

std::size_t scalar_flux_partial_size(const GridParams& gp) {
  const dim3 g = update_grid(gp);
  return std::size_t(gp.nz + 1) * g.x * g.y;
}

void launch_scalar_bounds(const GridParams& gp, const ScalarFields& sf, const StepState* st, cudaStream_t s) {
  const dim3 b(32, 8), g(div_up(gp.L.ext_x(), b.x), div_up(gp.L.ext_y(), b.y));
  for (int c = 0; c < sf.n; ++c) {
    // the z pass has no periodic case: Config::load rejects scalars that are periodic in z
    const ScalarSpec& sp = sf.spec[std::size_t(c)];
    if (sp.bottom.type == 3 || sp.top.type == 3)
      throw std::runtime_error("launch_scalar_bounds: scalars periodic in z are not supported");
    scalar_bounds_kernel<<<g, b, 0, s>>>(gp, select_scalar(sf, c), sf.tdiff, st);
    cuda_check_launch();
  }
}

void launch_scalar_update(const GridParams& gp, CVel u, const ScalarFields& sf, int stage, const StepState* st,
                          cudaStream_t s) {
  if (sf.mask) {
    // the configuration rejects profiles with side walls and obstacles, the only users of this mode
    for (int c = 0; c < sf.n; ++c)
      if (sf.spec[std::size_t(c)].flux_profile)
        throw std::runtime_error("scalar flux profiles are not implemented with side walls or obstacles");
    const dim3 b(32, 8), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), gp.nz);
    for (int c = 0; c < sf.n; ++c) {
      scalar_update_general_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, select_scalar(sf, c), sf.tdiff, sf.mask, sf.wall,
                                                   stage, st);
      cuda_check_launch();
    }
    return;
  }
  for (int c = 0; c < sf.n;) {
    const int n = std::min(sf.n - c, kMaxScalarsPerLaunch);
    if (n == 1) launch_scalar_group<1>(gp, u, sf, c, stage, st, s);
    else if (n == 2) launch_scalar_group<2>(gp, u, sf, c, stage, st, s);
    else if (n == 3) launch_scalar_group<3>(gp, u, sf, c, stage, st, s);
    else launch_scalar_group<4>(gp, u, sf, c, stage, st, s);
    c += n;
  }
}

void launch_scalar_solids(const GridParams& gp, real* f, const unsigned char* mask, const int* ids, int n, int mode,
                          real value, const StepState* st, cudaStream_t s) {
  if (n == 0) return;
  scalar_solids_kernel<<<div_up(n, 128), 128, 0, s>>>(gp, f, mask, ids, n, mode, value, st);
  cuda_check_launch();
}

}  // namespace elmm
