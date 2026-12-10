// Momentum-equation kernels of the explicit RK3 step:
//   sigma subgrid viscosity, wall model, 4th-order advection (Morinishi et al.),
//   explicit 3rd-order filter (Vasilyev et al.) and the fused
//   "z-filter + diffusion + forcing + RK3 update" kernel.
//
// Each kernel mirrors the arithmetic of the corresponding ELMM routine (named in
// the comments) so that results agree with the Fortran reference to rounding.

#include <cfloat>

#include "core/cuda_utils.hpp"
#include "physics/kernels.hpp"
#include "physics/step_device.cuh"

namespace elmm {

namespace {

// Stencil accessor relative to a centre point (i0, j0, k0). Stencil code is
// written with absolute indices (i + 1, j - 2, ...); after inlining the offsets
// to the centre are compile-time constants, so x offsets become immediate load
// offsets and only a few y/z stride multiples are computed per thread.
struct Acc {
  const real* __restrict__ c;
  int i0, j0, k0, sj, sk;
  __device__ __forceinline__ Acc(const real* __restrict__ f, const Layout& L, int i, int j, int k)
      : c(f + L(i, j, k)), i0(i), j0(j), k0(k), sj(L.sj), sk(L.sk) {}
  __device__ __forceinline__ real operator()(int i, int j, int k) const {
    return c[(i - i0) + (j - j0) * sj + (k - k0) * sk];
  }
};

__device__ __forceinline__ bool inside(int i, int j, int k, const int n[3]) {
  return i >= 1 && i <= n[0] && j >= 1 && j <= n[1] && k >= 1 && k <= n[2];
}

// RK3 coefficients (parameters.f90, module RK3)
__device__ __forceinline__ real rk_alpha(int s) {
  return s == 1 ? real(4) / real(15) : (s == 2 ? real(1) / real(15) : real(1) / real(6));
}
__device__ __forceinline__ real rk_beta(int s) {
  return s == 1 ? real(8) / real(15) : (s == 2 ? real(5) / real(12) : real(3) / real(4));
}
__device__ __forceinline__ real rk_rho(int s) {
  return s == 1 ? real(0) : (s == 2 ? real(-17) / real(60) : real(-5) / real(12));
}

// ============================================================================
// Sigma subgrid model (subgrid.f90: SGS_Sigma_uniform, 2nd-order gradients)
// Nicoud, Toda, Cabrit, Bose, Lee (2011), doi:10.1063/1.3623274
// ============================================================================
__device__ real sigma_operator(const real g[3][3]) {
  // g[a][b] = d u_b / d x_a  (ELMM's grads(a,b)); G = transpose(g) * g
  real G[3][3];
  G[0][0] = g[0][0] * g[0][0] + g[1][0] * g[1][0] + g[2][0] * g[2][0];
  G[0][1] = g[0][0] * g[0][1] + g[1][0] * g[1][1] + g[2][0] * g[2][1];
  G[0][2] = g[0][0] * g[0][2] + g[1][0] * g[1][2] + g[2][0] * g[2][2];
  G[1][0] = G[0][1];
  G[1][1] = g[0][1] * g[0][1] + g[1][1] * g[1][1] + g[2][1] * g[2][1];
  G[1][2] = g[0][1] * g[0][2] + g[1][1] * g[1][2] + g[2][1] * g[2][2];
  G[2][0] = G[0][2];
  G[2][1] = G[1][2];
  G[2][2] = g[0][2] * g[0][2] + g[1][2] * g[1][2] + g[2][2] * g[2][2];

  real trG2 = 0;
  for (int c = 0; c < 3; ++c) trG2 += G[0][c] * G[0][c] + G[1][c] * G[1][c] + G[2][c] * G[2][c];
  const real i1 = G[0][0] + G[1][1] + G[2][2];
  const real i2 = (i1 * i1 - trG2) * real(0.5);
  const real i3 = G[0][0] * G[1][1] * G[2][2] - G[0][0] * G[1][2] * G[2][1] - G[0][1] * G[1][0] * G[2][2] +
                  G[0][1] * G[1][2] * G[2][0] + G[0][2] * G[1][0] * G[2][1] - G[0][2] * G[1][1] * G[2][0];
  const real a1 = fmax(i1 * i1 * (real(1) / real(9)) - i2 * (real(1) / real(3)), real(0));
  const real a2 = i1 * i1 * i1 * (real(1) / real(27)) - i1 * i2 * (real(1) / real(6)) + i3 * real(0.5);
  real c = a2 / sqrt(a1 * a1 * a1);
  c = fmax(real(-1), fmin(real(1), c));  // NaN -> 1 (fmin returns the non-NaN operand)
  const real a3 = acos(c) * (real(1) / real(3));
  c = real(2) * sqrt(a1);
  const real pi = acos(real(-1));
  const real i1_3 = i1 * (real(1) / real(3)), pi_3 = pi * (real(1) / real(3));
  const real s1 = sqrt(i1_3 + c * cos(a3));
  const real s2 = sqrt(fmax(i1_3 - c * cos(pi_3 + a3), real(0)));
  const real s3 = sqrt(fmax(i1_3 - c * cos(pi_3 - a3), real(0)));
  const real D = (s3 * (s1 - s2) * (s2 - s3)) / (s1 * s1);
  return fmax(real(0), D);  // NaN -> 0
}

__device__ __forceinline__ real sigma_viscosity(const GridParams& gp, real C, real nu_mol, const real* __restrict__ U,
                                                const real* __restrict__ V, const real* __restrict__ W, int i, int j,
                                                int k) {
  if (!(C > 0)) return nu_mol;
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  const real rdx = real(1) / gp.dx, rdy = real(1) / gp.dy, rdz = real(1) / gp.dz;
  const real r4dx = real(0.25) * rdx, r4dy = real(0.25) * rdy, r4dz = real(0.25) * rdz;
  real g[3][3];
  g[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) * rdx;
  g[1][0] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) * r4dy;
  g[2][0] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) * r4dz;
  g[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) * rdy;
  g[0][1] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) * r4dx;
  g[2][1] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) * r4dz;
  g[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) * rdz;
  g[0][2] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) * r4dx;
  g[1][2] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) * r4dy;
  return C * sigma_operator(g) + nu_mol;
}

// ============================================================================
// Smooth / rough wall functions (wallmodels.f90: WMFlatUstar, WMRoughUstar)
// ============================================================================
__device__ real wm_flat_ustar(real ustar, real vel, real dist, real nu) {
  const real eps = real(1e-4), zpl_lam = 5, zpl_turb = 30;
  if (nu <= 0) return 0;
  const real ustar_lam = sqrt(nu * vel / dist);
  if ((dist * ustar_lam / nu) < zpl_lam) return ustar_lam;
  for (int it = 1;; ++it) {
    const real ustar2 = ustar;
    const real z_pl = dist * ustar2 / nu;
    if (z_pl <= zpl_lam) ustar = sqrt(nu * vel / dist);           // viscous sublayer
    else if (z_pl < zpl_turb) ustar = vel / (real(5) * log(z_pl) - real(3.05));  // buffer layer
    else ustar = vel / (log(z_pl) / real(0.4) + real(5.5));          // log layer
    if (fabs(ustar - ustar2) / fabs(ustar) < eps) break;
    if (it >= 50) {
      ustar = 0;
      break;
    }
  }
  return ustar;
}

__device__ real wm_rough_ustar(real ustar, real vel, real dist, real z0, real nu) {
  const real yplcrit = real(11.225);
  if (nu > 0) {
    ustar = sqrt(nu * vel / dist);
    if (dist * ustar / nu < yplcrit * real(1.1)) return ustar;
  }
  if (dist <= z0 * real(2)) return nu > 0 ? wm_flat_ustar(ustar, vel, dist, nu) : real(0);
  return vel * real(0.41) / log(dist / z0);
}

// One wall-model point (WMFlatStress/WMRoughStress + flux in ComputeUVWFluxesWM).
// (tx, ty) is the wall-tangential velocity, comp_t its component along the
// momentum component; returns the flux (already signed for the wall side).
__device__ real wm_point(real& ustar, real tx, real ty, real comp_t, real dist, real z0, real nu, real rdz,
                         bool bottom) {
  const real vel = sqrt(tx * tx + ty * ty);
  if (vel != 0) ustar = z0 > 0 ? wm_rough_ustar(ustar, vel, dist, z0, nu) : wm_flat_ustar(ustar, vel, dist, nu);
  if (ustar < 0) ustar = 0;
  const real eps = sqrt(sizeof(real) == 4 ? real(FLT_EPSILON) : real(DBL_EPSILON));  // sqrt(epsilon(1._knd))
  real flux = 0;
  if (vel > eps) flux = (comp_t / vel) * (ustar * ustar) * rdz;
  return bottom ? -flux : flux;  // MINUSZ is an odd direction -> negated
}

// Wall-model fluxes of the U and V points at (i, j) on both z walls (ComputeUVWFluxesWM).
__device__ void wall_model_point(const GridParams& gp, const PhysicsParams& pp, const real* __restrict__ U,
                                 const real* __restrict__ V, const WallModel& wm, int i, int j) {
  if (i > gp.nx || j > gp.ny) return;
  const Layout& L = gp.L;
  const int p = (i - 1) + (j - 1) * gp.nx;
  const real rdz = real(1) / gp.dz;
  const real nu = pp.nu_mol;
  for (int side = 0; side < 2; ++side) {
    const bool bottom = side == 0;
    if (bottom ? !gp.wm_bottom : !gp.wm_top) continue;
    const real dist = bottom ? pp.wm_dist_uv_bottom : pp.wm_dist_uv_top;
    const real z0 = bottom ? pp.wm_z0_bottom : pp.wm_z0_top;
    if (i <= gp.Un[0] && j <= gp.Un[1]) {  // U point (local_velocity, component 1)
      const int k = bottom ? 1 : gp.Un[2];
      const real tx = U[L(i, j, k)];
      const real ty = (V[L(i + 1, j, k)] + V[L(i, j, k)] + V[L(i + 1, j - 1, k)] + V[L(i, j - 1, k)]) / real(4);
      real& us = wm.ustar[(0 + side) * wm.nxy + p];
      wm.flux[(0 + side) * wm.nxy + p] = wm_point(us, tx, ty, tx, dist, z0, nu, rdz, bottom);
    }
    if (i <= gp.Vn[0] && j <= gp.Vn[1]) {  // V point (local_velocity, component 2)
      const int k = bottom ? 1 : gp.Vn[2];
      const real tx = (U[L(i, j + 1, k)] + U[L(i, j, k)] + U[L(i - 1, j + 1, k)] + U[L(i - 1, j, k)]) / real(4);
      const real ty = V[L(i, j, k)];
      real& us = wm.ustar[(2 + side) * wm.nxy + p];
      wm.flux[(2 + side) * wm.nxy + p] = wm_point(us, tx, ty, ty, dist, z0, nu, rdz, bottom);
    }
  }
  // The W component's wall flux is identically zero (its tangential stress has no z part).
}

// ============================================================================
// 4th-order divergence-form advection (advection.f90: CD4divU/V/W)
// Morinishi et al., JCP 143 (1998), doi:10.1006/jcph.1998.5962
// ============================================================================
// sum(i_mask4 * [a,b,c,d]) with i_mask4 = [-1, 9, 9, -1]
__device__ __forceinline__ real mask4(real a, real b, real c, real d) { return ((-a + real(9) * b) + real(9) * c) - d; }

// For each direction, the four fluxes around the point are formed from the
// 4th-order interpolated transport velocity T(q) at face q:
//   UV1(q) = T(q) * (sum of the 2 nearest values),  UV3(q) = T(q) * (sum of the 2 values 3 apart)
//   d/dx ~ (9 * (UV1 right - UV1 left) - (UV3 right - UV3 left) / 3) / dx   (scaled by -1/256 at the end)
// Each cd4_* returns the full (negated) advection tendency of one component.
__device__ real cd4_u(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy, real rdz) {
  real acc = 0;
  {  // x: faces p = i-1..i+2 (cell centres), transport U interpolated in x
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 1 + q;
      const real t = mask4(U(p - 2, j, k), U(p - 1, j, k), U(p, j, k), U(p + 1, j, k));
      uv1[q] = t * (U(p - 1, j, k) + U(p, j, k));
      uv3[q] = t * (U(p - 2, j, k) + U(p + 1, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: faces q = j-2..j+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 2 + q;
      const real t = mask4(V(i - 1, p, k), V(i, p, k), V(i + 1, p, k), V(i + 2, p, k));
      uv1[q] = t * (U(i, p, k) + U(i, p + 1, k));
      uv3[q] = t * (U(i, p - 1, k) + U(i, p + 2, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: faces q = k-2..k+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 2 + q;
      const real t = mask4(W(i - 1, j, p), W(i, j, p), W(i + 1, j, p), W(i + 2, j, p));
      uv1[q] = t * (U(i, j, p) + U(i, j, p + 1));
      uv3[q] = t * (U(i, j, p - 1) + U(i, j, p + 2));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

__device__ real cd4_v(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy, real rdz) {
  real acc = 0;
  {  // x: faces p = i-2..i+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 2 + q;
      const real t = mask4(U(p, j - 1, k), U(p, j, k), U(p, j + 1, k), U(p, j + 2, k));
      uv1[q] = t * (V(p, j, k) + V(p + 1, j, k));
      uv3[q] = t * (V(p - 1, j, k) + V(p + 2, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: cell centres p = j-1..j+2
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 1 + q;
      const real t = mask4(V(i, p - 2, k), V(i, p - 1, k), V(i, p, k), V(i, p + 1, k));
      uv1[q] = t * (V(i, p - 1, k) + V(i, p, k));
      uv3[q] = t * (V(i, p - 2, k) + V(i, p + 1, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: faces p = k-2..k+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 2 + q;
      const real t = mask4(W(i, j - 1, p), W(i, j, p), W(i, j + 1, p), W(i, j + 2, p));
      uv1[q] = t * (V(i, j, p) + V(i, j, p + 1));
      uv3[q] = t * (V(i, j, p - 1) + V(i, j, p + 2));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

__device__ real cd4_w(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy, real rdz) {
  real acc = 0;
  {  // x: faces p = i-2..i+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 2 + q;
      const real t = mask4(U(p, j, k - 1), U(p, j, k), U(p, j, k + 1), U(p, j, k + 2));
      uv1[q] = t * (W(p, j, k) + W(p + 1, j, k));
      uv3[q] = t * (W(p - 1, j, k) + W(p + 2, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: faces p = j-2..j+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 2 + q;
      const real t = mask4(V(i, p, k - 1), V(i, p, k), V(i, p, k + 1), V(i, p, k + 2));
      uv1[q] = t * (W(i, p, k) + W(i, p + 1, k));
      uv3[q] = t * (W(i, p - 1, k) + W(i, p + 2, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: cell centres p = k-1..k+2
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 1 + q;
      const real t = mask4(W(i, j, p - 2), W(i, j, p - 1), W(i, j, p), W(i, j, p + 1));
      uv1[q] = t * (W(i, j, p - 1) + W(i, j, p));
      uv3[q] = t * (W(i, j, p - 2) + W(i, j, p + 1));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

// ============================================================================
// Fused stage prologue: everything that only needs the stage-start velocity.
// Blocks have uniform roles (selected by blockIdx.z, in this order):
//   1 slice       wall model on the z walls (one block per (i,j) tile)
//   nz slices     sigma viscosity (+ time-step length reduction in stage 1)
//   3nz slices    advection tendency of component z%3 in plane z/3+1 (components
//                 of one plane are adjacent so their U,V,W loads share the cache)
// ============================================================================
enum PrologueRole : int { kRoleAdvection = 1, kRoleViscosity = 2, kRoleWallModel = 4, kRoleTimeStep = 8 };

__global__ void stage_prologue_kernel(GridParams gp, PhysicsParams pp, const real* __restrict__ U,
                                      const real* __restrict__ V, const real* __restrict__ W, real* __restrict__ AU,
                                      real* __restrict__ AV, real* __restrict__ AW, real* __restrict__ nu,
                                      WallModel wm, int roles, StepState* st) {
  if (!st->active) return;
  const int nz = gp.nz;
  int z = blockIdx.z;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const Layout& L = gp.L;
  // wall-model blocks first: their iterative solves have the longest latency
  if (roles & kRoleWallModel) {
    if (z == 0) {
      wall_model_point(gp, pp, U, V, wm, i, j);
      return;
    }
    z -= 1;
  }
  if (roles & kRoleViscosity) {
    if (z < nz) {
      const int k = z + 1;
      const bool in = i <= gp.nx && j <= gp.ny;
      if (in) store_with_ghosts(nu, L, gp.ghost_nu, i, j, k, sigma_viscosity(gp, pp.sgs_C, pp.nu_mol, U, V, W, i, j, k));
      if (roles & kRoleTimeStep) {
        bool nan = false;
        const real p = in ? cfl_cell(gp, U, V, W, i, j, k, nan) : real(0);
        cfl_reduce_and_finalize(p, nan, gridDim.x * gridDim.y * nz, st);
      }
      return;
    }
    z -= nz;
  }
  if ((roles & kRoleAdvection) && z < 3 * nz) {
    const int comp = z % 3, k = z / 3 + 1;
    const Acc u(U, L, i, j, k), v(V, L, i, j, k), w(W, L, i, j, k);
    const real rdx = real(1) / gp.dx, rdy = real(1) / gp.dy, rdz = real(1) / gp.dz;
    // outputs get BoundUVW(regime=2) ghosts, needed by the explicit filter
    if (comp == 0) {
      if (inside(i, j, k, gp.Un)) store_with_ghosts(AU, L, gp.ghost_vel[0], i, j, k, cd4_u(u, v, w, i, j, k, rdx, rdy, rdz));
    } else if (comp == 1) {
      if (inside(i, j, k, gp.Vn)) store_with_ghosts(AV, L, gp.ghost_vel[1], i, j, k, cd4_v(u, v, w, i, j, k, rdx, rdy, rdz));
    } else {
      if (inside(i, j, k, gp.Wn)) store_with_ghosts(AW, L, gp.ghost_vel[2], i, j, k, cd4_w(u, v, w, i, j, k, rdx, rdy, rdz));
    }
  }
}

// ============================================================================
// Explicit filter (filters.f90: Filter3ord, 3 vanishing moments, width 2 dx)
// Vasilyev, Lund, Moin (1998), doi:10.1006/jcph.1998.6060
//
// ELMM filters in place: x pass, then y pass, then z pass, each over the
// interior only. The y and z passes therefore read *unfiltered* ghost values.
// The x and y passes are done here in shared memory; the z pass is fused into
// the momentum kernel (which reads unfiltered values for z ghosts).
// No solid cells are supported, so the type masks are all zero and the weight
// normalisation q equals 1.
// ============================================================================
__device__ __forceinline__ real filt7(real m3, real m1, real c0, real p1, real p3) {
  // w(-3:3) = [-1/32, 0, 9/32, 1/2, 9/32, 0, -1/32], summed in Fortran order
  real s = real(-1) / real(32) * m3;
  s += real(9) / real(32) * m1;
  s += real(1) / real(2) * c0;
  s += real(9) / real(32) * p1;
  s += real(-1) / real(32) * p3;
  return s;
}

constexpr int FX = 32, FY = 8, FH = 3;

__global__ void filter_xy_kernel(GridParams gp, const real* __restrict__ AU, const real* __restrict__ AV,
                                 const real* __restrict__ AW, real* __restrict__ FU, real* __restrict__ FV,
                                 real* __restrict__ FW, const StepState* st) {
  if (!st->active) return;
  __shared__ real a[FY + 2 * FH][FX + 2 * FH];
  __shared__ real xf[FY + 2 * FH][FX];
  const int comp = blockIdx.z % 3;
  const int k = blockIdx.z / 3 + 1;
  const int* n = comp == 0 ? gp.Un : (comp == 1 ? gp.Vn : gp.Wn);
  if (k > n[2]) return;
  const real* A = comp == 0 ? AU : (comp == 1 ? AV : AW);
  real* F = comp == 0 ? FU : (comp == 1 ? FV : FW);
  const Layout& L = gp.L;
  const int i0 = blockIdx.x * FX + 1, j0 = blockIdx.y * FY + 1;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int lo = 1 - L.g;

  for (int jj = ty; jj < FY + 2 * FH; jj += FY)
    for (int ii = tx; ii < FX + 2 * FH; ii += FX) {
      const int i = i0 - FH + ii, j = j0 - FH + jj;
      a[jj][ii] = (i >= lo && i <= L.nx + L.g && j >= lo && j <= L.ny + L.g) ? A[L(i, j, k)] : real(0);
    }
  __syncthreads();
  // x pass on all rows needed by the y pass; ghost rows stay unfiltered
  for (int jj = ty; jj < FY + 2 * FH; jj += FY) {
    const int j = j0 - FH + jj;
    const real* r = a[jj];
    xf[jj][tx] = (j >= 1 && j <= n[1]) ? filt7(r[tx], r[tx + 2], r[tx + 3], r[tx + 4], r[tx + 6]) : r[tx + FH];
  }
  __syncthreads();
  const int i = i0 + tx, j = j0 + ty;
  if (i > n[0] || j > n[1]) return;
  const int c = ty + FH;
  F[L(i, j, k)] = filt7(xf[c - 3][tx], xf[c - 1][tx], xf[c][tx], xf[c + 1][tx], xf[c + 3][tx]);
}

// ============================================================================
// Fused per-point update (dynamics.f90 Convection tail + OtherTerms):
//   tendency  = zfilter(advection) [+ Coriolis] + diffusion (with wall model)
//   u_new     = rho*dt*tend_old + beta*dt*tendency - coef*(dp/dx_mean + grad Pr) + u
// Diffusion follows momentum_diffusion.f90 MomentumDiffusion_nobranch_2ord; on
// wall-model faces the viscous flux is replaced by the wall-model flux
// (wmfluxes-nobranch-*-inc.f90).
// ============================================================================

// Raw, non-aliased pointers of everything the momentum update touches.
struct MomentumPtrs {
  const real* __restrict__ u[3];   // velocity at the stage start
  const real* __restrict__ adv[3]; // advection tendency (ghosts)
  const real* __restrict__ advf[3];// xy-filtered advection tendency
  const real* __restrict__ nu;
  const real* __restrict__ pr;
  const real* __restrict__ wm_flux;
  real* __restrict__ tend[3];
  real* __restrict__ out[3];
};

// One momentum component C at one point. Everything component dependent is
// resolved at compile time, so each thread issues one burst of independent loads.
template <int C>
__device__ __forceinline__ void momentum_point(const GridParams& gp, const PhysicsParams& pp, const MomentumPtrs& p,
                                               int i, int j, int k, int stage, real dt, int nxy) {
  const int* n = C == 0 ? gp.Un : (C == 1 ? gp.Vn : gp.Wn);
  if (i > n[0] || j > n[1] || k > n[2]) return;
  const Layout& L = gp.L;
  const real* __restrict__ nu = p.nu;
  const real* __restrict__ F = p.u[C];  // the transported component
  const real rdx2 = real(1) / (gp.dx * gp.dx), rdy2 = real(1) / (gp.dy * gp.dy), rdz2 = real(1) / (gp.dz * gp.dz);
  const real q = real(0.25);
  const int id = L(i, j, k);
  const Acc NU(nu, L, i, j, k), FF(F, L, i, j, k), PR(p.pr, L, i, j, k);

  // advection term, z pass of the explicit filter (x and y passes already applied)
  real T;
  if (pp.filter) {
    const real* __restrict__ Fxy = p.advf[C];
    const real* __restrict__ A = p.adv[C];
    const Acc FX(Fxy, L, i, j, k), AA(A, L, i, j, k);
    auto src = [&](int kk) { return (kk >= 1 && kk <= n[2]) ? FX(i, j, kk) : AA(i, j, kk); };
    T = filt7(src(k - 3), src(k - 1), src(k), src(k + 1), src(k + 3));
  } else {
    T = p.adv[C][id];
  }
  if (C == 0 && pp.coriolis != 0) {
    const Acc V(p.u[1], L, i, j, k);
    T = T + pp.coriolis * (V(i, j - 1, k) + V(i + 1, j - 1, k) + V(i, j, k) + V(i + 1, j, k)) / real(4);
  }
  if (C == 1 && pp.coriolis != 0) {
    const Acc U(p.u[0], L, i, j, k);
    T = T - pp.coriolis * (U(i - 1, j, k) + U(i - 1, j + 1, k) + U(i, j, k) + U(i, j + 1, k)) / real(4);
  }

  // diffusion (MomentumDiffusion_nobranch_2ord); the viscosity is interpolated
  // to the faces of the staggered control volume of component C
  const real f0 = FF(i, j, k);
  // x faces
  if (C == 0) {
    T = T + NU(i + 1, j, k) * (FF(i + 1, j, k) - f0) * rdx2;
    T = T - NU(i, j, k) * (f0 - FF(i - 1, j, k)) * rdx2;
  } else if (C == 1) {
    T = T + q * (NU(i + 1, j + 1, k) + NU(i + 1, j, k) + NU(i, j + 1, k) + NU(i, j, k)) *
                (FF(i + 1, j, k) - f0) * rdx2;
    T = T - q * (NU(i, j + 1, k) + NU(i, j, k) + NU(i - 1, j + 1, k) + NU(i - 1, j, k)) *
                (f0 - FF(i - 1, j, k)) * rdx2;
  } else {
    T = T + q * (NU(i + 1, j, k + 1) + NU(i + 1, j, k) + NU(i, j, k + 1) + NU(i, j, k)) *
                (FF(i + 1, j, k) - f0) * rdx2;
    T = T - q * (NU(i, j, k + 1) + NU(i, j, k) + NU(i - 1, j, k + 1) + NU(i - 1, j, k)) *
                (f0 - FF(i - 1, j, k)) * rdx2;
  }
  // y faces
  if (C == 0) {
    T = T + q * (NU(i + 1, j + 1, k) + NU(i + 1, j, k) + NU(i, j + 1, k) + NU(i, j, k)) *
                (FF(i, j + 1, k) - f0) * rdy2;
    T = T - q * (NU(i + 1, j, k) + NU(i + 1, j - 1, k) + NU(i, j, k) + NU(i, j - 1, k)) *
                (f0 - FF(i, j - 1, k)) * rdy2;
  } else if (C == 1) {
    T = T + NU(i, j + 1, k) * (FF(i, j + 1, k) - f0) * rdy2;
    T = T - NU(i, j, k) * (f0 - FF(i, j - 1, k)) * rdy2;
  } else {
    T = T + q * (NU(i, j + 1, k + 1) + NU(i, j, k + 1) + NU(i, j + 1, k) + NU(i, j, k)) *
                (FF(i, j + 1, k) - f0) * rdy2;
    T = T - q * (NU(i, j, k + 1) + NU(i, j - 1, k + 1) + NU(i, j, k) + NU(i, j - 1, k)) *
                (f0 - FF(i, j - 1, k)) * rdy2;
  }
  // z faces; on wall-model faces the viscous flux is replaced by the wall stress
  // (wmfluxes-nobranch-*-inc.f90). For W the wall-model flux is zero.
  const bool wm_top = gp.wm_top && k == n[2], wm_bot = gp.wm_bottom && k == 1;
  if (!wm_top) {
    if (C == 0)
      T = T + q * (NU(i + 1, j, k + 1) + NU(i + 1, j, k) + NU(i, j, k + 1) + NU(i, j, k)) *
                  (FF(i, j, k + 1) - f0) * rdz2;
    else if (C == 1)
      T = T + q * (NU(i, j + 1, k + 1) + NU(i, j + 1, k) + NU(i, j, k + 1) + NU(i, j, k)) *
                  (FF(i, j, k + 1) - f0) * rdz2;
    else
      T = T + NU(i, j, k + 1) * (FF(i, j, k + 1) - f0) * rdz2;
  }
  if (!wm_bot) {
    if (C == 0)
      T = T - q * (NU(i + 1, j, k) + NU(i + 1, j, k - 1) + NU(i, j, k) + NU(i, j, k - 1)) *
                  (f0 - FF(i, j, k - 1)) * rdz2;
    else if (C == 1)
      T = T - q * (NU(i, j + 1, k) + NU(i, j + 1, k - 1) + NU(i, j, k) + NU(i, j, k - 1)) *
                  (f0 - FF(i, j, k - 1)) * rdz2;
    else
      T = T - NU(i, j, k) * (f0 - FF(i, j, k - 1)) * rdz2;
  }
  if (C < 2) {
    const int wp = (i - 1) + (j - 1) * gp.nx;
    if (wm_bot) T = T + p.wm_flux[(2 * C + 0) * nxy + wp];
    if (wm_top) T = T - p.wm_flux[(2 * C + 1) * nxy + wp];
  }

  // RK3 combination (Convection) and OtherTerms (PressureGrad, U2 = U2 + U)
  const real coef = real(2) * rk_alpha(stage) * dt;
  const real dxc = C == 0 ? gp.dx : (C == 1 ? gp.dy : gp.dz);
  const real Ac = -coef / dxc;
  real u2 = stage > 1 ? p.tend[C][id] * rk_rho(stage) * dt : real(0);
  u2 = u2 + T * rk_beta(stage) * dt;
  if (stage < 3) p.tend[C][id] = T;  // the next stage-1 update does not use it (rho(1) = 0)
  if (C == 0) {
    u2 = u2 + -coef * pp.pr_grad_x;
    u2 = u2 + Ac * (PR(i + 1, j, k) - PR(i, j, k));
  } else if (C == 1) {
    u2 = u2 + -coef * pp.pr_grad_y;
    u2 = u2 + Ac * (PR(i, j + 1, k) - PR(i, j, k));
  } else {
    u2 = u2 + Ac * (PR(i, j, k + 1) - PR(i, j, k));
  }
  u2 = u2 + f0;
  store_with_ghosts(p.out[C], L, gp.ghost_vel[C], i, j, k, u2);  // + BoundUVW(U2)
}

// grid.z = 3 * nz: blocks are component-uniform
__global__ void momentum_kernel(GridParams gp, PhysicsParams pp, MomentumPtrs p, int stage, const StepState* st,
                                int nxy) {
  if (!st->active) return;
  const int comp = blockIdx.z % 3;  // components of one plane are adjacent (shared nu/Pr loads)
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z / 3 + 1;
  const real dt = st->dt;
  if (comp == 0) momentum_point<0>(gp, pp, p, i, j, k, stage, dt, nxy);
  else if (comp == 1) momentum_point<1>(gp, pp, p, i, j, k, stage, dt, nxy);
  else momentum_point<2>(gp, pp, p, i, j, k, stage, dt, nxy);
}

}  // namespace

// ============================================================================
// Launchers
// ============================================================================
void launch_stage_prologue(const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv, real* nu, WallModel wm,
                           bool advection, bool time_step, StepState* st, cudaStream_t s) {
  int roles = kRoleViscosity | (advection ? kRoleAdvection : 0) | (time_step ? kRoleTimeStep : 0);
  const bool any_wm = gp.wm_bottom || gp.wm_top;
  if (any_wm) roles |= kRoleWallModel;
  const int zb = (advection ? 3 * gp.nz : 0) + gp.nz + (any_wm ? 1 : 0);
  const dim3 b(32, 8, 1), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), zb);
  stage_prologue_kernel<<<g, b, 0, s>>>(gp, pp, u.u, u.v, u.w, adv.u, adv.v, adv.w, nu, wm, roles, st);
  CUDA_CHECK_LAUNCH();
}

void launch_filter_xy(const GridParams& gp, CVel adv, Vel filtered, const StepState* st, cudaStream_t s) {
  const dim3 grid(div_up(gp.nx, FX), div_up(gp.ny, FY), 3 * gp.nz);
  filter_xy_kernel<<<grid, dim3(FX, FY), 0, s>>>(gp, adv.u, adv.v, adv.w, filtered.u, filtered.v, filtered.w, st);
  CUDA_CHECK_LAUNCH();
}

void launch_momentum(const GridParams& gp, const PhysicsParams& pp, const MomentumArgs& a, int stage,
                     const StepState* st, cudaStream_t s) {
  MomentumPtrs p{{a.u.u, a.u.v, a.u.w},          {a.adv.u, a.adv.v, a.adv.w},
                 {a.adv_xy.u, a.adv_xy.v, a.adv_xy.w}, a.nu, a.pr, a.wm.flux,
                 {a.tend.u, a.tend.v, a.tend.w},   {a.u_new.u, a.u_new.v, a.u_new.w}};
  const dim3 b(32, 8, 1), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), 3 * gp.nz);
  momentum_kernel<<<g, b, 0, s>>>(gp, pp, p, stage, st, a.wm.nxy);
  CUDA_CHECK_LAUNCH();
}

}  // namespace elmm
