// Momentum-equation kernels of the explicit RK3 step:
//   subgrid viscosity, wall model, advection (2nd or 4th order),
//   explicit 3rd-order filter (Vasilyev et al.) and the fused
//   "z-filter + forcing + diffusion + RK3 update" kernel.
//
// Each kernel mirrors the arithmetic of the corresponding ELMM routine (named in
// the comments) so that results agree with the Fortran reference to rounding.

#include <cmath>
#include <stdexcept>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/launch_limits.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/advection.cuh"
#include "physics/kernels.hpp"
#include "physics/sgs.cuh"
#include "physics/state.hpp"
#include "physics/stencil.cuh"
#include "physics/step_device.cuh"
#include "physics/wall_functions.cuh"

namespace elmm {

namespace {

// ============================================================================
// Wall model on the z walls at column (i, j) (ComputeUVWFluxesWM for the U and
// V points; with `scalar_points`, ComputeViscsWM's u* of the scalar points that
// the surface outputs use).
// ============================================================================
__device__ void wall_model_point(const GridParams& gp, const PhysicsParams& pp, const real* __restrict__ U,
                                 const real* __restrict__ V, const WallModel& wm, int i, int j, bool scalar_points) {
  if (i > gp.nx || j > gp.ny) return;
  const Layout& L = gp.L;
  const int p = (i - 1) + (j - 1) * gp.nx;
  const real rdz = real(1) / gp.dz;
  const real nu = pp.nu_mol;
  for (int side = 0; side < 2; ++side) {
    const bool bottom = side == 0;
    if (bottom ? !gp.wm_bottom : !gp.wm_top) continue;
    WallSide w;
    w.dist = bottom ? pp.wm_dist_uv_bottom : pp.wm_dist_uv_top;
    w.z0 = bottom ? pp.wm_z0_bottom : pp.wm_z0_top;
    w.tflux = bottom ? pp.wm_tflux_bottom : pp.wm_tflux_top;
    w.mo = pp.buoyancy > 0 && w.tflux > 0;
    if (i <= gp.Un[0] && j <= gp.Un[1]) {  // U point (local_velocity, component 1)
      const int k = bottom ? 1 : gp.Un[2];
      const real tx = U[L(i, j, k)];
      const real ty = (V[L(i + 1, j, k)] + V[L(i, j, k)] + V[L(i + 1, j - 1, k)] + V[L(i, j - 1, k)]) / real(4);
      const real vel = sqrt(tx * tx + ty * ty);
      real& us = wm.ustar[(0 + side) * wm.nxy + p];
      us = wm_ustar_uvw(us, vel, w, nu, pp.temperature_ref, pp.grav_acc);
      wm.flux[(0 + side) * wm.nxy + p] = wm_flux(us, vel, tx, rdz, bottom);
    }
    if (i <= gp.Vn[0] && j <= gp.Vn[1]) {  // V point (local_velocity, component 2)
      const int k = bottom ? 1 : gp.Vn[2];
      const real tx = (U[L(i, j + 1, k)] + U[L(i, j, k)] + U[L(i - 1, j + 1, k)] + U[L(i - 1, j, k)]) / real(4);
      const real ty = V[L(i, j, k)];
      const real vel = sqrt(tx * tx + ty * ty);
      real& us = wm.ustar[(2 + side) * wm.nxy + p];
      us = wm_ustar_uvw(us, vel, w, nu, pp.temperature_ref, pp.grav_acc);
      wm.flux[(2 + side) * wm.nxy + p] = wm_flux(us, vel, ty, rdz, bottom);
    }
    if (scalar_points) {  // cell-centred velocity of the first cell
      const int k = bottom ? 1 : gp.nz;
      const real tx = (U[L(i, j, k)] + U[L(i - 1, j, k)]) / real(2);
      const real ty = (V[L(i, j, k)] + V[L(i, j - 1, k)]) / real(2);
      real& us = wm.ustar[(4 + side) * wm.nxy + p];
      us = wm_ustar_scalar(us, sqrt(tx * tx + ty * ty), w, nu, pp.temperature_ref);
    }
  }
  // The W component's wall flux is identically zero (its tangential stress has no z part).
}

// Wall model on the y walls (GetOutsideBoundariesWM_UVW, sides S and N) for the
// points (i, k), k = k0, k0 + dk, ...: the wall-tangential velocity has the x
// and z components; V (wall normal) gets u* but no flux.
__device__ void wall_model_y(const GridParams& gp, const PhysicsParams& pp, const real* __restrict__ U,
                             const real* __restrict__ W, const WallModel& wm, int i, int k0, int dk) {
  if (i > gp.nx) return;
  const Layout& L = gp.L;
  const real rdy = real(1) / gp.dy;
  const real nu = pp.nu_mol;
  for (int k = k0; k <= gp.nz; k += dk) {
    const int p = (i - 1) + (k - 1) * gp.nx;
    for (int side = 0; side < 2; ++side) {
      const bool south = side == 0;
      if (south ? !gp.wm_south : !gp.wm_north) continue;
      WallSide w;
      w.z0 = south ? pp.wm_z0_south : pp.wm_z0_north;
      w.tflux = 0;
      w.mo = false;
      if (i <= gp.Un[0] && k <= gp.Un[2]) {  // U point (local_velocity, component 1)
        const int j = south ? 1 : gp.Un[1];
        const real tx = U[L(i, j, k)];
        const real tz = (W[L(i + 1, j, k)] + W[L(i, j, k)] + W[L(i + 1, j, k - 1)] + W[L(i, j, k - 1)]) / real(4);
        const real vel = sqrt(tx * tx + tz * tz);
        w.dist = south ? pp.wm_dist_uw_south : pp.wm_dist_uw_north;
        real& us = wm.ustar_y[(0 + side) * wm.nxz + p];
        us = wm_ustar_uvw(us, vel, w, nu, pp.temperature_ref, pp.grav_acc);
        wm.flux_y[(0 + side) * wm.nxz + p] = wm_flux(us, vel, tx, rdy, south);
      }
      if (i <= gp.Vn[0] && k <= gp.Vn[2]) {  // V point (component 2): u* only
        const int j = south ? 1 : gp.Vn[1];
        const real tx = (U[L(i, j + 1, k)] + U[L(i, j, k)] + U[L(i - 1, j + 1, k)] + U[L(i - 1, j, k)]) / real(4);
        const real tz = (W[L(i, j + 1, k)] + W[L(i, j, k)] + W[L(i, j + 1, k - 1)] + W[L(i, j, k - 1)]) / real(4);
        const real vel = sqrt(tx * tx + tz * tz);
        w.dist = south ? pp.wm_dist_v_south : pp.wm_dist_v_north;
        real& us = wm.ustar_y[(2 + side) * wm.nxz + p];
        us = wm_ustar_uvw(us, vel, w, nu, pp.temperature_ref, pp.grav_acc);
      }
      if (i <= gp.Wn[0] && k <= gp.Wn[2]) {  // W point (component 3)
        const int j = south ? 1 : gp.Wn[1];
        const real tx = (U[L(i, j, k + 1)] + U[L(i, j, k)] + U[L(i - 1, j, k + 1)] + U[L(i - 1, j, k)]) / real(4);
        const real tz = W[L(i, j, k)];
        const real vel = sqrt(tx * tx + tz * tz);
        w.dist = south ? pp.wm_dist_uw_south : pp.wm_dist_uw_north;
        real& us = wm.ustar_y[(4 + side) * wm.nxz + p];
        us = wm_ustar_uvw(us, vel, w, nu, pp.temperature_ref, pp.grav_acc);
        wm.flux_y[(4 + side) * wm.nxz + p] = wm_flux(us, vel, tz, rdy, south);
      }
    }
  }
}

// ============================================================================
// Fused stage prologue: everything that only needs the stage-start velocity.
// Blocks have uniform roles (selected by blockIdx.z, in this order):
//   1 slice       wall model on the z walls (one block per (i,j) tile)
//   nz slices     subgrid viscosity (+ diffusivity, + time-step length in stage 1)
//   3nz slices    advection tendency of component z%3 in plane z/3+1 (components
//                 of one plane are adjacent so their U,V,W loads share the cache)
// ============================================================================
enum PrologueRole : int {
  kRoleAdvection = 1,
  kRoleViscosity = 2,
  kRoleWallModel = 4,
  kRoleTimeStep = 8,
  kRoleScalarWall = 16,  // u* of the scalar wall points
};

// OB: obstacles (the near-solid form of CD4div needs the point types)
template <int Sgs, int Adv, bool OB>
__global__ void stage_prologue_kernel(GridParams gp, PhysicsParams pp, const real* __restrict__ U,
                                      const real* __restrict__ V, const real* __restrict__ W, real* __restrict__ AU,
                                      real* __restrict__ AV, real* __restrict__ AW, real* __restrict__ nu,
                                      real* __restrict__ tdiff, WallModel wm, int roles, StepState* st) {
  if (!st->active) return;
  const int nz = gp.nz;
  int z = blockIdx.z;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const Layout& L = gp.L;
  // wall-model blocks first: their iterative solves have the longest latency
  if (roles & kRoleWallModel) {
    if (z == 0) {
      wall_model_point(gp, pp, U, V, wm, i, j, (roles & kRoleScalarWall) != 0);
      if (gp.wm_south || gp.wm_north) wall_model_y(gp, pp, U, W, wm, i, j, gridDim.y * blockDim.y);
      return;
    }
    z -= 1;
  }
  if (roles & kRoleViscosity) {
    if (z < nz) {
      const int k = z + 1;
      const bool in = i <= gp.nx && j <= gp.ny;
      if (in) {
        const real v = subgrid_viscosity<Sgs>(gp, pp, U, V, W, i, j, k);
        store_with_ghosts(nu, L, gp.ghost_nu, i, j, k, v);
        // ComputeTDiff (or the diffusivity SGS_Sigma_stability sets itself); BoundViscosity(TDiff)
        if (tdiff) {
          const real td = pp.nu_mol > 0 ? (v - pp.nu_mol) / pp.pr_sgs + pp.diff_mol : v / pp.pr_sgs;
          store_with_ghosts(tdiff, L, gp.ghost_nu, i, j, k, td);
        }
      }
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
    // outputs get BoundUVW(regime=2) ghosts, needed by the explicit filter
    if (comp == 0) {
      if (inside(i, j, k, gp.Un))
        store_with_ghosts(AU, L, gp.ghost_vel[0], i, j, k,
                          advection_tendency<Adv, 0>(gp, u, v, w, i, j, k, OB ? pp.adv_type[0][L(i, j, k)] : 0));
    } else if (comp == 1) {
      if (inside(i, j, k, gp.Vn))
        store_with_ghosts(AV, L, gp.ghost_vel[1], i, j, k,
                          advection_tendency<Adv, 1>(gp, u, v, w, i, j, k, OB ? pp.adv_type[1][L(i, j, k)] : 0));
    } else {
      if (inside(i, j, k, gp.Wn))
        store_with_ghosts(AW, L, gp.ghost_vel[2], i, j, k,
                          advection_tendency<Adv, 2>(gp, u, v, w, i, j, k, OB ? pp.adv_type[2][L(i, j, k)] : 0));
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
  // c - 3 >= 0 and c + 3 < FY + 2 FH, as the block has FY rows
  // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound): the analyzer does not know blockDim.y == FY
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
  const real* __restrict__ temperature;  // scalars at the stage start (buoyancy)
  const real* __restrict__ moisture;
  const real* __restrict__ adv[3]; // advection tendency (ghosts)
  const real* __restrict__ advf[3];// xy-filtered advection tendency
  const real* __restrict__ nu;
  const real* __restrict__ pr;
  const real* __restrict__ wm_flux;
  const real* __restrict__ wm_flux_y;  // y walls (planes of nx*nz)
  int nxz;
  const int* __restrict__ wall_map[3];  // general wall-model points (obstacles), see ObstacleDev
  const WallRec* __restrict__ wall_rec;
  const real* __restrict__ wall_flux;
  real* __restrict__ tend[3];
  real* __restrict__ out[3];
};

// One momentum component C at one point. Everything component dependent is
// resolved at compile time, so each thread issues one burst of independent loads.
// Buoy: buoyancy mode (PhysicsParams::buoyancy), Prof: pressure-gradient profiles.
// YW: wall model on y walls; OB: general wall-model points (obstacles). All are
// template parameters so that cases without them keep the lean kernel.
template <int C, int Buoy, bool Prof, bool YW, bool OB>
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
  real T = [&] {
    if (!pp.filter) return p.adv[C][id];
    const real* __restrict__ Fxy = p.advf[C];
    const real* __restrict__ A = p.adv[C];
    const Acc FX(Fxy, L, i, j, k), AA(A, L, i, j, k);
    const auto src = [&](int kk) { return (kk >= 1 && kk <= n[2]) ? FX(i, j, kk) : AA(i, j, kk); };
    return filt7(src(k - 3), src(k - 1), src(k), src(k + 1), src(k + 3));
  }();
  if (C == 0 && pp.coriolis != 0) {
    const Acc V(p.u[1], L, i, j, k);
    T = T + pp.coriolis * (V(i, j - 1, k) + V(i + 1, j - 1, k) + V(i, j, k) + V(i + 1, j, k)) / real(4);
  }
  if (C == 1 && pp.coriolis != 0) {
    const Acc U(p.u[0], L, i, j, k);
    T = T - pp.coriolis * (U(i - 1, j, k) + U(i - 1, j + 1, k) + U(i, j, k) + U(i, j + 1, k)) / real(4);
  }
  // BuoyancyForce (2nd order). With moisture ELMM adds the two halves of the
  // interpolation in two passes over odd and even levels; the order is kept.
  if constexpr (C == 2 && Buoy > 0) {
    const real A = pp.grav_acc / pp.temperature_ref, A2 = A / real(2);
    const Acc TT(p.temperature, L, i, j, k);
    if constexpr (Buoy == 2) {
      const Acc QQ(p.moisture, L, i, j, k);
      const real tv0 = TT(i, j, k) * (real(1) + real(0.61) * QQ(i, j, k));
      const real tv1 = TT(i, j, k + 1) * (real(1) + real(0.61) * QQ(i, j, k + 1));
      if (k % 2 == 1) T = ((T + A2 * tv0) - A * pp.temperature_ref) + A2 * tv1;
      else T = ((T + A2 * tv1) + A2 * tv0) - A * pp.temperature_ref;
    } else {
      T = (T + A2 * (TT(i, j, k + 1) + TT(i, j, k))) - A * pp.temperature_ref;
    }
  }

  // general wall-model points of this point: bit d of `wmask` for direction d
  const int rec = OB ? p.wall_map[C][id] : -1;  // folded away without obstacles
  const WallRec wrec = rec >= 0 ? p.wall_rec[rec] : WallRec{};
  const int wmask = rec >= 0 ? wrec.mask : 0;

  // diffusion (MomentumDiffusion_nobranch_2ord); the viscosity is interpolated
  // to the faces of the staggered control volume of component C
  const real f0 = FF(i, j, k);
  // x faces
  const bool sxp = (wmask & 2) != 0, sxm = (wmask & 1) != 0;
  if (C == 0) {
    if (!sxp) T = T + NU(i + 1, j, k) * (FF(i + 1, j, k) - f0) * rdx2;
    if (!sxm) T = T - NU(i, j, k) * (f0 - FF(i - 1, j, k)) * rdx2;
  } else if (C == 1) {
    if (!sxp)
      T = T +
          q * (NU(i + 1, j + 1, k) + NU(i + 1, j, k) + NU(i, j + 1, k) + NU(i, j, k)) * (FF(i + 1, j, k) - f0) * rdx2;
    if (!sxm)
      T = T -
          q * (NU(i, j + 1, k) + NU(i, j, k) + NU(i - 1, j + 1, k) + NU(i - 1, j, k)) * (f0 - FF(i - 1, j, k)) * rdx2;
  } else {
    if (!sxp)
      T = T +
          q * (NU(i + 1, j, k + 1) + NU(i + 1, j, k) + NU(i, j, k + 1) + NU(i, j, k)) * (FF(i + 1, j, k) - f0) * rdx2;
    if (!sxm)
      T = T -
          q * (NU(i, j, k + 1) + NU(i, j, k) + NU(i - 1, j, k + 1) + NU(i - 1, j, k)) * (f0 - FF(i - 1, j, k)) * rdx2;
  }
  // y faces; with walls in y the wall-model faces are skipped like the z ones below
  const bool wm_n = (YW && gp.wm_north && j == n[1]) || (wmask & 8) != 0;
  const bool wm_s = (YW && gp.wm_south && j == 1) || (wmask & 4) != 0;
  if (C == 0) {
    if (!wm_n)
      T = T +
          q * (NU(i + 1, j + 1, k) + NU(i + 1, j, k) + NU(i, j + 1, k) + NU(i, j, k)) * (FF(i, j + 1, k) - f0) * rdy2;
    if (!wm_s)
      T = T -
          q * (NU(i + 1, j, k) + NU(i + 1, j - 1, k) + NU(i, j, k) + NU(i, j - 1, k)) * (f0 - FF(i, j - 1, k)) * rdy2;
  } else if (C == 1) {
    if (!wm_n) T = T + NU(i, j + 1, k) * (FF(i, j + 1, k) - f0) * rdy2;
    if (!wm_s) T = T - NU(i, j, k) * (f0 - FF(i, j - 1, k)) * rdy2;
  } else {
    if (!wm_n)
      T = T +
          q * (NU(i, j + 1, k + 1) + NU(i, j, k + 1) + NU(i, j + 1, k) + NU(i, j, k)) * (FF(i, j + 1, k) - f0) * rdy2;
    if (!wm_s)
      T = T -
          q * (NU(i, j, k + 1) + NU(i, j - 1, k + 1) + NU(i, j, k) + NU(i, j - 1, k)) * (f0 - FF(i, j - 1, k)) * rdy2;
  }
  // z faces; on wall-model faces the viscous flux is replaced by the wall stress
  // (wmfluxes-nobranch-*-inc.f90). For W the wall-model flux is zero.
  const bool wm_top = (gp.wm_top && k == n[2]) || (wmask & 32) != 0;
  const bool wm_bot = (gp.wm_bottom && k == 1) || (wmask & 16) != 0;
  if (!wm_top) {
    if (C == 0)
      T = T +
          q * (NU(i + 1, j, k + 1) + NU(i + 1, j, k) + NU(i, j, k + 1) + NU(i, j, k)) * (FF(i, j, k + 1) - f0) * rdz2;
    else if (C == 1)
      T = T +
          q * (NU(i, j + 1, k + 1) + NU(i, j + 1, k) + NU(i, j, k + 1) + NU(i, j, k)) * (FF(i, j, k + 1) - f0) * rdz2;
    else T = T + NU(i, j, k + 1) * (FF(i, j, k + 1) - f0) * rdz2;
  }
  if (!wm_bot) {
    if (C == 0)
      T = T -
          q * (NU(i + 1, j, k) + NU(i + 1, j, k - 1) + NU(i, j, k) + NU(i, j, k - 1)) * (f0 - FF(i, j, k - 1)) * rdz2;
    else if (C == 1)
      T = T -
          q * (NU(i, j + 1, k) + NU(i, j + 1, k - 1) + NU(i, j, k) + NU(i, j, k - 1)) * (f0 - FF(i, j, k - 1)) * rdz2;
    else T = T - NU(i, j, k) * (f0 - FF(i, j, k - 1)) * rdz2;
  }
  // wall stresses in ELMM's order (-x, +x, -y, +y, -z, +z)
  if constexpr (OB) {
#pragma unroll
    for (int d = 0; d < 6; ++d)
      if (wmask & (1 << d)) {
        const real f = p.wall_flux[wrec.pt[d]];
        T = d % 2 == 0 ? T + f : T - f;
      }
  }
  // the plane-based wall models (without obstacles): y walls, then z walls; V's y-wall flux is zero
  if (YW && C != 1) {
    const int wp = (i - 1) + (k - 1) * gp.nx;
    if (wm_s) T = T + p.wm_flux_y[(2 * C + 0) * p.nxz + wp];
    if (wm_n) T = T - p.wm_flux_y[(2 * C + 1) * p.nxz + wp];
  }
  if (!OB && C < 2) {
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
    u2 = u2 + -coef * (Prof && pp.pr_grad_profile_x ? pp.pr_grad_profile_x[k - 1] : pp.pr_grad_x);
    u2 = u2 + Ac * (PR(i + 1, j, k) - PR(i, j, k));
  } else if (C == 1) {
    u2 = u2 + -coef * (Prof && pp.pr_grad_profile_y ? pp.pr_grad_profile_y[k - 1] : pp.pr_grad_y);
    u2 = u2 + Ac * (PR(i, j + 1, k) - PR(i, j, k));
  } else {
    u2 = u2 + Ac * (PR(i, j, k + 1) - PR(i, j, k));
  }
  u2 = u2 + f0;
  store_with_ghosts(p.out[C], L, gp.ghost_vel[C], i, j, k, u2);  // + BoundUVW(U2)
}

// grid.z = 3 * nz: blocks are component-uniform
template <int Buoy, bool Prof, bool YW, bool OB>
__global__ void momentum_kernel(GridParams gp, PhysicsParams pp, MomentumPtrs p, int stage, const StepState* st,
                                int nxy) {
  if (!st->active) return;
  const int comp = blockIdx.z % 3;  // components of one plane are adjacent (shared nu/Pr loads)
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z / 3 + 1;
  const real dt = st->dt;
  if (comp == 0) momentum_point<0, Buoy, Prof, YW, OB>(gp, pp, p, i, j, k, stage, dt, nxy);
  else if (comp == 1) momentum_point<1, Buoy, Prof, YW, OB>(gp, pp, p, i, j, k, stage, dt, nxy);
  else momentum_point<2, Buoy, Prof, YW, OB>(gp, pp, p, i, j, k, stage, dt, nxy);
}

}  // namespace

// ============================================================================
// Launchers
// ============================================================================
namespace {
template <int Sgs, int Adv, bool OB = false>
void prologue(dim3 g, dim3 b, cudaStream_t s, const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv, real* nu,
              real* tdiff, const WallModel& wm, int roles, StepState* st) {
  stage_prologue_kernel<Sgs, Adv, OB>
      <<<g, b, 0, s>>>(gp, pp, u.u, u.v, u.w, adv.u, adv.v, adv.w, nu, tdiff, wm, roles, st);
}
template <int Sgs>
void prologue_adv(dim3 g, dim3 b, cudaStream_t s, const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv,
                  real* nu, real* tdiff, const WallModel& wm, int roles, StepState* st) {
  switch (pp.advection) {
    case 0: prologue<Sgs, 0>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 2: prologue<Sgs, 2>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 4:  // only CD4div has a different form next to obstacles
      if (pp.adv_type[0]) prologue<Sgs, 4, true>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st);
      else prologue<Sgs, 4>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st);
      break;
    case 5: prologue<Sgs, 5>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 6: prologue<Sgs, 6>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    default: throw std::runtime_error("unsupported advection method");
  }
}
}  // namespace

void launch_stage_prologue(const GridParams& gp, const PhysicsParams& pp, CVel u, Vel adv, real* nu, real* tdiff,
                           WallModel wm, bool advection, bool time_step, StepState* st, cudaStream_t s) {
  int roles = kRoleViscosity | (advection ? kRoleAdvection : 0) | (time_step ? kRoleTimeStep : 0);
  const bool any_wm = gp.wm_bottom || gp.wm_top || gp.wm_south || gp.wm_north;
  if (any_wm) roles |= kRoleWallModel;
  if ((gp.wm_bottom || gp.wm_top) && pp.scalar_wall) roles |= kRoleScalarWall;
  // advection: 3 planes per level, viscosity: 1, wall model: 1 more block (core/launch_limits.hpp)
  static_assert(3 + 1 == kProloguePlanesPerLevel);
  const int zb = (advection ? 3 * gp.nz : 0) + gp.nz + (any_wm ? 1 : 0);
  const dim3 b(32, 8, 1), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), zb);
  switch (pp.sgs) {
    case 0: prologue_adv<0>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 1: prologue_adv<1>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 2: prologue_adv<2>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 3: prologue_adv<3>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 4: prologue_adv<4>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 5: prologue_adv<5>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    case 6: prologue_adv<6>(g, b, s, gp, pp, u, adv, nu, tdiff, wm, roles, st); break;
    default: throw std::runtime_error("unsupported subgrid model");
  }
  cuda_check_launch();
}

void launch_filter_xy(const GridParams& gp, CVel adv, Vel filtered, const StepState* st, cudaStream_t s) {
  const dim3 grid(div_up(gp.nx, FX), div_up(gp.ny, FY), 3 * gp.nz);
  filter_xy_kernel<<<grid, dim3(FX, FY), 0, s>>>(gp, adv.u, adv.v, adv.w, filtered.u, filtered.v, filtered.w, st);
  cuda_check_launch();
}

void launch_momentum(const GridParams& gp, const PhysicsParams& pp, const MomentumArgs& a, int stage,
                     const StepState* st, cudaStream_t s) {
  MomentumPtrs p{.u = {a.u.u, a.u.v, a.u.w},
                 .temperature = a.temperature,
                 .moisture = a.moisture,
                 .adv = {a.adv.u, a.adv.v, a.adv.w},
                 .advf = {a.adv_xy.u, a.adv_xy.v, a.adv_xy.w},
                 .nu = a.nu,
                 .pr = a.pr,
                 .wm_flux = a.wm.flux,
                 .wm_flux_y = a.wm.flux_y,
                 .nxz = a.wm.nxz,
                 .wall_map = {nullptr, nullptr, nullptr},
                 .wall_rec = nullptr,
                 .wall_flux = nullptr,
                 .tend = {a.tend.u, a.tend.v, a.tend.w},
                 .out = {a.u_new.u, a.u_new.v, a.u_new.w}};
  const bool ob = a.ob && a.ob->enabled;
  if (ob) {
    for (int c = 0; c < 3; ++c) p.wall_map[c] = a.ob->wall_map[c];
    p.wall_rec = a.ob->wall_rec;
    p.wall_flux = a.ob->wall_flux;
  }
  const dim3 b(32, 8, 1), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), 3 * gp.nz);
  const bool prof = pp.pr_grad_profile_x || pp.pr_grad_profile_y;
  const auto launch = [&](auto kernel) { kernel<<<g, b, 0, s>>>(gp, pp, p, stage, st, a.wm.nxy); };
  if (ob) {  // obstacles or general walls: all wall-model points are general ones
    switch (pp.buoyancy * 2 + int(prof)) {
      case 0: launch(momentum_kernel<0, false, false, true>); break;
      case 1: launch(momentum_kernel<0, true, false, true>); break;
      case 2: launch(momentum_kernel<1, false, false, true>); break;
      case 3: launch(momentum_kernel<1, true, false, true>); break;
      case 4: launch(momentum_kernel<2, false, false, true>); break;
      default: launch(momentum_kernel<2, true, false, true>); break;
    }
  } else if (gp.wm_south || gp.wm_north) {  // y walls are rejected with scalars, so no buoyancy here
    if (pp.buoyancy) throw std::runtime_error("buoyancy with walls in y is not supported");
    if (prof) launch(momentum_kernel<0, true, true, false>);
    else launch(momentum_kernel<0, false, true, false>);
  } else {
    switch (pp.buoyancy * 2 + int(prof)) {
      case 0: launch(momentum_kernel<0, false, false, false>); break;
      case 1: launch(momentum_kernel<0, true, false, false>); break;
      case 2: launch(momentum_kernel<1, false, false, false>); break;
      case 3: launch(momentum_kernel<1, true, false, false>); break;
      case 4: launch(momentum_kernel<2, false, false, false>); break;
      default: launch(momentum_kernel<2, true, false, false>); break;
    }
  }
  cuda_check_launch();
}

}  // namespace elmm
