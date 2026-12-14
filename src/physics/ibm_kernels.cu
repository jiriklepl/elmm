// Immersed boundaries of solid obstacles (immersedboundary.f90, tsteps.f90):
//   IBMomentum / NullInterior: velocity of the forcing points from their
//   interpolation stencils, zero inside the solids;
//   the viscosity of solid cells next to the fluid (TIBPoint_Viscosity);
//   ComputeUVWFluxesWM for wall-model points of any orientation.

#include <cfloat>
#include <cmath>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"
#include "physics/wall_functions.cuh"

namespace elmm {

namespace {

__device__ __forceinline__ real interpolate(const IBPointDev& p, const real* __restrict__ F) {
  real v = 0;  // TIBPoint_Interpolate
  for (int m = 0; m < p.n; ++m) v = v + p.coef[m] * F[p.src[m]];
  return v;
}

// NullInterior followed by BoundUVW: zero inside the solids, with the ghost images.
__global__ void ib_null_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                               const IBPointDev* __restrict__ pts, int n, const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const IBPointDev& p = pts[t];
  const Layout& L = gp.L;
  real* F = p.comp == 0 ? U : (p.comp == 1 ? V : W);
  store_with_ghosts(F, L, gp.ghost_vel[p.comp], p.i, p.j, p.k, real(0));
}

// IBMomentum gathers all the values before it writes any: with a body on a wall or across
// a periodic side, the stencils read ghost images of forcing points.
__global__ void ib_gather_kernel(const real* __restrict__ U, const real* __restrict__ V, const real* __restrict__ W,
                                 const IBPointDev* __restrict__ pts, real* __restrict__ val, int n,
                                 const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const IBPointDev p = pts[t];
  val[t] = interpolate(p, p.comp == 0 ? U : (p.comp == 1 ? V : W));
}

// The values of the forcing points and, with `ghosts`, the following BoundUVW.
__global__ void ib_write_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                                const IBPointDev* __restrict__ pts, const real* __restrict__ val, int n, bool ghosts,
                                const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const IBPointDev& p = pts[t];
  const Layout& L = gp.L;
  real* F = p.comp == 0 ? U : (p.comp == 1 ? V : W);
  if (ghosts) store_with_ghosts(F, L, gp.ghost_vel[p.comp], p.i, p.j, p.k, val[t]);
  else F[L(p.i, p.j, p.k)] = val[t];
}

// ELMM updates these points one after another in place, and a few stencils read
// other such points. The points are grouped in dependency levels (host side), so
// that processing the levels in order reproduces the sequential loop. One block.
// With `tdiff` (ComputeTDiff runs after this in ELMM, then BoundViscosity(TDiff)), the
// diffusivity of these cells follows from the new viscosity, with its ghost images.
__global__ void ib_viscosity_kernel(GridParams gp, PhysicsParams pp, real* __restrict__ nu, real* __restrict__ tdiff,
                                    ObstacleDev ob, const StepState* st) {
  if (!st->active) return;
  for (int l = 0; l < ob.n_scalfl_levels; ++l) {
    const int b = ob.scalfl_off[l], e = ob.scalfl_off[l + 1];
    for (int t = b + int(threadIdx.x); t < e; t += int(blockDim.x)) {
      const IBPointDev p = ob.scalfl[t];
      nu[p.id] = interpolate(p, nu);
    }
    __syncthreads();
  }
  if (!tdiff) return;
  for (int t = int(threadIdx.x); t < ob.scalfl_off[ob.n_scalfl_levels]; t += int(blockDim.x)) {
    const IBPointDev p = ob.scalfl[t];
    const real v = nu[p.id];
    const real td = pp.nu_mol > 0 ? (v - pp.nu_mol) / pp.pr_sgs + pp.diff_mol : v / pp.pr_sgs;
    store_with_ghosts(tdiff, gp.L, gp.ghost_nu, p.i, p.j, p.k, td);
  }
}

// local_velocity (wallmodels.f90): the velocity vector at a point of component c
__device__ __forceinline__ void local_velocity(const Layout& L, const real* __restrict__ U, const real* __restrict__ V,
                                               const real* __restrict__ W, int c, int i, int j, int k, real v[3]) {
  if (c == 0) {
    v[0] = U[L(i, j, k)];
    v[1] = (V[L(i + 1, j, k)] + V[L(i, j, k)] + V[L(i + 1, j - 1, k)] + V[L(i, j - 1, k)]) / real(4);
    v[2] = (W[L(i + 1, j, k)] + W[L(i, j, k)] + W[L(i + 1, j, k - 1)] + W[L(i, j, k - 1)]) / real(4);
  } else if (c == 1) {
    v[0] = (U[L(i, j + 1, k)] + U[L(i, j, k)] + U[L(i - 1, j + 1, k)] + U[L(i - 1, j, k)]) / real(4);
    v[1] = V[L(i, j, k)];
    v[2] = (W[L(i, j + 1, k)] + W[L(i, j, k)] + W[L(i, j + 1, k - 1)] + W[L(i, j, k - 1)]) / real(4);
  } else {
    v[0] = (U[L(i, j, k + 1)] + U[L(i, j, k)] + U[L(i - 1, j, k + 1)] + U[L(i - 1, j, k)]) / real(4);
    v[1] = (V[L(i, j, k + 1)] + V[L(i, j, k)] + V[L(i, j - 1, k + 1)] + V[L(i, j - 1, k)]) / real(4);
    v[2] = W[L(i, j, k)];
  }
}

// ComputeUVWFluxesWM: u* from the velocity tangential to the wall (vel_and_dist)
// and the signed flux of the component; for cells (comp 3), ComputeViscsWM's u*.
__global__ void wall_points_kernel(GridParams gp, PhysicsParams pp, const real* __restrict__ U,
                                   const real* __restrict__ V, const real* __restrict__ W, ObstacleDev ob,
                                   const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ob.n_wall) return;
  const WallPointDev w = ob.wall[t];
  real vel[3];
  if (w.comp < 3) {
    local_velocity(gp.L, U, V, W, w.comp, w.i, w.j, w.k, vel);
  } else {  // a cell (ComputeViscsWM)
    const Layout& L = gp.L;
    vel[0] = (U[L(w.i, w.j, w.k)] + U[L(w.i - 1, w.j, w.k)]) / real(2);
    vel[1] = (V[L(w.i, w.j, w.k)] + V[L(w.i, w.j - 1, w.k)]) / real(2);
    vel[2] = (W[L(w.i, w.j, w.k)] + W[L(w.i, w.j, w.k - 1)]) / real(2);
  }
  const real d0 = w.dist[0], d1 = w.dist[1], d2 = w.dist[2];
  const real dist = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  const real dot = (vel[0] * d0 + vel[1] * d1) + vel[2] * d2;
  const real dd = dist * dist;
  const real tan[3] = {vel[0] - dot * d0 / dd, vel[1] - dot * d1 / dd, vel[2] - dot * d2 / dd};
  const real mag = sqrt(tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]);
  WallSide side;
  side.dist = dist;
  side.z0 = w.z0;
  side.tflux = w.tflux;
  side.mo = pp.buoyancy > 0 && w.tflux > 0;
  if (w.comp == 3) {  // scalar wall point: u* only
    ob.wall_ustar[t] = wm_ustar_scalar(ob.wall_ustar[t], mag, side, pp.nu_mol, pp.temperature_ref, fabs(d2) / dist);
    return;
  }
  real const us = wm_ustar_uvw(ob.wall_ustar[t], mag, side, pp.nu_mol, pp.temperature_ref, pp.grav_acc);
  ob.wall_ustar[t] = us;
  const real eps = sqrt(sizeof(real) == 4 ? real(FLT_EPSILON) : real(DBL_EPSILON));
  real f = 0;
  if (mag > eps) {
    const real drec = w.dir < 2 ? real(1) / gp.dx : (w.dir < 4 ? real(1) / gp.dy : real(1) / gp.dz);
    const real tc = w.comp == 0 ? tan[0] : (w.comp == 1 ? tan[1] : tan[2]);
    f = (tc / mag) * (us * us) * drec;
    if (w.dir % 2 == 0) f = -f;  // MINUSX, MINUSY, MINUSZ are odd in ELMM's numbering
  }
  ob.wall_flux[t] = f;
}

}  // namespace

void launch_ib_null(const GridParams& gp, Vel u, const ObstacleDev& ob, const StepState* st, cudaStream_t s) {
  const int n = ob.n_ib_all - ob.n_ib;
  if (n <= 0) return;
  ib_null_kernel<<<div_up(n, 128), 128, 0, s>>>(gp, u.u, u.v, u.w, ob.ib + ob.n_ib, n, st);
  cuda_check_launch();
}

void launch_ib_apply(const GridParams& gp, Vel u, const ObstacleDev& ob, bool ghosts, const StepState* st,
                     cudaStream_t s) {
  if (ob.n_ib == 0) return;
  ib_gather_kernel<<<div_up(ob.n_ib, 128), 128, 0, s>>>(u.u, u.v, u.w, ob.ib, ob.ib_val, ob.n_ib, st);
  cuda_check_launch();
  ib_write_kernel<<<div_up(ob.n_ib, 128), 128, 0, s>>>(gp, u.u, u.v, u.w, ob.ib, ob.ib_val, ob.n_ib, ghosts, st);
  cuda_check_launch();
}

void launch_ib_viscosity(const GridParams& gp, const PhysicsParams& pp, real* nu, real* tdiff, const ObstacleDev& ob,
                         const StepState* st, cudaStream_t s) {
  if (ob.n_scalfl_levels == 0) return;
  ib_viscosity_kernel<<<1, 1024, 0, s>>>(gp, pp, nu, tdiff, ob, st);
  cuda_check_launch();
}

void launch_wall_points(const GridParams& gp, const PhysicsParams& pp, CVel u, const ObstacleDev& ob,
                        const StepState* st, cudaStream_t s) {
  if (ob.n_wall == 0) return;
  wall_points_kernel<<<div_up(ob.n_wall, 128), 128, 0, s>>>(gp, pp, u.u, u.v, u.w, ob, st);
  cuda_check_launch();
}

}  // namespace elmm
