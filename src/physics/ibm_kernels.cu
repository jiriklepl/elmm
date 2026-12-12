// Immersed boundaries of solid obstacles (immersedboundary.f90, tsteps.f90):
//   IBMomentum / NullInterior: velocity of the forcing points from their
//   interpolation stencils, zero inside the solids;
//   the viscosity of solid cells next to the fluid (TIBPoint_Viscosity);
//   ComputeUVWFluxesWM for wall-model points of any orientation.

#include <cfloat>

#include "core/cuda_utils.hpp"
#include "physics/kernels.hpp"
#include "physics/wall_functions.cuh"

namespace elmm {

namespace {

__device__ __forceinline__ real interpolate(const IBPointDev& p, const real* __restrict__ F) {
  real v = 0;  // TIBPoint_Interpolate
  for (int m = 0; m < p.n; ++m) v = v + p.coef[m] * F[p.src[m]];
  return v;
}

// The stencils only read fluid points, which this kernel never writes.
__global__ void ib_apply_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                                const IBPointDev* __restrict__ pts, int n, const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const IBPointDev p = pts[t];
  const Layout& L = gp.L;
  if (p.comp == 0) store_with_ghosts(U, L, gp.ghost_vel[0], p.i, p.j, p.k, interpolate(p, U));
  else if (p.comp == 1) store_with_ghosts(V, L, gp.ghost_vel[1], p.i, p.j, p.k, interpolate(p, V));
  else store_with_ghosts(W, L, gp.ghost_vel[2], p.i, p.j, p.k, interpolate(p, W));
}

// ELMM updates these points one after another in place, and a few stencils read
// other such points. The points are grouped in dependency levels (host side), so
// that processing the levels in order reproduces the sequential loop. One block.
__global__ void ib_viscosity_kernel(real* __restrict__ nu, ObstacleDev ob, const StepState* st) {
  if (!st->active) return;
  for (int l = 0; l < ob.n_scalfl_levels; ++l) {
    const int b = ob.scalfl_off[l], e = ob.scalfl_off[l + 1];
    for (int t = b + int(threadIdx.x); t < e; t += int(blockDim.x)) {
      const IBPointDev p = ob.scalfl[t];
      nu[p.id] = interpolate(p, nu);
    }
    __syncthreads();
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

// ComputeUVWFluxesWM (smooth or rough walls, no buoyancy): u* from the velocity
// tangential to the wall (vel_and_dist) and the signed flux of the component.
__global__ void wall_points_kernel(GridParams gp, PhysicsParams pp, const real* __restrict__ U,
                                   const real* __restrict__ V, const real* __restrict__ W, ObstacleDev ob,
                                   const StepState* st) {
  if (!st->active) return;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ob.n_wall) return;
  const WallPointDev w = ob.wall[t];
  real vel[3];
  local_velocity(gp.L, U, V, W, w.comp, w.i, w.j, w.k, vel);
  const real d0 = w.dist[0], d1 = w.dist[1], d2 = w.dist[2];
  const real dist = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  const real dot = (vel[0] * d0 + vel[1] * d1) + vel[2] * d2;
  const real dd = dist * dist;
  const real tan[3] = {vel[0] - dot * d0 / dd, vel[1] - dot * d1 / dd, vel[2] - dot * d2 / dd};
  const real mag = sqrt(tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]);
  WallSide side;
  side.dist = dist;
  side.z0 = w.z0;
  side.tflux = 0;
  side.mo = false;
  real us = wm_ustar_uvw(ob.wall_ustar[t], mag, side, pp.nu_mol, pp.temperature_ref, pp.grav_acc);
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

void launch_ib_apply(const GridParams& gp, Vel u, const ObstacleDev& ob, bool with_nulled, const StepState* st,
                     cudaStream_t s) {
  const int n = with_nulled ? ob.n_ib_all : ob.n_ib;
  if (n == 0) return;
  ib_apply_kernel<<<div_up(n, 128), 128, 0, s>>>(gp, u.u, u.v, u.w, ob.ib, n, st);
  CUDA_CHECK_LAUNCH();
}

void launch_ib_viscosity(const GridParams&, real* nu, const ObstacleDev& ob, const StepState* st, cudaStream_t s) {
  if (ob.n_scalfl_levels == 0) return;
  ib_viscosity_kernel<<<1, 1024, 0, s>>>(nu, ob, st);
  CUDA_CHECK_LAUNCH();
}

void launch_wall_points(const GridParams& gp, const PhysicsParams& pp, CVel u, const ObstacleDev& ob,
                        const StepState* st, cudaStream_t s) {
  if (ob.n_wall == 0) return;
  wall_points_kernel<<<div_up(ob.n_wall, 128), 128, 0, s>>>(gp, pp, u.u, u.v, u.w, ob, st);
  CUDA_CHECK_LAUNCH();
}

}  // namespace elmm
