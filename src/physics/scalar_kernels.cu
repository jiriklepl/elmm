// Transport of temperature and moisture (scalars.f90 ScalarRK3):
//   ghost cells (scalarboundaries.f90 CommonBase), advection with the kappa
//   scheme and flux limiter (scalar_advection.f90 KappaScalar, Hundsdorfer et
//   al. 1995), diffusion (scalar_diffusion.f90 ScalarDiffusion_nobranch), the
//   surface fluxes of the wall-model points and the low-storage RK3 update.

#include "core/cuda_utils.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"
#include "physics/stencil.cuh"

namespace elmm {

namespace {

__device__ __forceinline__ int periodic_index(int i, int n) { return i < 1 ? i + n : (i > n ? i - n : i); }

// Ghost value of a scalar column at ghost level `m` (1..3) beyond the side.
// `a1..a3` are the first three interior values counted from the side, `td`
// the mean diffusivity across the boundary face.
__device__ __forceinline__ real scalar_ghost(const ScalarSide& s, bool bottom, int m, real a1, real a2, real a3,
                                             real td) {
  const real am = m == 1 ? a1 : (m == 2 ? a2 : a3);
  switch (s.type) {
    case 4:  // Dirichlet: reflection about the side value
      return s.value - (am - s.value);
    case 5: {  // Neumann
      const real d = m == 1 ? s.d[0] : (m == 2 ? s.d[1] : s.d[2]);
      return bottom ? a1 - s.value * d : a1 + s.value * d;
    }
    case 6: {  // constant flux
      const real g0 = bottom ? a1 + s.value * s.d[0] / td : a1 - s.value * s.d[0] / td;
      return g0 - real(m - 1) * (a1 - g0);
    }
    default:  // zero-gradient mirror
      return am;
  }
}

// One scalar of a ScalarFields, selected without runtime indexing of the
// kernel parameters (which would copy them to local memory).
struct ScalarOne {
  real* in;
  real* out;
  real* tend;
  ScalarSide bottom, top;
  real* flux_profile;  // this scalar's level sums, or nullptr
};

ScalarOne select_scalar(const ScalarFields& sf, int c, int nlev) {
  return {sf.in[c], sf.out[c], sf.tend[c], sf.bottom[c], sf.top[c],
          sf.flux_profile ? sf.flux_profile + c * nlev : nullptr};
}

// Fills all ghost cells of a scalar: periodic in x and y, the z rules of
// CommonBase on the bottom and top. One thread per padded (x, y) column.
__global__ void scalar_bounds_kernel(GridParams gp, ScalarOne sc, const real* __restrict__ tdiff,
                                     const StepState* st) {
  if (!st->active) return;
  const Layout& L = gp.L;
  const int ii = blockIdx.x * blockDim.x + threadIdx.x, jj = blockIdx.y * blockDim.y + threadIdx.y;
  if (ii >= L.ext_x() || jj >= L.ext_y()) return;
  const int i = ii + 1 - L.g, j = jj + 1 - L.g;
  const int si = periodic_index(i, gp.nx), sj = periodic_index(j, gp.ny);
  const bool interior_column = si == i && sj == j;
  const int nz = gp.nz;
  real* f = sc.in;
  if (!interior_column)
    for (int k = 1; k <= nz; ++k) f[L(i, j, k)] = f[L(si, sj, k)];
  const real b1 = f[L(si, sj, 1)], b2 = f[L(si, sj, 2)], b3 = f[L(si, sj, 3)];
  const real t1 = f[L(si, sj, nz)], t2 = f[L(si, sj, nz - 1)], t3 = f[L(si, sj, nz - 2)];
  const real tdb = tdiff ? (tdiff[L(si, sj, 1)] + tdiff[L(si, sj, 0)]) / real(2) : real(1);
  const real tdt = tdiff ? (tdiff[L(si, sj, nz)] + tdiff[L(si, sj, nz + 1)]) / real(2) : real(1);
  for (int m = 1; m <= L.g; ++m) {
    f[L(i, j, 1 - m)] = scalar_ghost(sc.bottom, true, m, b1, b2, b3, tdb);
    f[L(i, j, nz + m)] = scalar_ghost(sc.top, false, m, t1, t2, t3, tdt);
  }
}

// FluxLimiter of KappaScalar
__device__ __forceinline__ real kappa_limiter(real r) {
  return fmax(real(0), fmin(real(2) * r, fmin(real(2), (real(1) + real(2) * r) / real(3))));
}

// Advective flux through the face between cells 0 and 1 (velocity u on the
// face), from the values at cells -1, 0, 1, 2 along the face normal.
__device__ __forceinline__ real kappa_flux(real u, real sm1, real s0, real s1, real s2) {
  const real eps = real(1e-8);
  real sr, sl;
  if (u > 0) {
    sr = s1 - s0;
    sl = s0 - sm1;
  } else {
    sr = s0 - s1;
    sl = s1 - s2;
  }
  const real sg = copysign(real(1), sl);
  const real slope = kappa_limiter((sr + eps * sg) / (sl + eps * sg));
  if (u > 0) return u * (s0 + (s0 - sm1) * slope / real(2));
  return u * (s1 + (s1 - s2) * slope / real(2));
}

// Sum of the advective z fluxes over the block, added to the profile of the
// scalar (face k; the first level also adds the bottom face 0). Called by all
// threads of the block.
__device__ void scalar_flux_profile(real* prof, int k, real fzp, real fzm) {
  const real sp = block_reduce_sum(fzp);
  const real sm = k == 1 ? block_reduce_sum(fzm) : real(0);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    atomicAdd(&prof[k], sp);
    if (k == 1) atomicAdd(&prof[0], sm);
  }
}

// One scalar at one interior cell: tendency and RK3 update.
__global__ void scalar_update_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                     const real* __restrict__ W, ScalarOne sc, const real* __restrict__ tdiff,
                                     int stage, const StepState* st) {
  if (!st->active) return;
  const int k = blockIdx.z + 1;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const bool profile = sc.flux_profile && stage == 3;
  if (i > gp.nx || j > gp.ny) {
    if (profile) scalar_flux_profile(sc.flux_profile, k, real(0), real(0));
    return;
  }
  const Layout& L = gp.L;
  const Acc S(sc.in, L, i, j, k), u(U, L, i, j, k), v(V, L, i, j, k), w(W, L, i, j, k);
  const real Ax = real(1) / gp.dx, Ay = real(1) / gp.dy, Az = real(1) / gp.dz;

  // KappaScalar: x faces, then y faces, then z faces (odd/even passes in z)
  real a = 0;
  a = a + Ax * kappa_flux(u(i - 1, j, k), S(i - 2, j, k), S(i - 1, j, k), S(i, j, k), S(i + 1, j, k));
  a = a - Ax * kappa_flux(u(i, j, k), S(i - 1, j, k), S(i, j, k), S(i + 1, j, k), S(i + 2, j, k));
  a = a + Ay * kappa_flux(v(i, j - 1, k), S(i, j - 2, k), S(i, j - 1, k), S(i, j, k), S(i, j + 1, k));
  a = a - Ay * kappa_flux(v(i, j, k), S(i, j - 1, k), S(i, j, k), S(i, j + 1, k), S(i, j + 2, k));
  const real fzm = kappa_flux(w(i, j, k - 1), S(i, j, k - 2), S(i, j, k - 1), S(i, j, k), S(i, j, k + 1));
  const real fzp = kappa_flux(w(i, j, k), S(i, j, k - 1), S(i, j, k), S(i, j, k + 1), S(i, j, k + 2));
  if (k % 2 == 0) a = (a - Az * fzp) + Az * fzm;  // face k is in the first (even) pass
  else a = (a + Az * fzm) - Az * fzp;
  // temperature_flux_profile of the last stage: face k from every cell, face 0 from the first level
  if (profile) scalar_flux_profile(sc.flux_profile, k, fzp, fzm);

  // ScalarDiffusion_nobranch
  if (tdiff) {
    const Acc D(tdiff, L, i, j, k);
    const real Dx = real(1) / (real(2) * gp.dx * gp.dx), Dy = real(1) / (real(2) * gp.dy * gp.dy),
               Dz = real(1) / (real(2) * gp.dz * gp.dz);
    const real s0 = S(i, j, k), d0 = D(i, j, k);
    a = a + (D(i + 1, j, k) + d0) * (S(i + 1, j, k) - s0) * Dx;
    a = a - (d0 + D(i - 1, j, k)) * (s0 - S(i - 1, j, k)) * Dx;
    a = a + (D(i, j + 1, k) + d0) * (S(i, j + 1, k) - s0) * Dy;
    a = a - (d0 + D(i, j - 1, k)) * (s0 - S(i, j - 1, k)) * Dy;
    a = a + (D(i, j, k + 1) + d0) * (S(i, j, k + 1) - s0) * Dz;
    a = a - (d0 + D(i, j, k - 1)) * (s0 - S(i, j, k - 1)) * Dz;
  }

  // TemperatureExtra / MoistureExtra: surface flux of the wall-model points and
  // the divergence correction (DivergenceWM, computed from the stage velocity)
  const bool wall = k == 1 ? sc.bottom.wall_points : (k == gp.nz && sc.top.wall_points);
  if (wall) {
    a = a + (k == 1 ? sc.bottom.wall_flux : sc.top.wall_flux);
    real div = 0;
    div = div + u(i, j, k) / gp.dx;
    div = div - u(i - 1, j, k) / gp.dx;
    div = div + v(i, j, k) / gp.dy;
    div = div - v(i, j - 1, k) / gp.dy;
    div = div + w(i, j, k) / gp.dz;
    div = div - w(i, j, k - 1) / gp.dz;
    a = a + div * S(i, j, k);
  }

  // RK3: Array2 = rho*dt*adv_old (stage > 1) + beta*dt*adv; Array = Array + Array2
  const real dt = st->dt;
  const int id = L(i, j, k);
  real s2 = stage > 1 ? sc.tend[id] * (rk_rho(stage) * dt) : real(0);
  s2 = s2 + a * (rk_beta(stage) * dt);
  if (stage < 3) sc.tend[id] = a;
  sc.out[id] = S(i, j, k) + s2;
}

}  // namespace

void launch_scalar_bounds(const GridParams& gp, const ScalarFields& sf, const StepState* st, cudaStream_t s) {
  const dim3 b(32, 8), g(div_up(gp.L.ext_x(), b.x), div_up(gp.L.ext_y(), b.y));
  for (int c = 0; c < sf.n; ++c) {
    scalar_bounds_kernel<<<g, b, 0, s>>>(gp, select_scalar(sf, c, gp.nz + 2), sf.tdiff, st);
    CUDA_CHECK_LAUNCH();
  }
}

void launch_scalar_update(const GridParams& gp, const PhysicsParams&, CVel u, const ScalarFields& sf, int stage,
                          const StepState* st, cudaStream_t s) {
  const dim3 b(32, 8), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), gp.nz);
  for (int c = 0; c < sf.n; ++c) {
    scalar_update_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, select_scalar(sf, c, gp.nz + 2), sf.tdiff, stage, st);
    CUDA_CHECK_LAUNCH();
  }
}

}  // namespace elmm
