// Transport of temperature and moisture (scalars.f90 ScalarRK3):
//   ghost cells (scalarboundaries.f90 CommonBase), advection with the kappa
//   scheme and flux limiter (scalar_advection.f90 KappaScalar, Hundsdorfer et
//   al. 1995), diffusion (scalar_diffusion.f90 ScalarDiffusion_nobranch), the
//   surface fluxes of the wall-model points and the low-storage RK3 update.

#include "core/cuda_utils.hpp"
#include "physics/kernels.hpp"
#include "physics/kappa.hpp"
#include "physics/reduce.cuh"
#include "physics/stencil.cuh"

namespace elmm {

namespace {

// Ghost value at ghost level `m` (1..3) beyond a side that is not periodic.
// `a1..a3` are the first three interior values counted from the side, `td`
// the diffusivity at the boundary face (read only for a constant flux).
template <class TD>
__device__ __forceinline__ real scalar_ghost(const ScalarSide& s, bool low, int m, real a1, real a2, real a3,
                                             TD td) {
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
  real* in;
  real* out;
  real* tend;
  ScalarSpec spec;
};

ScalarOne select_scalar(const ScalarFields& sf, int c) { return {sf.in[c], sf.out[c], sf.tend[c], sf.spec[c]}; }

// CommonBase fills the ghost cells in three passes: x (rows j = 1..ny,
// k = 1..nz), then y (from the x-pass values), then z (from both). Every
// ghost value is thus a function of interior values only, which lets each
// thread compute its cells without synchronisation.

// value after the x pass at (i, j, k); j and k interior
__device__ __forceinline__ real x_pass(const GridParams& gp, const ScalarOne& sc, const real* __restrict__ tdiff,
                                       int i, int j, int k) {
  const Layout& L = gp.L;
  const real* f = sc.in;
  const int nx = gp.nx;
  if (i >= 1 && i <= nx) return f[L(i, j, k)];
  if (i < 1) {
    if (sc.spec.west.type == 3) return f[L(i + nx, j, k)];
    return scalar_ghost(sc.spec.west, true, 1 - i, f[L(1, j, k)], f[L(2, j, k)], f[L(3, j, k)],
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
__global__ void scalar_bounds_kernel(GridParams gp, ScalarOne sc, const real* __restrict__ tdiff,
                                     const StepState* st) {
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
  const bool profile = sc.spec.flux_profile && stage == 3;
  if (i > gp.nx || j > gp.ny) {
    if (profile) scalar_flux_profile(sc.spec.flux_profile, k, real(0), real(0));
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
  if (profile) scalar_flux_profile(sc.spec.flux_profile, k, fzp, fzm);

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

  // ScalarVolumeSources: area sources in the first fluid cell above the floor
  if (k == 1 && sc.spec.area_source) a = a + sc.spec.area_source[(i - 1) + (j - 1) * gp.nx];

  // TemperatureExtra / MoistureExtra / ScalarExtra: surface flux of the wall-model
  // points and the divergence correction (DivergenceWM, from the stage velocity)
  const bool wall = k == 1 ? sc.spec.bottom.wall_points : (k == gp.nz && sc.spec.top.wall_points);
  if (wall) {
    a = a + (k == 1 ? sc.spec.bottom.wall_flux : sc.spec.top.wall_flux);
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
    scalar_bounds_kernel<<<g, b, 0, s>>>(gp, select_scalar(sf, c), sf.tdiff, st);
    CUDA_CHECK_LAUNCH();
  }
}

void launch_scalar_update(const GridParams& gp, const PhysicsParams&, CVel u, const ScalarFields& sf, int stage,
                          const StepState* st, cudaStream_t s) {
  const dim3 b(32, 8), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), gp.nz);
  for (int c = 0; c < sf.n; ++c) {
    scalar_update_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, select_scalar(sf, c), sf.tdiff, stage, st);
    CUDA_CHECK_LAUNCH();
  }
}

}  // namespace elmm
