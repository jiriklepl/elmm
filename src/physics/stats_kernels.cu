// Time statistics accumulated at the end of each step (outputs.f90 OutTStep):
// the velocity second moments and subgrid stresses (avg_UU_prime,
// AddSubgridStresses), the passive-scalar mean, variance and mean fluxes
// (scalars_avg, scalars_variance, AddScalarFluxes), and the volume integrals
// of the scalars (scalsum_time).

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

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

// UU_prime = UU_prime + U**2 * time_weight over the whole arrays
__global__ void moments_kernel(long n, const real* __restrict__ U, const real* __restrict__ V,
                               const real* __restrict__ W, real* __restrict__ uu, real* __restrict__ vv,
                               real* __restrict__ ww, const StepState* st) {
  if (!st->active) return;
  const real w = st->avg_weight;
  if (!(w > 0)) return;
  for (long id = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; id < n;
       id += static_cast<long>(gridDim.x) * blockDim.x) {
    uu[id] = uu[id] + U[id] * U[id] * w;
    vv[id] = vv[id] + V[id] * V[id] * w;
    ww[id] = ww[id] + W[id] * W[id] * w;
  }
}

// Cell-centred products and AddSubgridStresses, one thread per interior cell.
__global__ void stresses_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                const real* __restrict__ W, const real* __restrict__ nu, real nu_mol, StressStats ss,
                                const StepState* st) {
  if (!st->active) return;
  const real w = st->avg_weight;
  if (!(w > 0)) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z + 1;
  if (i > gp.nx || j > gp.ny) return;
  const Layout& L = gp.L;
  const Acc u(U, L, i, j, k), v(V, L, i, j, k), wv(W, L, i, j, k), n(nu, L, i, j, k);
  const int id = L(i, j, k);
  const real su = u(i - 1, j, k) + u(i, j, k), sv = v(i, j - 1, k) + v(i, j, k), sw = wv(i, j, k - 1) + wv(i, j, k);
  ss.uv[id] = ss.uv[id] + su * sv * w / real(4);
  ss.uw[id] = ss.uw[id] + su * sw * w / real(4);
  ss.vw[id] = ss.vw[id] + sv * sw * w / real(4);

  const real Ax = w / (real(2) * gp.dx), Ay = w / (real(2) * gp.dy), Az = w / (real(2) * gp.dz);
  const real Ax2 = w / (real(8) * gp.dx), Ay2 = w / (real(8) * gp.dy), Az2 = w / (real(8) * gp.dz);
  const real n0 = n(i, j, k) - nu_mol;
  if (i <= gp.Un[0] && j <= gp.Un[1] && k <= gp.Un[2])
    ss.uu_sgs[id] = ss.uu_sgs[id] + Ax * ((n(i + 1, j, k) - nu_mol) * (u(i + 1, j, k) - u(i, j, k)) +
                                          n0 * (u(i, j, k) - u(i - 1, j, k)));
  if (i <= gp.Vn[0] && j <= gp.Vn[1] && k <= gp.Vn[2])
    ss.vv_sgs[id] = ss.vv_sgs[id] + Ay * ((n(i, j + 1, k) - nu_mol) * (v(i, j + 1, k) - v(i, j, k)) +
                                          n0 * (v(i, j, k) - v(i, j - 1, k)));
  if (i <= gp.Wn[0] && j <= gp.Wn[1] && k <= gp.Wn[2])
    ss.ww_sgs[id] = ss.ww_sgs[id] + Az * ((n(i, j, k + 1) - nu_mol) * (wv(i, j, k + 1) - wv(i, j, k)) +
                                          n0 * (wv(i, j, k) - wv(i, j, k - 1)));
  ss.uv_sgs[id] = ss.uv_sgs[id] +
                  n0 * (Ay2 * (u(i, j + 1, k) + u(i - 1, j + 1, k) - u(i, j - 1, k) - u(i - 1, j - 1, k)) +
                        Ax2 * (v(i + 1, j, k) + v(i + 1, j - 1, k) - v(i - 1, j, k) - v(i - 1, j - 1, k)));
  ss.uw_sgs[id] = ss.uw_sgs[id] +
                  n0 * (Az2 * (u(i, j, k + 1) + u(i - 1, j, k + 1) - u(i, j, k - 1) - u(i - 1, j, k - 1)) +
                        Ax2 * (wv(i + 1, j, k) + wv(i + 1, j, k - 1) - wv(i - 1, j, k) - wv(i - 1, j, k - 1)));
  ss.vw_sgs[id] = ss.vw_sgs[id] +
                  n0 * (Az2 * (v(i, j, k + 1) + v(i, j - 1, k + 1) - v(i, j, k - 1) - v(i, j - 1, k - 1)) +
                        Ay2 * (wv(i, j + 1, k) + wv(i, j + 1, k - 1) - wv(i, j - 1, k) - wv(i, j - 1, k - 1)));
  const real q = n0 / ss.tke_width;
  ss.tke_sgs[id] = ss.tke_sgs[id] + w * (q * q);
}

// Scalar_avg = Scalar_avg + Scalar * time_weight, Scalar_variance + Scalar**2 * time_weight
__global__ void scalar_moments_kernel(long n, const real* __restrict__ S, real* __restrict__ avg,
                                      real* __restrict__ var, const StepState* st) {
  if (!st->active) return;
  const real w = st->avg_weight;
  if (!(w > 0)) return;
  for (long id = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; id < n;
       id += static_cast<long>(gridDim.x) * blockDim.x) {
    const real s = S[id];
    if (avg) avg[id] = avg[id] + s * w;
    if (var) var[id] = var[id] + s * s * w;
  }
}

// AddScalarAdvVector then AddScalarDiffVector on the faces i, j, k of cell (i, j, k).
__global__ void scalar_fluxes_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                     const real* __restrict__ W, const real* __restrict__ tdiff,
                                     const real* __restrict__ S, real* __restrict__ fu, real* __restrict__ fv,
                                     real* __restrict__ fw, const StepState* st) {
  if (!st->active) return;
  const real w = st->avg_weight;
  if (!(w > 0)) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z + 1;
  const Layout& L = gp.L;
  const Acc s(S, L, i, j, k), d(tdiff, L, i, j, k);
  const int id = L(i, j, k);
  if (i <= gp.Un[0] && j <= gp.Un[1] && k <= gp.Un[2]) {
    const real x = fu[id] + kappa_flux(w * U[id], s(i - 1, j, k), s(i, j, k), s(i + 1, j, k), s(i + 2, j, k));
    fu[id] = x + w * (d(i + 1, j, k) + d(i, j, k)) * (s(i + 1, j, k) - s(i, j, k)) * (real(1) / (real(2) * gp.dx));
  }
  if (i <= gp.Vn[0] && j <= gp.Vn[1] && k <= gp.Vn[2]) {
    const real x = fv[id] + kappa_flux(w * V[id], s(i, j - 1, k), s(i, j, k), s(i, j + 1, k), s(i, j + 2, k));
    fv[id] = x + w * (d(i, j + 1, k) + d(i, j, k)) * (s(i, j + 1, k) - s(i, j, k)) * (real(1) / (real(2) * gp.dy));
  }
  if (i <= gp.Wn[0] && j <= gp.Wn[1] && k <= gp.Wn[2]) {
    const real x = fw[id] + kappa_flux(w * W[id], s(i, j, k - 1), s(i, j, k), s(i, j, k + 1), s(i, j, k + 2));
    fw[id] = x + w * (d(i, j, k + 1) + d(i, j, k)) * (s(i, j, k + 1) - s(i, j, k)) * (real(1) / (real(2) * gp.dz));
  }
}

// Volume integral of one scalar: partial sums of kScalarSumBlocks blocks.
__global__ void scalar_sum_partial_kernel(GridParams gp, const real* __restrict__ S, real* __restrict__ partial,
                                          const StepState* st) {
  if (!st->active) return;
  const long n = long(gp.nx) * gp.ny * gp.nz;
  real acc = 0;
  for (long t = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; t < n;
       t += static_cast<long>(gridDim.x) * blockDim.x) {
    const int i = int(t % gp.nx) + 1, j = int((t / gp.nx) % gp.ny) + 1, k = int(t / (long(gp.nx) * gp.ny)) + 1;
    acc += S[gp.L(i, j, k)] * gp.dx * gp.dy * gp.dz;
  }
  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

// One block per scalar: the sum of the partial sums into the ring slot of the step.
__global__ void scalar_sum_final_kernel(const real* __restrict__ partial, int n_scalars, real* __restrict__ ring,
                                        int ts_capacity, const StepState* st) {
  if (!st->active) return;
  const int c = blockIdx.x;
  real acc = threadIdx.x < kScalarSumBlocks ? partial[c * kScalarSumBlocks + threadIdx.x] : real(0);
  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) ring[((st->ts_count - 1) % ts_capacity) * n_scalars + c] = acc;
}

}  // namespace

void launch_accumulate_stresses(const GridParams& gp, CVel u, const real* nu, real nu_mol, const StressStats& ss,
                                const StepState* st, cudaStream_t s) {
  const int b = 256;
  const int g = std::min(div_up(gp.L.size, b), 4096);
  moments_kernel<<<g, b, 0, s>>>(gp.L.size, u.u, u.v, u.w, ss.uu, ss.vv, ss.ww, st);
  cuda_check_launch();
  const dim3 bc(32, 8), gc(div_up(gp.nx, bc.x), div_up(gp.ny, bc.y), gp.nz);
  stresses_kernel<<<gc, bc, 0, s>>>(gp, u.u, u.v, u.w, nu, nu_mol, ss, st);
  cuda_check_launch();
}

void launch_accumulate_scalar_stats(const GridParams& gp, CVel u, const real* tdiff, const ScalarStats& sc,
                                    const StepState* st, cudaStream_t s) {
  if (sc.avg || sc.var) {
    const int b = 256;
    const int g = std::min(div_up(gp.L.size, b), 4096);
    scalar_moments_kernel<<<g, b, 0, s>>>(gp.L.size, sc.s, sc.avg, sc.var, st);
    cuda_check_launch();
  }
  if (sc.fl[0]) {
    if (!tdiff) throw std::runtime_error("launch_accumulate_scalar_stats: the scalar fluxes need the diffusivity");
    const dim3 b(32, 8), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y), gp.nz);
    scalar_fluxes_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, tdiff, sc.s, sc.fl[0], sc.fl[1], sc.fl[2], st);
    cuda_check_launch();
  }
}

void launch_scalar_sums(const GridParams& gp, const std::vector<const real*>& scalars, real* partial, real* ring,
                        int ts_capacity, const StepState* st, cudaStream_t s) {
  const int n = int(scalars.size());
  if (n == 0) return;
  for (int c = 0; c < n; ++c) {
    scalar_sum_partial_kernel<<<kScalarSumBlocks, 256, 0, s>>>(gp, scalars[std::size_t(c)],
                                                               partial + std::ptrdiff_t(c) * kScalarSumBlocks, st);
    cuda_check_launch();
  }
  scalar_sum_final_kernel<<<n, 128, 0, s>>>(partial, n, ring, ts_capacity, st);
  cuda_check_launch();
}

}  // namespace elmm
