// Turbulent inlet and outflow boundaries:
//   the synthetic turbulence generator of the inlet (turbinlet.f90,
//   turbulence_generator_time_step, the Xie & Castro method), one step per time step;
//   the correction of the net boundary flux before the Poisson solve (pressure.f90, PrePoisson).
// The ghost cells of the inlet are filled by launch_replicate_ghosts.

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"
#include "physics/state.hpp"

namespace elmm {

namespace {

constexpr int kInletBx = 32, kInletBy = 8;

// One thread per point of the inlet plane: filters the normals of this step (the host drew
// them with ELMM's random streams), advances the time-correlated fields with the length of
// the previous time step, and transforms them to the inlet velocities. The sums of Uin over
// the blocks go to `partial` for the flux compatibility.
__global__ void stg_step_kernel(InletDev in, const StepState* st) {
  if (!st->active) return;
  const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const bool inside = j <= in.ny && k <= in.nz;
  real uin = 0;
  if (inside) {
    const int rw = in.ny + 2 * in.big_ny, rh = in.nz + 2 * in.big_nz, bw = 2 * in.big_ny + 1;
    const long nr = long(rw) * rh, np = long(in.ny) * in.nz;
    const real* __restrict__ R = in.random + (st->step % in.ring) * 3 * nr;
    real sum[3] = {0, 0, 0};
    // Psi(j,k) = sum(bfilt * R(j-Ny:j+Ny, k-Nz:k+Nz)); R starts at (1-Ny, 1-Nz)
    for (int kk = 0; kk < 2 * in.big_nz + 1; ++kk) {
      const real* __restrict__ row = R + (j - 1) + long(k - 1 + kk) * rw;
      const real* __restrict__ b = in.filter + long(kk) * bw;
      for (int jj = 0; jj < bw; ++jj) {
        const real w = b[jj];
        sum[0] = sum[0] + w * row[jj];
        sum[1] = sum[1] + w * row[nr + jj];
        sum[2] = sum[2] + w * row[2 * nr + jj];
      }
    }
    const real pi = std::numbers::pi_v<real>;
    const real dt = st->dt;
    const real decay = exp(-pi * dt / (real(2) * in.t_lag));
    const real mix = sqrt(real(1) - exp(-pi * dt / in.t_lag));
    const long q = (j - 1) + long(k - 1) * in.ny;
    real psi[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      real p = in.psi[c * np + q] * decay;
      p = p + sum[c] * mix;
      in.psi[c * np + q] = p;
      psi[c] = p;
    }
    const real* __restrict__ tt = in.tt;
    const int nz = in.nz, l = k - 1;
    uin = in.avg[q] + tt[l] * psi[0];
    in.uin[q] = uin;
    in.uin[np + q] = in.avg[np + q] + tt[nz + l] * psi[0] + tt[2 * nz + l] * psi[1];
    in.uin[2 * np + q] = in.avg[2 * np + q] + tt[3 * nz + l] * psi[0] + tt[4 * nz + l] * psi[1] +
                         tt[5 * nz + l] * psi[2];
  }
  const real s = block_reduce_sum(inside && j <= in.nu_y && k <= in.nu_z ? uin : real(0));
  if (threadIdx.x == 0 && threadIdx.y == 0) in.partial[blockIdx.x + blockIdx.y * gridDim.x] = s;
}

// ELMM adds (sum(Uin) - compat) / N to Uin: it doubles the deviation of the inlet flux from
// the mean one instead of removing it; reproduced as it is. One block.
__global__ void stg_flux_kernel(InletDev in, int n_partial, const StepState* st) {
  if (!st->active) return;
  __shared__ real shift;
  if (threadIdx.x == 0) {
    real s = 0;
    for (int b = 0; b < n_partial; ++b) s = s + in.partial[b];
    s = s - in.compat;
    shift = s / real(in.nu_y * in.nu_z);
  }
  __syncthreads();
  const long np = long(in.ny) * in.nz;
  for (long q = threadIdx.x; q < np; q += blockDim.x) in.uin[q] = in.uin[q] + shift;
}

// PrePoisson with correct_mass_flux: the net flux through the open sides (west in, east out;
// the other sides are walls), per block.
__global__ void boundary_flux_kernel(GridParams gp, const real* __restrict__ U, real* __restrict__ partial,
                                     const StepState* st) {
  if (st && !st->active) return;
  const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1;
  real f = 0;
  if (j <= gp.Un[1] && k <= gp.Un[2]) f = U[gp.L(0, j, k)] - U[gp.L(gp.nx, j, k)];
  const real s = block_reduce_sum(f);
  if (threadIdx.x == 0 && threadIdx.y == 0) partial[blockIdx.x + blockIdx.y * gridDim.x] = s;
}

// The velocity that removes the net flux is spread over the corrected sides: subtracted from
// the western ghost layers, added to the eastern ones. One block.
__global__ void boundary_flux_apply_kernel(GridParams gp, real* __restrict__ U, const real* __restrict__ partial,
                                           int n_partial, bool west, bool east, const StepState* st) {
  if (st && !st->active) return;
  __shared__ real shift;
  if (threadIdx.x == 0) {
    real s = 0;
    for (int b = 0; b < n_partial; ++b) s = s + partial[b];
    const real cell = gp.dy * gp.dz;
    const real area = real((west ? 1 : 0) + (east ? 1 : 0)) * (real(gp.Un[1] * gp.Un[2]) * cell);
    shift = (s * cell) / area;
  }
  __syncthreads();
  const int np = gp.Un[1] * gp.Un[2];
  for (int q = threadIdx.x; q < np; q += blockDim.x) {
    const int j = q % gp.Un[1] + 1, k = q / gp.Un[1] + 1;
    if (west)
      for (int i = -2; i <= 0; ++i) U[gp.L(i, j, k)] = U[gp.L(i, j, k)] - shift;
    if (east)
      for (int i = gp.nx; i <= gp.Un[0] + 3; ++i) U[gp.L(i, j, k)] = U[gp.L(i, j, k)] + shift;
  }
}

}  // namespace

int inlet_partial_size(int ny, int nz) { return div_up(ny, kInletBx) * div_up(nz, kInletBy); }

void launch_inlet_step(const InletDev& in, const StepState* st, cudaStream_t s) {
  if (!in.enabled) return;
  const dim3 b(kInletBx, kInletBy), g(div_up(in.ny, b.x), div_up(in.nz, b.y));
  stg_step_kernel<<<g, b, 0, s>>>(in, st);
  cuda_check_launch();
  stg_flux_kernel<<<1, 1024, 0, s>>>(in, int(g.x * g.y), st);
  cuda_check_launch();
}

void launch_boundary_flux_correction(const GridParams& gp, Vel u, real* partial, bool west, bool east,
                                     const StepState* st, cudaStream_t s) {
  if (!west && !east) return;
  // the configuration allows the correction only on the open sides of the inlet and outflow,
  // whose set-up allocates the buffer
  if (!partial) throw std::runtime_error("correct_mass_flux without the turbulent inlet's buffers");
  const dim3 b(kInletBx, kInletBy), g(div_up(gp.ny, b.x), div_up(gp.nz, b.y));
  boundary_flux_kernel<<<g, b, 0, s>>>(gp, u.u, partial, st);
  cuda_check_launch();
  boundary_flux_apply_kernel<<<1, 1024, 0, s>>>(gp, u.u, partial, int(g.x * g.y), west, east, st);
  cuda_check_launch();
}

}  // namespace elmm
