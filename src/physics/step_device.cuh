#pragma once

// Device helpers for the time-step-length reduction (dynamics.f90 TimeStepLength),
// shared by the fused stage-prologue kernel.

#include <cfloat>

#include "core/grid.hpp"
#include "physics/reduce.cuh"
#include "physics/state.hpp"

namespace elmm {

// Local CFL number per unit dt of cell (i,j,k); sets nan if any input is NaN.
__device__ __forceinline__ real cfl_cell(const GridParams& gp, const real* __restrict__ U, const real* __restrict__ V,
                                         const real* __restrict__ W, int i, int j, int k, bool& nan) {
  const Layout& L = gp.L;
  const real u1 = U[L(i, j, k)], u0 = U[L(i - 1, j, k)];
  const real v1 = V[L(i, j, k)], v0 = V[L(i, j - 1, k)];
  const real w1 = W[L(i, j, k)], w0 = W[L(i, j, k - 1)];
  real p = fmax(fabs(u1), fabs(u0)) / gp.dx;
  p = p + fmax(fabs(v1), fabs(v0)) / gp.dy;
  p = p + fmax(fabs(w1), fabs(w0)) / gp.dz;
  nan = isnan(u1 + u0 + v1 + v0 + w1 + w0);
  return p;
}

// Block-wide max + atomic accumulation; the last of `nblocks` blocks computes dt.
// Must be called by all threads of the block.
__device__ inline void cfl_reduce_and_finalize(real p, bool nan, unsigned int nblocks, StepState* st) {
  const real pmax = block_reduce_max(p);
  const int any_nan = __syncthreads_or(nan);
  const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  if (tid != 0) return;
  atomic_max_nonneg(&st->cfl_max, pmax);
  if (any_nan) atomicExch(&st->nan_flag, 1);
  __threadfence();
  if (atomicAdd(&st->blocks_done, 1u) == nblocks - 1) {  // the last block
    __threadfence();
    const real umax = *reinterpret_cast<volatile real*>(&st->cfl_max);
    const int nanf = *reinterpret_cast<volatile int*>(&st->nan_flag);
    // NaN: the smallest normal number, which stops the run below dt_min (TimeStepLength)
    real dt = umax > 0 ? fmin(st->CFL / umax, st->dt_max) : st->dt_max;
    if (nanf) dt = sizeof(real) == 4 ? real(FLT_MIN) : real(DBL_MIN);
    if (st->time + dt > st->end_time) dt = static_cast<real>(st->end_time - st->time);
    st->dt = dt;
  }
}

}  // namespace elmm
