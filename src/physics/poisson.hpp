#pragma once

#include <cuda_runtime.h>

#include <memory>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"

namespace elmm {

// FFT-based Poisson solver (poisson-solver library, a GPU port of PoisFFT).
// Solves  lap(phi) = rhs  with the 2nd-order finite-difference eigenvalues;
// periodic axes use FFTs, wall-bounded axes staggered Neumann (DCT-II).
// phi and rhs use the common field Layout; only the interior of phi is written.
class PoissonSolver {
 public:
  PoissonSolver(const Config& c, const GridParams& gp);
  ~PoissonSolver();
  PoissonSolver(const PoissonSolver&) = delete;
  PoissonSolver& operator=(const PoissonSolver&) = delete;

  void solve(real* phi, const real* rhs, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace elmm
