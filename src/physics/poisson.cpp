#include "physics/poisson.hpp"

#include <poisson-solver/solver.hpp>

#include <span>
#include <stdexcept>

#include "core/cuda_utils.hpp"

namespace elmm {

namespace ps = poisson_solver;

struct PoissonSolver::Impl {
  std::unique_ptr<ps::Solver<real, 3>> solver;
  ps::GridSizes<3> ghosts;
  std::size_t size = 0;
};

PoissonSolver::PoissonSolver(const Config& c, const GridParams& gp) : impl_(std::make_unique<Impl>()) {
  if (c.discretization_order != 2) throw std::runtime_error("only the 2nd-order Poisson operator is wired up");
  ps::BCs<3> bcs{};
  for (int a = 0; a < 3; ++a) {
    // pressure BCs (initial.f90): periodic sides -> periodic, walls -> Neumann at
    // the cell face (staggered Neumann for cell-centred pressure)
    const auto bc = gp.periodic[a] ? ps::BC::Periodic : ps::BC::NeumannStag;
    bcs[a] = {bc, bc};
  }
  const ps::GridSizes<3> n{std::size_t(gp.nx), std::size_t(gp.ny), std::size_t(gp.nz)};
  const std::array<real, 3> len{c.lx, c.ly, c.lz};
  impl_->solver = std::make_unique<ps::Solver<real, 3>>(n, len, bcs, ps::FiniteDifference2Approximation<real>{});
  const std::size_t g = std::size_t(gp.L.g);
  impl_->ghosts = {g, g, g};
  impl_->size = std::size_t(gp.L.size);
}

PoissonSolver::~PoissonSolver() = default;

void PoissonSolver::solve(real* phi, const real* rhs, cudaStream_t stream) {
  impl_->solver->ExecuteGPU(std::span<real>(phi, impl_->size), std::span<const real>(rhs, impl_->size),
                            impl_->ghosts, impl_->ghosts, stream);
  CUDA_CHECK_LAUNCH();
}

}  // namespace elmm
