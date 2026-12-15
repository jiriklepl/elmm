#include "solver/turbulent_inlet.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

#include "core/cuda_utils.hpp"
#include "core/precision.hpp"
#include "init/stg.hpp"
#include "physics/kernels.hpp"

namespace elmm {

TurbulentInlet::TurbulentInlet(std::unique_ptr<SyntheticTurbulenceGenerator> generator, int ring)
    : gen_(std::move(generator)) {
  const SyntheticTurbulenceGenerator::State g = gen_->state();
  np_ = std::size_t(g.ny) * std::size_t(g.nz);
  const std::size_t nr = gen_->random_size();
  dev_.enabled = true;
  dev_.ny = g.ny;
  dev_.nz = g.nz;
  dev_.big_ny = g.big_ny;
  dev_.big_nz = g.big_nz;
  dev_.nu_y = g.nu_y;
  dev_.nu_z = g.nu_z;
  dev_.compat = g.compat;
  dev_.t_lag = g.t_lag;
  dev_.ring = std::max(ring, 1);
  random_.allocate(std::size_t(dev_.ring) * 3 * nr);
  partial_.allocate(std::size_t(inlet_partial_size(g.ny, g.nz)));
  filter_.allocate(g.filter.size());
  filter_.upload(g.filter.data(), g.filter.size());
  avg_.allocate(3 * np_);
  avg_.upload(g.avg.data(), 3 * np_);
  tt_.allocate(g.tt.size());
  tt_.upload(g.tt.data(), g.tt.size());
  psi_.allocate(3 * np_);
  psi_.upload(g.psi.data(), 3 * np_);
  uin_.allocate(3 * np_);
  uin_.upload(g.avg.data(), 3 * np_);
  dev_.random = random_.get();
  dev_.filter = filter_.get();
  dev_.avg = avg_.get();
  dev_.tt = tt_.get();
  dev_.psi = psi_.get();
  dev_.uin = uin_.get();
  dev_.partial = partial_.get();
  host_.resize(3 * nr);
}

void TurbulentInlet::draw(long first, int n) {
  if (n > dev_.ring) throw std::logic_error("TurbulentInlet: more steps than the ring of normals holds");
  const std::size_t set = host_.size();
  for (long q = first; q < first + n; ++q) {
    gen_->next_random(host_.data());
    cuda_check(cudaMemcpy(random_.get() + std::size_t(dev_.slot(q)) * set, host_.data(), set * sizeof(real),
                          cudaMemcpyHostToDevice));
  }
}

}  // namespace elmm
