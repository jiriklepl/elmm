#pragma once

// The turbulent inlet (GLOSSARY.md) on the device. ELMM advances its synthetic turbulence
// generator once per time step. The normal deviates it filters do not depend on the
// solution, so the host draws those of a whole batch with ELMM's random streams; one kernel
// per step filters them, advances the time-correlated fields and writes the inlet planes
// (physics/inlet_kernels.cu).

#include <cstddef>
#include <memory>
#include <vector>

#include "core/cuda_utils.hpp"
#include "core/precision.hpp"
#include "init/stg.hpp"
#include "physics/kernels.hpp"

namespace elmm {

class TurbulentInlet {
 public:
  // Takes over the generator in the state the initial conditions leave it; the inlet planes
  // start from the mean profile (Uin_reset). The ring holds the normals of `ring` steps.
  TurbulentInlet(std::unique_ptr<SyntheticTurbulenceGenerator> generator, int ring);

  // Draws the normals of steps first .. first + n - 1 (n <= ring) in ELMM's order and
  // uploads them; the kernel of step q reads them while it runs.
  void draw(long first, int n);
  // what the inlet kernels read and write
  [[nodiscard]] const InletDev& device() const { return dev_; }
  // the inlet planes Uin, Vin, Win, indexed (j - 1) + (k - 1) * ny
  [[nodiscard]] real* plane(int component) const { return uin_.get() + std::size_t(component) * np_; }
  // scratch of the mass-flux sums
  [[nodiscard]] real* partial() const { return partial_.get(); }

 private:
  std::unique_ptr<SyntheticTurbulenceGenerator> gen_;
  InletDev dev_;
  std::size_t np_ = 0;  // points of a plane
  DeviceBuffer<real> random_, filter_, avg_, tt_, psi_, uin_, partial_;
  std::vector<real> host_;  // the normals of one step
};

}  // namespace elmm
