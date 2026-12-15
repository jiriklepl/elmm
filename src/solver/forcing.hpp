#pragma once

// The imposed mean pressure gradient: the uniform values of large_scale.conf and the
// tables pressure_gradient_profile.conf and geostrophic_wind_profile.conf, resolved per
// axis as ELMM does (initial.f90 get_pressure_gradient and get_geostrophic_wind, read in
// this order; dynamics.f90 PressureGradient).

#include <array>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"

namespace elmm {

struct PressureGradient {
  std::array<real, 2> uniform{0, 0};         // kinematic dp/dx and dp/dy where an axis has no profile
  std::array<std::vector<real>, 2> profile;  // per level k (index k - 1); empty: the uniform value applies
};

PressureGradient resolve_pressure_gradient(const Config& c, const HostGrid& g);

}  // namespace elmm
