#pragma once

// Kappa scheme with flux limiter for the scalar advection (scalar_advection.f90
// KappaScalar, AddScalarAdvVector; Hundsdorfer et al. 1995, JCP). Host and device.

// <math.h>, not <cmath>: it declares the float overloads of fmax, fmin and copysign in the
// global namespace, which the host calls here (exact in any precision)
#include <math.h>  // NOLINT(modernize-deprecated-headers)

#include "core/layout.hpp"
#include "core/precision.hpp"

namespace elmm {

// FluxLimiter of KappaScalar
ELMM_HD real kappa_limiter(real r) {
  return fmax(real(0), fmin(real(2) * r, fmin(real(2), (real(1) + real(2) * r) / real(3))));
}

// Advective flux through the face between cells 0 and 1 (velocity u on the
// face), from the values at cells -1, 0, 1, 2 along the face normal.
ELMM_HD real kappa_flux(real u, real sm1, real s0, real s1, real s2) {
  const real eps = real(1e-8f);  // `real(knd), parameter :: eps = 1e-8`: a single-precision literal
  // differences of the values downwind and upwind of the upwind cell
  const real d_down = u > 0 ? s1 - s0 : s0 - s1;
  const real d_up = u > 0 ? s0 - sm1 : s1 - s2;
  const real sg = copysign(real(1), d_up);
  const real slope = kappa_limiter((d_down + eps * sg) / (d_up + eps * sg));
  if (u > 0) return u * (s0 + (s0 - sm1) * slope / real(2));
  return u * (s1 + (s1 - s2) * slope / real(2));
}

}  // namespace elmm
