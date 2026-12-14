#pragma once

// Wall functions (wallmodels.f90): smooth and rough walls, and the
// Monin-Obukhov similarity law for a prescribed surface temperature flux.

#include <cfloat>

#include "core/precision.hpp"

namespace elmm {

// WMFlatUstar
__device__ inline real wm_flat_ustar(real ustar, real vel, real dist, real nu) {
  const real eps = real(1e-4), zpl_lam = 5, zpl_turb = 30;
  if (nu <= 0) return 0;
  const real ustar_lam = sqrt(nu * vel / dist);
  if ((dist * ustar_lam / nu) < zpl_lam) return ustar_lam;
  for (int it = 1;; ++it) {
    const real ustar2 = ustar;
    const real z_pl = dist * ustar2 / nu;
    if (z_pl <= zpl_lam) ustar = sqrt(nu * vel / dist);                        // viscous sublayer
    else if (z_pl < zpl_turb) ustar = vel / (real(5) * log(z_pl) - real(3.05));  // buffer layer
    else ustar = vel / (log(z_pl) / real(0.4) + real(5.5));                       // log layer
    if (fabs(ustar - ustar2) / fabs(ustar) < eps) break;
    if (it >= 50) {
      ustar = 0;
      break;
    }
  }
  return ustar;
}

// WMRoughUstar
__device__ inline real wm_rough_ustar(real ustar, real vel, real dist, real z0, real nu) {
  const real yplcrit = real(11.225);
  if (nu > 0) {
    ustar = sqrt(nu * vel / dist);
    if (dist * ustar / nu < yplcrit * real(1.1)) return ustar;
  }
  if (dist <= z0 * real(2)) return nu > 0 ? wm_flat_ustar(ustar, vel, dist, nu) : real(0);
  return vel * real(0.41) / log(dist / z0);
}

// PsiM_MO: stability function for momentum
__device__ __forceinline__ real psi_m_mo(real zeta) {
  if (zeta < 0) {
    const real x = pow(real(1) - real(15) * zeta, real(1) / real(4));
    const real pi = acos(real(-1));
    return log(((real(1) + x * x) / real(2)) * (((real(1) + x) / real(2)) * ((real(1) + x) / real(2)))) -
           real(2) * atan(x) + pi / real(2);
  }
  return real(-4.8) * zeta;
}

// WM_MO_Flux_ustar: u* for a prescribed surface temperature flux. `g` is the
// gravitational acceleration (ELMM passes 1 for the scalar wall points).
__device__ inline real wm_mo_flux_ustar(real ustar, real vel, real dist, real z0, real tflux, real tref, real g,
                                        real nu) {
  // eps, 1E-5 and 1E-4 are single-precision literals in WM_MO_Flux_ustar
  const real eps = real(1e-3f), yplcrit = real(11.225);
  if (dist <= z0) {
    if (nu > 0) {
      if ((dist * ustar / nu) < yplcrit) return sqrt(nu * vel / dist);
      return vel / (log(fabs(ustar * dist / nu)) / real(0.4) + real(5.2));
    }
    return 0;
  }
  real zL = 0, psi = 0;
  for (int it = 1;; ++it) {
    const real ustar2 = ustar;
    ustar = ustar + (fmax(vel * real(0.4) / log(fmax((dist / z0) - psi, real(1e-5f))), real(0)) - ustar) / real(2);
    if (ustar < real(1e-4f)) {
      zL = real(-10000);
    } else {
      const real zL2 = dist * (real(0.4) * (g / tref) * tflux) / (-(ustar * ustar * ustar));  // Obukhov_zL
      zL = zL + (zL2 - zL) / real(2);
    }
    psi = psi_m_mo(zL);
    if (fabs(ustar - ustar2) / fmax(fabs(ustar), real(1e-3)) < eps) break;
    if (it >= 50) {
      ustar = 0;
      break;
    }
  }
  return ustar;
}

// Parameters of the wall points on one side.
struct WallSide {
  real dist = 0, z0 = 0, tflux = 0;  // distance of the first point, roughness length, temperature flux
  bool mo = false;                   // Monin-Obukhov law (buoyancy and positive flux on a rough wall)
};

// u* of a momentum point (WMFlatStress / WMRoughStress / WM_MO_FluxStress) for
// the wall-tangential speed `vel`.
__device__ __forceinline__ real wm_ustar_uvw(real ustar, real vel, const WallSide& w, real nu, real tref,
                                             real grav) {
  if (w.z0 > 0 && w.mo) {
    ustar = vel != 0 ? wm_mo_flux_ustar(ustar, vel, w.dist, w.z0, w.tflux, tref, grav, nu) : real(0);
  } else if (vel != 0) {
    ustar = w.z0 > 0 ? wm_rough_ustar(ustar, vel, w.dist, w.z0, nu) : wm_flat_ustar(ustar, vel, w.dist, nu);
  }
  return ustar < 0 ? real(0) : ustar;
}

// u* of a scalar wall point (ComputeViscsWM: WM_MO_FLUX / WMRoughVisc / WMFlatVisc).
// `g_cos`: ELMM passes the cosine of the wall slope (|dist_z| / |dist|, 1 on z walls) in
// place of the gravitational acceleration.
__device__ __forceinline__ real wm_ustar_scalar(real ustar, real vel, const WallSide& w, real nu, real tref,
                                                real g_cos = real(1)) {
  if (w.z0 > 0 && w.mo) {
    ustar = vel != 0 ? wm_mo_flux_ustar(ustar, vel, w.dist, w.z0, w.tflux, tref, g_cos, nu) : real(0);
  } else if (w.z0 > 0) {
    if (vel != 0) ustar = wm_rough_ustar(ustar, vel, w.dist, w.z0, nu);
  } else {
    if (nu <= 0) return 0;
    if (vel != 0) ustar = wm_flat_ustar(ustar, vel, w.dist, nu);
  }
  return ustar < 0 ? real(0) : ustar;
}

// Wall-stress flux of one momentum point (ComputeUVWFluxesWM), signed for the wall side.
__device__ __forceinline__ real wm_flux(real ustar, real vel, real comp_t, real rdz, bool bottom) {
  const real eps = sqrt(sizeof(real) == 4 ? real(FLT_EPSILON) : real(DBL_EPSILON));  // sqrt(epsilon(1._knd))
  real flux = 0;
  if (vel > eps) flux = (comp_t / vel) * (ustar * ustar) * rdz;
  return bottom ? -flux : flux;  // MINUSZ is an odd direction -> negated
}

}  // namespace elmm
