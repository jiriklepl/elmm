#pragma once

// Momentum advection schemes (advection.f90). Each function returns the
// advection tendency (already negated) of one velocity component at (i,j,k).

#include "core/grid.hpp"
#include "core/precision.hpp"
#include "physics/stencil.cuh"

namespace elmm {

// ============================================================================
// 4th-order divergence-form advection (advection.f90: CD4divU/V/W)
// Morinishi et al., JCP 143 (1998), doi:10.1006/jcph.1998.5962
// ============================================================================
// sum(i_mask4 * [a,b,c,d]) with i_mask4 = [-1, 9, 9, -1]
__device__ __forceinline__ real mask4(real a, real b, real c, real d) { return ((-a + real(9) * b) + real(9) * c) - d; }

// For each direction, the four fluxes around the point are formed from the
// 4th-order interpolated transport velocity T(q) at face q:
//   UV1(q) = T(q) * (sum of the 2 nearest values),  UV3(q) = T(q) * (sum of the 2 values 3 apart)
//   d/dx ~ (9 * (UV1 right - UV1 left) - (UV3 right - UV3 left) / 3) / dx   (scaled by -1/256 at the end)
// Each cd4_* returns the full (negated) advection tendency of one component.
__device__ inline real cd4_u(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy,
                             real rdz) {
  real acc = 0;
  {  // x: faces p = i-1..i+2 (cell centres), transport U interpolated in x
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 1 + q;
      const real t = mask4(U(p - 2, j, k), U(p - 1, j, k), U(p, j, k), U(p + 1, j, k));
      uv1[q] = t * (U(p - 1, j, k) + U(p, j, k));
      uv3[q] = t * (U(p - 2, j, k) + U(p + 1, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: faces q = j-2..j+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 2 + q;
      const real t = mask4(V(i - 1, p, k), V(i, p, k), V(i + 1, p, k), V(i + 2, p, k));
      uv1[q] = t * (U(i, p, k) + U(i, p + 1, k));
      uv3[q] = t * (U(i, p - 1, k) + U(i, p + 2, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: faces q = k-2..k+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 2 + q;
      const real t = mask4(W(i - 1, j, p), W(i, j, p), W(i + 1, j, p), W(i + 2, j, p));
      uv1[q] = t * (U(i, j, p) + U(i, j, p + 1));
      uv3[q] = t * (U(i, j, p - 1) + U(i, j, p + 2));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

__device__ inline real cd4_v(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy,
                             real rdz) {
  real acc = 0;
  {  // x: faces p = i-2..i+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 2 + q;
      const real t = mask4(U(p, j - 1, k), U(p, j, k), U(p, j + 1, k), U(p, j + 2, k));
      uv1[q] = t * (V(p, j, k) + V(p + 1, j, k));
      uv3[q] = t * (V(p - 1, j, k) + V(p + 2, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: cell centres p = j-1..j+2
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 1 + q;
      const real t = mask4(V(i, p - 2, k), V(i, p - 1, k), V(i, p, k), V(i, p + 1, k));
      uv1[q] = t * (V(i, p - 1, k) + V(i, p, k));
      uv3[q] = t * (V(i, p - 2, k) + V(i, p + 1, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: faces p = k-2..k+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 2 + q;
      const real t = mask4(W(i, j - 1, p), W(i, j, p), W(i, j + 1, p), W(i, j + 2, p));
      uv1[q] = t * (V(i, j, p) + V(i, j, p + 1));
      uv3[q] = t * (V(i, j, p - 1) + V(i, j, p + 2));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

__device__ inline real cd4_w(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy,
                             real rdz) {
  real acc = 0;
  {  // x: faces p = i-2..i+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = i - 2 + q;
      const real t = mask4(U(p, j, k - 1), U(p, j, k), U(p, j, k + 1), U(p, j, k + 2));
      uv1[q] = t * (W(p, j, k) + W(p + 1, j, k));
      uv3[q] = t * (W(p - 1, j, k) + W(p + 2, j, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdx;
  }
  {  // y: faces p = j-2..j+1
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = j - 2 + q;
      const real t = mask4(V(i, p, k - 1), V(i, p, k), V(i, p, k + 1), V(i, p, k + 2));
      uv1[q] = t * (W(i, p, k) + W(i, p + 1, k));
      uv3[q] = t * (W(i, p - 1, k) + W(i, p + 2, k));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdy;
  }
  {  // z: cell centres p = k-1..k+2
    real uv1[4], uv3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = k - 1 + q;
      const real t = mask4(W(i, j, p - 2), W(i, j, p - 1), W(i, j, p), W(i, j, p + 1));
      uv1[q] = t * (W(i, j, p - 1) + W(i, j, p));
      uv3[q] = t * (W(i, j, p - 2) + W(i, j, p + 1));
    }
    real d = real(9) * (uv1[2] - uv1[1]);
    d = d - (uv3[3] - uv3[0]) * (real(1) / real(3));
    acc = acc + d * rdz;
  }
  return acc * (real(-1) / real(256));
}

// ============================================================================
// 2nd-order central schemes (CDUdiv/CDUadv and their V, W counterparts).
// advection_method 2 is the skew-symmetric average 0.5*(div - adv) (CDU),
// 5 the divergence form, 6 the advective form.
// ============================================================================
__device__ __forceinline__ real cd2div_u(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.25) / dx, Ay = real(0.25) / dy, Az = real(0.25) / dz;
  return -((Ax * (U(i + 1, j, k) + U(i, j, k)) * (U(i + 1, j, k) + U(i, j, k)) -
            Ax * (U(i, j, k) + U(i - 1, j, k)) * (U(i, j, k) + U(i - 1, j, k))) +
           (Ay * (U(i, j + 1, k) + U(i, j, k)) * (V(i + 1, j, k) + V(i, j, k)) -
            Ay * (U(i, j, k) + U(i, j - 1, k)) * (V(i + 1, j - 1, k) + V(i, j - 1, k))) +
           (Az * (U(i, j, k + 1) + U(i, j, k)) * (W(i + 1, j, k) + W(i, j, k)) -
            Az * (U(i, j, k) + U(i, j, k - 1)) * (W(i + 1, j, k - 1) + W(i, j, k - 1))));
}
__device__ __forceinline__ real cd2adv_u(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.5) / dx, Ay = real(0.125) / dy, Az = real(0.125) / dz;
  const real Vadv = (V(i, j, k) + V(i + 1, j, k) + V(i, j - 1, k) + V(i + 1, j - 1, k));
  const real Wadv = (W(i, j, k) + W(i + 1, j, k) + W(i, j, k - 1) + W(i + 1, j, k - 1));
  return Ax * (U(i + 1, j, k) - U(i - 1, j, k)) * U(i, j, k) + Ay * (U(i, j + 1, k) - U(i, j - 1, k)) * Vadv +
         Az * (U(i, j, k + 1) - U(i, j, k - 1)) * Wadv;
}
__device__ __forceinline__ real cd2div_v(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.25) / dx, Ay = real(0.25) / dy, Az = real(0.25) / dz;
  return -((Ay * (V(i, j + 1, k) + V(i, j, k)) * (V(i, j + 1, k) + V(i, j, k)) -
            Ay * (V(i, j, k) + V(i, j - 1, k)) * (V(i, j, k) + V(i, j - 1, k))) +
           (Ax * (V(i + 1, j, k) + V(i, j, k)) * (U(i, j + 1, k) + U(i, j, k)) -
            Ax * (V(i, j, k) + V(i - 1, j, k)) * (U(i - 1, j + 1, k) + U(i - 1, j, k))) +
           (Az * (V(i, j, k + 1) + V(i, j, k)) * (W(i, j + 1, k) + W(i, j, k)) -
            Az * (V(i, j, k) + V(i, j, k - 1)) * (W(i, j + 1, k - 1) + W(i, j, k - 1))));
}
__device__ __forceinline__ real cd2adv_v(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.125) / dx, Ay = real(0.5) / dy, Az = real(0.125) / dz;
  const real Uadv = (U(i, j, k) + U(i, j + 1, k) + U(i - 1, j, k) + U(i - 1, j + 1, k));
  const real Wadv = (W(i, j, k) + W(i, j + 1, k) + W(i, j, k - 1) + W(i, j + 1, k - 1));
  return Ax * (V(i + 1, j, k) - V(i - 1, j, k)) * Uadv + Ay * (V(i, j + 1, k) - V(i, j - 1, k)) * V(i, j, k) +
         Az * (V(i, j, k + 1) - V(i, j, k - 1)) * Wadv;
}
__device__ __forceinline__ real cd2div_w(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.25) / dx, Ay = real(0.25) / dy, Az = real(0.25) / dz;
  return -((Az * (W(i, j, k + 1) + W(i, j, k)) * (W(i, j, k + 1) + W(i, j, k)) -
            Az * (W(i, j, k) + W(i, j, k - 1)) * (W(i, j, k) + W(i, j, k - 1))) +
           (Ay * (W(i, j + 1, k) + W(i, j, k)) * (V(i, j, k + 1) + V(i, j, k)) -
            Ay * (W(i, j, k) + W(i, j - 1, k)) * (V(i, j - 1, k) + V(i, j - 1, k + 1))) +
           (Ax * (W(i + 1, j, k) + W(i, j, k)) * (U(i, j, k + 1) + U(i, j, k)) -
            Ax * (W(i, j, k) + W(i - 1, j, k)) * (U(i - 1, j, k + 1) + U(i - 1, j, k))));
}
__device__ __forceinline__ real cd2adv_w(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx,
                                         real dy, real dz) {
  const real Ax = real(0.125) / dx, Ay = real(0.125) / dy, Az = real(0.5) / dz;
  const real Uadv = (U(i, j, k) + U(i, j, k + 1) + U(i - 1, j, k) + U(i - 1, j, k + 1));
  const real Vadv = (V(i, j, k) + V(i, j, k + 1) + V(i, j - 1, k) + V(i, j - 1, k + 1));
  return Ax * (W(i + 1, j, k) - W(i - 1, j, k)) * Uadv + Ay * (W(i, j + 1, k) - W(i, j - 1, k)) * Vadv +
         Az * (W(i, j, k + 1) - W(i, j, k - 1)) * W(i, j, k);
}

// CD4divU/V/W at a fluid point next to a solid (type < 0): 2nd-order divergence
// form with ELMM's weights (coef2ord = 256 / 4, then the common factor -1/256).
template <int C>
__device__ inline real cd4_near(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real rdx, real rdy,
                                real rdz) {
  const real c = real(64);
  real a = 0;
  if constexpr (C == 0) {
    const real up = U(i + 1, j, k) + U(i, j, k), um = U(i, j, k) + U(i - 1, j, k);
    a = a + c * (up * up - um * um) * rdx;
    a = a + c *
                ((U(i, j + 1, k) + U(i, j, k)) * (V(i + 1, j, k) + V(i, j, k)) -
                 (U(i, j, k) + U(i, j - 1, k)) * (V(i + 1, j - 1, k) + V(i, j - 1, k))) *
                rdy;
    a = a + c *
                ((U(i, j, k + 1) + U(i, j, k)) * (W(i + 1, j, k) + W(i, j, k)) -
                 (U(i, j, k) + U(i, j, k - 1)) * (W(i + 1, j, k - 1) + W(i, j, k - 1))) *
                rdz;
  } else if constexpr (C == 1) {
    a = a + c *
                ((V(i + 1, j, k) + V(i, j, k)) * (U(i, j + 1, k) + U(i, j, k)) -
                 (V(i, j, k) + V(i - 1, j, k)) * (U(i - 1, j + 1, k) + U(i - 1, j, k))) *
                rdx;
    const real vp = V(i, j + 1, k) + V(i, j, k), vm = V(i, j, k) + V(i, j - 1, k);
    a = a + c * (vp * vp - vm * vm) * rdy;
    a = a + c *
                ((V(i, j, k + 1) + V(i, j, k)) * (W(i, j + 1, k) + W(i, j, k)) -
                 (V(i, j, k) + V(i, j, k - 1)) * (W(i, j + 1, k - 1) + W(i, j, k - 1))) *
                rdz;
  } else {
    a = a + c *
                ((W(i + 1, j, k) + W(i, j, k)) * (U(i, j, k + 1) + U(i, j, k)) -
                 (W(i, j, k) + W(i - 1, j, k)) * (U(i - 1, j, k + 1) + U(i - 1, j, k))) *
                rdx;
    a = a + c *
                ((W(i, j + 1, k) + W(i, j, k)) * (V(i, j, k + 1) + V(i, j, k)) -
                 (W(i, j, k) + W(i, j - 1, k)) * (V(i, j - 1, k) + V(i, j - 1, k + 1))) *
                rdy;
    const real wp = W(i, j, k + 1) + W(i, j, k), wm = W(i, j, k) + W(i, j, k - 1);
    a = a + c * (wp * wp - wm * wm) * rdz;
  }
  return a * (real(-1) / real(256));
}

// Advection tendency of component C with scheme `Scheme` (advection_method).
template <int C>
__device__ __forceinline__ real cd2div(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx, real dy,
                                       real dz) {
  if constexpr (C == 0) return cd2div_u(U, V, W, i, j, k, dx, dy, dz);
  else if constexpr (C == 1) return cd2div_v(U, V, W, i, j, k, dx, dy, dz);
  else return cd2div_w(U, V, W, i, j, k, dx, dy, dz);
}
template <int C>
__device__ __forceinline__ real cd2adv(const Acc& U, const Acc& V, const Acc& W, int i, int j, int k, real dx, real dy,
                                       real dz) {
  if constexpr (C == 0) return cd2adv_u(U, V, W, i, j, k, dx, dy, dz);
  else if constexpr (C == 1) return cd2adv_v(U, V, W, i, j, k, dx, dy, dz);
  else return cd2adv_w(U, V, W, i, j, k, dx, dy, dz);
}

// `type` is the point type with obstacles (CD4div only): 0 fluid, < 0 next to a
// solid (2nd order), > 0 solid (no advection).
template <int Scheme, int C>
__device__ __forceinline__ real advection_tendency(const GridParams& gp, const Acc& U, const Acc& V, const Acc& W,
                                                   int i, int j, int k, int type = 0) {
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  if constexpr (Scheme == 4) {
    const real rdx = real(1) / dx, rdy = real(1) / dy, rdz = real(1) / dz;
    if (type != 0) return type > 0 ? real(0) : cd4_near<C>(U, V, W, i, j, k, rdx, rdy, rdz);
    if constexpr (C == 0) return cd4_u(U, V, W, i, j, k, rdx, rdy, rdz);
    else if constexpr (C == 1) return cd4_v(U, V, W, i, j, k, rdx, rdy, rdz);
    else return cd4_w(U, V, W, i, j, k, rdx, rdy, rdz);
  } else if constexpr (Scheme == 2 || Scheme == 5 || Scheme == 6) {
    // the scheme is a constant: the operand that is not needed is never evaluated
    const real div = Scheme != 6 ? cd2div<C>(U, V, W, i, j, k, dx, dy, dz) : real(0);
    const real adv = Scheme != 5 ? cd2adv<C>(U, V, W, i, j, k, dx, dy, dz) : real(0);
    if constexpr (Scheme == 5) return div;
    else if constexpr (Scheme == 6) return real(0) - adv;
    else return (div - adv) * real(0.5);  // CDU: set 0, CDUdiv, CDUadv, multiply by 0.5
  } else {
    return real(0);
  }
}

}  // namespace elmm
