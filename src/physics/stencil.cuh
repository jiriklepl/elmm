#pragma once

// Small device helpers shared by the stencil kernels.

#include "core/layout.hpp"
#include "core/precision.hpp"

namespace elmm {

// Stencil accessor relative to a centre point (i0, j0, k0). Stencil code is
// written with absolute indices (i + 1, j - 2, ...); after inlining the offsets
// to the centre are compile-time constants, so x offsets become immediate load
// offsets and only a few y/z stride multiples are computed per thread.
struct Acc {
  const real* __restrict__ c;
  int i0, j0, k0, sj, sk;
  __device__ __forceinline__ Acc(const real* __restrict__ f, const Layout& L, int i, int j, int k)
      : c(f + L(i, j, k)), i0(i), j0(j), k0(k), sj(L.sj), sk(L.sk) {}
  __device__ __forceinline__ real operator()(int i, int j, int k) const {
    return c[(i - i0) + (j - j0) * sj + (k - k0) * sk];
  }
};

__device__ __forceinline__ bool inside(int i, int j, int k, const int n[3]) {
  return i >= 1 && i <= n[0] && j >= 1 && j <= n[1] && k >= 1 && k <= n[2];
}

// RK3 coefficients (parameters.f90, module RK3)
__device__ __forceinline__ real rk_alpha(int s) {
  return s == 1 ? real(4) / real(15) : (s == 2 ? real(1) / real(15) : real(1) / real(6));
}
__device__ __forceinline__ real rk_beta(int s) {
  return s == 1 ? real(8) / real(15) : (s == 2 ? real(5) / real(12) : real(3) / real(4));
}
__device__ __forceinline__ real rk_rho(int s) {
  return s == 1 ? real(0) : (s == 2 ? real(-17) / real(60) : real(-5) / real(12));
}

}  // namespace elmm
