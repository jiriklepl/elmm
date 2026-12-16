#pragma once

// Subgrid viscosity models (subgrid.f90), uniform grid, 2nd-order gradients.
// Each returns the total viscosity (subgrid + molecular) at cell (i,j,k).

#include <cfloat>
#include <cmath>
#include <numbers>

#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/stencil.cuh"

namespace elmm {

// ---- sigma model (SGS_Sigma_uniform) ------------------------------------------
// Nicoud, Toda, Cabrit, Bose, Lee (2011), doi:10.1063/1.3623274
__device__ inline real sigma_operator(const real g[3][3]) {
  // g[a][b] = d u_b / d x_a  (ELMM's grads(a,b)); G = transpose(g) * g
  real G[3][3];
  G[0][0] = g[0][0] * g[0][0] + g[1][0] * g[1][0] + g[2][0] * g[2][0];
  G[0][1] = g[0][0] * g[0][1] + g[1][0] * g[1][1] + g[2][0] * g[2][1];
  G[0][2] = g[0][0] * g[0][2] + g[1][0] * g[1][2] + g[2][0] * g[2][2];
  G[1][0] = G[0][1];
  G[1][1] = g[0][1] * g[0][1] + g[1][1] * g[1][1] + g[2][1] * g[2][1];
  G[1][2] = g[0][1] * g[0][2] + g[1][1] * g[1][2] + g[2][1] * g[2][2];
  G[2][0] = G[0][2];
  G[2][1] = G[1][2];
  G[2][2] = g[0][2] * g[0][2] + g[1][2] * g[1][2] + g[2][2] * g[2][2];

  real trG2 = 0;
  for (int c = 0; c < 3; ++c) trG2 += G[0][c] * G[0][c] + G[1][c] * G[1][c] + G[2][c] * G[2][c];
  const real i1 = G[0][0] + G[1][1] + G[2][2];
  const real i2 = (i1 * i1 - trG2) * real(0.5);
  const real i3 = G[0][0] * G[1][1] * G[2][2] - G[0][0] * G[1][2] * G[2][1] - G[0][1] * G[1][0] * G[2][2] +
                  G[0][1] * G[1][2] * G[2][0] + G[0][2] * G[1][0] * G[2][1] - G[0][2] * G[1][1] * G[2][0];
  const real a1 = fmax(i1 * i1 * (real(1) / real(9)) - i2 * (real(1) / real(3)), real(0));
  const real a2 = i1 * i1 * i1 * (real(1) / real(27)) - i1 * i2 * (real(1) / real(6)) + i3 * real(0.5);
  real c = a2 / sqrt(a1 * a1 * a1);
  c = fmax(real(-1), fmin(real(1), c));  // NaN -> 1 (fmin returns the non-NaN operand)
  const real a3 = acos(c) * (real(1) / real(3));
  c = real(2) * sqrt(a1);
  const real pi = std::numbers::pi_v<real>;  // acos(-1) on the device is the same value
  const real i1_3 = i1 * (real(1) / real(3)), pi_3 = pi * (real(1) / real(3));
  const real s1 = sqrt(i1_3 + c * cos(a3));
  const real s2 = sqrt(fmax(i1_3 - c * cos(pi_3 + a3), real(0)));
  const real s3 = sqrt(fmax(i1_3 - c * cos(pi_3 - a3), real(0)));
  const real D = (s3 * (s1 - s2) * (s2 - s3)) / (s1 * s1);
  return fmax(real(0), D);  // NaN -> 0
}

__device__ __forceinline__ real sigma_viscosity(const GridParams& gp, const PhysicsParams& pp,
                                                const real* __restrict__ U, const real* __restrict__ V,
                                                const real* __restrict__ W, int i, int j, int k) {
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  const real rdx = real(1) / gp.dx, rdy = real(1) / gp.dy, rdz = real(1) / gp.dz;
  const real r4dx = real(0.25) * rdx, r4dy = real(0.25) * rdy, r4dz = real(0.25) * rdz;
  real g[3][3];
  g[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) * rdx;
  g[1][0] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) * r4dy;
  g[2][0] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) * r4dz;
  g[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) * rdy;
  g[0][1] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) * r4dx;
  g[2][1] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) * r4dz;
  g[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) * rdz;
  g[0][2] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) * r4dx;
  g[1][2] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) * r4dy;
  return pp.sgs_C * sigma_operator(g) + pp.nu_mol;
}

// ---- Vreman model (SGS_Vreman, Physics of Fluids 2004) ------------------------
__device__ __forceinline__ real vreman_viscosity(const GridParams& gp, const PhysicsParams& pp,
                                                 const real* __restrict__ U, const real* __restrict__ V,
                                                 const real* __restrict__ W, int i, int j, int k) {
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  real a[3][3];  // a[x][c] = d u_c / d x_x
  a[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) / dx;
  a[1][0] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) / (real(4) * dy);
  a[2][0] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) / (real(4) * dz);
  a[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) / dy;
  a[0][1] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) / (real(4) * dx);
  a[2][1] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) / (real(4) * dz);
  a[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) / dz;
  a[0][2] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) / (real(4) * dx);
  a[1][2] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) / (real(4) * dy);
  const real dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
  real b[3][3];
#pragma unroll
  for (int jj = 0; jj < 3; ++jj)
#pragma unroll
    for (int ii = 0; ii < 3; ++ii)
      b[ii][jj] = dx2 * a[0][ii] * a[0][jj] + dy2 * a[1][ii] * a[1][jj] + dz2 * a[2][ii] * a[2][jj];
  real bb = b[0][0] * b[1][1] - b[0][1] * b[0][1];
  bb = bb + b[0][0] * b[2][2] - b[0][2] * b[0][2];
  bb = bb + b[1][1] * b[2][2] - b[1][2] * b[1][2];
  real aa = 0;
#pragma unroll
  for (int jj = 0; jj < 3; ++jj)
#pragma unroll
    for (const auto& row : a) aa = aa + row[jj] * row[jj];
  const real nu = pp.sgs_C * sqrt(bb / aa);
  return fmax(real(0), nu) + pp.nu_mol;  // 0/0 for a uniform flow -> 0
}

// ---- Smagorinsky model (SGS_Smag / NuSmag / StrainIJ) -----------------------
__device__ __forceinline__ real smagorinsky_viscosity(const GridParams& gp, const PhysicsParams& pp,
                                                      const real* __restrict__ U, const real* __restrict__ V,
                                                      const real* __restrict__ W, int i, int j, int k) {
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  real D[3][3];  // D[a][b] = d u_a / d x_b
  D[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) / dx;
  D[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) / dy;
  D[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) / dz;
  D[0][1] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) / (real(4) * dy);
  D[0][2] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) / (real(4) * dz);
  D[1][0] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) / (real(4) * dx);
  D[1][2] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) / (real(4) * dz);
  D[2][0] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) / (real(4) * dx);
  D[2][1] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) / (real(4) * dy);
  real s2 = 0;
#pragma unroll
  for (int jj = 0; jj < 3; ++jj)
#pragma unroll
    for (int ii = 0; ii < 3; ++ii) {
      const real S = (D[ii][jj] + D[jj][ii]) / real(2);
      s2 = s2 + S * S;
    }
  return sqrt(real(2) * s2) * pp.sgs_C + pp.nu_mol;
}

// ---- mixed time scale model (SGS_MixedTimeScale, Inagaki et al. 2005) ---------
// FilterTopHat_no_Utype of component C at its own staggered point (i, j, k):
// inside the component's box the separable (1, 2, 1) / 4 filter in x, then y,
// then z; outside the box the unfiltered value.
template <int C>
__device__ __forceinline__ real mts_filtered(const GridParams& gp, const PhysicsParams& pp, const real* __restrict__ F,
                                             int i, int j, int k) {
  const Acc A(F, gp.L, i, j, k);
  if (i < pp.mts_lo[C][0] || i > pp.mts_hi[C][0] || j < pp.mts_lo[C][1] || j > pp.mts_hi[C][1] || k < pp.mts_lo[C][2] ||
      k > pp.mts_hi[C][2])
    return A(i, j, k);
  real fy[3];
#pragma unroll
  for (int dk = -1; dk <= 1; ++dk) {
    real fx[3];
#pragma unroll
    for (int dj = -1; dj <= 1; ++dj)
      fx[dj + 1] = real(0.25) *
                   ((A(i + 1, j + dj, k + dk) + real(2) * A(i, j + dj, k + dk)) + A(i - 1, j + dj, k + dk));
    fy[dk + 1] = real(0.25) * ((fx[2] + real(2) * fx[1]) + fx[0]);
  }
  return real(0.25) * ((fy[2] + real(2) * fy[1]) + fy[0]);
}

__device__ __forceinline__ real mts_viscosity(const GridParams& gp, const PhysicsParams& pp, const real* __restrict__ U,
                                              const real* __restrict__ V, const real* __restrict__ W, int i, int j,
                                              int k) {
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  // subgrid kinetic energy estimate (the components are not interpolated to the cell centre)
  const real du = Ua(i, j, k) - mts_filtered<0>(gp, pp, U, i, j, k);
  const real dv = Va(i, j, k) - mts_filtered<1>(gp, pp, V, i, j, k);
  const real dw = Wa(i, j, k) - mts_filtered<2>(gp, pp, W, i, j, k);
  const real k_es = (du * du + dv * dv) + dw * dw;
  // TimeScale: GradientTensorUG, g[a][b] = d u_b / d x_a
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  real g[3][3];
  g[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) / dx;
  g[1][0] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) / (real(4) * dy);
  g[2][0] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) / (real(4) * dz);
  g[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) / dy;
  g[0][1] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) / (real(4) * dx);
  g[2][1] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) / (real(4) * dz);
  g[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) / dz;
  g[0][2] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) / (real(4) * dx);
  g[1][2] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) / (real(4) * dy);
  // symmetric part, then ELMM subtracts trace/3 from *every* element (not only the diagonal)
  real D[3][3];
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b) D[a][b] = (g[a][b] + g[b][a]) / real(2);
  const real t3 = ((D[0][0] + D[1][1]) + D[2][2]) / real(3);
  real s2 = 0;  // sum(D**2) in column-major order
#pragma unroll
  for (int b = 0; b < 3; ++b)
#pragma unroll
    for (const auto& row : D) {
      const real d = row[b] - t3;
      s2 = s2 + d * d;
    }
  const real magD = sqrt(real(2) * s2);
  const real eps = sizeof(real) == 4 ? real(FLT_EPSILON) : real(DBL_EPSILON);
  real ts = sqrt(k_es) * pp.mts_rec_width;
  ts = ts + magD / real(10);  // Ct = 10
  ts = real(1) / fmax(ts, eps);
  return pp.sgs_C * k_es * ts + pp.nu_mol;
}

// ---- WALE model (SGS_WALE, Nicoud & Ducros 1999) --------------------------------
__device__ __forceinline__ real wale_viscosity(const GridParams& gp, const PhysicsParams& pp,
                                               const real* __restrict__ U, const real* __restrict__ V,
                                               const real* __restrict__ W, int i, int j, int k) {
  const Layout& L = gp.L;
  const Acc Ua(U, L, i, j, k), Va(V, L, i, j, k), Wa(W, L, i, j, k);
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  real D[3][3];  // S_Omega_IJ: D[a][b] = d u_a / d x_b
  D[0][0] = (Ua(i, j, k) - Ua(i - 1, j, k)) / dx;
  D[1][1] = (Va(i, j, k) - Va(i, j - 1, k)) / dy;
  D[2][2] = (Wa(i, j, k) - Wa(i, j, k - 1)) / dz;
  D[0][1] = (Ua(i, j + 1, k) + Ua(i - 1, j + 1, k) - Ua(i, j - 1, k) - Ua(i - 1, j - 1, k)) / (real(4) * dy);
  D[0][2] = (Ua(i, j, k + 1) + Ua(i - 1, j, k + 1) - Ua(i, j, k - 1) - Ua(i - 1, j, k - 1)) / (real(4) * dz);
  D[1][0] = (Va(i + 1, j, k) + Va(i + 1, j - 1, k) - Va(i - 1, j, k) - Va(i - 1, j - 1, k)) / (real(4) * dx);
  D[1][2] = (Va(i, j, k + 1) + Va(i, j - 1, k + 1) - Va(i, j, k - 1) - Va(i, j - 1, k - 1)) / (real(4) * dz);
  D[2][0] = (Wa(i + 1, j, k) + Wa(i + 1, j, k - 1) - Wa(i - 1, j, k) - Wa(i - 1, j, k - 1)) / (real(4) * dx);
  D[2][1] = (Wa(i, j + 1, k) + Wa(i, j + 1, k - 1) - Wa(i, j - 1, k) - Wa(i, j - 1, k - 1)) / (real(4) * dy);
  real S[3][3], O[3][3];
#pragma unroll
  for (int b = 0; b < 3; ++b)
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      S[a][b] = (D[a][b] + D[b][a]) / real(2);
      O[a][b] = (D[a][b] - D[b][a]) / real(2);
    }
  real s2 = 0, o2 = 0, ivs = 0;
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      s2 = s2 + S[a][b] * S[a][b];
      o2 = o2 + O[a][b] * O[a][b];
    }
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b)
#pragma unroll
      for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int d = 0; d < 3; ++d) ivs = ivs + S[a][c] * S[c][b] * O[b][d] * O[d][a];
  real sdsd = (real(1) / real(6)) * (s2 * s2 + o2 * o2) + (real(2) / real(3)) * (s2 * o2) + real(2) * ivs;
  sdsd = fmax(sdsd, real(0));
  const real op1 = pow(sdsd, real(3) / real(2));
  const real op2 = pow(s2, real(5) / real(2)) + pow(sdsd, real(5) / real(4));
  const real nu = op2 == 0 ? real(0) : pp.sgs_C * op1 / op2;
  return nu + pp.nu_mol;
}

// Total viscosity of the configured model (SubgridModel). Model 4 (sigma_stability)
// is the sigma model: its stability correction never applies in ELMM (README, quirks).
template <int Model>
__device__ __forceinline__ real subgrid_viscosity(const GridParams& gp, const PhysicsParams& pp,
                                                  const real* __restrict__ U, const real* __restrict__ V,
                                                  const real* __restrict__ W, int i, int j, int k) {
  if constexpr (Model == 1) return smagorinsky_viscosity(gp, pp, U, V, W, i, j, k);
  else if constexpr (Model == 2 || Model == 4) return sigma_viscosity(gp, pp, U, V, W, i, j, k);
  else if constexpr (Model == 3) return vreman_viscosity(gp, pp, U, V, W, i, j, k);
  else if constexpr (Model == 5) return mts_viscosity(gp, pp, U, V, W, i, j, k);
  else if constexpr (Model == 6) return wale_viscosity(gp, pp, U, V, W, i, j, k);
  else return pp.nu_mol;
}

}  // namespace elmm
