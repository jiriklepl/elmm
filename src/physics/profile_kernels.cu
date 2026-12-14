// Vertical profiles (outputs.f90 BLProfiles, StressProfiles, FluxSGSProfiles;
// vertical_profiles.f90 TimeStep) and the end-of-step wall model of the scalar
// points (wallmodels.f90 ComputeViscsWM) that OutTStep runs before them.
// No solid bodies are supported, so every horizontal point counts.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/reduce.cuh"
#include "physics/state.hpp"
#include "physics/stencil.cuh"
#include "physics/wall_functions.cuh"

namespace elmm {

namespace {

// ComputeViscsWM for one scalar point: updates u* and returns the wall-model
// viscosity (WM_MO_FLUX / WMRoughVisc / WMFlatVisc).
__device__ real scalar_point_visc(real& ustar, real vel, const WallSide& w, real nu, real tref) {
  ustar = wm_ustar_scalar(ustar, vel, w, nu, tref);
  const real dflt = nu > 0 ? nu : real(0);
  if (w.z0 > 0) {
    if (vel > 0 && (ustar * ustar) * w.dist / vel > nu) return (ustar * ustar) * w.dist / vel;
    return dflt;
  }
  if (nu <= 0) return 0;
  if (vel > 0) return w.dist * ustar / nu > 1 ? (ustar * ustar) * w.dist / vel : nu;
  return nu;
}

__global__ void scalar_wall_points_kernel(GridParams gp, PhysicsParams pp, const real* __restrict__ U,
                                          const real* __restrict__ V, real* __restrict__ nu, WallModel wm, bool ghosts,
                                          const StepState* st) {
  if (!st->active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  if (i > gp.nx || j > gp.ny) return;
  const Layout& L = gp.L;
  const int p = (i - 1) + (j - 1) * gp.nx;
  for (int side = 0; side < 2; ++side) {
    const bool bottom = side == 0;
    if (bottom ? !gp.wm_bottom : !gp.wm_top) continue;
    WallSide w;
    w.dist = bottom ? pp.wm_dist_uv_bottom : pp.wm_dist_uv_top;
    w.z0 = bottom ? pp.wm_z0_bottom : pp.wm_z0_top;
    w.tflux = bottom ? pp.wm_tflux_bottom : pp.wm_tflux_top;
    w.mo = pp.buoyancy > 0 && w.tflux > 0;
    const int k = bottom ? 1 : gp.nz;
    const real tx = (U[L(i, j, k)] + U[L(i - 1, j, k)]) / real(2);
    const real ty = (V[L(i, j, k)] + V[L(i, j - 1, k)]) / real(2);
    real& us = wm.ustar[(4 + side) * wm.nxy + p];
    const real visc = scalar_point_visc(us, sqrt(tx * tx + ty * ty), w, pp.nu_mol, pp.temperature_ref);
    if (ghosts) store_with_ghosts(nu, L, gp.ghost_nu, i, j, k, visc);
    else nu[L(i, j, k)] = visc;
  }
}

// ---- horizontal sums of one level -----------------------------------------------
struct ProfileArgs {
  const real* __restrict__ U;
  const real* __restrict__ V;
  const real* __restrict__ W;
  const real* __restrict__ nu;
  const real* __restrict__ tdiff;
  const real* __restrict__ T;
  const real* __restrict__ Q;
};

// GradUIJ (2nd order) and TKEDissipation
__device__ real tke_dissipation(const GridParams& gp, const ProfileArgs& a, int i, int j, int k) {
  const Layout& L = gp.L;
  const Acc U(a.U, L, i, j, k), V(a.V, L, i, j, k), W(a.W, L, i, j, k);
  const real dx = gp.dx, dy = gp.dy, dz = gp.dz;
  real g[3][3];
  g[0][0] = (U(i, j, k) - U(i - 1, j, k)) / dx;
  g[1][1] = (V(i, j, k) - V(i, j - 1, k)) / dy;
  g[2][2] = (W(i, j, k) - W(i, j, k - 1)) / dz;
  g[0][1] = (U(i, j + 1, k) + U(i - 1, j + 1, k) - U(i, j - 1, k) - U(i - 1, j - 1, k)) / (real(4) * dy);
  g[0][2] = (U(i, j, k + 1) + U(i - 1, j, k + 1) - U(i, j, k - 1) - U(i - 1, j, k - 1)) / (real(4) * dz);
  g[1][0] = (V(i + 1, j, k) + V(i + 1, j - 1, k) - V(i - 1, j, k) - V(i - 1, j - 1, k)) / (real(4) * dx);
  g[1][2] = (V(i, j, k + 1) + V(i, j - 1, k + 1) - V(i, j, k - 1) - V(i, j - 1, k - 1)) / (real(4) * dz);
  g[2][0] = (W(i + 1, j, k) + W(i + 1, j, k - 1) - W(i - 1, j, k) - W(i - 1, j, k - 1)) / (real(4) * dx);
  g[2][1] = (W(i, j + 1, k) + W(i, j + 1, k - 1) - W(i, j - 1, k) - W(i, j - 1, k - 1)) / (real(4) * dy);
  real r = 0;
  for (int jj = 0; jj < 3; ++jj)
    for (const auto& row : g) r = r + row[jj] * row[jj];
  return a.nu[L(i, j, k)] * r;
}

// One block per level k = blockIdx.x (0..nz+1).
// Sums of one chunk of the columns of level k = blockIdx.x (chunk blockIdx.y). The
// quantities stay in registers (all indices are constants after unrolling).
constexpr int kProfileThreads = 256;
__global__ void __launch_bounds__(kProfileThreads) profile_sums_kernel(GridParams gp, PhysicsParams pp, ProfileArgs a,
                                                                       ProfileBuffers pb, const StepState* st) {
  if (!st->active) return;
  const int k = blockIdx.x;
  const Layout& L = gp.L;
  const int nz = gp.nz;
  const real nu_mol = pp.nu_mol, dm = pp.diff_mol;
  const real dz = gp.dz;
  real acc[kNumProfileQuantities];
#pragma unroll
  for (real& q : acc) q = 0;
  const bool in_pr = k >= 1 && k <= nz;
  const int ncol = gp.nx * gp.ny, per = (ncol + pb.chunks - 1) / pb.chunks;
  const int t0 = int(blockIdx.y) * per, t1 = min(t0 + per, ncol);
  for (int t = t0 + int(threadIdx.x); t < t1; t += blockDim.x) {
    const int i = t % gp.nx + 1, j = t / gp.nx + 1;
    const bool u_pt = i <= gp.Un[0] && j <= gp.Un[1], v_pt = i <= gp.Vn[0] && j <= gp.Vn[1];
    const bool w_pt = i <= gp.Wn[0] && j <= gp.Wn[1];
    const real Uk = a.U[L(i, j, k)], Vk = a.V[L(i, j, k)], Wk = a.W[L(i, j, k)];
    // BLProfiles
    if (u_pt && k <= gp.Un[2] + 1) acc[kProfU] += Uk;
    if (v_pt && k >= 1 && k <= gp.Vn[2] + 1) acc[kProfV] += Vk;
    if (u_pt && k >= 1 && k <= gp.Un[2]) acc[kProfUU] += Uk * Uk;
    if (v_pt && k >= 1 && k <= gp.Vn[2]) acc[kProfVV] += Vk * Vk;
    if (w_pt && k <= gp.Wn[2]) acc[kProfWW] += Wk * Wk;
    if (in_pr && a.T) {
      const real Tk = a.T[L(i, j, k)];
      acc[kProfTemp] += Tk;
      acc[kProfTT] += Tk * Tk;
    }
    if (in_pr && a.Q) {
      const real Qk = a.Q[L(i, j, k)];
      acc[kProfMoist] += Qk;
      acc[kProfMM] += Qk * Qk;
    }
    // StressProfiles
    if (in_pr) {
      const real s = (a.nu[L(i, j, k)] - nu_mol) / pb.tke_width;
      acc[kProfTKEsgs] += s * s;
      acc[kProfDissip] += tke_dissipation(gp, a, i, j, k);
    }
    if (k <= nz) {
      const real* nu = a.nu;
      if (u_pt) {
        const real U1 = a.U[L(i, j, k + 1)];
        acc[kProfUW] += (U1 + Uk) * (a.W[L(i + 1, j, k)] + Wk) / real(4);
        acc[kProfUWsgs] -=
            ((nu[L(i + 1, j, k + 1)] + nu[L(i + 1, j, k)] + nu[L(i, j, k + 1)] + nu[L(i, j, k)]) / real(4) - nu_mol) *
            (U1 - Uk) / dz;
        acc[kProfUZvisc] -= nu_mol * (U1 - Uk) / dz;
      }
      if (v_pt) {
        const real V1 = a.V[L(i, j, k + 1)];
        acc[kProfVW] += (V1 + Vk) * (a.W[L(i, j + 1, k)] + Wk) / real(4);
        acc[kProfVWsgs] -=
            ((nu[L(i, j + 1, k + 1)] + nu[L(i, j + 1, k)] + nu[L(i, j, k + 1)] + nu[L(i, j, k)]) / real(4) - nu_mol) *
            (V1 - Vk) / dz;
        acc[kProfVZvisc] -= nu_mol * (V1 - Vk) / dz;
      }
      if (u_pt && k >= 1 && k <= gp.Un[2])
        acc[kProfUUsgs] -= ((nu[L(i, j, k + 1)] + nu[L(i, j, k)]) / real(2) - nu_mol) *
                           (a.U[L(i + 1, j, k)] - a.U[L(i - 1, j, k)]) / gp.dx / real(2);
      if (v_pt && k >= 1 && k <= gp.Vn[2])
        acc[kProfVVsgs] -= ((nu[L(i, j + 1, k)] + nu[L(i, j, k)]) / real(2) - nu_mol) *
                           (a.V[L(i, j + 1, k)] - a.V[L(i, j - 1, k)]) / gp.dy / real(2);
      if (w_pt && k <= gp.Wn[2])
        acc[kProfWWsgs] -= ((nu[L(i, j, k + 1)] + nu[L(i, j, k)]) / real(2) - nu_mol) *
                           (a.W[L(i, j, k + 1)] - a.W[L(i, j, k - 1)]) / dz / real(2);
      // FluxSGSProfiles (subgrid part of the temperature flux starts at level 1)
      if (a.T) {
        const real dT = a.T[L(i, j, k + 1)] - a.T[L(i, j, k)];
        if (k >= 1) acc[kProfTempFlSgs] -= (((a.tdiff[L(i, j, k + 1)] + a.tdiff[L(i, j, k)]) / real(2) - dm) * dT) / dz;
        acc[kProfTempFlVisc] -= (dm * dT) / dz;
      }
      if (a.Q) {
        const real dQ = a.Q[L(i, j, k + 1)] - a.Q[L(i, j, k)];
        acc[kProfMoistFlSgs] -= (((a.tdiff[L(i, j, k + 1)] + a.tdiff[L(i, j, k)]) / real(2) - dm) * dQ) / dz;
        acc[kProfMoistFlVisc] -= (dm * dQ) / dz;
      }
    }
  }
  // all quantities in one block reduction: warps by shuffles, then across the warps
  __shared__ real red[kNumProfileQuantities][kProfileThreads / 32];
  const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
#pragma unroll
  for (int q = 0; q < kNumProfileQuantities; ++q) {
    const real v = warp_reduce(acc[q], [](real x, real y) { return x + y; });
    if (lane == 0) red[q][warp] = v;
  }
  __syncthreads();
  const int nl = pb.nlev;
  if (threadIdx.x < kNumProfileQuantities) {
    const int q = int(threadIdx.x);
    real v = 0;
    for (int w = 0; w < int(blockDim.x) / 32; ++w) v = v + red[q][w];
    pb.part[(long(q) * nl + k) * pb.chunks + blockIdx.y] = v;
  }
}

// The sums of the chunks, in their order, and the quantities that do not come from the columns.
static_assert(kNumProfileQuantities <= 32, "profile_finish_kernel: one thread per quantity in one warp");
__global__ void profile_finish_kernel(GridParams gp, ProfileArgs a, ProfileBuffers pb, const StepState* st) {
  if (!st->active) return;
  const int k = blockIdx.x, nz = gp.nz, nl = pb.nlev;
  real* cur = pb.cur;
  if (threadIdx.x < kNumProfileQuantities) {
    const int q = int(threadIdx.x);
    const real* part = pb.part + (long(q) * nl + k) * pb.chunks;
    real v = 0;
    for (int c = 0; c < pb.chunks; ++c) v = v + part[c];
    cur[q * nl + k] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (k <= nz) {
      cur[kProfTempFl * nl + k] = a.T && pb.adv_flux ? pb.adv_flux[0 * nl + k] : real(0);
      cur[kProfMoistFl * nl + k] = a.Q && pb.adv_flux ? pb.adv_flux[1 * nl + k] : real(0);
    }
    if (k == 0) {  // surface: the wall-model flux replaces the resolved viscous one
      for (int c = 0; c < 2; ++c) {
        if (c == 0 ? !a.T : !a.Q) continue;
        const int qs = c == 0 ? kProfTempFlSgs : kProfMoistFlSgs, qv = c == 0 ? kProfTempFlVisc : kProfMoistFlVisc;
        real S = c == 0 ? pb.ground_tflux : pb.ground_mflux;
        real& visc = cur[std::ptrdiff_t(qv) * nl];  // level 0
        if (fabs(S) < fabs(visc)) visc = 0;
        else S = S - visc;
        cur[std::ptrdiff_t(qs) * nl] = S;
      }
    }
  }
}

// TimeAveragedProfiles_TimeStep for every window, InstantaneousProfiles_TimeStep.
__global__ void profile_accumulate_kernel(ProfileBuffers pb, const StepState* st) {
  if (!st->active) return;
  const int n = kNumProfileQuantities * pb.nlev;
  const real t = real(st->time), dt = real(st->step_dt);
  for (int w = blockIdx.y; w < pb.n_windows; w += gridDim.y) {
    const real start = real(pb.win_start[w]), end = real(pb.win_end[w]);
    if (!(t >= start && t - dt <= end)) continue;
    const real weight = fmin(fmin(dt, t - start), fmin(end - (t - dt), end - start)) / (end - start);
    real* acc = pb.win + long(w) * n;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n; q += gridDim.x * blockDim.x)
      acc[q] = acc[q] + pb.cur[q] * weight;
  }
  if (blockIdx.y == 0 && st->prof_inst_trigger) {
    real* slot = pb.inst_ring + (st->prof_inst_number % pb.inst_capacity) * long(n);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n; q += gridDim.x * blockDim.x) slot[q] = pb.cur[q];
  }
}

}  // namespace

void launch_scalar_wall_points(const GridParams& gp, const PhysicsParams& pp, CVel u, real* nu, WallModel wm,
                               bool ghosts, const StepState* st, cudaStream_t s) {
  if (!(gp.wm_bottom || gp.wm_top)) return;
  const dim3 b(32, 8), g(div_up(gp.nx, b.x), div_up(gp.ny, b.y));
  scalar_wall_points_kernel<<<g, b, 0, s>>>(gp, pp, u.u, u.v, nu, wm, ghosts, st);
  cuda_check_launch();
}

void launch_profile_sums(const GridParams& gp, const PhysicsParams& pp, CVel u, const real* nu, const real* tdiff,
                         const real* temperature, const real* moisture, const ProfileBuffers& pb, const StepState* st,
                         cudaStream_t s) {
  if ((temperature || moisture) && !tdiff)
    throw std::runtime_error("launch_profile_sums: the scalar flux profiles need the diffusivity");
  const ProfileArgs a{.U = u.u, .V = u.v, .W = u.w, .nu = nu, .tdiff = tdiff, .T = temperature, .Q = moisture};
  profile_sums_kernel<<<dim3(pb.nlev, pb.chunks), kProfileThreads, 0, s>>>(gp, pp, a, pb, st);
  cuda_check_launch();
  profile_finish_kernel<<<pb.nlev, 32, 0, s>>>(gp, a, pb, st);
  cuda_check_launch();
}

void launch_profile_accumulate(const ProfileBuffers& pb, const StepState* st, cudaStream_t s) {
  const int n = kNumProfileQuantities * pb.nlev;
  const dim3 g(div_up(n, 256), std::max(1, std::min(pb.n_windows, 64)));
  profile_accumulate_kernel<<<g, 256, 0, s>>>(pb, st);
  cuda_check_launch();
}

}  // namespace elmm
