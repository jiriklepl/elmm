// Pressure projection kernels (pressure.f90: PrePoisson, PostPoisson,
// FixPressureToReference) and generic ghost filling.

#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/launch_limits.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "physics/kernels.hpp"
#include "physics/state.hpp"

namespace elmm {

namespace {

constexpr dim3 kBlock3(32, kPressureBlockY, 2);  // its y extent bounds ny (core/launch_limits.hpp)
dim3 grid3(int nx, int ny, int nz) {
  return {static_cast<unsigned>(div_up(nx, kBlock3.x)), static_cast<unsigned>(div_up(ny, kBlock3.y)),
          static_cast<unsigned>(div_up(nz, kBlock3.z))};
}

__device__ __forceinline__ real stage_dt2(int stage, const StepState* st) {
  if (stage == 0) return real(1);
  const real alpha = stage == 1 ? real(4) / real(15) : (stage == 2 ? real(1) / real(15) : real(1) / real(6));
  return real(2) * alpha * st->dt;
}

// RHS = div(U) / dt2 (2nd-order, uniform grid)
__global__ void divergence_kernel(GridParams gp, const real* __restrict__ U, const real* __restrict__ V,
                                  const real* __restrict__ W, real* __restrict__ rhs, int stage, const StepState* st,
                                  const unsigned char* __restrict__ ib_faces) {
  if (!st->active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
  if (i > gp.nx || j > gp.ny || k > gp.nz) return;
  const Layout& L = gp.L;
  const real dt2_rec = real(1) / stage_dt2(stage, st);
  const int id = L(i, j, k);
  real r = (U[id] - U[id - 1]) * (real(1) / gp.dx) + (V[id] - V[id - L.sj]) * (real(1) / gp.dy) +
           (W[id] - W[id - L.sk]) * (real(1) / gp.dz);
  if (ib_faces) {  // IBMassSources, in the order its loops add to this cell
    const unsigned f = ib_faces[id];
    if (f) {
      real q = 0;
      if (f & 1u) q = q - U[id - 1] / gp.dx;
      if (f & 2u) q = q + U[id] / gp.dx;
      if (f & 4u) q = q - V[id - L.sj] / gp.dy;
      if (f & 8u) q = q + V[id] / gp.dy;
      if (f & 16u) q = q - W[id - L.sk] / gp.dz;
      if (f & 32u) q = q + W[id] / gp.dz;
      r = r - q;
    }
  }
  rhs[id] = r * dt2_rec;
}

__device__ __forceinline__ int next_index(int i, int n, bool periodic) {
  return i < n ? i + 1 : (periodic ? 1 : n);  // Bound_Phi: periodic copy or Neumann mirror
}

// U -= dt2 * grad(Phi); Pr = Pr + Phi (PostPoisson, 2nd order).
// ELMM then shifts Pr so that its mean over the top layer is zero
// (FixPressureToReference). Pressure enters the dynamics only through
// differences, so the shift is applied lazily when Pr is output (see the
// end-of-step kernel, which computes the reference once per step).
__global__ void projection_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                                  real* __restrict__ pr, const real* __restrict__ phi, int stage, bool velocity_ghosts,
                                  const StepState* st) {
  if (!st->active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
  if (i > gp.nx || j > gp.ny || k > gp.nz) return;
  const Layout& L = gp.L;
  const real dt2 = stage_dt2(stage, st);
  const real p0 = phi[L(i, j, k)];
  const auto update = [&](real* f, int comp, const int* n, real A, real dphi) {
    if (i > n[0] || j > n[1] || k > n[2]) return;
    const real v = f[L(i, j, k)] - A * dphi;
    if (velocity_ghosts) store_with_ghosts(f, L, gp.ghost_vel[comp], i, j, k, v);
    else f[L(i, j, k)] = v;
  };
  update(U, 0, gp.Un, dt2 / gp.dx, phi[L(next_index(i, gp.nx, gp.periodic[0]), j, k)] - p0);
  update(V, 1, gp.Vn, dt2 / gp.dy, phi[L(i, next_index(j, gp.ny, gp.periodic[1]), k)] - p0);
  update(W, 2, gp.Wn, dt2 / gp.dz, phi[L(i, j, next_index(k, gp.nz, gp.periodic[2]))] - p0);
  store_with_ghosts(pr, L, gp.ghost_p, i, j, k, pr[L(i, j, k)] + p0);
}

// Fills all ghost cells of U, V, W from the interior (BoundUVW, gather form).
__global__ void fill_velocity_ghosts_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V,
                                            real* __restrict__ W) {
  const Layout& L = gp.L;
  const long id = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (id >= L.size) return;
  const int ii = static_cast<int>(id % L.sj), jj = static_cast<int>((id / L.sj) % L.ext_y()),
            kk = static_cast<int>(id / L.sk);
  const int i = ii + 1 - L.g, j = jj + 1 - L.g, k = kk + 1 - L.g;
  for (int c = 0; c < 3; ++c) {
    real* const f = c == 0 ? U : (c == 1 ? V : W);
    const GhostSpec& gs = gp.ghost_vel[c];
    const bool interior = i >= 1 && i <= gs.ax[0].n && j >= 1 && j <= gs.ax[1].n && k >= 1 && k <= gs.ax[2].n;
    if (interior) continue;
    real sign = 1;
    const int si = axis_source(gs.ax[0], i, sign);
    const int sj = axis_source(gs.ax[1], j, sign);
    const int sk = axis_source(gs.ax[2], k, sign);
    // indices beyond the component's ghost band (e.g. W(Wnz+3) only exists through allocation) are skipped
    if (si < 1 || si > gs.ax[0].n || sj < 1 || sj > gs.ax[1].n || sk < 1 || sk > gs.ax[2].n) continue;
    f[id] = sign == 0 ? real(0) : sign * f[L(si, sj, sk)];
  }
}

// BoundUVW on the turbulent inlet (western side) for the points with interior j, k:
// U(0) = Uin and the outer layers extrapolate through it; V and W extrapolate through
// Vin, Win at the boundary between the first point and the first ghost one. ELMM's y and z
// passes then run over these ghost columns as well, hence the images.
__global__ void inlet_ghosts_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                                    const StepState* st) {
  if (st && !st->active) return;
  const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int c = blockIdx.z;
  const GhostSpec& gs = gp.ghost_vel[c];
  if (j > gs.ax[1].n || k > gs.ax[2].n) return;
  const Layout& L = gp.L;
  real* f = c == 0 ? U : (c == 1 ? V : W);
  const real in = gp.inlet[c][(j - 1) + (k - 1) * gp.ny];
  const int first = c == 0 ? 0 : 1;  // U(0) lies on the boundary
  if (c == 0) store_with_yz_ghosts(f, L, gs, 0, j, k, in);
#pragma unroll
  for (int m = 1; m <= 3 - (c == 0 ? 1 : 0); ++m)
    store_with_yz_ghosts(f, L, gs, first - m, j, k, in + (in - f[L(m, j, k)]));
}

// Free slip: every ghost layer beyond the first copies the first one (which
// store_with_ghosts wrote), along `axis`, for all (padded) indices a, b of the
// other two axes. BoundUVW does x, then y over all x, then z over all x and y,
// so the axes are launched in that order.
__global__ void replicate_ghosts_kernel(GridParams gp, real* __restrict__ U, real* __restrict__ V, real* __restrict__ W,
                                        AxisMap m0, AxisMap m1, AxisMap m2, int axis, int ext_a, int ext_b,
                                        const StepState* st) {
  if (st && !st->active) return;
  const Layout& L = gp.L;
  const int aa = blockIdx.x * blockDim.x + threadIdx.x, bb = blockIdx.y * blockDim.y + threadIdx.y;
  if (aa >= ext_a || bb >= ext_b) return;
  const int a = aa + 1 - L.g, b = bb + 1 - L.g;
  const int c = blockIdx.z;
  real* f = c == 0 ? U : (c == 1 ? V : W);
  const AxisMap m = c == 0 ? m0 : (c == 1 ? m1 : m2);
  const auto at = [&](int q) { return axis == 0 ? L(q, a, b) : (axis == 1 ? L(a, q, b) : L(a, b, q)); };
  if (m.lo == AxisRule::CopyEdge) {
    const real v = f[at(0)];
    for (int q = 1; q < m.ghost; ++q) f[at(-q)] = v;
  }
  if (m.hi == AxisRule::CopyEdge) {
    const real v = f[at(m.n + 1)];
    for (int q = 2; q <= m.ghost; ++q) f[at(m.n + q)] = v;
  }
}

__global__ void fill_scalar_kernel(real* f, long n, real v) {
  const long id = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (id < n) f[id] = v;
}

}  // namespace

void launch_divergence(const GridParams& gp, CVel u, real* rhs, int stage, const StepState* st, cudaStream_t s,
                       const unsigned char* ib_faces) {
  divergence_kernel<<<grid3(gp.nx, gp.ny, gp.nz), kBlock3, 0, s>>>(gp, u.u, u.v, u.w, rhs, stage, st, ib_faces);
  cuda_check_launch();
}

void launch_projection(const GridParams& gp, Vel u, real* pr, const real* phi, int stage, bool velocity_ghosts,
                       const StepState* st, cudaStream_t s) {
  projection_kernel<<<grid3(gp.nx, gp.ny, gp.nz), kBlock3, 0, s>>>(gp, u.u, u.v, u.w, pr, phi, stage, velocity_ghosts,
                                                                   st);
  cuda_check_launch();
}

void launch_fill_velocity_ghosts(const GridParams& gp, Vel u, cudaStream_t s) {
  const int b = 256;
  fill_velocity_ghosts_kernel<<<div_up(gp.L.size, b), b, 0, s>>>(gp, u.u, u.v, u.w);
  cuda_check_launch();
  if (gp.inlet[0]) launch_replicate_ghosts(gp, u, nullptr, s);  // the ghost cells of the inlet
}

void launch_replicate_ghosts(const GridParams& gp, Vel u, const StepState* st, cudaStream_t s) {
  if (gp.inlet[0]) {
    const dim3 b(32, 8), g(div_up(gp.ny, b.x), div_up(gp.nz, b.y), 3);
    inlet_ghosts_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, st);
    cuda_check_launch();
  }
  if (!(has_replicated_ghosts(gp.ghost_vel[0]) || has_replicated_ghosts(gp.ghost_vel[1]) ||
        has_replicated_ghosts(gp.ghost_vel[2])))
    return;
  const int ext[3] = {gp.L.ext_x(), gp.L.ext_y(), gp.L.ext_z()};
  for (int axis = 0; axis < 3; ++axis) {
    bool any = false;
    for (const auto& c : gp.ghost_vel) {
      const AxisMap& m = c.ax[axis];
      any |= m.ghost > 1 && (m.lo == AxisRule::CopyEdge || m.hi == AxisRule::CopyEdge);
    }
    if (!any) continue;
    const int ea = ext[axis == 0 ? 1 : 0], eb = ext[axis == 2 ? 1 : 2];
    const dim3 b(32, 8), g(div_up(ea, b.x), div_up(eb, b.y), 3);
    replicate_ghosts_kernel<<<g, b, 0, s>>>(gp, u.u, u.v, u.w, gp.ghost_vel[0].ax[axis], gp.ghost_vel[1].ax[axis],
                                            gp.ghost_vel[2].ax[axis], axis, ea, eb, st);
    cuda_check_launch();
  }
}

void launch_fill_scalar(real* f, long n, real value, cudaStream_t s) {
  if (n <= 0) return;
  const int b = 256;
  fill_scalar_kernel<<<div_up(n, b), b, 0, s>>>(f, n, value);
  cuda_check_launch();
}

}  // namespace elmm
