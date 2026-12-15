// GPU kernel tests: ghost-cell scatter vs. gather consistency, the Poisson
// solver against the discrete Laplacian, and the projection step.

#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "config/config.hpp"
#include "core/cuda_utils.hpp"
#include "core/grid.hpp"
#include "core/layout.hpp"
#include "core/precision.hpp"
#include "init/initial_conditions.hpp"
#include "init/stg.hpp"
#include "physics/kernels.hpp"
#include "physics/poisson.hpp"
#include "physics/state.hpp"
#include "solver/effective_config.hpp"
#include "solver/turbulent_inlet.hpp"

namespace elmm {

namespace {

Config small_channel(int nx, int ny, int nz) {
  Config c = Config::load(std::string(ELMM_CASES_DIR) + "/channel");
  c.nx = nx;
  c.ny = ny;
  c.nz = nz;
  return c;
}

std::vector<real> random_interior(const GridParams& gp, const int* n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<real> d(-1, 1);
  std::vector<real> f(std::size_t(gp.L.size), real(0));
  for (int k = 1; k <= n[2]; ++k)
    for (int j = 1; j <= n[1]; ++j)
      for (int i = 1; i <= n[0]; ++i) f[std::size_t(gp.L(i, j, k))] = d(gen);
  return f;
}

__global__ void scatter_kernel(GridParams gp, const real* src, real* u, real* v, real* w) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1, j = blockIdx.y + 1, k = blockIdx.z + 1;
  const Layout& L = gp.L;
  real* f[3] = {u, v, w};
  const int* n[3] = {gp.Un, gp.Vn, gp.Wn};
  for (int c = 0; c < 3; ++c)
    if (i <= n[c][0] && j <= n[c][1] && k <= n[c][2])
      store_with_ghosts(f[c], L, gp.ghost_vel[c], i, j, k, src[c * L.size + L(i, j, k)]);
}

// Keeps the multiprocessors busy (contention for the stream-ordering test).
__global__ void spin_kernel(float* a, std::size_t n) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    for (int k = 0; k < 200; ++k) a[i] = a[i] * 0.999F + 0.001F;
}

__global__ void count_unequal_kernel(const float* a, std::size_t n, float expect, unsigned* bad) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < n && a[i] != expect) atomicAdd(bad, 1U);
}

__global__ void fill_kernel(float* a, std::size_t n, float v) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < n) a[i] = v;
}

StepState* active_state() {
  static const DeviceBuffer<StepState> st(1);
  StepState s{};
  s.active = 1;
  cuda_check(cudaMemcpy(st.get(), &s, sizeof s, cudaMemcpyHostToDevice));
  return st.get();
}

}  // namespace

TEST_CASE("the solver stream is ordered with uploads and downloads", "[kernels]") {
  // DeviceBuffer copies on the legacy default stream. A non-blocking stream does not wait
  // for those copies (and a cudaMemcpy from pageable memory may return before its last chunk
  // has arrived), nor do they wait for the kernels on it. With work on a stream of its own,
  // as from another process sharing the GPU, a non-blocking solver stream makes the
  // unsynchronised downloads below read stale values (the stale uploads needed the load of
  // another process to show).
  const std::size_t n = std::size_t(1) << 24;
  const auto blocks = static_cast<unsigned>((n + 255) / 256);
  struct StreamDeleter {
    void operator()(cudaStream_t s) const { cudaStreamDestroy(s); }
  };
  const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDeleter> other([] {
    cudaStream_t s = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return s;
  }());
  const PinnedBuffer<float> pinned(n);
  const DeviceBuffer<float> busy_copy(n), busy_kernel(n);
  DeviceBuffer<float> field(n);
  const DeviceBuffer<unsigned> bad(1);
  const Stream s;
  std::vector<float> host(n);
  int stale_after_upload = 0, stale_download = 0;
  for (int t = 1; t <= 10; ++t) {
    cuda_check(cudaMemcpyAsync(busy_copy.get(), pinned.get(), n * sizeof(float), cudaMemcpyHostToDevice, other.get()));
    spin_kernel<<<blocks, 256, 0, other.get()>>>(busy_kernel.get(), n);
    cuda_check_launch();
    std::ranges::fill(host, float(t));
    cuda_check(cudaMemsetAsync(bad.get(), 0, sizeof(unsigned), s.get()));
    field.upload(host.data(), n);
    count_unequal_kernel<<<blocks, 256, 0, s.get()>>>(field.get(), n, float(t), bad.get());
    cuda_check_launch();
    s.sync();
    unsigned b = 0;
    bad.download(&b, 1);
    stale_after_upload += b > 0 ? 1 : 0;
    fill_kernel<<<blocks, 256, 0, s.get()>>>(field.get(), n, float(-t));
    cuda_check_launch();
    field.download(host.data(), n);  // no synchronisation: the stream must order it
    stale_download += std::ranges::any_of(host, [t](float x) { return x != float(-t); }) ? 1 : 0;
    cuda_check(cudaStreamSynchronize(other.get()));
  }
  CHECK(stale_after_upload == 0);
  CHECK(stale_download == 0);
}

TEST_CASE("ghost scatter reproduces BoundUVW (gather)", "[kernels]") {
  const Config c = small_channel(16, 12, 10);
  const GridParams gp = HostGrid::make(c).p;
  const auto n = std::size_t(gp.L.size);
  const int* ns[3] = {gp.Un, gp.Vn, gp.Wn};
  std::vector<real> src;
  for (int comp = 0; comp < 3; ++comp) {
    auto f = random_interior(gp, ns[comp], 7 + comp);
    src.insert(src.end(), f.begin(), f.end());
  }
  DeviceBuffer<real> d_src(3 * n), g[3], s[3];
  d_src.upload(src.data(), src.size());
  for (int comp = 0; comp < 3; ++comp) {
    g[comp].allocate(n);
    g[comp].upload(src.data() + comp * n, n);
    s[comp].allocate(n);
    s[comp].zero();
  }
  launch_fill_velocity_ghosts(gp, Vel{.u = g[0].get(), .v = g[1].get(), .w = g[2].get()}, nullptr);
  scatter_kernel<<<dim3(1, gp.ny, gp.nz), 32>>>(gp, d_src.get(), s[0].get(), s[1].get(), s[2].get());
  cuda_check(cudaDeviceSynchronize());
  for (int comp = 0; comp < 3; ++comp) {
    std::vector<real> a(n), b(n);
    g[comp].download(a.data(), n);
    s[comp].download(b.data(), n);
    long mismatches = 0;
    // compare over ELMM's allocation of the component: 1-g .. n_c+g
    for (int k = 1 - gp.L.g; k <= ns[comp][2] + gp.L.g; ++k)
      for (int j = 1 - gp.L.g; j <= ns[comp][1] + gp.L.g; ++j)
        for (int i = 1 - gp.L.g; i <= ns[comp][0] + gp.L.g; ++i)
          if (a[std::size_t(gp.L(i, j, k))] != b[std::size_t(gp.L(i, j, k))]) ++mismatches;
    INFO("component " << comp);
    CHECK(mismatches == 0);
  }
}

TEST_CASE("Poisson solver inverts the 2nd-order Laplacian (periodic x,y; Neumann z)", "[kernels]") {
  const Config c = small_channel(32, 16, 24);
  const GridParams gp = HostGrid::make(c).p;
  const Layout& L = gp.L;
  const int n3[3] = {gp.nx, gp.ny, gp.nz};
  auto rhs = random_interior(gp, n3, 3);
  double mean = 0;
  for (int k = 1; k <= gp.nz; ++k)
    for (int j = 1; j <= gp.ny; ++j)
      for (int i = 1; i <= gp.nx; ++i) mean += rhs[std::size_t(L(i, j, k))];
  mean /= double(gp.nx) * gp.ny * gp.nz;
  for (int k = 1; k <= gp.nz; ++k)
    for (int j = 1; j <= gp.ny; ++j)
      for (int i = 1; i <= gp.nx; ++i) rhs[std::size_t(L(i, j, k))] -= real(mean);  // compatibility

  PoissonSolver solver(c, gp);
  DeviceBuffer<real> d_rhs(std::size_t(L.size)), d_phi(std::size_t(L.size));
  d_rhs.upload(rhs.data(), rhs.size());
  d_phi.zero();
  solver.solve(d_phi.get(), d_rhs.get(), nullptr);
  cuda_check(cudaDeviceSynchronize());
  std::vector<real> phi(std::size_t(L.size));
  d_phi.download(phi.data(), phi.size());

  const auto P = [&](int i, int j, int k) {
    i = (i - 1 + gp.nx) % gp.nx + 1;
    j = (j - 1 + gp.ny) % gp.ny + 1;
    k = std::clamp(k, 1, gp.nz);  // staggered Neumann: phi(0) = phi(1)
    return double(phi[std::size_t(L(i, j, k))]);
  };
  double err = 0, ref = 0;
  for (int k = 1; k <= gp.nz; ++k)
    for (int j = 1; j <= gp.ny; ++j)
      for (int i = 1; i <= gp.nx; ++i) {
        const double lap = (P(i + 1, j, k) - 2 * P(i, j, k) + P(i - 1, j, k)) / (gp.dx * gp.dx) +
                           (P(i, j + 1, k) - 2 * P(i, j, k) + P(i, j - 1, k)) / (gp.dy * gp.dy) +
                           (P(i, j, k + 1) - 2 * P(i, j, k) + P(i, j, k - 1)) / (gp.dz * gp.dz);
        err = std::max(err, std::abs(lap - rhs[std::size_t(L(i, j, k))]));
        ref = std::max(ref, std::abs(double(rhs[std::size_t(L(i, j, k))])));
      }
  INFO("max residual " << err << " vs max rhs " << ref);
  CHECK(err < 1e-3 * ref);
}

TEST_CASE("projection makes the velocity discretely divergence free", "[kernels]") {
  const Config c = small_channel(32, 16, 24);
  const GridParams gp = HostGrid::make(c).p;
  const Layout& L = gp.L;
  const auto n = std::size_t(L.size);
  const int* ns[3] = {gp.Un, gp.Vn, gp.Wn};
  DeviceBuffer<real> u[3], pr(n), phi(n), rhs(n);
  for (int comp = 0; comp < 3; ++comp) {
    auto f = random_interior(gp, ns[comp], 11 + comp);
    u[comp].allocate(n);
    u[comp].upload(f.data(), n);
  }
  pr.zero();
  phi.zero();
  const Vel v{.u = u[0].get(), .v = u[1].get(), .w = u[2].get()};
  StepState* st = active_state();
  PoissonSolver solver(c, gp);
  const auto max_div = [&] {
    launch_fill_velocity_ghosts(gp, v, nullptr);
    launch_divergence(gp, v, rhs.get(), 0, st, nullptr);
    cuda_check(cudaDeviceSynchronize());
    std::vector<real> r(n);
    rhs.download(r.data(), n);
    double m = 0;
    for (int k = 1; k <= gp.nz; ++k)
      for (int j = 1; j <= gp.ny; ++j)
        for (int i = 1; i <= gp.nx; ++i) m = std::max(m, std::abs(double(r[std::size_t(L(i, j, k))])));
    return m;
  };
  const double before = max_div();
  solver.solve(phi.get(), rhs.get(), nullptr);
  launch_projection(gp, v, pr.get(), phi.get(), 0, true, st, nullptr);
  const double after = max_div();
  INFO("max divergence before " << before << ", after " << after);
  CHECK(after < 1e-4 * before);
}

TEST_CASE("one step of the turbulence generator agrees on the host and the device", "[kernels][inlet]") {
  // the generator as the initial conditions leave it: stepped once by step() on the host and
  // once by the inlet kernels (one set of normals, drawn by the host)
  const Config c = Config::load(std::string(ELMM_CASES_DIR) + "/../tests/cases/inlet_walls");
  const EffectiveConfig e = EffectiveConfig::derive(c, RunOptions{});
  std::unique_ptr<SyntheticTurbulenceGenerator> gen;
  (void)make_initial_fields(e, 1, true, &gen);
  REQUIRE(gen);
  SyntheticTurbulenceGenerator host = *gen;
  TurbulentInlet inlet(std::move(gen), 1);
  const real dt = real(0.05);
  inlet.draw(0, 1);
  StepState s{};
  s.active = 1;
  s.dt = dt;
  DeviceBuffer<StepState> st(1);
  st.upload(&s, 1);
  launch_inlet_step(inlet.device(), st.get(), nullptr);
  cuda_check(cudaDeviceSynchronize());
  host.step(dt);

  const InletDev& d = inlet.device();
  const auto np = std::size_t(d.ny) * std::size_t(d.nz);
  const Array2* planes[3] = {&host.uin(), &host.vin(), &host.win()};
  // the points of each component inside the domain: bound_inlet sets the wall faces of V and
  // W on the host, which the device leaves to the ghost-cell kernels
  const GridParams& gp = e.grid.p;
  const int* extent[3] = {gp.Un, gp.Vn, gp.Wn};
  // the device contracts multiplications and additions into FMAs, the host does not
  const double tol = sizeof(real) == sizeof(float) ? 1e-5 : 1e-12;
  for (int comp = 0; comp < 3; ++comp) {
    std::vector<real> dev(np);
    cuda_check(cudaMemcpy(dev.data(), inlet.plane(comp), np * sizeof(real), cudaMemcpyDeviceToHost));
    double scale = 0, err = 0;
    for (int k = 1; k <= extent[comp][2]; ++k)
      for (int j = 1; j <= extent[comp][1]; ++j) {
        const double h = (*planes[comp])(j, k), g = dev[std::size_t(j - 1) + std::size_t(k - 1) * std::size_t(d.ny)];
        scale = std::max(scale, std::abs(h));
        err = std::max(err, std::abs(h - g));
      }
    INFO("component " << comp << ": max |host - device| " << err << " of " << scale);
    CHECK(scale > 0);
    CHECK(err <= tol * scale);
  }
}

}  // namespace elmm
