#pragma once

// Port of ELMM's synthetic turbulence generator (turbinlet.f90, Xie & Castro
// method, "XC"). It builds turbulent initial conditions on the host at start-up, in
// `real` precision with the same loop and summation order as the Fortran code, so that
// the initial field can be reproduced exactly. For a turbulent inlet boundary the
// solver then continues from state() on the device (physics/inlet_kernels.cu) and
// only draws the normals here (next_random).

#include <cstddef>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "init/rng.hpp"

namespace elmm {

// 2D array with Fortran lower bounds (first index fastest).
struct Array2 {
  int lo1 = 0, lo2 = 0, n1 = 0, n2 = 0;
  std::vector<real> v;
  Array2() = default;
  Array2(int l1, int u1, int l2, int u2, real init = 0)
      : lo1(l1), lo2(l2), n1(u1 - l1 + 1), n2(u2 - l2 + 1), v(static_cast<std::size_t>(n1) * n2, init) {}
  real& operator()(int i, int j) {
    return v[static_cast<std::size_t>(i - lo1) + static_cast<std::size_t>(j - lo2) * n1];
  }
  real operator()(int i, int j) const {
    return v[static_cast<std::size_t>(i - lo1) + static_cast<std::size_t>(j - lo2) * n1];
  }
  [[nodiscard]] int hi1() const { return lo1 + n1 - 1; }
  [[nodiscard]] int hi2() const { return lo2 + n2 - 1; }
  [[nodiscard]] real maxval() const;
};

class SyntheticTurbulenceGenerator {
 public:
  // `rng_threads` emulates the per-OpenMP-thread random streams of a Fortran run
  // with OMP_NUM_THREADS=rng_threads (1 = deterministic serial stream).
  SyntheticTurbulenceGenerator(const Config& c, const HostGrid& g, int rng_threads);

  // turbulence_generator_time_step + step_xc: advances the generator and
  // updates the inlet planes Uin/Vin/Win.
  void step(real dt);

  // the inlet planes Uin, Vin, Win: (-2:n_y+3, -2:n_z+3) of the respective component
  [[nodiscard]] const Array2& uin() const { return uin_; }
  [[nodiscard]] const Array2& vin() const { return vin_; }
  [[nodiscard]] const Array2& win() const { return win_; }

  // The per-thread random streams (shared by all random initialisation in ELMM).
  std::vector<rng::Xoroshiro128Plus>& streams() { return streams_; }

  // ---- the generator's state for the device version of step() (inlet boundary) ----
  struct State {
    int ny = 0, nz = 0;          // cells of the inlet plane
    int big_ny = 0, big_nz = 0;  // half widths of the filter
    int nu_y = 0, nu_z = 0;      // U points of the plane (flux compatibility)
    real compat = 0, t_lag = 1;
    std::vector<real> psi;     // 3 * ny * nz: the correlated fields
    std::vector<real> avg;     // 3 * ny * nz: the mean Uin, Vin, Win
    std::vector<real> tt;      // 6 * nz: the transform tensor per level
    std::vector<real> filter;  // (2 big_ny + 1) * (2 big_nz + 1)
  };
  [[nodiscard]] State state() const;
  // normals of one step per component: (ny + 2 big_ny) * (nz + 2 big_nz)
  [[nodiscard]] std::size_t random_size() const { return R_[0][1].size(); }
  // Copies the three sets of normals that the next step filters to dst (3 * random_size()),
  // then draws the following ones, as the end of step() does.
  void next_random(real* dst);

 private:
  Array2 uin_, vin_, win_;
  void fill_random(int slot);
  void periodic_copy();
  void filter(int slot);
  void bound_inlet(int component, Array2& a) const;

  const Config& c_;
  const HostGrid& g_;
  std::vector<rng::Xoroshiro128Plus> streams_;
  int ny_, nz_, bigNy_, bigNz_, jlo_, jup_, klo_, kup_;
  int n_comp_y_[3], n_comp_z_[3];
  std::vector<real> R_[3][2];    // Ru/Rv/Rw (jlo:jup, klo:kup) for slots 1,2
  std::vector<real> Psi_[3][2];  // (1:ny, 1:nz)
  std::vector<real> bfilt_;      // (-bigNy:bigNy, -bigNz:bigNz)
  std::vector<real> tt_[6];      // transform tensor per k (a11, a21, a22, a31, a32, a33)
  Array2 Uavg_, Vavg_, Wavg_;
  real compat_ = 0;
  real T_lag_;

  real& R(int c, int s, int j, int k) {
    return R_[c][s][static_cast<std::size_t>(j - jlo_) + static_cast<std::size_t>(k - klo_) * (jup_ - jlo_ + 1)];
  }
  real& Psi(int c, int s, int j, int k) {
    return Psi_[c][s][static_cast<std::size_t>(j - 1) + static_cast<std::size_t>(k - 1) * ny_];
  }
};

}  // namespace elmm
