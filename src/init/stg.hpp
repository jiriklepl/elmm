#pragma once

// Port of ELMM's synthetic turbulence generator (turbinlet.f90, Xie & Castro
// method, "XC") as used to build turbulent initial conditions. It runs on the
// host once at start-up, in `real` precision with the same loop and summation
// order as the Fortran code so that the initial field can be reproduced exactly.

#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "init/rng.hpp"

namespace elmm {

// 2D array with Fortran lower bounds (first index fastest).
struct Array2 {
  int lo1 = 0, lo2 = 0, n1 = 0, n2 = 0;
  std::vector<real> v;
  Array2() = default;
  Array2(int l1, int u1, int l2, int u2, real init = 0)
      : lo1(l1), lo2(l2), n1(u1 - l1 + 1), n2(u2 - l2 + 1), v(static_cast<std::size_t>(n1) * n2, init) {}
  real& operator()(int i, int j) { return v[static_cast<std::size_t>(i - lo1) + static_cast<std::size_t>(j - lo2) * n1]; }
  real operator()(int i, int j) const {
    return v[static_cast<std::size_t>(i - lo1) + static_cast<std::size_t>(j - lo2) * n1];
  }
  int hi1() const { return lo1 + n1 - 1; }
  int hi2() const { return lo2 + n2 - 1; }
  real maxval() const;
};

class SyntheticTurbulenceGenerator {
 public:
  // `rng_threads` emulates the per-OpenMP-thread random streams of a Fortran run
  // with OMP_NUM_THREADS=rng_threads (1 = deterministic serial stream).
  SyntheticTurbulenceGenerator(const Config& c, const HostGrid& g, int rng_threads);

  // turbulence_generator_time_step + step_xc: advances the generator and
  // updates the inlet planes Uin/Vin/Win.
  void step(real dt);

  Array2 Uin, Vin, Win;  // (-2:n_y+3, -2:n_z+3) of the respective component

  // The per-thread random streams (shared by all random initialisation in ELMM).
  std::vector<rng::Xoroshiro128Plus>& streams() { return streams_; }

 private:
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
