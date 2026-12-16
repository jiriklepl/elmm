#include "init/stg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "init/rng.hpp"

namespace elmm {

namespace {
constexpr real PI = std::numbers::pi_v<real>;
}

real Array2::maxval() const {
  real m = -std::numeric_limits<real>::max();
  for (const real x : v) m = std::max(m, x);
  return m;
}

SyntheticTurbulenceGenerator::SyntheticTurbulenceGenerator(const Config& c, const HostGrid& g, int rng_threads)
    : c_(c), g_(g), streams_(rng::make_thread_streams(std::max(1, rng_threads))), T_lag_(c.stg.T_lag) {
  const GridParams& p = g.p;
  const StgConfig& s = c.stg;
  if (s.direction != 1) throw std::runtime_error("turbulence generator: only x-directed generators are supported");
  if (s.profile < 1 || s.profile > 3)
    throw std::runtime_error("turbulence generator: mean profiles from files are not supported");
  const real karman = real(0.41);

  ny_ = p.ny;  // direction 1
  nz_ = p.nz;
  n_comp_y_[0] = p.Un[1];
  n_comp_y_[1] = p.Vn[1];
  n_comp_y_[2] = p.Wn[1];
  n_comp_z_[0] = p.Un[2];
  n_comp_z_[1] = p.Vn[2];
  n_comp_z_[2] = p.Wn[2];

  // ---- init_turbulence_profiles (Cholesky factor of the Reynolds stress) ----
  real ustar_surf = s.u_star;
  if (s.profile != 1 && ustar_surf <= 0) ustar_surf = std::abs(karman * s.U_ref / std::log(s.z0 / s.z_ref));
  const real R11 = s.stress[0], R22 = s.stress[1], R33 = s.stress[2];
  const real R21 = s.stress[3], R31 = s.stress[4], R32 = s.stress[5];
  std::vector<real> ustar_inlet(static_cast<std::size_t>(nz_) + 1);
  for (auto& t : tt_) t.resize(static_cast<std::size_t>(nz_) + 1);
  for (int k = 1; k <= nz_; ++k) {
    const real ust = ustar_surf * std::sqrt(std::max(real(1) + s.stress_gradient * g.zPr(k), real(1e-5)));
    ustar_inlet[std::size_t(k)] = ust;
    const real us2 = ust * ust;
    const real t1 = std::sqrt(us2 * R11);
    const real t2 = us2 * R21 / t1;
    const real t3 = std::sqrt(us2 * R22 - t2 * t2);
    const real t4 = us2 * R31 / t1;
    const real t5 = (us2 * R32 - t2 * t4) / t3;
    const real t6 = std::sqrt(us2 * R33 - t4 * t4 - t5 * t5);
    tt_[0][k] = t1;
    tt_[1][k] = t2;
    tt_[2][k] = t3;
    tt_[3][k] = t4;
    tt_[4][k] = t5;
    tt_[5][k] = t6;
  }

  // ---- init_mean_profiles ----
  Uavg_ = Array2(-2, n_comp_y_[0] + 3, -2, n_comp_z_[0] + 3, real(0));
  Vavg_ = Array2(-2, n_comp_y_[1] + 3, -2, n_comp_z_[1] + 3, real(0));
  Wavg_ = Array2(-2, n_comp_y_[2] + 3, -2, n_comp_z_[2] + 3, real(0));
  const auto set_u_level = [&](int k, real u) {
    for (int j = Uavg_.lo1; j <= Uavg_.hi1(); ++j) Uavg_(j, k) = u;
  };
  bool fix_direction = false;
  if (s.profile == 1) {  // constant
    for (int k = 1; k <= nz_; ++k) {
      set_u_level(k, s.Uinlet_vec[0]);
      for (int j = Vavg_.lo1; j <= Vavg_.hi1(); ++j) Vavg_(j, k) = s.Uinlet_vec[1];
      for (int j = Wavg_.lo1; j <= Wavg_.hi1(); ++j) Wavg_(j, k) = s.Uinlet_vec[2];
    }
  } else if (s.profile == 2) {  // logarithmic; below u*/2 a linear profile (the literal 1.22 is single precision)
    const real c122 = real(1.22f);
    if (s.U_ref != 0 && s.z_ref > 0) {
      const real ustar_prof = s.U_ref * karman / std::log(s.z_ref / s.z0);
      for (int k = 1; k <= nz_; ++k) {
        const real z = g.zPr(k);
        real u = z > 0 ? (ustar_prof / karman) * std::log(z / s.z0) : real(0);
        if (std::copysign(real(1), ustar_prof) * u < std::abs(ustar_prof) / 2) u = (ustar_prof / 2) * z / (s.z0 * c122);
        set_u_level(k, u);
      }
    } else {
      const real us1 = ustar_inlet[1];
      bool first_point = true;
      real z = g.zPr(1), u = 0;
      if (z > 0) {
        u = (us1 / karman) * std::log(z / s.z0);
        first_point = false;
      }
      set_u_level(1, u);
      for (int k = 2; k <= nz_; ++k) {
        z = g.zPr(k);
        if (z > 0 && first_point) {
          u = (us1 / karman) * std::log(z / s.z0);
          first_point = false;
        } else if (z > 0) {
          u = (ustar_inlet[std::size_t(k)] / karman) * std::log(z / g.zPr(k - 1)) + u;
        } else {
          u = 0;
        }
        if (std::copysign(real(1), us1) * u < std::abs(us1) / 2) u = (us1 / 2) * z / (s.z0 * c122);
        set_u_level(k, u);
      }
    }
    fix_direction = true;
  } else {  // power law
    for (int k = 1; k <= nz_; ++k) set_u_level(k, s.U_ref * std::pow(g.zPr(k) / s.z_ref, s.power_exponent));
  }
  if (fix_direction) {  // turn the profile into the direction of Uinlet (or of the wind angle)
    const int maxj = std::min({Uavg_.hi1(), Vavg_.hi1(), Wavg_.hi1()});
    const int maxk = std::min({Uavg_.hi2(), Vavg_.hi2(), Wavg_.hi2()});
    const real n23 = std::sqrt(s.Uinlet_vec[1] * s.Uinlet_vec[1] + s.Uinlet_vec[2] * s.Uinlet_vec[2]);
    if (s.Uinlet > 0 && n23 > 0) {
      for (int k = -2; k <= maxk; ++k)
        for (int j = -2; j <= maxj; ++j) {
          Vavg_(j, k) = (s.Uinlet_vec[1] / s.Uinlet) * Uavg_(j, k);
          Wavg_(j, k) = (s.Uinlet_vec[2] / s.Uinlet) * Uavg_(j, k);
          Uavg_(j, k) = (s.Uinlet_vec[0] / s.Uinlet) * Uavg_(j, k);
        }
    } else if (c.windangle != 0) {
      for (int k = -2; k <= maxk; ++k)
        for (int j = -2; j <= maxj; ++j) Vavg_(j, k) = Uavg_(j, k) * std::sin(c.windangle / real(180) * PI);
      for (auto& x : Uavg_.v) x = x * std::cos(c.windangle / real(180) * PI);
    }
  }

  // Invalid parameters (u_star = 0 with the constant profile, a Reynolds stress tensor that is
  // not positive definite, z0 or z_ref not positive) make ELMM continue with NaN in every
  // velocity of the run; stop with a message instead.
  for (int k = 1; k <= nz_; ++k)
    for (const auto& t : tt_)
      if (!std::isfinite(t[std::size_t(k)]))
        throw std::runtime_error(
            "turbulence generator: the Reynolds stresses are not finite; check u_star (needed with the constant "
            "profile), z0, z_ref and that the stress tensor is positive definite");
  for (const Array2* a : {&Uavg_, &Vavg_, &Wavg_})
    for (int k = 1; k <= nz_; ++k)
      for (int j = 1; j <= ny_; ++j)
        if (!std::isfinite((*a)(j, k)))
          throw std::runtime_error(
              "turbulence generator: the mean inlet profile is not finite; check U_ref, z0 and z_ref");

  // ---- filter sizes ----
  const auto nint = [](real x) { return static_cast<int>(std::lround(x)); };
  const int filtny = std::min(std::max(nint(s.L_y / p.dy), 1), int(std::ceil(real(1) * real(p.ny) / real(3))));
  const int filtnz = std::min(std::max(nint(s.L_z / p.dz), 1), int(std::ceil(real(1) * real(p.nz) / real(3))));
  bigNy_ = 2 * filtny;
  bigNz_ = 2 * filtnz;
  jlo_ = -bigNy_ + 1;
  jup_ = ny_ + bigNy_;
  klo_ = -bigNz_ + 1;
  kup_ = nz_ + bigNz_;
  const std::size_t nR = static_cast<std::size_t>(jup_ - jlo_ + 1) * (kup_ - klo_ + 1);
  for (auto& comp : R_)
    for (auto& slot : comp) slot.assign(nR, real(0));
  for (auto& comp : Psi_)
    for (auto& slot : comp) slot.assign(static_cast<std::size_t>(ny_) * nz_, real(0));

  fill_random(0);
  fill_random(1);
  periodic_copy();

  // ---- filter kernel ----
  std::vector<real> expsy(2 * bigNy_ + 1), expsz(2 * bigNz_ + 1);
  real bysum = 0, bzsum = 0;
  for (int i = -bigNy_; i <= bigNy_; ++i) {
    expsy[i + bigNy_] = std::exp(-PI * real(std::abs(i)) / real(bigNy_));
    bysum += expsy[i + bigNy_] * expsy[i + bigNy_];
  }
  bysum = std::sqrt(bysum);
  for (auto& e : expsy) e = e / bysum;
  for (int i = -bigNz_; i <= bigNz_; ++i) {
    expsz[i + bigNz_] = std::exp(-PI * real(std::abs(i)) / real(bigNz_));
    bzsum += expsz[i + bigNz_] * expsz[i + bigNz_];
  }
  bzsum = std::sqrt(bzsum);
  for (auto& e : expsz) e = e / bzsum;
  bfilt_.resize(expsy.size() * expsz.size());
  for (int k = -bigNz_; k <= bigNz_; ++k)
    for (int j = -bigNy_; j <= bigNy_; ++j)
      bfilt_[static_cast<std::size_t>(j + bigNy_) + static_cast<std::size_t>(k + bigNz_) * expsy.size()] =
          expsy[j + bigNy_] * expsz[k + bigNz_];

  filter(0);

  compat_ = 0;
  for (int k = 1; k <= n_comp_z_[0]; ++k)
    for (int j = 1; j <= n_comp_y_[0]; ++j) compat_ += Uavg_(j, k);

  uin_ = Array2(-2, n_comp_y_[0] + 3, -2, n_comp_z_[0] + 3, real(0));
  vin_ = Array2(-2, n_comp_y_[1] + 3, -2, n_comp_z_[1] + 3, real(0));
  win_ = Array2(-2, n_comp_y_[2] + 3, -2, n_comp_z_[2] + 3, real(0));
}

void SyntheticTurbulenceGenerator::fill_random(int slot) {
  // !$omp do collapse(2) over (k, j) with libgomp's static schedule; every thread
  // draws Ru, Rv, Rw per iteration from its own stream.
  const long nj = jup_ - jlo_ + 1, nk = kup_ - klo_ + 1, n = nj * nk;
  const int nt = static_cast<int>(streams_.size());
  for (int t = 0; t < nt; ++t) {
    long b = 0, e = 0;
    rng::static_chunk(n, nt, t, b, e);
    for (long it = b; it < e; ++it) {
      const int k = klo_ + static_cast<int>(it / nj);
      const int j = jlo_ + static_cast<int>(it % nj);
      for (int c = 0; c < 3; ++c) R(c, slot, j, k) = static_cast<real>(rng::normal(streams_[t]));
    }
  }
}

void SyntheticTurbulenceGenerator::periodic_copy() {
  if (c_.btype[South] == BcType::Periodic || c_.btype[North] == BcType::Periodic) {
    for (int s = 0; s < 2; ++s)
      for (int c = 0; c < 3; ++c)
        for (int k = klo_; k <= kup_; ++k) {
          for (int j = jlo_; j <= 0; ++j) R(c, s, j, k) = R(c, s, j + ny_, k);
          for (int j = ny_ + 1; j <= jup_; ++j) R(c, s, j, k) = R(c, s, j - ny_, k);
        }
  }
  if (c_.btype[Bottom] == BcType::Periodic || c_.btype[Top] == BcType::Periodic) {
    for (int s = 0; s < 2; ++s)
      for (int c = 0; c < 3; ++c) {
        for (int k = klo_; k <= 0; ++k)
          for (int j = jlo_; j <= jup_; ++j) R(c, s, j, k) = R(c, s, j, k + nz_);
        for (int k = nz_ + 1; k <= kup_; ++k)
          for (int j = jlo_; j <= jup_; ++j) R(c, s, j, k) = R(c, s, j, k - nz_);
      }
  }
}

void SyntheticTurbulenceGenerator::filter(int slot) {
  const std::size_t bw = 2 * static_cast<std::size_t>(bigNy_) + 1;
  for (int c = 0; c < 3; ++c)
    for (int k = 1; k <= nz_; ++k)
      for (int j = 1; j <= ny_; ++j) {
        real sum = 0;  // Fortran SUM: sequential, first index fastest
        for (int kk = -bigNz_; kk <= bigNz_; ++kk)
          for (int jj = -bigNy_; jj <= bigNy_; ++jj)
            sum += bfilt_[static_cast<std::size_t>(jj + bigNy_) + static_cast<std::size_t>(kk + bigNz_) * bw] *
                   R(c, slot, j + jj, k + kk);
        Psi(c, slot, j, k) = sum;
      }
}

// bound_Uin. Only the planes' interior values are ever read (the initial field, BoundUVW
// of the inlet), so these ghost values do not matter; free-slip sides, which ELMM treats like
// a Neumann copy for the tangential components, are handled like no-slip ones here.
void SyntheticTurbulenceGenerator::bound_inlet(int component, Array2& a) const {
  const int ny = n_comp_y_[component - 1], nz = n_comp_z_[component - 1];
  // bottom
  if (c_.btype[Bottom] == BcType::Periodic) {
    for (int j = 1; j <= ny; ++j) {
      a(j, -1) = a(j, nz - 1);
      a(j, 0) = a(j, nz);
    }
  } else {  // no-slip
    for (int j = 1; j <= ny; ++j) {
      if (component == 3) {
        a(j, 0) = 0;
        a(j, -1) = -a(j, 1);
      } else {
        a(j, -1) = -a(j, 2);
        a(j, 0) = -a(j, 1);
      }
    }
  }
  // top
  if (c_.btype[Top] == BcType::Periodic) {
    for (int j = 1; j <= ny; ++j) {  // NOTE: ELMM copies nz-1:nz here (not 1:2); kept as is
      a(j, nz + 1) = a(j, nz - 1);
      a(j, nz + 2) = a(j, nz);
    }
  } else {
    for (int j = 1; j <= ny; ++j) {
      if (component == 3) {
        a(j, nz + 1) = 0;
        a(j, nz + 2) = -a(j, nz);
      } else {
        const real a1 = a(j, nz), a2 = a(j, nz - 1);
        a(j, nz + 1) = -a1;
        a(j, nz + 2) = -a2;
      }
    }
  }
  // south / north: periodic or no-slip (validated by the configuration)
  if (c_.btype[South] == BcType::Periodic) {
    for (int k = -1; k <= nz + 2; ++k) {
      a(0, k) = a(ny, k);
      a(-1, k) = a(ny - 1, k);
    }
  } else {
    for (int k = -1; k <= nz + 2; ++k) {
      if (component == 2) {
        a(0, k) = 0;
        a(-1, k) = -a(1, k);
      } else {
        a(0, k) = -a(1, k);
        a(-1, k) = -a(2, k);
      }
    }
  }
  if (c_.btype[North] == BcType::Periodic) {
    for (int k = -1; k <= nz + 2; ++k) {
      a(ny + 1, k) = a(1, k);
      a(ny + 2, k) = a(2, k);
    }
  } else {
    for (int k = -1; k <= nz + 2; ++k) {
      if (component == 2) {
        a(ny + 1, k) = 0;
        a(ny + 2, k) = -a(ny, k);
      } else {
        const real a1 = a(ny, k), a2 = a(ny - 1, k);
        a(ny + 1, k) = -a1;
        a(ny + 2, k) = -a2;
      }
    }
  }
}

void SyntheticTurbulenceGenerator::step(real dt) {
  filter(1);
  const real decay = std::exp(-PI * dt / (real(2) * T_lag_));
  const real mix = std::sqrt(real(1) - std::exp(-PI * dt / T_lag_));
  for (auto& c : Psi_) {
    auto& p1 = c[0];
    const auto& p2 = c[1];
    for (real& i : p1) i = i * decay;
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = p1[i] + p2[i] * mix;
  }
  std::ranges::fill(uin_.v, real(0));
  std::ranges::fill(vin_.v, real(0));
  std::ranges::fill(win_.v, real(0));
  for (int k = 1; k <= nz_; ++k)
    for (int j = 1; j <= ny_; ++j) {
      const real Ui = Psi(0, 0, j, k), Vi = Psi(1, 0, j, k), Wi = Psi(2, 0, j, k);
      uin_(j, k) = Uavg_(j, k) + tt_[0][k] * Ui;
      vin_(j, k) = Vavg_(j, k) + tt_[1][k] * Ui + tt_[2][k] * Vi;
      win_(j, k) = Wavg_(j, k) + tt_[3][k] * Ui + tt_[4][k] * Vi + tt_[5][k] * Wi;
    }
  real psum = 0;
  for (int k = 1; k <= n_comp_z_[0]; ++k)
    for (int j = 1; j <= n_comp_y_[0]; ++j) psum += uin_(j, k);
  // NOTE: ELMM *adds* (sum - compat)/N, which doubles rather than removes the
  // deviation of the inlet flux; reproduced as is (only affects the initial field).
  psum = psum - compat_;
  psum = psum / real(n_comp_y_[0] * n_comp_z_[0]);
  for (auto& x : uin_.v) x = x + psum;

  bound_inlet(1, uin_);
  bound_inlet(2, vin_);
  bound_inlet(3, win_);

  fill_random(1);
  periodic_copy();
}

SyntheticTurbulenceGenerator::State SyntheticTurbulenceGenerator::state() const {
  State st;
  st.ny = ny_;
  st.nz = nz_;
  st.big_ny = bigNy_;
  st.big_nz = bigNz_;
  st.nu_y = n_comp_y_[0];
  st.nu_z = n_comp_z_[0];
  st.compat = compat_;
  st.t_lag = T_lag_;
  const std::size_t np = static_cast<std::size_t>(ny_) * nz_;
  for (const auto& c : Psi_) st.psi.insert(st.psi.end(), c[0].begin(), c[0].end());
  st.avg.resize(3 * np);
  st.tt.resize(6 * static_cast<std::size_t>(nz_));
  for (int k = 1; k <= nz_; ++k) {
    for (int j = 1; j <= ny_; ++j) {
      const std::size_t q = static_cast<std::size_t>(j - 1) + static_cast<std::size_t>(k - 1) * ny_;
      st.avg[q] = Uavg_(j, k);
      st.avg[np + q] = Vavg_(j, k);
      st.avg[2 * np + q] = Wavg_(j, k);
    }
    for (int t = 0; t < 6; ++t)
      st.tt[static_cast<std::size_t>(t) * nz_ + (k - 1)] = tt_[t][static_cast<std::size_t>(k)];
  }
  st.filter = bfilt_;
  return st;
}

void SyntheticTurbulenceGenerator::next_random(real* dst) {
  for (const auto& comp : R_) dst = std::ranges::copy(comp[1], dst).out;
  fill_random(1);
  periodic_copy();
}

}  // namespace elmm
