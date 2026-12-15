#include "io/profiles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "config/config.hpp"
#include "core/grid.hpp"
#include "core/precision.hpp"
#include "io/out_file.hpp"
#include "physics/kernels.hpp"
#include "solver/effective_config.hpp"

namespace elmm {

namespace {

constexpr int kDigits = sizeof(real) == 4 ? 9 : 17;   // significant digits
constexpr int kExpDigits = sizeof(real) == 4 ? 2 : 3;  // exponent digits
constexpr int kWidth = sizeof(real) == 4 ? 16 : 25;   // list-directed field width

// Decimal exponent E of x rounded to kDigits significant digits (x = m 10^E, 1 <= m < 10),
// and the mantissa digits.
int decimal_exponent(double x, std::string& digits) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*e", kDigits - 1, std::fabs(x));
  const std::string s(buf);
  const std::size_t e = s.find('e');
  digits = s.substr(0, 1) + s.substr(2, e - 2);
  return std::stoi(s.substr(e + 1));
}

std::string exponent_text(int e) {
  char buf[16];
  std::snprintf(buf, sizeof buf, "%c%0*d", e < 0 ? '-' : '+', kExpDigits, std::abs(e));
  return buf;
}

// F form of G editing, or empty if the value needs the E form.
std::string g_fixed(double x) {
  std::string digits;
  int decimals = 0;
  if (x == 0) {
    decimals = kDigits - 1;
  } else {
    const int E = decimal_exponent(x, digits);
    if (E < -1 || E + 1 > kDigits) return {};
    decimals = kDigits - (E + 1);
  }
  char buf[128];
  std::snprintf(buf, sizeof buf, "%.*f", decimals, x);
  std::string s(buf);
  if (decimals == 0) s += '.';
  return s;
}

}  // namespace

std::string fortran_list_real(real xr) {
  const double x = double(xr);
  std::string field;
  if (std::isnan(x)) {
    field = "NaN";
  } else if (std::isinf(x)) {
    field = x > 0 ? "Infinity" : "-Infinity";
  } else {
    const std::string f = g_fixed(x);
    if (!f.empty()) {
      field = std::string(std::max(0, kWidth - (kExpDigits + 2) - int(f.size())), ' ') + f +
              std::string(kExpDigits + 2, ' ');
      return " " + field;
    }
    std::string digits;
    const int E = decimal_exponent(x, digits);
    field = std::string(x < 0 ? "-" : "") + digits.substr(0, 1) + "." + digits.substr(1) + "E" + exponent_text(E);
  }
  return " " + std::string(std::max(0, kWidth - int(field.size())), ' ') + field;
}

std::string fortran_g0(real xr) {
  const double x = double(xr);
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "Inf" : "-Inf";
  std::string f = g_fixed(x);
  if (!f.empty()) return f;
  std::string digits;
  const int E = decimal_exponent(x, digits);
  return std::string(x < 0 ? "-" : "") + "0." + digits + "E" + exponent_text(E + 1);
}

namespace {

class TextFile {
 public:
  explicit TextFile(const std::string& path) : f_(path, "w") {}
  // list-directed record of reals
  void list(std::initializer_list<real> v) {
    std::string line;
    for (const real x : v) line += fortran_list_real(x);
    f_.write(line + "\n");
  }
  // '(*(g0,2x))' record
  void g0(std::initializer_list<real> v) {
    std::string line;
    for (const real x : v) line += fortran_g0(x) + "  ";
    if (!line.empty()) line.resize(line.size() - 2);  // the 2x after the last item moves past the record's end
    f_.write(line + "\n");
  }
  void text(const std::string& s) { f_.write(s + "\n"); }

 private:
  OutFile f_;
};

real sign1(real x) { return std::copysign(real(1), x); }

}  // namespace

void save_profiles(const EffectiveConfig& e, std::vector<real> sums, const std::string& dir, long nth) {
  const Config& c = e.c;
  const HostGrid& g = e.grid;
  const GridParams& p = g.p;
  const int nz = p.nz, nl = nz + 2;
  auto P = [&](int q) { return sums.data() + std::size_t(q) * std::size_t(nl); };  // P(q)[k], k = 0..nz+1
  const std::string suffix = nth > 0 ? "-" + std::to_string(nth) : "";
  const auto path = [&](const char* name) { return dir + name + suffix + ".txt"; };

  // ReduceProfile: means over the free points (all points: no solid bodies)
  const real nU = real(p.Un[0] * p.Un[1]), nV = real(p.Vn[0] * p.Vn[1]), nW = real(p.Wn[0] * p.Wn[1]);
  const real nPr = real(p.nx * p.ny);
  const real nSurf = p.wm_bottom ? nPr : real(0);  // n_free_PrW_surf: bottom wall-model points
  const auto reduce = [&](int q, int k0, int k1, real n) {
    for (int k = k0; k <= k1; ++k) P(q)[k] = P(q)[k] / n;
  };
  const int Unz = p.Un[2], Vnz = p.Vn[2], Wnz = p.Wn[2];
  reduce(kProfU, 0, Unz + 1, nU);
  reduce(kProfV, 0, Vnz + 1, nV);
  reduce(kProfUU, 1, Unz, nU);
  reduce(kProfVV, 1, Vnz, nV);
  reduce(kProfWW, 0, nz, nW);
  reduce(kProfUUsgs, 1, Unz, nU);
  reduce(kProfVVsgs, 1, Vnz, nV);
  reduce(kProfWWsgs, 0, nz, nW);
  reduce(kProfTKEsgs, 1, nz, nPr);
  reduce(kProfDissip, 1, nz, nPr);
  reduce(kProfUW, 0, nz, nU);
  reduce(kProfVW, 0, nz, nV);
  reduce(kProfUWsgs, 0, nz, nU);
  reduce(kProfVWsgs, 0, nz, nV);
  reduce(kProfUZvisc, 0, nz, nU);
  reduce(kProfVZvisc, 0, nz, nV);
  if (c.enable_buoyancy) {
    reduce(kProfTemp, 1, nz, nPr);
    reduce(kProfTempFl, 0, nz, nPr);
    P(kProfTempFlSgs)[0] = P(kProfTempFlSgs)[0] / nSurf;
    reduce(kProfTempFlSgs, 1, nz, nPr);
    reduce(kProfTempFlVisc, 0, nz, nPr);
    reduce(kProfTT, 1, nz, nPr);
  }
  if (c.enable_moisture) {
    reduce(kProfMoist, 1, nz, nPr);
    reduce(kProfMoistFl, 0, nz, nPr);
    reduce(kProfMoistFlSgs, 0, nz, nPr);
    reduce(kProfMoistFlVisc, 0, nz, nPr);
    reduce(kProfMM, 1, nz, nPr);
  }

  real *u = P(kProfU), *v = P(kProfV), *uu = P(kProfUU), *vv = P(kProfVV), *ww = P(kProfWW);
  real *uusgs = P(kProfUUsgs), *vvsgs = P(kProfVVsgs), *wwsgs = P(kProfWWsgs), *tke = P(kProfTKEsgs);
  real *dissip = P(kProfDissip), *uw = P(kProfUW), *vw = P(kProfVW), *uwsgs = P(kProfUWsgs);
  real *vwsgs = P(kProfVWsgs), *uzv = P(kProfUZvisc), *vzv = P(kProfVZvisc);
  for (int k = 1; k <= Unz; ++k) uu[k] = uu[k] - u[k] * u[k];
  for (int k = 1; k <= Vnz; ++k) vv[k] = vv[k] - v[k] * v[k];
  for (int k = 1; k <= Unz; ++k) uusgs[k] = uusgs[k] + real(2) * tke[k] / real(3);
  for (int k = 1; k <= Vnz; ++k) vvsgs[k] = vvsgs[k] + real(2) * tke[k] / real(3);
  for (int k = 1; k <= nz - 1; ++k) wwsgs[k] = wwsgs[k] + real(2) * ((tke[k] + tke[k + 1]) / real(2)) / real(3);

  const auto& zPr = g.zPr;
  const auto& zW = g.zW;
  {
    TextFile f(path("profu"));
    for (int k = 1; k <= Unz; ++k) f.list({zPr(k), u[k], v[k]});
  }
  {
    TextFile f(path("profuu"));
    for (int k = 1; k <= Unz; ++k) f.list({zPr(k), uu[k], uusgs[k]});
  }
  {
    TextFile f(path("profvv"));
    for (int k = 1; k <= Vnz; ++k) f.list({zPr(k), vv[k], vvsgs[k]});
  }
  {
    TextFile f(path("profww"));
    for (int k = 1; k <= Wnz; ++k) f.list({zW(k), ww[k], wwsgs[k]});
  }
  {
    TextFile f(path("proftke"));
    for (int k = 1; k <= nz; ++k) f.list({zPr(k), (uu[k] + vv[k] + (ww[k - 1] + ww[k]) / real(2)) / real(2), tke[k]});
  }
  {
    TextFile f(path("profdissip"));
    for (int k = 1; k <= nz; ++k) f.list({zPr(k), dissip[k]});
  }
  {
    TextFile f(path("profuw"));
    for (int k = 0; k <= nz; ++k) f.list({zW(k), uw[k], uwsgs[k], uzv[k]});
  }
  {
    TextFile f(path("profvw"));
    for (int k = 0; k <= nz; ++k) f.list({zW(k), vw[k], vwsgs[k], vzv[k]});
  }

  const real dz = p.dz;
  const real eps = std::numeric_limits<real>::epsilon();
  real *temp = P(kProfTemp), *tfl = P(kProfTempFl), *tfls = P(kProfTempFlSgs), *tflv = P(kProfTempFlVisc);
  if (c.enable_buoyancy) {
    {
      TextFile f(path("proftemp"));
      for (int k = 1; k <= nz; ++k) f.list({zPr(k), temp[k]});
    }
    {
      TextFile f(path("proftempfl"));
      for (int k = 0; k <= nz; ++k) f.list({zW(k), tfl[k], tfls[k], tflv[k]});
    }
    real* tt = P(kProfTT);
    TextFile f(path("proftt"));
    for (int k = 1; k <= nz; ++k) {
      tt[k] = tt[k] - temp[k] * temp[k];
      const real h = (tfls[k - 1] + tfls[k]) / real(2);
      const real c067 = real(0.67);
      const real ttsgs = (h * h) / ((c067 * c067 * c067 * c067) * tke[k]);
      f.list({zPr(k), tt[k], ttsgs});
    }
  }

  // profother: derived turbulence statistics (the first and last levels use one-sided differences)
  const real g_tref = c.grav_acc / c.temperature_ref;
  const real nu = c.molecular_viscosity;
  {
    TextFile f(path("profother"));
    if (c.enable_buoyancy)
      f.text("#  z  Ri  Rf  shear  N_BV  u_star  theta_star  L_MO  L_Oz  L_Ko  Prt  Km  Kh  l_mix");
    else f.text("#  z  shear  u_star  L_Ko  Km  l_mix");
    for (int k = 1; k <= nz; ++k) {
      real du = 0, dv = 0, dth = 0;
      if (k == 1) {
        du = (u[2] - real(0)) / dz;
        dv = (v[2] - real(0)) / dz;
        if (c.enable_buoyancy) dth = (temp[2] - temp[1]) / dz;
      } else if (k == nz) {
        du = (u[k] - u[k - 1]) / dz;
        dv = (v[k] - v[k - 1]) / dz;
        if (c.enable_buoyancy) dth = (temp[k] - temp[k - 1]) / dz;
      } else {
        du = (u[k + 1] - u[k - 1]) / (real(2) * dz);
        dv = (v[k + 1] - v[k - 1]) / (real(2) * dz);
        if (c.enable_buoyancy) dth = (temp[k + 1] - temp[k - 1]) / (real(2) * dz);
      }
      const real shear = std::hypot(du, dv);
      const real stress = std::hypot(uw[k] + uwsgs[k], vw[k] + vwsgs[k]);
      const real Km = stress / shear;
      const real u_star = std::sqrt(stress);
      const real L_Ko = std::pow(nu * nu * nu / dissip[k], real(1) / real(4));
      const real l_mix = std::sqrt(Km / shear);
      if (!c.enable_buoyancy) {
        f.g0({zPr(k), shear, u_star, L_Ko, Km, l_mix});
        continue;
      }
      real num = g_tref * dth, denom = shear * shear;
      const real Ri = (std::fabs(denom) > real(1e-5) * std::fabs(num) && std::fabs(denom) > eps)
                          ? num / denom
                          : real(100000) * sign1(num) * sign1(denom);
      num = g_tref * (tfl[k] + tfls[k]);
      denom = (uw[k] + uwsgs[k]) * du + (vw[k] + vwsgs[k]) * dv;
      const real Rf = (std::fabs(denom) > real(1e-5) * std::fabs(num) && std::fabs(num) > eps)
                          ? num / denom
                          : real(100000) * sign1(num) * sign1(denom);
      const real Kh = -(tfl[k] + tfls[k]) / dth;
      const real Prt = Km / Kh;
      const real N_BV = std::sqrt(g_tref * dth);
      const real theta_star = -(tfl[k] + tfls[k]) / u_star;
      const real L_MO = u_star * u_star * c.temperature_ref / (real(0.41) * c.grav_acc * theta_star);
      const real L_Oz = std::sqrt(dissip[k] / (N_BV * N_BV * N_BV));
      f.g0({zPr(k), Ri, Rf, shear, N_BV, u_star, theta_star, L_MO, L_Oz, L_Ko, Prt, Km, Kh, l_mix});
    }
  }

  if (c.enable_moisture) {
    real *moist = P(kProfMoist), *mfl = P(kProfMoistFl), *mfls = P(kProfMoistFlSgs), *mflv = P(kProfMoistFlVisc);
    {
      TextFile f(path("profmoist"));
      for (int k = 1; k <= nz; ++k) f.list({zPr(k), moist[k]});
    }
    {
      TextFile f(path("profmoistfl"));
      for (int k = 0; k <= nz; ++k) f.list({zW(k), mfl[k], mfls[k], mflv[k]});
    }
    real* mm = P(kProfMM);
    TextFile f(path("profmm"));
    for (int k = 1; k <= nz; ++k) {
      mm[k] = mm[k] - moist[k] * moist[k];
      const real h = (mfls[k - 1] + mfls[k]) / real(2);
      const real c067 = real(0.67);
      const real mmsgs = (h * h) / ((c067 * c067 * c067 * c067) * tke[k]);
      f.list({zPr(k), mm[k], mmsgs});
    }
  }
}

}  // namespace elmm
