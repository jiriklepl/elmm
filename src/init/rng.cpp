#include "init/rng.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace elmm::rng {

namespace {

struct ZigguratTables {
  std::int32_t kn[128];
  double wn[128];
  double fn[128];

  ZigguratTables() {
    // rng_zigset (tables for RNOR), all in double precision
    const double m1 = 2147483648.0;
    const double vn = 0.00991256303526217;
    double dn = 3.442619855899, tn = dn;
    const double q = vn * std::exp(0.5 * dn * dn);
    kn[0] = static_cast<std::int32_t>((dn / q) * m1);
    kn[1] = 0;
    wn[0] = q / m1;
    wn[127] = dn / m1;
    fn[0] = 1.0;
    fn[127] = std::exp(-0.5 * dn * dn);
    for (int i = 126; i >= 1; --i) {
      dn = std::sqrt(-2.0 * std::log(vn / dn + std::exp(-0.5 * dn * dn)));
      kn[i + 1] = static_cast<std::int32_t>((dn / tn) * m1);
      tn = dn;
      fn[i] = std::exp(-0.5 * dn * dn);
      wn[i] = dn / m1;
    }
  }
};

const ZigguratTables& tables() {
  static const ZigguratTables t;
  return t;
}

// Fortran ABS on int32 wraps for -2^31 (gfortran), keep that behaviour.
std::int32_t fabs32(std::int32_t x) {
  return x == std::numeric_limits<std::int32_t>::min() ? x : (x < 0 ? -x : x);
}

}  // namespace

double Xoroshiro128Plus::next_uniform() {
  const std::uint64_t bits = 0x3FF0000000000000ULL | (next() >> 12);
  double d;
  std::memcpy(&d, &bits, sizeof d);
  return d - 1.0;
}

float Xoroshiro128Plus::next_uniform32() {
  const std::uint32_t hi = static_cast<std::uint32_t>(next() >> 32);
  const std::uint32_t bits = 0x3F800000u | (hi >> 9);
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f - 1.0f;
}

void Xoroshiro128Plus::jump() {
  static const std::uint64_t JUMP[] = {0xdf900294d8f554a5ULL, 0x170865df4b3201fcULL};
  std::uint64_t s0 = 0, s1 = 0;
  for (std::uint64_t w : JUMP)
    for (int b = 0; b < 64; ++b) {
      if (w & (std::uint64_t{1} << b)) {
        s0 ^= s[0];
        s1 ^= s[1];
      }
      next();
    }
  s[0] = s0;
  s[1] = s1;
}

double normal(Xoroshiro128Plus& g) {
  const auto& T = tables();
  const double r = 3.442620;
  std::int32_t hz = g.next_int32();
  int iz = hz & 127;
  if (fabs32(hz) < T.kn[iz]) return hz * T.wn[iz];
  while (true) {
    if (iz == 0) {
      double x, y;
      do {
        x = -0.2904764 * std::log(g.next_uniform());
        y = -std::log(g.next_uniform());
      } while (!(y + y >= x * x));
      return hz <= 0 ? -(r + x) : r + x;
    }
    const double x = hz * T.wn[iz];
    const double z = g.next_uniform();
    if (T.fn[iz] + z * (T.fn[iz - 1] - T.fn[iz]) < std::exp(-0.5 * x * x)) return x;
    hz = g.next_int32();
    iz = hz & 127;
    if (fabs32(hz) < T.kn[iz]) return hz * T.wn[iz];
  }
}

std::vector<Xoroshiro128Plus> make_thread_streams(int nthreads) {
  // init_random_seed: "just some initial entropy for a reproducible random sequence"
  Xoroshiro128Plus s{{0x1DADBEEFBAADD0D0ULL, 0x5BADD0D0DEADBEEFULL}};
  std::vector<Xoroshiro128Plus> streams;
  for (int t = 0; t < nthreads; ++t) {
    streams.push_back(s);
    s.jump();
  }
  return streams;
}

}  // namespace elmm::rng
