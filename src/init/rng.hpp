#pragma once

// Bit-exact port of ELMM's random number generator (rng_par_zig.f90):
// xoroshiro128+ (with the 2^64 jump for independent per-thread streams) and the
// Marsaglia & Tsang ziggurat sampler for normal deviates.

#include <cstdint>
#include <vector>

namespace elmm::rng {

struct Xoroshiro128Plus {
  std::uint64_t s[2];

  std::uint64_t next() {
    const std::uint64_t s1 = s[0];
    std::uint64_t s2 = s[1];
    const std::uint64_t result = s1 + s2;
    s2 ^= s1;
    s[0] = rotl(s1, 24) ^ s2 ^ (s2 << 16);
    s[1] = rotl(s2, 37);
    return result;
  }
  // Upper 32 bits interpreted as a signed integer (rng_xoroshiro128plus_kpar_32).
  std::int32_t next_int32() { return static_cast<std::int32_t>(static_cast<std::uint32_t>(next() >> 32)); }
  // Uniform double in [0,1) from 52 random bits (rng_int64_to_real64).
  double next_uniform();
  // Uniform float in [0,1) from the upper 23 bits (rng_int64_to_real32).
  float next_uniform32();
  // Advance by 2^64 steps (rng_jump).
  void jump();

 private:
  static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
};

// Normal deviate with the ziggurat method (rng_rnor), computed in double.
double normal(Xoroshiro128Plus& g);

// ELMM's seeding: thread t uses the base seed jumped t times (init_random_seed).
std::vector<Xoroshiro128Plus> make_thread_streams(int nthreads);

// libgomp's default static schedule: [begin, end) of thread t out of nt over n iterations.
inline void static_chunk(long n, int nt, int t, long& begin, long& end) {
  long q = n / nt, r = n % nt;
  if (t < r) {
    r = 0;
    ++q;
  }
  begin = q * t + r;
  end = begin + q;
}

}  // namespace elmm::rng
