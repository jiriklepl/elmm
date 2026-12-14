#include <catch2/catch_test_macros.hpp>

#include "init/rng.hpp"

namespace elmm::rng {

// Reference values produced by ELMM's rng_par_zig.f90 (rng_init(3, seed) with the
// init_random_seed seed, six rng_norm draws per stream, then draw 200007 of stream 0).
TEST_CASE("ziggurat normals are bit-identical to ELMM", "[rng]") {
  const double ref[3][6] = {{1.4535309436179982, 1.0540489049639532, 9.9464449601220570e-02, -2.8716685718915906,
                             -4.0808924778597411e-01, 3.6784617781108073e-02},
                            {-3.4300849045680110e-01, 4.7308726388493622e-02, -1.3901938006121035,
                             -5.7207622606363873e-01, -2.1746064938039100e-01, -2.7754206628388378e-01},
                            {1.1696788718100082, -9.4807917128050823e-01, 8.3045207437607615e-01,
                             -3.9497183845234768e-01, 8.9127147092182313e-01, -8.4249538686817926e-01}};
  auto streams = make_thread_streams(3);
  for (int t = 0; t < 3; ++t)
    for (int i = 0; i < 6; ++i) CHECK(normal(streams[t]) == ref[t][i]);
  double x = 0;
  for (int i = 0; i < 200000; ++i) x = normal(streams[0]);
  CHECK(x == -8.6243241386702707e-01);
}

TEST_CASE("libgomp static schedule chunks", "[rng]") {
  long b = 0, e = 0;
  static_chunk(10, 3, 0, b, e);
  CHECK((b == 0 && e == 4));
  static_chunk(10, 3, 1, b, e);
  CHECK((b == 4 && e == 7));
  static_chunk(10, 3, 2, b, e);
  CHECK((b == 7 && e == 10));
}

}  // namespace elmm::rng
