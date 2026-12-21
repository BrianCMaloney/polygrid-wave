#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "polygrid_index.hpp"

namespace pg = polygrid;

static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// 1. Exhaustive round-trip bijection check: zero holes, zero collisions.
static void test_bijection() {
  const pg::GridDims d{16, 14, 12};
  std::vector<int> seen[2];
  seen[0].assign(d.half_count(), 0);
  seen[1].assign(d.half_count(), 0);

  for (int z = 0; z < d.nz; ++z) {
    for (int y = 0; y < d.ny; ++y) {
      for (int x = 0; x < d.nx; ++x) {
        const int p = pg::parity(x, y, z);
        const int u = pg::pack_u(x);
        require(pg::unpack_x(u, y, z, p) == x, "unpack_x mismatch");
        seen[p][pg::idx_packed(d, u, y, z)] += 1;
      }
    }
  }
  for (int p = 0; p < 2; ++p) {
    for (size_t i = 0; i < d.half_count(); ++i) {
      require(seen[p][i] == 1, "bijection hole or collision detected");
    }
  }
  std::printf("[PASS] Bijection: %zu cells packed into 2 x %zu zero-hole arrays\n",
              d.full_count(), d.half_count());
}

// 2. Unit-impulse geometry audit: verifies exact neighbor counts & distances.
static void test_neighbor_geometry() {
  const pg::GridDims d{12, 12, 12};
  const int pts[2][3] = {{6, 6, 6}, {5, 6, 6}};  // Even & odd test centers.

  for (int t = 0; t < 2; ++t) {
    const int cx = pts[t][0], cy = pts[t][1], cz = pts[t][2];
    const int cp = pg::parity(cx, cy, cz);
    std::vector<int32_t> buf[2];
    buf[0].assign(d.half_count(), 0);
    buf[1].assign(d.half_count(), 0);
    buf[cp][pg::idx_packed(d, pg::pack_u(cx), cy, cz)] = 1;

    int fcc_hits = 0, axial_hits = 0;
    for (int z = 1; z < d.nz - 1; ++z) {
      for (int y = 1; y < d.ny - 1; ++y) {
        for (int u = 0; u < d.hx(); ++u) {
          for (int p = 0; p < 2; ++p) {
            if (!pg::is_interior_packed(d, u, y, z, p)) continue;
            const int x = pg::unpack_x(u, y, z, p);
            const int dist2 =
                (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz);
            const int64_t s12 = pg::sum_fcc12(buf[p].data(), d, u, y, z, p);
            const int64_t s6 = pg::sum_axial6(buf[1 - p].data(), d, u, y, z, p);
            if (s12 != 0) {
              require(s12 == 1 && dist2 == 2 && p == cp, "bad FCC neighbor");
              fcc_hits++;
            }
            if (s6 != 0) {
              require(s6 == 1 && dist2 == 1 && p != cp, "bad axial neighbor");
              axial_hits++;
            }
          }
        }
      }
    }
    require(fcc_hits == 12, "expected exactly 12 FCC neighbors");
    require(axial_hits == 6, "expected exactly 6 axial neighbors");
  }
  std::printf("[PASS] Geometry: 12 same-parity (d^2=2) + 6 opp-parity (d^2=1)\n");
}

// 3. Numerical 4th-order isotropy audit using Q24 integer stencils on cos(k.r).
static void test_isotropy_order() {
  const pg::GridDims d{12, 12, 12};
  const int cx = 6, cy = 6, cz = 6;
  const double k = 0.40;
  const double exact_lap = -k * k;

  auto eval_errors = [&](double kx, double ky, double kz, double& e7,
                         double& e13, double& e19) {
    std::vector<int32_t> even(d.half_count(), 0), odd(d.half_count(), 0);
    for (int z = 0; z < d.nz; ++z) {
      for (int y = 0; y < d.ny; ++y) {
        for (int x = 0; x < d.nx; ++x) {
          const double phase = kx * (x - cx) + ky * (y - cy) + kz * (z - cz);
          const int32_t q = pg::double_to_q24(std::cos(phase));
          auto& dst = (pg::parity(x, y, z) == 0) ? even : odd;
          dst[pg::idx_packed(d, pg::pack_u(x), y, z)] = q;
        }
      }
    }
    const int u = pg::pack_u(cx);
    const int64_t c = even[pg::idx_packed(d, u, cy, cz)];
    const int64_t l7 = pg::sum_axial6(odd.data(), d, u, cy, cz, 0) - 6LL * c;
    const int64_t l13 = pg::lap_fcc13_raw(even.data(), d, u, cy, cz, 0);
    const int64_t l19 =
        pg::lap_poly19_raw(even.data(), odd.data(), d, u, cy, cz, 0);

    e7 = std::fabs((static_cast<double>(l7) / pg::Q24_ONE) - exact_lap);
    e13 = std::fabs((static_cast<double>(l13) / (4.0 * pg::Q24_ONE)) - exact_lap);
    e19 = std::fabs((static_cast<double>(l19) / (6.0 * pg::Q24_ONE)) - exact_lap);
  };

  double ax7, ax13, ax19, dg7, dg13, dg19;
  eval_errors(k, 0.0, 0.0, ax7, ax13, ax19);
  const double q = k / std::sqrt(3.0);
  eval_errors(q, q, q, dg7, dg13, dg19);

  const double spread7 = std::fabs(ax7 - dg7) / std::fabs(exact_lap) * 100.0;
  const double spread13 = std::fabs(ax13 - dg13) / std::fabs(exact_lap) * 100.0;
  const double spread19 = std::fabs(ax19 - dg19) / std::fabs(exact_lap) * 100.0;

  std::printf("[PASS] Directional Dispersion Spread (|k|=%.2f, Q24 int32):\n", k);
  std::printf("       cart7      : %.6f%%  (axis/diag ratio %.3fx)\n", spread7,
              ax7 / dg7);
  std::printf("       poly13_fcc : %.6f%%  (diag/axis ratio %.3fx)\n", spread13,
              dg13 / ax13);
  std::printf("       poly19     : %.6f%%  (axis/diag ratio %.4fx)\n", spread19,
              ax19 / dg19);

  require(spread13 < spread7 * 0.55, "poly13_fcc did not beat cart7");
  require(spread19 < spread7 * 0.02, "poly19 did not cancel 4th-order error");
}

// 4. Verify exact dyadic shift step (alpha = 3/16 -> poly19 factor = 1/32).
static void test_dyadic_step() {
  const int64_t lap = pg::Q24_ONE * 6;  // Exact +6.0 raw Laplacian -> +1.0 nabla^2
  const int64_t du_shift = pg::div_pow2_round(lap, 5);
  const int64_t du_mul = pg::q24_mul_round(lap, pg::Q24_ONE / 32);
  require(du_shift == du_mul && du_shift == (pg::Q24_ONE * 3) / 16,
          "dyadic alpha=3/16 mismatch");
  std::printf("[PASS] Dyadic Step: alpha=3/16 exact bit-shift verified\n");
}

int main() {
  test_bijection();
  test_neighbor_geometry();
  test_isotropy_order();
  test_dyadic_step();
  return 0;
}
