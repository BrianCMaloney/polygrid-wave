#pragma once

#include "polygrid_types.hpp"

namespace polygrid {

// Zero-hole parity bijection between Z^3 and two contiguous [nz][ny][nx/2]
// arrays:
//   p = (x + y + z) & 1       (0 = even FCC sublattice, 1 = odd dual sublattice)
//   u = x >> 1                (packed x index, contiguous across CUDA warps)
//   x = (u << 1) | ((y + z + p) & 1)
PG_HD int parity(int x, int y, int z) { return (x + y + z) & 1; }

PG_HD int pack_u(int x) { return x >> 1; }

PG_HD int row_x_bit(int y, int z, int p) { return (y + z + p) & 1; }

PG_HD int unpack_x(int u, int y, int z, int p) {
  return (u << 1) | row_x_bit(y, z, p);
}

PG_HD size_t idx_packed(GridDims d, int u, int y, int z) {
  const size_t hx = static_cast<size_t>(d.hx());
  return (static_cast<size_t>(z) * static_cast<size_t>(d.ny) +
          static_cast<size_t>(y)) *
             hx +
         static_cast<size_t>(u);
}

PG_HD size_t idx_cart(GridDims d, int x, int y, int z) {
  return (static_cast<size_t>(z) * static_cast<size_t>(d.ny) +
          static_cast<size_t>(y)) *
             static_cast<size_t>(d.nx) +
         static_cast<size_t>(x);
}

PG_HD bool is_interior_packed(GridDims d, int u, int y, int z, int p) {
  const int x = unpack_x(u, y, z, p);
  return (x > 0) && (x < d.nx - 1) && (y > 0) && (y < d.ny - 1) && (z > 0) &&
         (z < d.nz - 1);
}

// 12 equidistant same-parity (FCC / IVM) neighbors at squared distance d^2 = 2.
// Every thread in a warp shares (y, z, p) -> identical bit b -> zero divergence
// and 100% unit-stride coalesced reads.
PG_HD int64_t sum_fcc12(const int32_t* same, GridDims d, int u, int y, int z,
                        int p) {
  const int b = row_x_bit(y, z, p);
  const int um = u + b - 1;
  const int up = u + b;

  const size_t sy = static_cast<size_t>(d.hx());
  const size_t sz = sy * static_cast<size_t>(d.ny);
  const size_t base =
      static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;

  // yz-plane (dx = 0, dy = +-1, dz = +-1)
  int64_t s = static_cast<int64_t>(same[base - sz - sy + u]) +
              static_cast<int64_t>(same[base - sz + sy + u]) +
              static_cast<int64_t>(same[base + sz - sy + u]) +
              static_cast<int64_t>(same[base + sz + sy + u]);

  // xy-plane (dx = +-1, dy = +-1, dz = 0)
  s += static_cast<int64_t>(same[base - sy + um]) +
       static_cast<int64_t>(same[base - sy + up]) +
       static_cast<int64_t>(same[base + sy + um]) +
       static_cast<int64_t>(same[base + sy + up]);

  // xz-plane (dx = +-1, dy = 0, dz = +-1)
  s += static_cast<int64_t>(same[base - sz + um]) +
       static_cast<int64_t>(same[base - sz + up]) +
       static_cast<int64_t>(same[base + sz + um]) +
       static_cast<int64_t>(same[base + sz + up]);
  return s;
}

// 6 equidistant opposite-parity (axial) neighbors at squared distance d^2 = 1.
// Reads exclusively from the complementary parity array (1 - p).
PG_HD int64_t sum_axial6(const int32_t* opp, GridDims d, int u, int y, int z,
                         int p) {
  const int b = row_x_bit(y, z, p);
  const int um = u + b - 1;
  const int up = u + b;

  const size_t sy = static_cast<size_t>(d.hx());
  const size_t sz = sy * static_cast<size_t>(d.ny);
  const size_t base =
      static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;

  return static_cast<int64_t>(opp[base + um]) +
         static_cast<int64_t>(opp[base + up]) +
         static_cast<int64_t>(opp[base - sy + u]) +
         static_cast<int64_t>(opp[base + sy + u]) +
         static_cast<int64_t>(opp[base - sz + u]) +
         static_cast<int64_t>(opp[base + sz + u]);
}

// Unscaled raw integer stencils:
//   lap_fcc13_raw = 4 * h^2 * nabla^2 u
//   lap_poly19_raw = 6 * h^2 * nabla^2 u  (0.0% 4th-order directional error)
PG_HD int64_t lap_fcc13_raw(const int32_t* same, GridDims d, int u, int y,
                            int z, int p) {
  const int64_t c = static_cast<int64_t>(same[idx_packed(d, u, y, z)]);
  return sum_fcc12(same, d, u, y, z, p) - 12LL * c;
}

PG_HD int64_t lap_poly19_raw(const int32_t* same, const int32_t* opp,
                             GridDims d, int u, int y, int z, int p) {
  const int64_t c = static_cast<int64_t>(same[idx_packed(d, u, y, z)]);
  const int64_t s6 = sum_axial6(opp, d, u, y, z, p);
  const int64_t s12 = sum_fcc12(same, d, u, y, z, p);
  return 2LL * s6 + s12 - 24LL * c;
}

}  // namespace polygrid
