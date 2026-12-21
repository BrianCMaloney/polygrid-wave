#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define PG_HD __host__ __device__ inline
#else
#define PG_HD inline
#endif

namespace polygrid {

// Q24 fixed-point: 4 bytes/cell (exact bandwidth parity with float32),
// 24-bit fractional precision (~5.96e-8), [-128, +128) dynamic range.
constexpr int Q24_SHIFT = 24;
constexpr int64_t Q24_ONE = int64_t{1} << Q24_SHIFT;
constexpr int64_t Q24_HALF = int64_t{1} << (Q24_SHIFT - 1);

struct GridDims {
  int nx;  // Must be even so even/odd parity sublattices pack with zero holes.
  int ny;
  int nz;

  PG_HD int hx() const { return nx >> 1; }
  PG_HD size_t half_count() const {
    return static_cast<size_t>(hx()) * static_cast<size_t>(ny) *
           static_cast<size_t>(nz);
  }
  PG_HD size_t full_count() const {
    return static_cast<size_t>(nx) * static_cast<size_t>(ny) *
           static_cast<size_t>(nz);
  }
};

// Host conversions for initialization and error evaluation only.
inline int32_t double_to_q24(double v) {
  return static_cast<int32_t>(std::llround(v * static_cast<double>(Q24_ONE)));
}

inline double q24_to_double(int32_t q) {
  return static_cast<double>(q) / static_cast<double>(Q24_ONE);
}

// Symmetric round-to-nearest (half away from zero) to eliminate DC bias.
// Bit-identical across x86, ARM64, and CUDA two's-complement int64.
PG_HD int64_t q24_mul_round(int64_t val, int64_t coeff_q24) {
  const int64_t prod = val * coeff_q24;
  const int64_t bias = (prod >= 0) ? Q24_HALF : -Q24_HALF;
  return (prod + bias) / Q24_ONE;
}

PG_HD int64_t div_pow2_round(int64_t val, int shift) {
  const int64_t half = int64_t{1} << (shift - 1);
  const int64_t denom = int64_t{1} << shift;
  const int64_t bias = (val >= 0) ? half : -half;
  return (val + bias) / denom;
}

// Deterministic 64-bit FNV-1a hash for bit-exact CPU vs. GPU verification.
inline uint64_t fnv1a_int32(const int32_t* data, size_t count,
                            uint64_t seed = 14695981039346656037ULL) {
  uint64_t h = seed;
  for (size_t i = 0; i < count; ++i) {
    uint32_t v = static_cast<uint32_t>(data[i]);
    for (int b = 0; b < 4; ++b) {
      h ^= static_cast<uint64_t>((v >> (b * 8)) & 0xFFU);
      h *= 1099511628211ULL;
    }
  }
  return h;
}

}  // namespace polygrid
