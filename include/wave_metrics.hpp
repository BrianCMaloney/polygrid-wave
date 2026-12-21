#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define PGW_HD __host__ __device__
#else
#define PGW_HD
#endif

namespace pgw {

constexpr int Q24_SHIFT = 24;
constexpr double Q24_SCALE = 16777216.0;
constexpr double ALPHA_DYADIC = 3.0 / 16.0;

struct WaveDims {
    int nx, ny, nz;
    PGW_HD inline int nu() const { return nx >> 1; }
    PGW_HD inline size_t full_cells() const { return static_cast<size_t>(nx) * ny * nz; }
    PGW_HD inline size_t half_cells() const { return static_cast<size_t>(nu()) * ny * nz; }
    PGW_HD inline size_t idx_cart(int x, int y, int z) const {
        return (static_cast<size_t>(z) * ny + y) * nx + x;
    }
    PGW_HD inline size_t idx_half(int u, int y, int z) const {
        return (static_cast<size_t>(z) * ny + y) * nu() + u;
    }
    PGW_HD inline int unpack_x(int u, int y, int z, int p) const {
        return (u << 1) | ((y + z + p) & 1);
    }
};

struct AnisoMetrics {
    double l2_err_pct = 0.0, arrival_err_pct = 0.0, amp_err_pct = 0.0;
    double r_axial = 0.0, r_diag = 0.0;
};

struct BenchResult {
    const char* name = "";
    int n = 0, steps = 0;
    double time_ms = 0.0, vram_mb = 0.0, eff_gbps = 0.0;
    AnisoMetrics aniso{};
    uint64_t hash = 0;
};

PGW_HD inline int64_t rshift_sym(int64_t v, int s) {
    const int64_t half = int64_t(1) << (s - 1);
    return (v >= 0) ? ((v + half) >> s) : -((-v + half) >> s);
}

inline int32_t to_q24(double v) { return static_cast<int32_t>(std::llround(v * Q24_SCALE)); }
inline double from_q24(int32_t v) { return static_cast<double>(v) / Q24_SCALE; }

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t hash_i32_vec(const std::vector<int32_t>& a,
                             const std::vector<int32_t>* b = nullptr) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, a.data(), a.size() * sizeof(int32_t));
    if (b) h = fnv1a_update(h, b->data(), b->size() * sizeof(int32_t));
    return h;
}

inline double exact_wave_3d(double r, double ct, double sigma) {
    const double inv2s2 = 0.5 / (sigma * sigma);
    if (r < 1e-9) return (1.0 - (ct * ct) / (sigma * sigma)) * std::exp(-ct * ct * inv2s2);
    const double rm = r - ct, rp = r + ct;
    return (rm * std::exp(-rm * rm * inv2s2) + rp * std::exp(-rp * rp * inv2s2)) / (2.0 * r);
}

inline void init_cart_fields(WaveDims d, double sigma, double dt,
                             std::vector<float>& u0, std::vector<float>& u1) {
    u0.assign(d.full_cells(), 0.0f); u1.assign(d.full_cells(), 0.0f);
    const int cx = d.nx / 2, cy = d.ny / 2, cz = d.nz / 2;
    for (int z = 1; z < d.nz - 1; ++z) {
        const double dz = z - cz;
        for (int y = 1; y < d.ny - 1; ++y) {
            const double dy = y - cy;
            for (int x = 1; x < d.nx - 1; ++x) {
                const double dx = x - cx, r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const size_t idx = d.idx_cart(x, y, z);
                u0[idx] = static_cast<float>(exact_wave_3d(r, 0.0, sigma));
                u1[idx] = static_cast<float>(exact_wave_3d(r, dt, sigma));
            }
        }
    }
}

inline void init_poly_fields(WaveDims d, double sigma, double dt, bool dual,
                             std::vector<int32_t>& e0, std::vector<int32_t>& e1,
                             std::vector<int32_t>& o0, std::vector<int32_t>& o1) {
    e0.assign(d.half_cells(), 0); e1.assign(d.half_cells(), 0);
    if (dual) { o0.assign(d.half_cells(), 0); o1.assign(d.half_cells(), 0); }
    const int cx = d.nx / 2, cy = d.ny / 2, cz = d.nz / 2, pmax = dual ? 2 : 1;
    for (int p = 0; p < pmax; ++p) {
        auto& f0 = p ? o0 : e0; auto& f1 = p ? o1 : e1;
        for (int z = 1; z < d.nz - 1; ++z) {
            const double dz = z - cz;
            for (int y = 1; y < d.ny - 1; ++y) {
                const double dy = y - cy;
                for (int u = 0; u < d.nu(); ++u) {
                    const int x = d.unpack_x(u, y, z, p);
                    if (x <= 0 || x >= d.nx - 1) continue;
                    const double dx = x - cx, r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const size_t idx = d.idx_half(u, y, z);
                    f0[idx] = to_q24(exact_wave_3d(r, 0.0, sigma));
                    f1[idx] = to_q24(exact_wave_3d(r, dt, sigma));
                }
            }
        }
    }
}

template <typename Getter>
AnisoMetrics measure_anisotropy(WaveDims d, double r_target, double sigma,
                                bool even_only, Getter get_val) {
    constexpr int NB = 65;
    const double r_lo = std::max(1.0, r_target - 3.2 * sigma), r_hi = r_target + 3.2 * sigma;
    const double dr = (r_hi - r_lo) / (NB - 1), hr = 0.22 * sigma, inv2h2 = 0.5 / (hr * hr);
    const double r_lo2 = std::pow(std::max(0.0, r_lo - 3.0 * hr), 2);
    const double r_hi2 = std::pow(r_hi + 3.0 * hr, 2);
    struct Acc { double s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0; };
    Acc ax[NB], dg[NB];
    const int cx = d.nx / 2, cy = d.ny / 2, cz = d.nz / 2;

    for (int z = 1; z < d.nz - 1; ++z) {
        const int dz = z - cz, dz2 = dz * dz, az = std::abs(dz);
        for (int y = 1; y < d.ny - 1; ++y) {
            const int dy = y - cy, yz2 = dy * dy + dz2, ay = std::abs(dy);
            if (static_cast<double>(yz2) > r_hi2) continue;
            for (int x = 1; x < d.nx - 1; ++x) {
                if (even_only && ((x + y + z) & 1)) continue;
                const int dx = x - cx, axx = std::abs(dx);
                const double r2 = static_cast<double>(dx * dx + yz2);
                if (r2 < r_lo2 || r2 > r_hi2) continue;
                const int m = std::max(axx, std::max(ay, az)), s = axx + ay + az;
                const bool is_ax = (static_cast<double>(m * m) >= 0.969846 * r2);
                const bool is_dg = (static_cast<double>(s * s) >= 2.909539 * r2);
                if (!is_ax && !is_dg) continue;
                const double r = std::sqrt(r2), w = r * get_val(x, y, z);
                Acc* dst = is_ax ? ax : dg;
                const int k0 = std::max(0, static_cast<int>(std::floor((r - 3.0 * hr - r_lo) / dr)));
                const int k1 = std::min(NB - 1, static_cast<int>(std::ceil((r + 3.0 * hr - r_lo) / dr)));
                for (int k = k0; k <= k1; ++k) {
                    const double diff = r - (r_lo + k * dr), wt = std::exp(-diff * diff * inv2h2);
                    dst[k].s0 += wt; dst[k].s1 += wt * diff; dst[k].s2 += wt * diff * diff;
                    dst[k].t0 += wt * w; dst[k].t1 += wt * diff * w;
                }
            }
        }
    }
    auto eval = [](const Acc& a) {
        const double det = a.s0 * a.s2 - a.s1 * a.s1;
        return (det > 1e-12) ? (a.s2 * a.t0 - a.s1 * a.t1) / det : (a.s0 > 1e-12 ? a.t0 / a.s0 : 0.0);
    };
    double diff2 = 0, norm2 = 0, e_ax = 0, e_dg = 0, rw_ax = 0, rw_dg = 0, mx_a = 0, mx_d = 0;
    for (int k = 0; k < NB; ++k) {
        const double rk = r_lo + k * dr, va = eval(ax[k]), vd = eval(dg[k]), dv = va - vd;
        diff2 += dv * dv; norm2 += 0.5 * (va * va + vd * vd);
        e_ax += va * va; rw_ax += rk * va * va; e_dg += vd * vd; rw_dg += rk * vd * vd;
        mx_a = std::max(mx_a, std::abs(va)); mx_d = std::max(mx_d, std::abs(vd));
    }
    AnisoMetrics m;
    m.r_axial = e_ax > 0 ? rw_ax / e_ax : 0.0; m.r_diag = e_dg > 0 ? rw_dg / e_dg : 0.0;
    m.l2_err_pct = norm2 > 0 ? 100.0 * std::sqrt(diff2 / norm2) : 0.0;
    const double r_avg = 0.5 * (m.r_axial + m.r_diag), a_avg = 0.5 * (mx_a + mx_d);
    m.arrival_err_pct = r_avg > 0 ? 100.0 * std::abs(m.r_axial - m.r_diag) / r_avg : 0.0;
    m.amp_err_pct = a_avg > 0 ? 100.0 * std::abs(mx_a - mx_d) / a_avg : 0.0;
    return m;
}

uint64_t cpu_run_poly13(WaveDims d, int steps, double sigma);
uint64_t cpu_run_poly19(WaveDims d, int steps, double sigma);
BenchResult bench_cart7_gpu(WaveDims d, int steps, double sigma);
BenchResult bench_cart19_gpu(WaveDims d, int steps, double sigma);
BenchResult bench_poly13_gpu(WaveDims d, int steps, double sigma);
BenchResult bench_poly19_gpu(WaveDims d, int steps, double sigma);

} // namespace pgw
