#include "wave_metrics.hpp"
#include <utility>

namespace pgw {

static void step_poly13_cpu(WaveDims d, const int32_t* prv, const int32_t* cur,
                            int32_t* nxt) {
    const int nu = d.nu();
    const size_t sy = static_cast<size_t>(nu);
    const size_t sz = static_cast<size_t>(d.ny) * sy;

    for (int z = 1; z < d.nz - 1; ++z) {
        for (int y = 1; y < d.ny - 1; ++y) {
            const int b = (y + z) & 1;
            const size_t base = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
            for (int u = 0; u < nu; ++u) {
                const int x = (u << 1) | b;
                if (x <= 0 || x >= d.nx - 1) continue;
                const int um = u + b - 1;
                const int up = u + b;
                const size_t idx = base + u;

                const int64_t s12 =
                    int64_t(cur[base - sz - sy + u]) + int64_t(cur[base - sz + sy + u]) +
                    int64_t(cur[base + sz - sy + u]) + int64_t(cur[base + sz + sy + u]) +
                    int64_t(cur[base - sy + um])     + int64_t(cur[base - sy + up]) +
                    int64_t(cur[base + sy + um])     + int64_t(cur[base + sy + up]) +
                    int64_t(cur[base - sz + um])     + int64_t(cur[base - sz + up]) +
                    int64_t(cur[base + sz + um])     + int64_t(cur[base + sz + up]);

                const int64_t c = int64_t(cur[idx]);
                const int64_t lap = s12 - 12LL * c;
                const int64_t delta = rshift_sym(3LL * lap, 6);
                nxt[idx] = static_cast<int32_t>((c << 1) - int64_t(prv[idx]) + delta);
            }
        }
    }
}

static void step_poly19_cpu(WaveDims d,
                            const int32_t* e_prv, const int32_t* e_cur, int32_t* e_nxt,
                            const int32_t* o_prv, const int32_t* o_cur, int32_t* o_nxt) {
    const int nu = d.nu();
    const size_t sy = static_cast<size_t>(nu);
    const size_t sz = static_cast<size_t>(d.ny) * sy;

    for (int p = 0; p < 2; ++p) {
        const int32_t* same = p ? o_cur : e_cur;
        const int32_t* opp  = p ? e_cur : o_cur;
        const int32_t* prv  = p ? o_prv : e_prv;
        int32_t* nxt        = p ? o_nxt : e_nxt;

        for (int z = 1; z < d.nz - 1; ++z) {
            for (int y = 1; y < d.ny - 1; ++y) {
                const int b = (y + z + p) & 1;
                const size_t base = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy;
                for (int u = 0; u < nu; ++u) {
                    const int x = (u << 1) | b;
                    if (x <= 0 || x >= d.nx - 1) continue;
                    const int um = u + b - 1;
                    const int up = u + b;
                    const size_t idx = base + u;

                    const int64_t s6 =
                        int64_t(opp[base + um])      + int64_t(opp[base + up]) +
                        int64_t(opp[base - sy + u])  + int64_t(opp[base + sy + u]) +
                        int64_t(opp[base - sz + u])  + int64_t(opp[base + sz + u]);

                    const int64_t s12 =
                        int64_t(same[base - sz - sy + u]) + int64_t(same[base - sz + sy + u]) +
                        int64_t(same[base + sz - sy + u]) + int64_t(same[base + sz + sy + u]) +
                        int64_t(same[base - sy + um])     + int64_t(same[base - sy + up]) +
                        int64_t(same[base + sy + um])     + int64_t(same[base + sy + up]) +
                        int64_t(same[base - sz + um])     + int64_t(same[base - sz + up]) +
                        int64_t(same[base + sz + um])     + int64_t(same[base + sz + up]);

                    const int64_t c = int64_t(same[idx]);
                    const int64_t lap = (s6 << 1) + s12 - 24LL * c;
                    const int64_t delta = rshift_sym(lap, 5);
                    nxt[idx] = static_cast<int32_t>((c << 1) - int64_t(prv[idx]) + delta);
                }
            }
        }
    }
}

uint64_t cpu_run_poly13(WaveDims d, int steps, double sigma) {
    std::vector<int32_t> e0, e1, e2(d.half_cells(), 0), dummy;
    init_poly_fields(d, sigma, std::sqrt(ALPHA_DYADIC), false, e0, e1, dummy, dummy);
    int32_t *prv = e0.data(), *cur = e1.data(), *nxt = e2.data();
    for (int s = 1; s < steps; ++s) {
        step_poly13_cpu(d, prv, cur, nxt);
        int32_t* tmp = prv; prv = cur; cur = nxt; nxt = tmp;
    }
    const auto& final_e = (cur == e0.data()) ? e0 : ((cur == e1.data()) ? e1 : e2);
    return hash_i32_vec(final_e);
}

uint64_t cpu_run_poly19(WaveDims d, int steps, double sigma) {
    std::vector<int32_t> e0, e1, e2(d.half_cells(), 0);
    std::vector<int32_t> o0, o1, o2(d.half_cells(), 0);
    init_poly_fields(d, sigma, std::sqrt(ALPHA_DYADIC), true, e0, e1, o0, o1);
    int32_t *ep = e0.data(), *ec = e1.data(), *en = e2.data();
    int32_t *op = o0.data(), *oc = o1.data(), *on = o2.data();
    for (int s = 1; s < steps; ++s) {
        step_poly19_cpu(d, ep, ec, en, op, oc, on);
        int32_t* te = ep; ep = ec; ec = en; en = te;
        int32_t* to = op; op = oc; oc = on; on = to;
    }
    const auto& fe = (ec == e0.data()) ? e0 : ((ec == e1.data()) ? e1 : e2);
    const auto& fo = (oc == o0.data()) ? o0 : ((oc == o1.data()) ? o1 : o2);
    return hash_i32_vec(fe, &fo);
}

} // namespace pgw
