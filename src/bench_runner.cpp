#include "wave_metrics.hpp"
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace pgw;

void print_header(const char* title) {
    std::printf("\n=== %s ===\n", title);
    std::printf("%-15s %7s %5s %8s %7s %7s %9s %8s %9s %16s\n",
                "Contender", "Grid", "Steps", "AnisoL2%", "Arriv%", "Amp%",
                "Time(ms)", "VRAM(MB)", "Eff(GB/s)", "FNV-1a(64)");
    std::printf("------------------------------------------------------------------"
                "------------------------------------------\n");
}

void print_row(const BenchResult& r) {
    std::printf("%-15s %4d^3 %5d %7.4f%% %6.3f%% %6.3f%% %9.2f %8.1f %9.2f %016" PRIx64 "\n",
                r.name, r.n, r.steps, r.aniso.l2_err_pct, r.aniso.arrival_err_pct,
                r.aniso.amp_err_pct, r.time_ms, r.vram_mb, r.eff_gbps, r.hash);
}

bool verify_determinism(int n, int steps, double sigma) {
    const WaveDims d{n, n, n};
    std::printf("=== 1. Cross-Device Bit-Exact Determinism (N=%d^3, steps=%d) ===\n", n, steps);

    const uint64_t cpu13 = cpu_run_poly13(d, steps, sigma);
    const BenchResult gpu13 = bench_poly13_gpu(d, steps, sigma);
    const bool ok13 = (cpu13 == gpu13.hash);
    std::printf("[%s] poly13_fcc_int : CPU=%016" PRIx64 "  GPU=%016" PRIx64 "\n",
                ok13 ? "PASS" : "FAIL", cpu13, gpu13.hash);

    const uint64_t cpu19 = cpu_run_poly19(d, steps, sigma);
    const BenchResult gpu19 = bench_poly19_gpu(d, steps, sigma);
    const bool ok19 = (cpu19 == gpu19.hash);
    std::printf("[%s] poly19_int     : CPU=%016" PRIx64 "  GPU=%016" PRIx64 "\n",
                ok19 ? "PASS" : "FAIL", cpu19, gpu19.hash);

    return ok13 && ok19;
}

template <typename Runner>
BenchResult find_matched_accuracy(Runner run_fn, double target_err_pct,
                                  int base_n, int base_steps, double base_sigma) {
    const int candidates[] = {128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448};
    BenchResult last{};
    for (int n : candidates) {
        const double scale = static_cast<double>(n) / static_cast<double>(base_n);
        const int steps = static_cast<int>(std::lround(base_steps * scale));
        const double sigma = base_sigma * scale;
        last = run_fn(WaveDims{n, n, n}, steps, sigma);
        if (last.aniso.l2_err_pct < target_err_pct) return last;
    }
    return last;
}

} // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    bool full_verify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick_mode = true;
        if (std::strcmp(argv[i], "--full-verify") == 0) full_verify = true;
    }

    constexpr int BASE_N = 128;
    constexpr int BASE_STEPS = 100;
    constexpr double BASE_SIGMA = 2.5;
    constexpr double TARGET_ANISO_PCT = 1.0;

    if (quick_mode) {
        // Short deterministic pass for Nsight Compute (ncu) kernel profiling.
        const WaveDims d{128, 128, 128};
        print_header("Quick Profile Run (128^3, 10 steps)");
        print_row(bench_cart7_gpu(d, 10, BASE_SIGMA));
        print_row(bench_cart19_gpu(d, 10, BASE_SIGMA));
        print_row(bench_poly13_gpu(d, 10, BASE_SIGMA));
        print_row(bench_poly19_gpu(d, 10, BASE_SIGMA));
        return 0;
    }

    const int ver_n = full_verify ? 128 : 64;
    const int ver_steps = full_verify ? 100 : 40;
    const double ver_sigma = full_verify ? BASE_SIGMA : 2.2;
    if (!verify_determinism(ver_n, ver_steps, ver_sigma)) {
        std::fprintf(stderr, "FATAL: CPU/GPU integer hash mismatch detected!\n");
        return 2;
    }

    // 2. Matched-Resolution 4-Way Shootout
    const WaveDims d128{BASE_N, BASE_N, BASE_N};
    print_header("2. Matched-Resolution 4-Way Shootout (128^3, alpha=3/16, sigma=2.5)");
    const BenchResult m_c7  = bench_cart7_gpu(d128, BASE_STEPS, BASE_SIGMA);
    const BenchResult m_c19 = bench_cart19_gpu(d128, BASE_STEPS, BASE_SIGMA);
    const BenchResult m_p13 = bench_poly13_gpu(d128, BASE_STEPS, BASE_SIGMA);
    const BenchResult m_p19 = bench_poly19_gpu(d128, BASE_STEPS, BASE_SIGMA);
    print_row(m_c7);
    print_row(m_c19);
    print_row(m_p13);
    print_row(m_p19);

    // 3. Matched-Accuracy (< 1.0% Anisotropy L2) Time-to-Accuracy Shootout
    print_header("3. Matched-Accuracy Time-to-Accuracy (Target Aniso L2 < 1.0%)");
    const BenchResult a_c7  = find_matched_accuracy(bench_cart7_gpu,  TARGET_ANISO_PCT, BASE_N, BASE_STEPS, BASE_SIGMA);
    const BenchResult a_c19 = find_matched_accuracy(bench_cart19_gpu, TARGET_ANISO_PCT, BASE_N, BASE_STEPS, BASE_SIGMA);
    const BenchResult a_p13 = find_matched_accuracy(bench_poly13_gpu, TARGET_ANISO_PCT, BASE_N, BASE_STEPS, BASE_SIGMA);
    const BenchResult a_p19 = find_matched_accuracy(bench_poly19_gpu, TARGET_ANISO_PCT, BASE_N, BASE_STEPS, BASE_SIGMA);
    print_row(a_c7);
    print_row(a_c19);
    print_row(a_p13);
    print_row(a_p19);

    std::printf("\nTime-to-Accuracy vs cart7_fp32 (< %.1f%% anisotropy):\n", TARGET_ANISO_PCT);
    std::printf("  poly19_int     : %.2fx faster, %.2fx less VRAM (%d^3 vs %d^3)\n",
                a_c7.time_ms / a_p19.time_ms, a_c7.vram_mb / a_p19.vram_mb, a_p19.n, a_c7.n);
    std::printf("  poly13_fcc_int : %.2fx faster, %.2fx less VRAM (%d^3 vs %d^3)\n",
                a_c7.time_ms / a_p13.time_ms, a_c7.vram_mb / a_p13.vram_mb, a_p13.n, a_c7.n);
    std::printf("  cart19_fp32    : %.2fx faster, %.2fx less VRAM (%d^3 vs %d^3)\n",
                a_c7.time_ms / a_c19.time_ms, a_c7.vram_mb / a_c19.vram_mb, a_c19.n, a_c7.n);
    return 0;
}
