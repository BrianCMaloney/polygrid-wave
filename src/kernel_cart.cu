#include "wave_metrics.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define PGW_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace pgw {

__global__ void cart7_fp32_kernel(const float* __restrict__ prv,
                                  const float* __restrict__ cur,
                                  float* __restrict__ nxt,
                                  int nx, int ny, int nz, float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x <= 0 || x >= nx - 1 || y <= 0 || y >= ny - 1 || z <= 0 || z >= nz - 1)
        return;

    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(ny) * sy;
    const size_t idx = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;

    const float c = __ldg(&cur[idx]);
    const float s6 =
        __ldg(&cur[idx - 1])  + __ldg(&cur[idx + 1]) +
        __ldg(&cur[idx - sy]) + __ldg(&cur[idx + sy]) +
        __ldg(&cur[idx - sz]) + __ldg(&cur[idx + sz]);

    const float lap = s6 - 6.0f * c;
    nxt[idx] = 2.0f * c - __ldg(&prv[idx]) + alpha * lap;
}

__global__ void cart19_fp32_kernel(const float* __restrict__ prv,
                                   const float* __restrict__ cur,
                                   float* __restrict__ nxt,
                                   int nx, int ny, int nz, float alpha_div6) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x <= 0 || x >= nx - 1 || y <= 0 || y >= ny - 1 || z <= 0 || z >= nz - 1)
        return;

    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(ny) * sy;
    const size_t idx = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;

    const float c = __ldg(&cur[idx]);
    const float s6 =
        __ldg(&cur[idx - 1])  + __ldg(&cur[idx + 1]) +
        __ldg(&cur[idx - sy]) + __ldg(&cur[idx + sy]) +
        __ldg(&cur[idx - sz]) + __ldg(&cur[idx + sz]);

    const float s12 =
        __ldg(&cur[idx - sz - sy]) + __ldg(&cur[idx - sz + sy]) +
        __ldg(&cur[idx + sz - sy]) + __ldg(&cur[idx + sz + sy]) +
        __ldg(&cur[idx - sy - 1])  + __ldg(&cur[idx - sy + 1]) +
        __ldg(&cur[idx + sy - 1])  + __ldg(&cur[idx + sy + 1]) +
        __ldg(&cur[idx - sz - 1])  + __ldg(&cur[idx - sz + 1]) +
        __ldg(&cur[idx + sz - 1])  + __ldg(&cur[idx + sz + 1]);

    const float lap = 2.0f * s6 + s12 - 24.0f * c;
    nxt[idx] = 2.0f * c - __ldg(&prv[idx]) + alpha_div6 * lap;
}

static BenchResult run_cart_gpu(WaveDims d, int steps, double sigma, bool is19) {
    const size_t cells = d.full_cells();
    const size_t bytes = cells * sizeof(float);
    std::vector<float> h0, h1;
    init_cart_fields(d, sigma, std::sqrt(ALPHA_DYADIC), h0, h1);

    float *d0 = nullptr, *d1 = nullptr, *d2 = nullptr;
    PGW_CUDA_CHECK(cudaMalloc(&d0, bytes));
    PGW_CUDA_CHECK(cudaMalloc(&d1, bytes));
    PGW_CUDA_CHECK(cudaMalloc(&d2, bytes));
    PGW_CUDA_CHECK(cudaMemset(d0, 0, bytes));
    PGW_CUDA_CHECK(cudaMemset(d1, 0, bytes));
    PGW_CUDA_CHECK(cudaMemset(d2, 0, bytes));

    const dim3 blk(32, 8, 1);
    const dim3 grd((d.nx + blk.x - 1) / blk.x, (d.ny + blk.y - 1) / blk.y, d.nz);
    const float alpha = static_cast<float>(ALPHA_DYADIC);
    const float alpha_div6 = static_cast<float>(ALPHA_DYADIC / 6.0);

    // Warmup GPU clocks & cache hierarchy on zeroed buffers.
    for (int w = 0; w < 3; ++w) {
        if (is19) cart19_fp32_kernel<<<grd, blk>>>(d0, d1, d2, d.nx, d.ny, d.nz, alpha_div6);
        else      cart7_fp32_kernel<<<grd, blk>>>(d0, d1, d2, d.nx, d.ny, d.nz, alpha);
    }
    PGW_CUDA_CHECK(cudaDeviceSynchronize());

    PGW_CUDA_CHECK(cudaMemcpy(d0, h0.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemcpy(d1, h1.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemset(d2, 0, bytes));

    cudaEvent_t ev0, ev1;
    PGW_CUDA_CHECK(cudaEventCreate(&ev0));
    PGW_CUDA_CHECK(cudaEventCreate(&ev1));
    float *prv = d0, *cur = d1, *nxt = d2;

    PGW_CUDA_CHECK(cudaEventRecord(ev0));
    for (int s = 1; s < steps; ++s) {
        if (is19) cart19_fp32_kernel<<<grd, blk>>>(prv, cur, nxt, d.nx, d.ny, d.nz, alpha_div6);
        else      cart7_fp32_kernel<<<grd, blk>>>(prv, cur, nxt, d.nx, d.ny, d.nz, alpha);
        float* tmp = prv; prv = cur; cur = nxt; nxt = tmp;
    }
    PGW_CUDA_CHECK(cudaEventRecord(ev1));
    PGW_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    PGW_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    std::vector<float> h_out(cells);
    PGW_CUDA_CHECK(cudaMemcpy(h_out.data(), cur, bytes, cudaMemcpyDeviceToHost));
    PGW_CUDA_CHECK(cudaEventDestroy(ev0));
    PGW_CUDA_CHECK(cudaEventDestroy(ev1));
    PGW_CUDA_CHECK(cudaFree(d0));
    PGW_CUDA_CHECK(cudaFree(d1));
    PGW_CUDA_CHECK(cudaFree(d2));

    BenchResult res;
    res.name = is19 ? "cart19_fp32" : "cart7_fp32";
    res.n = d.nx;
    res.steps = steps;
    res.time_ms = static_cast<double>(ms);
    res.vram_mb = (3.0 * static_cast<double>(bytes)) / (1024.0 * 1024.0);
    const double algo_bytes = 12.0 * static_cast<double>(cells) * (steps - 1);
    res.eff_gbps = (ms > 0.0f) ? (algo_bytes / (res.time_ms * 1e6)) : 0.0;
    const double r_tgt = static_cast<double>(steps) * std::sqrt(ALPHA_DYADIC);
    res.aniso = measure_anisotropy(d, r_tgt, sigma, false, [&](int x, int y, int z) {
        return static_cast<double>(h_out[d.idx_cart(x, y, z)]);
    });
    res.hash = fnv1a_update(14695981039346656037ULL, h_out.data(), bytes);
    return res;
}

BenchResult bench_cart7_gpu(WaveDims d, int steps, double sigma) {
    return run_cart_gpu(d, steps, sigma, false);
}

BenchResult bench_cart19_gpu(WaveDims d, int steps, double sigma) {
    return run_cart_gpu(d, steps, sigma, true);
}

} // namespace pgw
