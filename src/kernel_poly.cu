#include "wave_metrics.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define PGW_CUDA_CHECK(call) do {                                              \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__,           \
                     cudaGetErrorString(err));                                 \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

namespace pgw {

static int32_t* alloc_zero_i32(size_t bytes) {
    int32_t* p = nullptr;
    PGW_CUDA_CHECK(cudaMalloc(&p, bytes));
    PGW_CUDA_CHECK(cudaMemset(p, 0, bytes));
    return p;
}

__global__ __launch_bounds__(256)
void poly13_fcc_int_kernel(const int32_t* __restrict__ prv,
                           const int32_t* __restrict__ cur,
                           int32_t* __restrict__ nxt,
                           int nx, int ny, int nz) {
    const int nu = nx >> 1;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (u >= nu || y <= 0 || y >= ny - 1 || z <= 0 || z >= nz - 1) return;

    const int b = (y + z) & 1;
    const int x = (u << 1) | b;
    if (x <= 0 || x >= nx - 1) return;

    const int sy = nu, sz = ny * sy;
    const int idx = (z * ny + y) * sy + u;
    const int32_t* __restrict__ pc = cur + idx;
    const int32_t* __restrict__ ps = pc + b;

    const int32_t s12 =
        __ldg(pc - sz - sy) + __ldg(pc - sz + sy) +
        __ldg(pc + sz - sy) + __ldg(pc + sz + sy) +
        __ldg(ps - sy - 1)  + __ldg(ps - sy) +
        __ldg(ps + sy - 1)  + __ldg(ps + sy) +
        __ldg(ps - sz - 1)  + __ldg(ps - sz) +
        __ldg(ps + sz - 1)  + __ldg(ps + sz);

    const int64_t c = int64_t(__ldg(pc));
    const int64_t delta = rshift_sym(3LL * (int64_t(s12) - 12LL * c), 6);
    nxt[idx] = static_cast<int32_t>((c << 1) - int64_t(__ldg(prv + idx)) + delta);
}

__global__ __launch_bounds__(256)
void poly19_int_kernel(const int32_t* __restrict__ e_prv,
                       const int32_t* __restrict__ e_cur,
                       int32_t* __restrict__ e_nxt,
                       const int32_t* __restrict__ o_prv,
                       const int32_t* __restrict__ o_cur,
                       int32_t* __restrict__ o_nxt,
                       int nx, int ny, int nz) {
    const int nu = nx >> 1;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z >> 1;
    const int p = blockIdx.z & 1;
    if (u >= nu || y <= 0 || y >= ny - 1 || z <= 0 || z >= nz - 1) return;

    const int b = (y + z + p) & 1;
    const int x = (u << 1) | b;
    if (x <= 0 || x >= nx - 1) return;

    const int32_t* __restrict__ same = p ? o_cur : e_cur;
    const int32_t* __restrict__ opp  = p ? e_cur : o_cur;
    const int32_t* __restrict__ prv  = p ? o_prv : e_prv;
    int32_t* __restrict__ nxt        = p ? o_nxt : e_nxt;

    const int sy = nu, sz = ny * sy;
    const int idx = (z * ny + y) * sy + u;
    const int32_t* __restrict__ pc = same + idx;
    const int32_t* __restrict__ ps = pc + b;
    const int32_t* __restrict__ po = opp + idx;
    const int32_t* __restrict__ pos = po + b;

    const int32_t s6 =
        __ldg(pos - 1)  + __ldg(pos) +
        __ldg(po - sy)  + __ldg(po + sy) +
        __ldg(po - sz)  + __ldg(po + sz);

    const int32_t s12 =
        __ldg(pc - sz - sy) + __ldg(pc - sz + sy) +
        __ldg(pc + sz - sy) + __ldg(pc + sz + sy) +
        __ldg(ps - sy - 1)  + __ldg(ps - sy) +
        __ldg(ps + sy - 1)  + __ldg(ps + sy) +
        __ldg(ps - sz - 1)  + __ldg(ps - sz) +
        __ldg(ps + sz - 1)  + __ldg(ps + sz);

    const int64_t c = int64_t(__ldg(pc));
    const int64_t lap = (int64_t(s6) << 1) + int64_t(s12) - 24LL * c;
    nxt[idx] = static_cast<int32_t>((c << 1) - int64_t(__ldg(prv + idx)) + rshift_sym(lap, 5));
}

BenchResult bench_poly13_gpu(WaveDims d, int steps, double sigma) {
    const size_t hcells = d.half_cells(), bytes = hcells * sizeof(int32_t);
    std::vector<int32_t> e0, e1, dummy;
    init_poly_fields(d, sigma, std::sqrt(ALPHA_DYADIC), false, e0, e1, dummy, dummy);

    int32_t *d0 = alloc_zero_i32(bytes), *d1 = alloc_zero_i32(bytes), *d2 = alloc_zero_i32(bytes);
    const dim3 blk(32, 8, 1);
    const dim3 grd((d.nu() + blk.x - 1) / blk.x, (d.ny + blk.y - 1) / blk.y, d.nz);
    for (int w = 0; w < 3; ++w) poly13_fcc_int_kernel<<<grd, blk>>>(d0, d1, d2, d.nx, d.ny, d.nz);
    PGW_CUDA_CHECK(cudaDeviceSynchronize());

    PGW_CUDA_CHECK(cudaMemcpy(d0, e0.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemcpy(d1, e1.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemset(d2, 0, bytes));
    e0.clear(); e0.shrink_to_fit(); e1.clear(); e1.shrink_to_fit();

    cudaEvent_t ev0, ev1;
    PGW_CUDA_CHECK(cudaEventCreate(&ev0)); PGW_CUDA_CHECK(cudaEventCreate(&ev1));
    int32_t *prv = d0, *cur = d1, *nxt = d2;

    PGW_CUDA_CHECK(cudaEventRecord(ev0));
    for (int s = 1; s < steps; ++s) {
        poly13_fcc_int_kernel<<<grd, blk>>>(prv, cur, nxt, d.nx, d.ny, d.nz);
        int32_t* t = prv; prv = cur; cur = nxt; nxt = t;
    }
    PGW_CUDA_CHECK(cudaEventRecord(ev1)); PGW_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f; PGW_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    std::vector<int32_t> h_out(hcells);
    PGW_CUDA_CHECK(cudaMemcpy(h_out.data(), cur, bytes, cudaMemcpyDeviceToHost));
    PGW_CUDA_CHECK(cudaEventDestroy(ev0)); PGW_CUDA_CHECK(cudaEventDestroy(ev1));
    PGW_CUDA_CHECK(cudaFree(d0)); PGW_CUDA_CHECK(cudaFree(d1)); PGW_CUDA_CHECK(cudaFree(d2));

    BenchResult res{"poly13_fcc_int", d.nx, steps, ms,
                    (3.0 * bytes) / 1048576.0,
                    ms > 0.0f ? (12.0 * hcells * (steps - 1) / (ms * 1e6)) : 0.0, {}, 0};
    res.aniso = measure_anisotropy(d, steps * std::sqrt(ALPHA_DYADIC), sigma, true,
                                   [&](int x, int y, int z) { return from_q24(h_out[d.idx_half(x >> 1, y, z)]); });
    res.hash = hash_i32_vec(h_out);
    return res;
}

BenchResult bench_poly19_gpu(WaveDims d, int steps, double sigma) {
    const size_t hcells = d.half_cells(), bytes = hcells * sizeof(int32_t);
    std::vector<int32_t> e0, e1, o0, o1;
    init_poly_fields(d, sigma, std::sqrt(ALPHA_DYADIC), true, e0, e1, o0, o1);

    int32_t *de0 = alloc_zero_i32(bytes), *de1 = alloc_zero_i32(bytes), *de2 = alloc_zero_i32(bytes);
    int32_t *do0 = alloc_zero_i32(bytes), *do1 = alloc_zero_i32(bytes), *do2 = alloc_zero_i32(bytes);
    const dim3 blk(32, 8, 1);
    const dim3 grd((d.nu() + blk.x - 1) / blk.x, (d.ny + blk.y - 1) / blk.y, 2 * d.nz);
    for (int w = 0; w < 3; ++w)
        poly19_int_kernel<<<grd, blk>>>(de0, de1, de2, do0, do1, do2, d.nx, d.ny, d.nz);
    PGW_CUDA_CHECK(cudaDeviceSynchronize());

    PGW_CUDA_CHECK(cudaMemcpy(de0, e0.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemcpy(de1, e1.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemcpy(do0, o0.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemcpy(do1, o1.data(), bytes, cudaMemcpyHostToDevice));
    PGW_CUDA_CHECK(cudaMemset(de2, 0, bytes)); PGW_CUDA_CHECK(cudaMemset(do2, 0, bytes));
    e0.clear(); e0.shrink_to_fit(); e1.clear(); e1.shrink_to_fit();
    o0.clear(); o0.shrink_to_fit(); o1.clear(); o1.shrink_to_fit();

    cudaEvent_t ev0, ev1;
    PGW_CUDA_CHECK(cudaEventCreate(&ev0)); PGW_CUDA_CHECK(cudaEventCreate(&ev1));
    int32_t *ep = de0, *ec = de1, *en = de2, *op = do0, *oc = do1, *on = do2;

    PGW_CUDA_CHECK(cudaEventRecord(ev0));
    for (int s = 1; s < steps; ++s) {
        poly19_int_kernel<<<grd, blk>>>(ep, ec, en, op, oc, on, d.nx, d.ny, d.nz);
        int32_t* te = ep; ep = ec; ec = en; en = te;
        int32_t* to = op; op = oc; oc = on; on = to;
    }
    PGW_CUDA_CHECK(cudaEventRecord(ev1)); PGW_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f; PGW_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    std::vector<int32_t> he(hcells), ho(hcells);
    PGW_CUDA_CHECK(cudaMemcpy(he.data(), ec, bytes, cudaMemcpyDeviceToHost));
    PGW_CUDA_CHECK(cudaMemcpy(ho.data(), oc, bytes, cudaMemcpyDeviceToHost));
    PGW_CUDA_CHECK(cudaEventDestroy(ev0)); PGW_CUDA_CHECK(cudaEventDestroy(ev1));
    PGW_CUDA_CHECK(cudaFree(de0)); PGW_CUDA_CHECK(cudaFree(de1)); PGW_CUDA_CHECK(cudaFree(de2));
    PGW_CUDA_CHECK(cudaFree(do0)); PGW_CUDA_CHECK(cudaFree(do1)); PGW_CUDA_CHECK(cudaFree(do2));

    BenchResult res{"poly19_int", d.nx, steps, ms,
                    (6.0 * bytes) / 1048576.0,
                    ms > 0.0f ? (12.0 * d.full_cells() * (steps - 1) / (ms * 1e6)) : 0.0, {}, 0};
    res.aniso = measure_anisotropy(d, steps * std::sqrt(ALPHA_DYADIC), sigma, false,
                                   [&](int x, int y, int z) {
                                       const size_t idx = d.idx_half(x >> 1, y, z);
                                       return from_q24(((x + y + z) & 1) ? ho[idx] : he[idx]);
                                   });
    res.hash = hash_i32_vec(he, &ho);
    return res;
}

} // namespace pgw
