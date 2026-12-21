# PolyGrid (`polygrid-wave`) — Core Source & Architecture Brief

## 1. End Goal & Mission
- **Mission:** Build open, verifiable computational infrastructure with purpose before profit—maximizing safe, rapid adoption across industries (physics simulation, radar/acoustics, gaming, medical imaging, and local edge AI) rather than locking foundational math behind patents.
- **Licensing Strategy:** Release the core PolyGrid coordinate specification and reference benchmark under Apache-2.0. Open-sourcing creates immediate, timestamped defensive prior art against monopolization while removing adoption friction for systems engineers.
- **Naming & Positioning:** "Cubic Grid vs. PolyGrid." PolyGrid signals polyhedral/polytope space-packing in 3D–8D alongside polymathic cross-domain utility, with A-IVM (Alternating Isotropic Vector Matrix) documented internally as its mathematical lineage.
- **Long-Horizon Hardware View:** Today's 2D CMOS silicon favors orthogonal Manhattan routing, which gives Cartesian grids a home-field advantage on flat dies. As compute moves toward 3D-stacked chiplets, photonics, and neuromorphic meshes—where equal-length 12-way interconnects eliminate diagonal signal-propagation skew—PolyGrid becomes a native hardware topology (testable via FPGAs and physical phased-array prototypes).

## 2. Strategic Focal Point & Sequencing
The primary macro-bottleneck across modern simulation and AI is the **Memory Bandwidth Wall** (bytes moved per unit of accuracy). Rather than pitching five industries at once, execution follows a strict two-step sequence:

1. **Repo #1 (Standalone Apache-2.0 — Active Now):** `polygrid-wave`. A compact, zero-dependency C++17/CUDA 3D isotropic wave shootout on uncontested open-source turf. Any engineer can clone, run `make test && make bench`, and verify accuracy, bandwidth, and determinism in under 60 seconds.
2. **Release #2 (Upstream PR — Next):** 4D/8D Edge-AI Lattice Quantization. Lift alternating-parity math from 3D ($D_3$, -5.5% MSE) to 4D ($D_4$, -8.1% MSE) and 8D ($E_8$, -14.0% MSE / ~6x KV-cache compression) as a targeted CUDA integer kernel PR into an established inference engine (e.g., `llama.cpp`), linking back to `polygrid-wave` as the formal spec.

## 3. The Burden of Proof
Cartesian grids did not win solely through familiarity; plain FCC and Quadray failed in production due to the Quadray indexing tax (+33% memory, `v -= min` normalization, hash tables destroying GPU warp coalescing) and stencil bandwidth overhead. PolyGrid does not claim to replace Cartesian grids for 2D UIs, rectangular CAD, or separable filters—it targets 3D isotropic space where cubic grids suffer up to 3x directional error and 23%–29% sampling waste.

To prove PolyGrid beats both naive Cartesian and plain FCC/Quadray on real silicon, `polygrid-wave` must pass an airtight 4-way shootout (3D scalar acoustic wave equation $\partial_{tt}u = c^2\nabla^2 u$ propagating a radially symmetric Gaussian pulse in free space):

| Contender | Memory Layout | Precision | Neighbor Reads | Role in Benchmark |
| --- | --- | --- | --- | --- |
| `cart7_fp32` | Standard `A[z][y][x]` | `float32` (4B) | 6 | Industry-default Cartesian baseline (high anisotropy). |
| `cart19_fp32` | Standard `A[z][y][x]` | `float32` (4B) | 18 | Honest isotropic Cartesian control (prevents strawman critique). |
| `poly13_fcc_int` | Even-only `E[z][y][x>>1]` | `int32` Q24 (4B) | 12 | 50% node density; proves zero-hole coalesced FCC indexing. |
| `poly19_int` | Dual `E[] + O[]` (`x>>1`) | `int32` Q24 (4B) | 6 odd + 12 even | 0.0% 4th-order anisotropy; exact integer determinism; toggleable dual layers. |

### Four Mandatory Evaluation Metrics
1. **Directional Anisotropy Error (%):** Amplitude and arrival spread between axial $(1,0,0)$ and body-diagonal $(1,1,1)$ wavefronts.
2. **Time-to-Accuracy (ms):** GPU wall-clock time to keep spherical anisotropy error < 1.0% (forcing `cart7_fp32` to refine resolution until accuracy matches).
3. **VRAM Footprint & Effective Bandwidth (MB, GB/s):** Audited via wall-clock timing and Nsight Compute (`ncu`) to verify zero L2 thrashing.
4. **Cross-Device Determinism:** Bit-identical 64-bit FNV-1a final field hash across CPU (x86/ARM64) and CUDA GPU.

## 4. Core Mathematical & Engineering Specification
- **Zero-Hole Parity Bijection:** Integer space $\mathbb{Z}^3$ splits into two contiguous `[nz][ny][nx/2]` arrays with zero holes and zero hash tables:
  $$p = (x + y + z) \mathbin{\&} 1, \quad u = x \gg 1, \quad x = (u \ll 1) \mid \big((y + z + p) \mathbin{\&} 1\big)$$
  Every thread in a CUDA warp shares `(y, z, p)`, yielding identical parity shift `b = (y + z + p) & 1`, zero warp divergence, and unit-stride coalesced loads.
- **Exact 4th-Order Isotropy Cancellation:** Combining 6 opposite-parity axial neighbors ($\times 2$) with 12 same-parity FCC neighbors ($\times 1$) minus $24u$ cancels 4th-order directional error to 0.0% using pure integers, zero trig, and zero `sqrt`:
  $$\nabla^2_{\text{Poly19}} f = \frac{1}{6h^2}\left(2\sum_{6\text{ odd}} f + \sum_{12\text{ even}} f - 24f\right) = \nabla^2 f + \frac{h^2}{12}(\nabla^2)^2 f + O(h^4)$$
- **Storage & Arithmetic:** 4-byte `int32_t` storage at Q24 scale ($1.0 = 2^{24}$, exact bandwidth parity with `float32`) paired with `int64_t` accumulators and symmetric round-to-nearest (half away from zero) for zero overflow and zero DC drift.
- **Dyadic Sweet Spot & CFL Advantage:** At $\alpha = (c\Delta t/h)^2 = \frac{3}{16} = 0.1875$, `poly19`'s Laplacian factor is $\frac{\alpha}{6} = \frac{1}{32}$ (exact 5-bit shift) and `poly13_fcc`'s factor is $\frac{3}{64}$. Maximum CFL stability limits are $\alpha \le 0.333$ (`cart7`), $\alpha \le 0.75$ (`poly19`), and $\alpha \le 1.0$ (`poly13_fcc`), enabling up to 1.5x larger stable timesteps for PolyGrid.
- **Hard Engineering Constraints:** Every `.hpp`, `.cpp`, and `.cu` file capped at $\le 215$ lines; C++17 + CUDA Toolkit only (zero external libraries); target hardware NVIDIA Jetson Orin Nano Super (`sm_87`, CUDA 12.6, 8 GB unified memory) plus portable desktop CUDA (`sm_75–sm_90`) and CPU reference.

## 5. Current State: Phase 1 Complete & Verified
Phase 1 compiles cleanly under `polygrid-wave/` with `-std=c++17 -O3 -Wall -Wextra` (zero warnings):
- `include/polygrid_types.hpp` — Q24 fixed-point math, `GridDims`, symmetric rounding, FNV-1a hash.
- `include/polygrid_index.hpp` — Zero-hole bijection, `sum_fcc12`, `sum_axial6`, `lap_fcc13_raw`, `lap_poly19_raw`.
- `src/test_determinism.cpp` — Exhaustive bijection, neighbor geometry, Q24 isotropy audit, and dyadic shift tests.
- `Makefile` — Build/test harness (`CUDA_ARCH ?= sm_87`).

Verified `make test` output:
```text
[PASS] Bijection: 2688 cells packed into 2 x 1344 zero-hole arrays
[PASS] Geometry: 12 same-parity (d^2=2) + 6 opp-parity (d^2=1)
[PASS] Directional Dispersion Spread (|k|=0.40, Q24 int32):
       cart7      : 0.882670%  (axis/diag ratio 2.990x)
       poly13_fcc : 0.438932%  (diag/axis ratio 1.331x)
       poly19     : 0.001602%  (axis/diag ratio 1.0012x)
[PASS] Dyadic Step: alpha=3/16 exact bit-shift verified
```

## 6. Next Milestone: Phase 2 Build Queue
Remaining modular files ($\le 215$ lines each) to complete `polygrid-wave` v0.1:
1. `include/wave_metrics.hpp` — Radially symmetric 3D Gaussian pulse initializer, axial vs. diagonal wavefront sampler, anisotropy error metrics.
2. `src/cpu_reference.cpp` — Deterministic C++17 CPU timestepper for `poly13_fcc_int` and `poly19_int` (ground-truth FNV-1a hash oracle).
3. `src/kernel_cart.cu` — Optimized `cart7_fp32` and `cart19_fp32` CUDA kernels.
4. `src/kernel_poly.cu` — Coalesced `poly13_fcc_int` and `poly19_int` CUDA kernels (`sm_87` tuned).
5. `src/bench_runner.cpp` — 4-way shootout harness (matched-resolution + matched-accuracy < 1.0% runs + CPU/GPU hash verification + bandwidth readout) and updated `Makefile` targets (`make bench`, `make ncu`).
6. `LICENSE` (Apache-2.0), `README.md` (zero-hype with real Jetson numbers + "Where Cartesian Still Wins"), and `docs/POLYGRID_SPEC.md`.
