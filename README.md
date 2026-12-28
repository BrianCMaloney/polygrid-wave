# PolyGrid (`polygrid-wave`)

[![Verify Proof & CPU Tests](https://github.com/BrianCMaloney/polygrid-wave/actions/workflows/verify.yml/badge.svg)](https://github.com/BrianCMaloney/polygrid-wave/actions/workflows/verify.yml)

Zero-dependency C++17 / CUDA benchmark comparing **Cubic Grids vs. PolyGrid** (zero-hole alternating-parity FCC / dual-parity lattices) on the 3D isotropic scalar acoustic wave equation ($\partial_{tt}u = c^2 \nabla^2 u$).

- **Zero-hole, zero-hash-table parity packing:** Maps 3D integer coordinates $(x,y,z)$ into contiguous `[nz][ny][nx/2]` even (`E`) and odd (`O`) arrays with warp-uniform addressing and unit-stride coalesced GPU loads.
- **Exact 4th-order isotropy cancellation:** Pure integer `Q24` arithmetic (`int32_t` storage, `int64_t` final accumulation, symmetric round-to-nearest) cancels leading directional dispersion without trig or `sqrt`.
- **Cross-device bit-exact determinism:** Identical 64-bit FNV-1a final field hashes across ARM64/x86 CPU and CUDA GPU.
- **Zero bloat:** Every `.hpp`, `.cpp`, and `.cu` source file is strictly $\le 215$ lines (1,127 lines total across 8 files).

---

## Quick Start (< 60 Seconds)

Requires only `g++` (C++17) and the CUDA Toolkit (`nvcc`). Default target is Jetson Orin Nano Super (`sm_87`); override `CUDA_ARCH` for desktop GPUs (`sm_75`–`sm_90`).

```bash
git clone https://github.com/BrianCMaloney/polygrid-wave.git
cd polygrid-wave

# Build and verify Phase 1 geometry/isotropy + Phase 2 4-way GPU shootout
make linecount && make test && make bench

# Override for desktop GPUs (e.g., RTX 30/40 series)
make CUDA_ARCH=sm_86 bench

# Optional Nsight Compute L2/occupancy audit (portable across unified & discrete GPUs)
sudo env "PATH=$PATH:/usr/local/cuda/bin" make ncu

# Optional full 128^3, 100-step CPU/GPU hash audit
./bin/polygrid_bench --full-verify

# Verify Core Lean 4 formal proof (requires lean >= 4.7; zero Mathlib)
lean proofs/PolyGridProof.lean   # or: make proof
```

## Formal Proof (Core Lean 4)

[`proofs/PolyGridProof.lean`](proofs/PolyGridProof.lean) machine-checks the core PolyGrid guarantees in self-contained **Core Lean 4** — standard Lean 4 core axioms only (zero imports, zero Mathlib, zero sorry, zero custom axioms):
- **Zero-hole pack/unpack bijection:** `unpackX (packU x) y z (parity x y z) = x`, `packU (unpackX u y z p) = u`, and `parity (unpackX u y z p) y z = p`.
- **Bounds, injectivity & memory safety:** `idxPacked_lt`, `idxPacked_inj`, and `interior_um_up_bounds` prove every packed interior neighbor offset stays within `[0, nz * ny * hx)`.
- **FCC-12 & Axial-6 parity invariants:** `fcc12_same_parity` ($d^2 = 2$ stays in same sublattice) and `axial6_flip_parity` ($d^2 = 1$ flips sublattice $p \leftrightarrow 1 - p$).
- **4th-order rotational isotropy:** `poly19_rotational_isotropy` proves $\text{sym}_4(\text{poly19}, k) = 12 (k_x^2 + k_y^2 + k_z^2)^2$ depends only on $|k|^2$, whereas `cart7_anisotropy` witnesses $(3,0,0)$ vs. $(2,2,1)$ having equal $|k|^2 = 9$ and unequal 4th-order symbols (`162` vs. `66`).

Verify locally with `lean proofs/PolyGridProof.lean` (or `make proof`), or paste the file directly into [live.lean-lang.org](https://live.lean-lang.org/).

---

## Benchmark Results (NVIDIA Jetson Orin Nano Super, `sm_87`, CUDA 12.6)

All tables below were recorded with `sudo jetson_clocks` locked (zero DVFS drift) and `alpha = (c * dt / h)^2 = 3/16 = 0.1875`.

### 1. Cross-Device Bit-Exact Determinism (`64^3`, 40 steps)

```text
[PASS] poly13_fcc_int : CPU=6a68f4d05a4e322c  GPU=6a68f4d05a4e322c
[PASS] poly19_int     : CPU=f4722fe9ad8747b3  GPU=f4722fe9ad8747b3
```

Phase 1 single-mode directional dispersion spread (`|k| = 0.40`, `Q24 int32`):
- `cart7`: `0.882670%` (axis/diag error ratio `2.990x`)
- `poly13_fcc`: `0.438932%` (diag/axis error ratio `1.331x`)
- `poly19`: `0.001602%` (axis/diag error ratio `1.0012x`)

### 2. Matched-Resolution Shootout (`128^3`, 100 steps, $\alpha = 3/16$, `jetson_clocks` locked)

| Contender | Precision / Layout | Grid | Aniso L2% | Arriv% | Amp% | Time (ms) | VRAM (MB) | Eff. BW (GB/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cart7_fp32` | FP32, `A[z][y][x]` (6-pt) | $128^3$ | 23.0725% | 1.584% | 0.460% | 31.57 | 24.0 | 78.92 |
| `cart19_fp32` | FP32, `A[z][y][x]` (18-pt control) | $128^3$ | 0.2829% | 0.011% | 0.008% | 40.10 | 24.0 | 62.13 |
| `poly13_fcc_int` | Q24 `int32`, `E[z][y][x>>1]` (12-pt) | $128^3$ | 11.3938% | 0.688% | 2.422% | **20.48** | **12.0** | 60.83 |
| `poly19_int` | Q24 `int32`, `E[]+O[]` (18-pt) | $128^3$ | 0.2830% | 0.011% | 0.007% | 49.53 | 24.0 | 50.30 |

### 3. Matched-Accuracy Shootout (Target: Anisotropy L2 Error < 1.0%)

| Contender | Winning Grid | Steps | Aniso L2% | Time (ms) | VRAM (MB) | Eff. BW (GB/s) | Speedup vs. `cart7` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cart7_fp32` | $448^3$ *(cap)* | 350 | 1.9549%* | 6,587.83 | 1,029.0 | 57.16 | 1.00× |
| `poly13_fcc_int` | $448^3$ | 350 | **0.9802%** | 3,196.91 | 514.5 | **58.90** | **2.06×** (2.00× less VRAM) |
| `cart19_fp32` | $128^3$ | 100 | **0.2829%** | **39.32** | **24.0** | 63.36 | **167.53×** (42.88× less VRAM) |
| `poly19_int` | $128^3$ | 100 | **0.2830%** | 49.52 | **24.0** | 50.32 | **133.05×** (42.88× less VRAM) |

*\*`cart7_fp32` remained above the 1.0% anisotropy target at the `448^3` candidate cap.*

### 4. Nsight Compute Hardware Counter Audit (`128^3`, 12-Launch Mean, `sm_87`)

| Kernel | L2 Sector Hit Rate | Active Warps (% Peak) |
| :--- | ---: | ---: |
| `cart7_fp32_kernel` | 60.43% | 83.10% |
| `cart19_fp32_kernel` | 66.24% | 86.03% |
| `poly13_fcc_int_kernel` | **62.89%** | **86.76%** |
| `poly19_int_kernel` | **66.37%** | 83.44% |

- `poly13_fcc_int` outperforms `cart7_fp32` on both L2 hit rate (+2.46 pp) and active warp occupancy (86.76%), runs **1.54× faster** at $128^3$, and beats `cart7_fp32` in effective bandwidth at $448^3$ (**58.90 vs. 57.16 GB/s**) with **2.00× less VRAM**.
- `poly19_int` matches `cart19_fp32`'s anisotropy error (0.2830% vs. 0.2829%) and L2 hit rate (66.37% vs. 66.24%) with bit-exact CPU/GPU integer determinism. The **1.24×–1.26×** raw kernel gap vs. `cart19_fp32` (49.52 ms vs. 39.32–40.10 ms) comes from dual-array base pointers and `int64_t` final rounding vs. native FP32 FMA pipes—not memory stalls.

---

## Where Cartesian Still Wins

PolyGrid is not a universal replacement for Cartesian grids. Stick with standard Cartesian arrays when your workload relies on:

- **2D UIs, raster images, and rectangular CAD/axis-aligned bounding boxes**, where orthogonal rows and columns match memory and display hardware directly.
- **Separable 1D passes** (box blurs, FFTs, separable convolutions), where Cartesian factorization turns $O(k^3)$ work into $O(3k)$.
- **Pure FP32 throughput where cross-device bit-exact determinism is not required**, where `cart19_fp32` achieves comparable 4th-order isotropy at ~1.25× faster raw runtime on current 2D CMOS GPUs (`sm_87`).

PolyGrid earns its keep in **3D isotropic volumetric simulation** (when half-density `poly13_fcc_int` saves 2× VRAM and beats `cart7` bandwidth/speed, or when `poly19_int` adds exact integer reproducibility and toggleable dual-parity subgrids without L2/warp penalties).

---

## Repository Layout

```text
polygrid-wave/
├── .github/
│   └── workflows/
│       └── verify.yml       # CI: Core Lean 4 proof check, linecount, C++17 CPU tests
├── include/
│   ├── polygrid_types.hpp   # Phase 1 Q24 fixed-point types, symmetric rounding, FNV-1a
│   ├── polygrid_index.hpp   # Zero-hole bijection & raw FCC-13 / Poly-19 integer stencils
│   └── wave_metrics.hpp     # Analytical 3D Gaussian pulse & cone-regression anisotropy evaluator
├── src/
│   ├── test_determinism.cpp # Phase 1 bijection, geometry, isotropy, and dyadic shift tests
│   ├── cpu_reference.cpp    # Deterministic C++17 CPU oracle for poly13_fcc_int & poly19_int
│   ├── kernel_cart.cu       # Coalesced cart7_fp32 & cart19_fp32 CUDA kernels
│   ├── kernel_poly.cu       # Warp-uniform poly13_fcc_int & L2-interleaved poly19_int kernels
│   └── bench_runner.cpp     # 4-way matched-resolution & matched-accuracy harness
├── docs/
│   ├── POLYGRID_SPEC.md     # Formal coordinate, stencil, and determinism specification
│   └── PROJECT_BRIEF.md     # Architecture brief & roadmap
├── proofs/
│   └── PolyGridProof.lean   # Self-contained Core Lean 4 formal proof (<= 215 lines)
├── Makefile
├── LICENSE                  # Apache-2.0
└── NOTICE
```

## License

Released under the [Apache License 2.0](LICENSE) as open, verifiable computational infrastructure and defensive prior art. See [NOTICE](NOTICE) for attribution.
