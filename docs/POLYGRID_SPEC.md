# PolyGrid Technical Specification (`v0.1.0`)

This document formally specifies the **PolyGrid** alternating-parity 3D coordinate packing, integer stencil operators, fixed-point arithmetic, and cross-device determinism contract implemented in `polygrid-wave`.

Its mathematical lineage traces to the Alternating Isotropic Vector Matrix (A-IVM) even/odd lattice partition. Release `v0.1.0` specifies the 3D ($D_3$ and dual-$D_3$) discrete scalar wave instantiation.

---

## 1. Zero-Hole Parity Bijection ($\mathbb{Z}^3 \leftrightarrow E \sqcup O$)

Traditional FCC/Quadray implementations incur up to +33% coordinate storage overhead, `v -= min` normalization steps, or hash tables that break GPU warp coalescing. PolyGrid eliminates those taxes by partitioning $\mathbb{Z}^3$ into two contiguous 3D arrays of dimensions `[nz][ny][nx/2]`, requiring only that `nx` be even.

### Forward Mapping (3D Coordinate $\to$ Parity Array)
$$p = (x + y + z) \mathbin{\&} 1 \in \{0, 1\}, \qquad u = x \gg 1$$

- $p = 0$: Even sublattice array `E[z][y][u]` (FCC / IVM sites).
- $p = 1$: Odd complementary sublattice array `O[z][y][u]`.

### Inverse Mapping (Packed Index $\to$ 3D Coordinate)
$$b(y, z, p) = (y + z + p) \mathbin{\&} 1, \qquad x = (u \ll 1) \mid b(y, z, p)$$

### GPU Coalescing & Zero Warp Divergence
Within a CUDA thread block configured as `(32, 8, 1)`:
- Every thread in a 32-lane warp shares identical `(y, z, p)`.
- Therefore `b = (y + z + p) & 1` is **warp-uniform** (zero control-flow divergence).
- Neighbor horizontal indices `um = u + b - 1` and `up = u + b` access strictly contiguous memory addresses across warp lanes (unit-stride coalescing).
- Pre-shifting the row pointer (`ps = pc + b`) collapses horizontal neighbor offsets to compile-time immediates `[-1]` and `[0]`.

---

## 2. Neighbor Stencils & Discrete Laplacians

For an interior site at $(x, y, z)$ with parity $p$, packed coordinate $(u, y, z)$, row bit $b = (y + z + p) \mathbin{\&} 1$, row stride `sy = nx >> 1`, and slice stride `sz = ny * sy`:

### Same-Parity FCC-12 Neighborhood ($d^2 = 2$, same array `same`)
All 12 equidistant neighbors reside in the same parity array:

- **yz-plane** ($\Delta x = 0, \Delta y = \pm 1, \Delta z = \pm 1$): `pc ± sz ± sy` (4 reads)
- **xy-plane** ($\Delta x = \pm 1, \Delta y = \pm 1, \Delta z = 0$): `ps ± sy - 1`, `ps ± sy` (4 reads)
- **xz-plane** ($\Delta x = \pm 1, \Delta y = 0, \Delta z = \pm 1$): `ps ± sz - 1`, `ps ± sz` (4 reads)

$$S_{12}(u, y, z, p) = \sum_{\|\Delta\|_2^2 = 2,\, \Delta \in \{-1,0,1\}^3} f(x + \Delta x, y + \Delta y, z + \Delta z)$$

### Opposite-Parity Axial-6 Neighborhood ($d^2 = 1$, complementary array `opp`)
All 6 face-adjacent neighbors reside in the complementary parity array ($1 - p$):

- **x-axis** ($\Delta x = \pm 1$): `pos - 1`, `pos` (2 reads)
- **y-axis** ($\Delta y = \pm 1$): `po - sy`, `po + sy` (2 reads)
- **z-axis** ($\Delta z = \pm 1$): `po - sz`, `po + sz` (2 reads)

$$S_{6}(u, y, z, p) = \sum_{\|\Delta\|_2^2 = 1,\, \Delta \in \{-1,0,1\}^3} f(x + \Delta x, y + \Delta y, z + \Delta z)$$

### Discrete Laplacian Operators
1. **`poly13_fcc` (even-only, 50% node density):**
   $$L_{13} = S_{12} - 12 f_c = 4 h^2 \nabla^2 f + O(h^4)$$
   Directional 4th-order spread is reduced relative to `cart7` (single-mode axis/diag error ratio `1.331x` vs. `2.990x` at $|k| = 0.40$).

2. **`poly19` (dual-parity `E + O`, 100% node density):**
   $$L_{19} = 2 S_{6} + S_{12} - 24 f_c = 6 h^2 \nabla^2 f + \frac{h^4}{2} (\nabla^2)^2 f + O(h^6)$$
   The $2:1$ weight ratio cancels the anisotropic $\partial_x^4 + \partial_y^4 + \partial_z^4$ term identically, collapsing leading directional error to 0.0% at 4th order using pure integer arithmetic, zero trigonometry, and zero `sqrt`.

---

## 3. Q24 Fixed-Point Arithmetic & Rounding Contract

- **Storage format:** Signed 32-bit integer (`int32_t`) at Q24 scale ($1.0 = 2^{24} = 16,777,216$), providing 4 bytes/cell (exact VRAM and memory-bandwidth parity with IEEE `float32`), fractional resolution $2^{-24} \approx 5.96 \times 10^{-8}$, and dynamic range $[-128, +128)$.
- **Intermediate accumulation:**
  - In `src/cpu_reference.cpp` and `include/polygrid_index.hpp`, neighbor sums accumulate in `int64_t`.
  - In `src/kernel_poly.cu`, `s6` and `s12` accumulate in `int32_t` (overflow-free for $|u| < 10.6$ since $12 \times 2^{24} \approx 2.01 \times 10^8 \ll 2^{31}-1$) and widen to `int64_t` for the Laplacian combination and rounding step to relieve register pressure on `sm_87`.
- **Symmetric round-to-nearest (half away from zero):**
  $$\text{rshift\_sym}(v, s) = \begin{cases} (v + 2^{s-1}) \gg s & v \ge 0 \\ -((-v + 2^{s-1}) \gg s) & v < 0 \end{cases}$$
  Eliminates two's-complement truncation DC bias and produces bit-identical results across x86, ARM64, and CUDA targets.

---

## 4. Leapfrog Time Integration & Dyadic CFL Step

The scalar acoustic wave equation $\partial_{tt} u = c^2 \nabla^2 u$ is integrated via second-order leapfrog with Courant parameter $\alpha = (c \Delta t / h)^2$:

$$u^{n+1} = 2 u^n - u^{n-1} + \alpha h^2 \nabla^2 u^n$$

At the exact dyadic operating point $\alpha = \frac{3}{16} = 0.1875$:

| Scheme | Stencil Factor | Update Formula | CFL Limit ($\alpha_{\max}$) |
| :--- | :--- | :--- | ---: |
| `cart7_fp32` | $\alpha = 3/16$ | $2c - p + (3/16) L_7$ | $1/3 \approx 0.333$ |
| `cart19_fp32` | $\alpha / 6 = 1/32$ | $2c - p + (1/32) L_{19}$ | $0.75$ |
| `poly13_fcc_int` | $\alpha / 4 = 3/64$ | $2c - p + \text{rshift\_sym}(3 L_{13}, 6)$ | $1.00$ |
| `poly19_int` | $\alpha / 6 = 1/32$ | $2c - p + \text{rshift\_sym}(L_{19}, 5)$ | $0.75$ |

---

## 5. L2-Interleaved Dual-Parity Kernel Launch (`poly19_int`)

Rather than launching two separate passes for `E` and `O`, `poly19_int_kernel` sets `gridDim.z = 2 * nz` and decodes:

```cuda
const int z = blockIdx.z >> 1;
const int p = blockIdx.z & 1;
```

This schedules even and odd slices at the same $z$ concurrently, keeping `(z-1, z, z+1)` planes of both arrays hot in L2 cache (verified at `66.37%` L2 sector hit rate on `sm_87`, matching `cart19_fp32` at `66.24%`).

---

## 6. Verification & Determinism Contract

Every conforming implementation must reproduce:
1. Zero holes and zero collisions over the exhaustive `E ⊔ O` bijection (`make test`).
2. Exact neighbor counts: 12 same-parity ($d^2 = 2$) and 6 opposite-parity ($d^2 = 1$).
3. Bit-identical 64-bit FNV-1a hashes (seed `14695981039346656037ULL`, prime `1099511628211ULL`, little-endian raw `int32_t` byte stream; `E` followed by `O` for dual-parity) between CPU and GPU:
   - `N=64^3, steps=40, sigma=2.2`: `poly13_fcc_int = 6a68f4d05a4e322c`, `poly19_int = f4722fe9ad8747b3`.
4. Wavefront anisotropy evaluated via local linear regression across 6 axial $(1,0,0)$ cones and 8 body-diagonal $(1,1,1)$ cones ($10^\circ$ half-angle), using `even_only = true` when evaluating `poly13_fcc_int`.

---

## 7. Scope & Versioning

- **v0.1.0 (this document):** 3D $D_3$ / dual-$D_3$ scalar acoustic wave specification and CUDA reference shootout.
- **Future work (separate downstream releases):** Extension of alternating-parity packing and integer quantization to higher-dimensional lattices ($D_4$, $E_8$) for edge-AI memory-bandwidth reduction.
