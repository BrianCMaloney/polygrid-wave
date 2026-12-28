-- Core Lean 4 formal verification of PolyGrid coordinate bijection, bounds,
-- FCC/axial parity invariants, 4th-order poly19 isotropy, and cart7 anisotropy.
-- Standard Lean 4 core axioms only (zero imports, zero Mathlib, zero sorry, zero custom axioms).

namespace PolyGridProof

/-! ## 1. Zero-Hole Parity Bijection (Nat) -/

def parity (x y z : Nat) : Nat := (x + y + z) % 2
def packU (x : Nat) : Nat := x / 2
def rowXBit (y z p : Nat) : Nat := (y + z + p) % 2
def unpackX (u y z p : Nat) : Nat := 2 * u + rowXBit y z p

theorem unpack_pack (x y z : Nat) : unpackX (packU x) y z (parity x y z) = x := by
  unfold unpackX packU rowXBit parity; omega

theorem pack_unpack_u (u y z p : Nat) : packU (unpackX u y z p) = u := by
  unfold packU unpackX rowXBit; omega

theorem pack_unpack_p (u y z p : Nat) (hp : p < 2) : parity (unpackX u y z p) y z = p := by
  unfold parity unpackX rowXBit; omega

/-! ## 2. Zero-Hole Bounds, Injectivity & Interior Memory Safety -/

def idxPacked (hx ny u y z : Nat) : Nat := (z * ny + y) * hx + u

private theorem mul_le_right (a b c : Nat) (h : a ≤ b) : a * c ≤ b * c := by
  induction c with
  | zero => exact Nat.le_refl 0
  | succ k ih => rw [Nat.mul_succ, Nat.mul_succ]; omega

private theorem succ_mul_eq (n m : Nat) : (n + 1) * m = n * m + m := by
  induction m with
  | zero => rfl
  | succ k ih => rw [Nat.mul_succ, Nat.mul_succ, ih]; omega

private theorem linear_le_aux (x y rx ry m : Nat) (hry : ry < m) (heq : x * m + rx = y * m + ry) : x ≤ y :=
  if h : x ≤ y then h
  else by
    have hmul : (y + 1) * m ≤ x * m := mul_le_right (y + 1) x m (by omega)
    have hsm : (y + 1) * m = y * m + m := succ_mul_eq y m
    omega

theorem linear_unique (a1 a2 r1 r2 m : Nat) (hr1 : r1 < m) (hr2 : r2 < m)
    (heq : a1 * m + r1 = a2 * m + r2) : a1 = a2 ∧ r1 = r2 := by
  have h12 : a1 ≤ a2 := linear_le_aux a1 a2 r1 r2 m hr2 heq
  have h21 : a2 ≤ a1 := linear_le_aux a2 a1 r2 r1 m hr1 heq.symm
  have ha : a1 = a2 := by omega
  subst ha; exact ⟨rfl, by omega⟩

theorem packU_lt (x hx : Nat) (hx_lt : x < 2 * hx) : packU x < hx := by unfold packU; omega
theorem unpackX_lt (u y z p hx : Nat) (hu : u < hx) : unpackX u y z p < 2 * hx := by
  unfold unpackX rowXBit; omega

theorem idxPacked_lt (hx ny nz u y z : Nat) (hu : u < hx) (hy : y < ny) (hz : z < nz) :
    idxPacked hx ny u y z < nz * ny * hx := by
  unfold idxPacked
  have h1 : (z + 1) * ny ≤ nz * ny := mul_le_right (z + 1) nz ny (by omega)
  have h2 : (z + 1) * ny = z * ny + ny := succ_mul_eq z ny
  have hm1 : (z * ny + y + 1) * hx ≤ (nz * ny) * hx := mul_le_right _ _ hx (by omega)
  have hm2 : (z * ny + y + 1) * hx = (z * ny + y) * hx + hx := succ_mul_eq (z * ny + y) hx
  omega

theorem idxPacked_inj (hx ny u1 u2 y1 y2 z1 z2 : Nat)
    (hu1 : u1 < hx) (hu2 : u2 < hx) (hy1 : y1 < ny) (hy2 : y2 < ny)
    (heq : idxPacked hx ny u1 y1 z1 = idxPacked hx ny u2 y2 z2) : u1 = u2 ∧ y1 = y2 ∧ z1 = z2 := by
  unfold idxPacked at heq
  have hrow := linear_unique (z1 * ny + y1) (z2 * ny + y2) u1 u2 hx hu1 hu2 heq
  have hcol := linear_unique z1 z2 y1 y2 ny hy1 hy2 hrow.1
  exact ⟨hrow.2, hcol.2, hcol.1⟩

theorem interior_um_up_bounds (u y z p hx : Nat)
    (hlo : 0 < unpackX u y z p) (hhi : unpackX u y z p + 1 < 2 * hx) :
    packU (unpackX u y z p - 1) = u + rowXBit y z p - 1 ∧
    packU (unpackX u y z p + 1) = u + rowXBit y z p ∧
    1 ≤ u + rowXBit y z p ∧ u + rowXBit y z p - 1 < hx ∧ u + rowXBit y z p < hx := by
  unfold packU unpackX rowXBit at *; omega

/-! ## 3. FCC-12 & Axial-6 Strut Parity Invariants (Int) -/

def fcc12Offsets : List (Int × Int × Int) :=
  [(0, -1, -1), (0, 1, -1), (0, -1, 1), (0, 1, 1),
   (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0),
   (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (1, 0, 1)]
def axial6Offsets : List (Int × Int × Int) :=
  [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]

theorem fcc12_card : fcc12Offsets.length = 12 := rfl
theorem axial6_card : axial6Offsets.length = 6 := rfl

theorem fcc12_offsets_props :
    ∀ o ∈ fcc12Offsets, o.1 * o.1 + o.2.1 * o.2.1 + o.2.2 * o.2.2 = 2 ∧ (o.1 + o.2.1 + o.2.2) % 2 = 0 := by
  decide
theorem axial6_offsets_props :
    ∀ o ∈ axial6Offsets, o.1 * o.1 + o.2.1 * o.2.1 + o.2.2 * o.2.2 = 1 ∧ (o.1 + o.2.1 + o.2.2) % 2 = 1 := by
  decide

theorem fcc12_same_parity (x y z : Int) (o : Int × Int × Int) (ho : o ∈ fcc12Offsets) :
    ((x + o.1) + (y + o.2.1) + (z + o.2.2)) % 2 = (x + y + z) % 2 := by
  have hmod : (o.1 + o.2.1 + o.2.2) % 2 = 0 := (fcc12_offsets_props o ho).2; omega

theorem axial6_flip_parity (x y z : Int) (o : Int × Int × Int) (ho : o ∈ axial6Offsets) :
    ((x + o.1) + (y + o.2.1) + (z + o.2.2)) % 2 = 1 - (x + y + z) % 2 := by
  have hmod : (o.1 + o.2.1 + o.2.2) % 2 = 1 := (axial6_offsets_props o ho).2; omega

/-! ## 4. 2nd-Order Laplacian, Poly-19 4th-Order Isotropy & Cart-7 Anisotropy -/

def cart7Stencil : List (Int × Int × Int × Int) := axial6Offsets.map fun o => (1, o.1, o.2.1, o.2.2)
def poly13Stencil : List (Int × Int × Int × Int) := fcc12Offsets.map fun o => (1, o.1, o.2.1, o.2.2)
def poly19Stencil : List (Int × Int × Int × Int) :=
  axial6Offsets.map (fun o => (2, o.1, o.2.1, o.2.2)) ++ poly13Stencil
def p2 (x : Int) : Int := x * x
def p4 (x : Int) : Int := (x * x) * (x * x)
def sym2 (st : List (Int × Int × Int × Int)) (kx ky kz : Int) : Int :=
  match st with
  | [] => 0
  | (w, dx, dy, dz) :: rest => w * p2 (dx * kx + dy * ky + dz * kz) + sym2 rest kx ky kz
def sym4 (st : List (Int × Int × Int × Int)) (kx ky kz : Int) : Int :=
  match st with
  | [] => 0
  | (w, dx, dy, dz) :: rest => w * p4 (dx * kx + dy * ky + dz * kz) + sym4 rest kx ky kz

private theorem neg_mul_neg (a b : Int) : (-a) * (-b) = a * b := by
  rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
private theorem sq_add (a b : Int) : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]; omega
private theorem sq_sub (a b : Int) : (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by
  rw [Int.sub_eq_add_neg, sq_add, Int.mul_neg, Int.mul_neg, neg_mul_neg]; omega
private theorem mul_four_comm (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) := by
  rw [Int.mul_assoc, ← Int.mul_assoc b a b, Int.mul_comm b a, Int.mul_assoc a b b, ← Int.mul_assoc]
private theorem p2_neg (a : Int) : p2 (-a) = p2 a := by unfold p2; exact neg_mul_neg a a
private theorem p4_neg (a : Int) : p4 (-a) = p4 a := by unfold p4; rw [neg_mul_neg]

private theorem p2_quad (a b r : Int) :
    p2 (-a + -b) + (p2 (a + -b) + (p2 (-a + b) + (p2 (a + b) + r))) = 4 * (p2 a + p2 b) + r := by
  rw [show -a + -b = -(a + b) by omega, show -a + b = -(a - b) by omega, ← Int.sub_eq_add_neg, p2_neg, p2_neg]
  unfold p2; have h1 := sq_add a b; have h2 := sq_sub a b; omega
private theorem p2_quad_end (a b : Int) :
    p2 (-a + -b) + (p2 (a + -b) + (p2 (-a + b) + p2 (a + b))) = 4 * (p2 a + p2 b) := by
  have h := p2_quad a b 0; omega

private theorem p4_quad (a b r : Int) :
    p4 (-a + -b) + (p4 (a + -b) + (p4 (-a + b) + (p4 (a + b) + r))) =
      4 * (p4 a + 6 * ((a * a) * (b * b)) + p4 b) + r := by
  rw [show -a + -b = -(a + b) by omega, show -a + b = -(a - b) by omega, ← Int.sub_eq_add_neg, p4_neg, p4_neg]
  have hst : p4 (a + b) + p4 (a - b) = 2 * (p4 a + 6 * ((a * a) * (b * b)) + p4 b) := by
    unfold p4; rw [sq_add a b, sq_sub a b]
    rw [show a * a + 2 * (a * b) + b * b = (a * a + b * b) + 2 * (a * b) by omega]
    rw [show a * a - 2 * (a * b) + b * b = (a * a + b * b) - 2 * (a * b) by omega]
    rw [sq_add (a * a + b * b) (2 * (a * b)), sq_sub (a * a + b * b) (2 * (a * b)), sq_add (a * a) (b * b)]
    have htt : (2 * (a * b)) * (2 * (a * b)) = 4 * ((a * a) * (b * b)) := by
      rw [Int.mul_assoc, Int.mul_comm (a * b), Int.mul_assoc 2, ← Int.mul_assoc 2 2, mul_four_comm]
      rw [show (2 : Int) * 2 = 4 from rfl]
    rw [htt]; omega
  omega
private theorem p4_quad_end (a b : Int) :
    p4 (-a + -b) + (p4 (a + -b) + (p4 (-a + b) + p4 (a + b))) =
      4 * (p4 a + 6 * ((a * a) * (b * b)) + p4 b) := by
  have h := p4_quad a b 0; omega

private theorem sq_sum3 (kx ky kz : Int) :
    (kx * kx + ky * ky + kz * kz) * (kx * kx + ky * ky + kz * kz) =
      p4 kx + p4 ky + p4 kz + 2 * ((kx * kx) * (ky * ky) + (kx * kx) * (kz * kz) + (ky * ky) * (kz * kz)) := by
  unfold p4; have h1 := sq_add (kx * kx + ky * ky) (kz * kz); have h2 := sq_add (kx * kx) (ky * ky)
  rw [Int.add_mul (kx * kx) (ky * ky) (kz * kz)] at h1; omega

theorem poly19_sym2_exact (kx ky kz : Int) :
    sym2 poly19Stencil kx ky kz = 12 * (kx * kx + ky * ky + kz * kz) := by
  simp only [poly19Stencil, poly13Stencil, axial6Offsets, fcc12Offsets, sym2,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    Int.zero_mul, Int.one_mul, Int.neg_mul, Int.add_zero, Int.zero_add]
  rw [p2_neg, p2_neg, p2_neg, p2_quad ky kz, p2_quad kx ky, p2_quad_end kx kz]; unfold p2; omega

theorem poly19_sym4_exact (kx ky kz : Int) :
    sym4 poly19Stencil kx ky kz = 12 * ((kx * kx + ky * ky + kz * kz) * (kx * kx + ky * ky + kz * kz)) := by
  simp only [poly19Stencil, poly13Stencil, axial6Offsets, fcc12Offsets, sym4,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    Int.zero_mul, Int.one_mul, Int.neg_mul, Int.add_zero, Int.zero_add]
  rw [p4_neg, p4_neg, p4_neg, p4_quad ky kz, p4_quad kx ky, p4_quad_end kx kz, sq_sum3]; omega

theorem poly19_rotational_isotropy (kx1 ky1 kz1 kx2 ky2 kz2 : Int)
    (hnorm : kx1 * kx1 + ky1 * ky1 + kz1 * kz1 = kx2 * kx2 + ky2 * ky2 + kz2 * kz2) :
    sym4 poly19Stencil kx1 ky1 kz1 = sym4 poly19Stencil kx2 ky2 kz2 := by
  rw [poly19_sym4_exact, poly19_sym4_exact, hnorm]

theorem cart7_sym2_exact (kx ky kz : Int) :
    sym2 cart7Stencil kx ky kz = 2 * (kx * kx + ky * ky + kz * kz) := by
  simp only [cart7Stencil, axial6Offsets, sym2, List.map_cons, List.map_nil,
    Int.zero_mul, Int.one_mul, Int.neg_mul, Int.add_zero, Int.zero_add]
  rw [p2_neg, p2_neg, p2_neg]; unfold p2; omega

theorem cart7_sym4_exact (kx ky kz : Int) : sym4 cart7Stencil kx ky kz = 2 * (p4 kx + p4 ky + p4 kz) := by
  simp only [cart7Stencil, axial6Offsets, sym4, List.map_cons, List.map_nil,
    Int.zero_mul, Int.one_mul, Int.neg_mul, Int.add_zero, Int.zero_add]
  rw [p4_neg, p4_neg, p4_neg]; omega

theorem cart7_anisotropy :
    ∃ kx1 ky1 kz1 kx2 ky2 kz2 : Int,
      kx1 * kx1 + ky1 * ky1 + kz1 * kz1 = kx2 * kx2 + ky2 * ky2 + kz2 * kz2 ∧
      sym4 cart7Stencil kx1 ky1 kz1 ≠ sym4 cart7Stencil kx2 ky2 kz2 :=
  ⟨3, 0, 0, 2, 2, 1, by decide⟩

end PolyGridProof
