/-
  TGR-RAMANUJAN-COVER-01:
  Ramanujan–Selberg Temperedness, Vanishing-Quadratic Diffusion,
  and Covering-Tower Quotient Lifting for Reversible Latent Factors.

  Pure Lean 4.35.0 (Init-only, zero external dependencies, zero `sorry`, zero custom axioms).

  Grounded in `constantterm/gln` theorems:
  - `Results.cusp_forms_are_covers` (`Results/Main.lean:122-125`)
  - `Results.ramanujan_selberg` (`Results/Main.lean:127-130`)
  - `Results.eigenvalue_one_quarter_implies_artin` (`Results/Main.lean:152-155`)
  - `Results.arthurForm`, `Results.genericTempered` (`Results/Beyond.lean:9-15`)
  - `FiniteCoverTheory.Main.coversHaveVanishingQuadraticPart`
      (`GaussianModel/FiniteCovers/MainTheoremPart01.lean:25`),
    `FiniteCoverTheory.Plane.noDiffusion`
      (`GaussianModel/FiniteCovers/Diffusion/Main.lean:13`),
    `QuaternionForms.Sig.HasFormula`
      (`GaussianModel/Signature.lean:138-148`)
  - `MainClauses.AnabelianReciprocity.Tower.{derived, Extension, Extension.Surjection,
      Level, Lift, Lift.Isomorphic, MetabelianTheorem, LiftingTheorem, Chain, Chain.Cone,
      LimitTheorem}` (`AnabelianGeometry/CoveringTowers/Statement.lean`)

  Bridges to `TranscendgramReals`:
  - `TGR-FOURIER-LOOP-01` / `TGR-SPECTRAL-JEPA-01` (spectral mixing & selective forecasting)
  - `TGR-LATENT-FACTOR-01` / `TGR-RELATION-SIEVE-01` (maximal reversible retractions & quotients)
-/

set_option autoImplicit false

namespace TGR.RamanujanCover

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have h := Int.mul_nonneg (show 0 ≤ -x by omega) (show 0 ≤ -x by omega)
    rw [Int.neg_mul_neg] at h
    exact h

private theorem int_mul_pair_comm (a b : Int) :
    (a * b) * (a * b) = (a * a) * (b * b) := by
  calc
    (a * b) * (a * b) = a * (b * (a * b)) := Int.mul_assoc _ _ _
    _ = a * ((a * b) * b) := by rw [Int.mul_comm b (a * b)]
    _ = a * (a * (b * b)) := by rw [Int.mul_assoc a b b]
    _ = (a * a) * (b * b) := (Int.mul_assoc _ _ _).symm

/-! ============================================================================
    PART A1: Ramanujan–Selberg Spectral Bounds & Tempered Discriminants
    ============================================================================ -/

/-- Cleared-denominator Satake discriminant `p^2 - 4(d-1)q^2` for a rational
    adjacency eigenvalue `λ = p / q` of a `d`-regular graph/Hecke operator.
    Nonpositivity is equivalent to unit-circle temperedness `‖g_i‖ = 1` of the
    normalized Satake roots of `X^2 - (λ/√(d-1)) X + 1 = 0`. -/
def satakeDisc (p q : Int) (d : Nat) : Int :=
  p * p - 4 * ((d : Int) - 1) * (q * q)

/-- Exact rational Ramanujan spectral bound: `λ = p / q` with `q > 0`, `d ≥ 2`,
    and `λ^2 ≤ 4(d - 1)`. -/
def IsRamanujanRat (p q : Int) (d : Nat) : Prop :=
  2 ≤ d ∧ 0 < q ∧ p * p ≤ 4 * ((d : Int) - 1) * (q * q)

/-- Ramanujan bound holds iff the Satake quadratic discriminant is nonpositive. -/
theorem ramanujan_iff_satake_disc_nonpos (p q : Int) (d : Nat)
    (hd : 2 ≤ d) (hq : 0 < q) :
    IsRamanujanRat p q d ↔ satakeDisc p q d ≤ 0 := by
  unfold IsRamanujanRat satakeDisc
  omega

/-- Algebraic gap identity: `d^2 - 4(d - 1) = (d - 2)^2`. -/
theorem ramanujan_gap_identity (d : Int) :
    d * d - 4 * (d - 1) = (d - 2) * (d - 2) := by
  have h1 : (d - 2) * (d - 2) = d * d - 4 * d + 4 := by
    calc
      (d - 2) * (d - 2) = d * (d - 2) - 2 * (d - 2) := Int.sub_mul d 2 (d - 2)
      _ = (d * d - d * 2) - (2 * d - 2 * 2) := by
        rw [Int.mul_sub, Int.mul_sub]
      _ = d * d - 4 * d + 4 := by omega
  omega

/-- For every degree `d ≥ 3`, the Ramanujan threshold `4(d - 1)` is strictly
    below `d^2`, yielding a strict normalized spectral gap. -/
theorem ramanujan_strict_contraction_factor (d : Nat) (hd : 3 ≤ d) :
    4 * ((d : Int) - 1) < (d : Int) * (d : Int) := by
  have hpos : (0 : Int) < ((d : Int) - 2) * ((d : Int) - 2) :=
    Int.mul_pos (by omega) (by omega)
  have hid := ramanujan_gap_identity (d : Int)
  omega

/-- At degree `d = 2` (cycles), `4(d - 1) = d^2 = 4`: the isometric zero-gap boundary. -/
theorem ramanujan_cycle_boundary :
    4 * ((2 : Int) - 1) = (2 : Int) * (2 : Int) := by
  decide

/-- Cleared-denominator normalized spectral gap lower bound:
    if `λ = p / q` is Ramanujan for degree `d`, then for `μ = λ / d`,
    `1 - μ^2 ≥ ((d - 2) / d)^2`. -/
theorem ramanujan_normalized_gap_sq (p q : Int) (d : Nat)
    (h : IsRamanujanRat p q d) :
    ((d : Int) - 2) * ((d : Int) - 2) * (q * q) ≤
      (d : Int) * (d : Int) * (q * q) - p * p := by
  rcases h with ⟨_, _, hram⟩
  have hid := ramanujan_gap_identity (d : Int)
  have hmul :
      ((d : Int) * (d : Int) - 4 * ((d : Int) - 1)) * (q * q) =
        (d : Int) * (d : Int) * (q * q) - 4 * ((d : Int) - 1) * (q * q) :=
    Int.sub_mul _ _ _
  rw [← hid, hmul]
  omega

private theorem sq_lt_sq_implies_abs_lt {a b : Int} (hb : 0 < b) (h : a * a < b * b) :
    -b < a ∧ a < b := by
  constructor
  · by_cases hle : a ≤ -b
    · have h1 : b ≤ -a := by omega
      have h2 : b * b ≤ (-a) * (-a) := Int.mul_le_mul h1 h1 (by omega) (by omega)
      have h3 : (-a) * (-a) = a * a := Int.neg_mul_neg a a
      omega
    · omega
  · by_cases hge : b ≤ a
    · have h2 : b * b ≤ a * a := Int.mul_le_mul hge hge (by omega) (by omega)
      omega
    · omega

/-- For `d ≥ 3`, every Ramanujan eigenvalue `λ = p / q` satisfies `|λ| < d` strictly
    (cleared: `-d*q < p < d*q`). -/
theorem ramanujan_strict_sub_degree (p q : Int) (d : Nat)
    (hd : 3 ≤ d) (h : IsRamanujanRat p q d) :
    -((d : Int) * q) < p ∧ p < (d : Int) * q := by
  rcases h with ⟨_, hq, hram⟩
  have hfac := ramanujan_strict_contraction_factor d hd
  have hq2 : 0 < q * q := Int.mul_pos hq hq
  have hlt : 4 * ((d : Int) - 1) * (q * q) < ((d : Int) * (d : Int)) * (q * q) :=
    Int.mul_lt_mul_of_pos_right hfac hq2
  have hsq : ((d : Int) * q) * ((d : Int) * q) = ((d : Int) * (d : Int)) * (q * q) :=
    int_mul_pair_comm (d : Int) q
  have hp : p * p < ((d : Int) * q) * ((d : Int) * q) := by omega
  have hdq : 0 < (d : Int) * q := Int.mul_pos (by omega) hq
  exact sq_lt_sq_implies_abs_lt hdq hp

/-- Exact geometric `ℓ²` mixing decay for a Ramanujan eigenmode after `t` steps:
    `(p^t)^2 ≤ (4(d-1))^t * (q^t)^2`. -/
theorem ramanujan_tempered_mixing_decay (p q : Int) (d : Nat)
    (h : IsRamanujanRat p q d) :
    ∀ t : Nat, (p ^ t) * (p ^ t) ≤ (4 * ((d : Int) - 1)) ^ t * ((q ^ t) * (q ^ t)) := by
  rcases h with ⟨hd, _, hram⟩
  let c : Int := 4 * ((d : Int) - 1)
  have hc_nn : (0 : Int) ≤ c := by dsimp [c]; omega
  intro t
  induction t with
  | zero =>
    simp
  | succ k ih =>
    have hqk : 0 ≤ (q ^ k) * (q ^ k) := int_sq_nonneg (q ^ k)
    have hck : 0 ≤ c ^ k := Int.pow_nonneg hc_nn
    have hstep1 :
        ((p ^ k) * (p ^ k)) * (p * p) ≤
          (c ^ k * ((q ^ k) * (q ^ k))) * (c * (q * q)) :=
      Int.mul_le_mul ih hram (int_sq_nonneg p) (Int.mul_nonneg hck hqk)
    have hlhs : (p ^ (k + 1)) * (p ^ (k + 1)) = ((p ^ k) * (p ^ k)) * (p * p) := by
      rw [Int.pow_succ p k]
      exact int_mul_pair_comm (p ^ k) p
    have hrhs :
        c ^ (k + 1) * ((q ^ (k + 1)) * (q ^ (k + 1))) =
          (c ^ k * ((q ^ k) * (q ^ k))) * (c * (q * q)) := by
      rw [Int.pow_succ c k, Int.pow_succ q k, int_mul_pair_comm (q ^ k) q]
      calc
        (c ^ k * c) * ((q ^ k * q ^ k) * (q * q))
            = c ^ k * (c * ((q ^ k * q ^ k) * (q * q))) := Int.mul_assoc _ _ _
        _ = c ^ k * (((q ^ k * q ^ k) * c) * (q * q)) := by
              rw [← Int.mul_assoc c (q ^ k * q ^ k) (q * q), Int.mul_comm c (q ^ k * q ^ k)]
        _ = c ^ k * ((q ^ k * q ^ k) * (c * (q * q))) := by
              rw [Int.mul_assoc (q ^ k * q ^ k) c (q * q)]
        _ = (c ^ k * (q ^ k * q ^ k)) * (c * (q * q)) := (Int.mul_assoc _ _ _).symm
    change (p ^ (k + 1)) * (p ^ (k + 1)) ≤ c ^ (k + 1) * ((q ^ (k + 1)) * (q ^ (k + 1)))
    rw [hlhs, hrhs]
    exact hstep1

private theorem pow_lt_pow_of_lt {a b : Int} (ha : 0 ≤ a) (hab : a < b) :
    ∀ t : Nat, 1 ≤ t → a ^ t < b ^ t := by
  intro t ht
  cases t with
  | zero => omega
  | succ k =>
    clear ht
    induction k with
    | zero =>
      rw [Int.pow_one, Int.pow_one]
      exact hab
    | succ m ih =>
      rw [Int.pow_succ a (m + 1), Int.pow_succ b (m + 1)]
      have hbm : 0 < b ^ (m + 1) := Int.pow_pos (by omega)
      have h1 : a ^ (m + 1) * a ≤ b ^ (m + 1) * a :=
        Int.mul_le_mul_of_nonneg_right (Int.le_of_lt ih) ha
      have h2 : b ^ (m + 1) * a < b ^ (m + 1) * b :=
        Int.mul_lt_mul_of_pos_left hab hbm
      omega

/-- Strict geometric decay ratio `(4(d-1))^t < (d^2)^t` for all `d ≥ 3` and `t ≥ 1`. -/
theorem ramanujan_strict_energy_decay (d : Nat) (hd : 3 ≤ d) :
    ∀ t : Nat, 1 ≤ t → (4 * ((d : Int) - 1)) ^ t < ((d : Int) * (d : Int)) ^ t := by
  exact pow_lt_pow_of_lt (by omega) (ramanujan_strict_contraction_factor d hd)

/-- Selberg discriminant `b - 4a` for rational Laplace eigenvalue `λ₁ = a / b` (`b > 0`).
    Nonpositivity `1 - 4λ₁ ≤ 0` places the spectral parameter `s(1 - s) = λ₁`
    on the tempered critical line `Re(s) = 1/2`. -/
def selbergDisc (a b : Int) : Int :=
  b - 4 * a

/-- Selberg `1/4` temperedness predicate: `λ₁ = a / b ≥ 1/4` (`b > 0`). -/
def IsSelbergTempered (a b : Int) : Prop :=
  0 < b ∧ b ≤ 4 * a

/-- Selberg `1/4` threshold holds iff the hyperbolic Laplacian discriminant is nonpositive. -/
theorem selberg_quarter_iff_disc_nonpos (a b : Int) (hb : 0 < b) :
    IsSelbergTempered a b ↔ selbergDisc a b ≤ 0 := by
  unfold IsSelbergTempered selbergDisc
  omega

/-- Exceptional-spectrum parameterization `s = (q + u) / (2q)` gives
    `4 q^2 · s(1 - s) = (q - u)(q + u) = q^2 - u^2`. -/
theorem selberg_exceptional_param_identity (u q : Int) :
    (q - u) * (q + u) = q * q - u * u := by
  calc
    (q - u) * (q + u) = q * (q + u) - u * (q + u) := Int.sub_mul q u (q + u)
    _ = (q * q + q * u) - (u * q + u * u) := by rw [Int.mul_add, Int.mul_add]
    _ = (q * q + q * u) - (q * u + u * u) := by rw [Int.mul_comm u q]
    _ = q * q - u * u := by omega

/-- Any real shift `u / (2q)` off the critical line `Re(s) = 1/2` satisfies
    `4 q^2 · s(1 - s) ≤ q^2`, hitting Selberg's `1/4` boundary (the Artin threshold
    of `Results.eigenvalue_one_quarter_implies_artin`) iff `u = 0`. -/
theorem selberg_critical_line_iff_quarter (u q : Int) :
    (q - u) * (q + u) = q * q ↔ u = 0 := by
  rw [selberg_exceptional_param_identity]
  constructor
  · intro h
    have hu2 : u * u = 0 := by omega
    rcases Int.mul_eq_zero.mp hu2 with h0 | h0 <;> exact h0
  · intro hu
    subst hu
    omega

/-- Discrete-to-continuous bridge: if the normalized discrete Laplacian eigenvalue
    `ν = r / (d q) = 1 - λ / d` comes from a Ramanujan eigenvalue `λ = (dq - r)/q`
    with `d ≥ 3`, then `0 < ν < 2` strictly (cleared: `0 < r < 2 d q`). -/
theorem ramanujan_laplacian_strict_bounds (r q : Int) (d : Nat)
    (hd : 3 ≤ d) (h : IsRamanujanRat ((d : Int) * q - r) q d) :
    0 < r ∧ r < 2 * (d : Int) * q := by
  have hsub := ramanujan_strict_sub_degree ((d : Int) * q - r) q d hd h
  have h2 : 2 * (d : Int) * q = (d : Int) * q + (d : Int) * q := by
    rw [Int.mul_assoc]
    omega
  omega

/-! ============================================================================
    PART A2: Vanishing-Quadratic Diffusion vs Non-Normal Jordan Transients
    ============================================================================ -/

/-- Exact 2D integer state vector for discrete linear dynamical cores. -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

/-- Squared Euclidean energy `‖v‖² = x² + y²`. -/
def Vec2.normSq (v : Vec2) : Int :=
  v.x * v.x + v.y * v.y

theorem Vec2.normSq_nonneg (v : Vec2) : 0 ≤ v.normSq := by
  unfold Vec2.normSq
  have hx := int_sq_nonneg v.x
  have hy := int_sq_nonneg v.y
  omega

/-- Exact 2×2 integer evolution matrix. -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq, Repr

def Mat2.apply (M : Mat2) (v : Vec2) : Vec2 :=
  ⟨M.a * v.x + M.b * v.y, M.c * v.x + M.d * v.y⟩

def Mat2.iter (M : Mat2) : Nat → Vec2 → Vec2
  | 0, v => v
  | t + 1, v => M.apply (M.iter t v)

/-- Scaled 2D rotation matrix `[[c, -s], [s, c]]` (normal operator). -/
def rot2 (c s : Int) : Mat2 :=
  ⟨c, -s, s, c⟩

/-- Non-normal Jordan shear block `[[p, η], [0, p]]`. -/
def jordan2 (p eta : Int) : Mat2 :=
  ⟨p, eta, 0, p⟩

/-- Exact Brahmagupta–Fibonacci norm identity for normal 2D rotations:
    `‖rot2(c, s) v‖² = (c² + s²) ‖v‖²`. -/
theorem rot2_normSq_exact (c s : Int) (v : Vec2) :
    ((rot2 c s).apply v).normSq = (c * c + s * s) * v.normSq := by
  unfold rot2 Mat2.apply Vec2.normSq
  simp only
  have hx :
      (c * v.x + -s * v.y) * (c * v.x + -s * v.y) =
        c * c * (v.x * v.x) - 2 * (c * s * v.x * v.y) + s * s * (v.y * v.y) := by
    have hneg : -s * v.y = -(s * v.y) := Int.neg_mul s v.y
    rw [hneg]
    have hsub : c * v.x + -(s * v.y) = c * v.x - s * v.y := rfl
    rw [hsub, Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have t1 : (c * v.x) * (c * v.x) = c * c * (v.x * v.x) := int_mul_pair_comm c v.x
    have t2 : (s * v.y) * (s * v.y) = s * s * (v.y * v.y) := int_mul_pair_comm s v.y
    have t3 : (c * v.x) * (s * v.y) = c * s * v.x * v.y := by
      calc
        (c * v.x) * (s * v.y) = c * (v.x * (s * v.y)) := Int.mul_assoc _ _ _
        _ = c * ((v.x * s) * v.y) := by rw [← Int.mul_assoc v.x s v.y]
        _ = c * ((s * v.x) * v.y) := by rw [Int.mul_comm v.x s]
        _ = (c * (s * v.x)) * v.y := (Int.mul_assoc _ _ _).symm
        _ = ((c * s) * v.x) * v.y := by rw [Int.mul_assoc c s v.x]
    have t4 : (s * v.y) * (c * v.x) = c * s * v.x * v.y := by
      rw [Int.mul_comm (s * v.y) (c * v.x), t3]
    rw [t1, t2, t3, t4]
    omega
  have hy :
      (s * v.x + c * v.y) * (s * v.x + c * v.y) =
        s * s * (v.x * v.x) + 2 * (c * s * v.x * v.y) + c * c * (v.y * v.y) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have t1 : (s * v.x) * (s * v.x) = s * s * (v.x * v.x) := int_mul_pair_comm s v.x
    have t2 : (c * v.y) * (c * v.y) = c * c * (v.y * v.y) := int_mul_pair_comm c v.y
    have t3 : (s * v.x) * (c * v.y) = c * s * v.x * v.y := by
      calc
        (s * v.x) * (c * v.y) = s * (v.x * (c * v.y)) := Int.mul_assoc _ _ _
        _ = s * ((v.x * c) * v.y) := by rw [← Int.mul_assoc v.x c v.y]
        _ = s * ((c * v.x) * v.y) := by rw [Int.mul_comm v.x c]
        _ = (s * (c * v.x)) * v.y := (Int.mul_assoc _ _ _).symm
        _ = ((s * c) * v.x) * v.y := by rw [Int.mul_assoc s c v.x]
        _ = ((c * s) * v.x) * v.y := by rw [Int.mul_comm s c]
    have t4 : (c * v.y) * (s * v.x) = c * s * v.x * v.y := by
      rw [Int.mul_comm (c * v.y) (s * v.x), t3]
    rw [t1, t2, t3, t4]
    omega
  have hrhs :
      (c * c + s * s) * (v.x * v.x + v.y * v.y) =
        c * c * (v.x * v.x) + c * c * (v.y * v.y) +
          (s * s * (v.x * v.x) + s * s * (v.y * v.y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [hx, hy, hrhs]
  omega

/-- Exact multi-step energy evolution of a normal 2D rotation core. -/
theorem rot2_iter_normSq (c s : Int) (v : Vec2) (t : Nat) :
    ((rot2 c s).iter t v).normSq = (c * c + s * s) ^ t * v.normSq := by
  induction t with
  | zero =>
    simp [Mat2.iter]
  | succ k ih =>
    simp only [Mat2.iter]
    rw [rot2_normSq_exact, ih, Int.pow_succ]
    calc
      (c * c + s * s) * ((c * c + s * s) ^ k * v.normSq)
          = ((c * c + s * s) * (c * c + s * s) ^ k) * v.normSq := (Int.mul_assoc _ _ _).symm
      _ = ((c * c + s * s) ^ k * (c * c + s * s)) * v.normSq := by
            rw [Int.mul_comm (c * c + s * s) ((c * c + s * s) ^ k)]

/-- Vanishing quadratic diffusion part (`δ := c² + s² - r² = 0`, analogous to
    `FiniteCoverTheory.Main.coversHaveVanishingQuadraticPart` and temperedness `‖g_i‖ = 1`)
    is equivalent to exact norm preservation on any nonzero vector. -/
theorem vanishing_quadratic_diffusion_iff_isometric (c s r : Int) (v : Vec2)
    (hv : 0 < v.normSq) :
    ((rot2 c s).apply v).normSq = r * r * v.normSq ↔ c * c + s * s - r * r = 0 := by
  rw [rot2_normSq_exact]
  constructor
  · intro heq
    have hdiff : (c * c + s * s - r * r) * v.normSq = 0 := by
      rw [Int.sub_mul]
      omega
    rcases Int.mul_eq_zero.mp hdiff with h0 | h0
    · exact h0
    · omega
  · intro h0
    have hcs : c * c + s * s = r * r := by omega
    rw [hcs]

/-- Purely tempered (zero quadratic diffusion) evolution preserves normalized squared norm
    at every iteration depth `t`. -/
theorem tempered_rotation_iter_preserves_norm (c s r : Int)
    (htemp : c * c + s * s = r * r) (v : Vec2) (t : Nat) :
    ((rot2 c s).iter t v).normSq = (r * r) ^ t * v.normSq := by
  rw [rot2_iter_normSq, htemp]

/-- Normal contracting cores (`c² + s² ≤ r²`) never exhibit transient norm overshoot
    at any depth `t ≥ 0`. -/
theorem normal_contraction_no_overshoot (c s r : Int)
    (hcon : c * c + s * s ≤ r * r) (v : Vec2) (t : Nat) :
    ((rot2 c s).iter t v).normSq ≤ (r * r) ^ t * v.normSq := by
  rw [rot2_iter_normSq]
  have hcs_nn : 0 ≤ c * c + s * s := by
    have hc := int_sq_nonneg c
    have hs := int_sq_nonneg s
    omega
  have hpow : (c * c + s * s) ^ t ≤ (r * r) ^ t := by
    induction t with
    | zero => simp
    | succ k ih =>
      rw [Int.pow_succ (c * c + s * s) k, Int.pow_succ (r * r) k]
      have h1 : (c * c + s * s) ^ k * (c * c + s * s) ≤ (r * r) ^ k * (c * c + s * s) :=
        Int.mul_le_mul_of_nonneg_right ih hcs_nn
      have hrk : 0 ≤ (r * r) ^ k := Int.pow_nonneg (int_sq_nonneg r)
      have h2 : (r * r) ^ k * (c * c + s * s) ≤ (r * r) ^ k * (r * r) :=
        Int.mul_le_mul_of_nonneg_left hcon hrk
      omega
  exact Int.mul_le_mul_of_nonneg_right hpow (Vec2.normSq_nonneg v)

/-- Any strictly positive quadratic diffusion drift `δ > 0` breaks tempered norm
    preservation at every positive depth `t ≥ 1`. -/
theorem quadratic_diffusion_strict_escape (c s r delta : Int)
    (hdiff : c * c + s * s = r * r + delta) (hdelta : 0 < delta)
    (v : Vec2) (hv : 0 < v.normSq) (t : Nat) (ht : 1 ≤ t) :
    (r * r) ^ t * v.normSq < ((rot2 c s).iter t v).normSq := by
  rw [rot2_iter_normSq, hdiff]
  have hlt : (r * r) ^ t < (r * r + delta) ^ t :=
    pow_lt_pow_of_lt (int_sq_nonneg r) (by omega) t ht
  exact Int.mul_lt_mul_of_pos_right hlt hv

/-- Exact trajectory of a unit-eigenvalue non-normal Jordan shear `[[1, η], [0, 1]]`. -/
theorem jordan_unit_iter_exact (eta : Int) (v : Vec2) (t : Nat) :
    (jordan2 1 eta).iter t v = ⟨v.x + (t : Int) * eta * v.y, v.y⟩ := by
  induction t with
  | zero =>
    simp [Mat2.iter]
  | succ k ih =>
    simp only [Mat2.iter]
    rw [ih]
    simp only [jordan2, Mat2.apply]
    have h1 : 1 * (v.x + (k : Int) * eta * v.y) + eta * v.y =
        v.x + ((k + 1 : Nat) : Int) * eta * v.y := by
      have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := Int.natCast_succ k
      rw [hcast, Int.add_mul, Int.add_mul, Int.one_mul, Int.one_mul]
      omega
    have h2 : 0 * (v.x + (k : Int) * eta * v.y) + 1 * v.y = v.y := by omega
    rw [h1, h2]

/-- Despite unit eigenvalues `{1, 1}`, a non-normal Jordan shear injects exact
    quadratic transient energy growth `‖J_η^t e₂‖² = 1 + t² η²`. -/
theorem jordan_unit_quadratic_energy_growth (eta : Int) (t : Nat) :
    ((jordan2 1 eta).iter t ⟨0, 1⟩).normSq = 1 + (t : Int) * (t : Int) * (eta * eta) := by
  rw [jordan_unit_iter_exact]
  unfold Vec2.normSq
  simp only
  have h0 : 0 + (t : Int) * eta * 1 = (t : Int) * eta := by omega
  rw [h0, int_mul_pair_comm (t : Int) eta]
  omega

/-- Exact trajectory of a scaled non-normal Jordan block `[[p, η], [0, p]]` on `e₂ = (0, 1)`. -/
theorem jordan_scaled_iter_e2 (p eta : Int) (t : Nat) :
    (jordan2 p eta).iter t ⟨0, 1⟩ = ⟨(t : Int) * p ^ (t - 1) * eta, p ^ t⟩ := by
  induction t with
  | zero =>
    simp [Mat2.iter]
  | succ k ih =>
    simp only [Mat2.iter]
    rw [ih]
    simp only [jordan2, Mat2.apply]
    have hy : 0 * ((k : Int) * p ^ (k - 1) * eta) + p * p ^ k = p ^ (k + 1) := by
      rw [Int.pow_succ, Int.mul_comm p (p ^ k)]
      omega
    have hx : p * ((k : Int) * p ^ (k - 1) * eta) + eta * p ^ k =
        ((k + 1 : Nat) : Int) * p ^ k * eta := by
      cases k with
      | zero =>
        simp
      | succ m =>
        have hm : m + 1 - 1 = m := by omega
        rw [hm]
        have hcast : ((m + 1 + 1 : Nat) : Int) = ((m + 1 : Nat) : Int) + 1 := Int.natCast_succ (m + 1)
        rw [hcast, Int.add_mul, Int.add_mul, Int.one_mul, Int.pow_succ]
        have hterm : p * (((m + 1 : Nat) : Int) * p ^ m * eta) =
            ((m + 1 : Nat) : Int) * (p ^ m * p) * eta := by
          calc
            p * (((m + 1 : Nat) : Int) * p ^ m * eta)
                = (p * (((m + 1 : Nat) : Int) * p ^ m)) * eta := (Int.mul_assoc _ _ _).symm
            _ = (((m + 1 : Nat) : Int) * (p ^ m * p)) * eta := by
                  rw [Int.mul_comm p (((m + 1 : Nat) : Int) * p ^ m),
                      Int.mul_assoc ((m + 1 : Nat) : Int) (p ^ m) p]
        rw [hterm, Int.mul_comm eta (p ^ m * p)]
    have hsub : k + 1 - 1 = k := by omega
    rw [hsub, hx, hy]

/-- Non-normal transient overshoot despite strict spectral contraction (`|p/q| < 1`):
    when `p² < q² < p² + η²`, `‖(J_{p,η}/q) e₂‖² > ‖e₂‖² = 1` at `t = 1`. -/
theorem nonnormal_contracting_transient_overshoot (p q eta : Int)
    (_hspec : p * p < q * q) (heta : q * q < p * p + eta * eta) :
    (q * q) * (Vec2.mk 0 1).normSq < ((jordan2 p eta).iter 1 ⟨0, 1⟩).normSq := by
  rw [jordan_scaled_iter_e2]
  unfold Vec2.normSq
  simp only [Nat.sub_self, Int.pow_zero, Int.pow_one, Int.natCast_one, Int.one_mul, Int.mul_one]
  omega

/-- Concrete multi-step non-normal overshoot witness:
    spectral radius `ρ = 3/4 < 1` (`p = 3, q = 4`), shear `η = 12`,
    gives normalized squared norm `> 1` at `t = 1, 2, 3`, whereas the normal
    core with the exact same eigenvalues contracts strictly below `1`. -/
theorem nonnormal_transient_overshoot_witness :
    (3 : Int) * 3 < 4 * 4 ∧
    (4 * 4) ^ 1 < ((jordan2 3 12).iter 1 ⟨0, 1⟩).normSq ∧
    (4 * 4) ^ 2 < ((jordan2 3 12).iter 2 ⟨0, 1⟩).normSq ∧
    (4 * 4) ^ 3 < ((jordan2 3 12).iter 3 ⟨0, 1⟩).normSq := by
  decide

/-! ============================================================================
    PART B1: Covering-Tower Quotient Lifting for Reversible Latent Factors
    ============================================================================ -/

/-- A reversible deterministic state-transition system indexed by alphabet `Act`. -/
structure RevSystem (Act : Type) where
  State : Type
  step : Act → State → State
  invStep : Act → State → State
  left_inv : ∀ a s, invStep a (step a s) = s
  right_inv : ∀ a s, step a (invStep a s) = s

/-- Execute a word of actions left-to-right on a reversible system. -/
def RevSystem.runWord {Act : Type} (S : RevSystem Act) : List Act → S.State → S.State
  | [], s => s
  | a :: w, s => S.runWord w (S.step a s)

/-- Exact inverse word execution. -/
def RevSystem.runWordInv {Act : Type} (S : RevSystem Act) : List Act → S.State → S.State
  | [], s => s
  | a :: w, s => S.invStep a (S.runWordInv w s)

theorem RevSystem.runWord_nil {Act : Type} (S : RevSystem Act) (s : S.State) :
    S.runWord [] s = s := rfl

theorem RevSystem.runWord_cons {Act : Type} (S : RevSystem Act) (a : Act) (w : List Act) (s : S.State) :
    S.runWord (a :: w) s = S.runWord w (S.step a s) := rfl

theorem RevSystem.runWord_append {Act : Type} (S : RevSystem Act) (w₁ w₂ : List Act) (s : S.State) :
    S.runWord (w₁ ++ w₂) s = S.runWord w₂ (S.runWord w₁ s) := by
  induction w₁ generalizing s with
  | nil => rfl
  | cons a w ih => exact ih (S.step a s)

theorem RevSystem.runWord_left_inv {Act : Type} (S : RevSystem Act) (w : List Act) (s : S.State) :
    S.runWordInv w (S.runWord w s) = s := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord, RevSystem.runWordInv]
    rw [ih (S.step a s), S.left_inv]

theorem RevSystem.runWord_right_inv {Act : Type} (S : RevSystem Act) (w : List Act) (s : S.State) :
    S.runWord w (S.runWordInv w s) = s := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord, RevSystem.runWordInv]
    rw [S.right_inv, ih s]

/-- A surjective equivariant covering projection `π : Top → Base` intertwining
    the reversible transition actions (finite-state analogue of
    `MainClauses.AnabelianReciprocity.Tower.Extension.Surjection`). -/
structure CoverLift {Act : Type} (Top Base : RevSystem Act) where
  proj : Top.State → Base.State
  surj : Function.Surjective proj
  equivariant : ∀ a s, proj (Top.step a s) = Base.step a (proj s)

/-- Every covering lift automatically intertwines inverse transitions. -/
theorem CoverLift.inv_equivariant {Act : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (a : Act) (s : Top.State) :
    π.proj (Top.invStep a s) = Base.invStep a (π.proj s) := by
  have h := π.equivariant a (Top.invStep a s)
  rw [Top.right_inv] at h
  have h2 := congrArg (Base.invStep a) h
  rw [Base.left_inv] at h2
  exact h2.symm

/-- Every covering lift intertwines arbitrary action words `w : List Act`. -/
theorem CoverLift.runWord_equivariant {Act : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (w : List Act) (s : Top.State) :
    π.proj (Top.runWord w s) = Base.runWord w (π.proj s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord]
    rw [ih (Top.step a s), π.equivariant]

/-- Identity covering lift. -/
def CoverLift.id {Act : Type} (S : RevSystem Act) : CoverLift S S where
  proj := fun s => s
  surj := fun s => ⟨s, rfl⟩
  equivariant := fun _ _ => rfl

/-- Composition of covering lifts preserves surjectivity and equivariance. -/
def CoverLift.comp {Act : Type} {S₂ S₁ S₀ : RevSystem Act}
    (f : CoverLift S₂ S₁) (g : CoverLift S₁ S₀) : CoverLift S₂ S₀ where
  proj := fun s => g.proj (f.proj s)
  surj := fun s₀ => by
    rcases g.surj s₀ with ⟨s₁, hs₁⟩
    rcases f.surj s₁ with ⟨s₂, hs₂⟩
    exact ⟨s₂, by dsimp only; rw [hs₂, hs₁]⟩
  equivariant := fun a s => by
    rw [f.equivariant, g.equivariant]

theorem CoverLift.comp_proj {Act : Type} {S₂ S₁ S₀ : RevSystem Act}
    (f : CoverLift S₂ S₁) (g : CoverLift S₁ S₀) (s : S₂.State) :
    (f.comp g).proj s = g.proj (f.proj s) := rfl

theorem CoverLift.comp_assoc_proj {Act : Type} {S₃ S₂ S₁ S₀ : RevSystem Act}
    (f : CoverLift S₃ S₂) (g : CoverLift S₂ S₁) (h : CoverLift S₁ S₀) (s : S₃.State) :
    ((f.comp g).comp h).proj s = (f.comp (g.comp h)).proj s := rfl

/-- Inductive covering tower `... → S_{k+1} → S_k → ... → S_0`
    (finite reversible analogue of `AnabelianReciprocity.Tower.Chain`). -/
structure CoveringTower (Act : Type) where
  level : Nat → RevSystem Act
  down : ∀ k : Nat, CoverLift (level (k + 1)) (level k)

/-- Multi-step tower projection `S_{k+m} → S_k` built by induction on `m`. -/
def CoveringTower.projUp {Act : Type} (T : CoveringTower Act) (k : Nat) :
    (m : Nat) → CoverLift (T.level (k + m)) (T.level k)
  | 0 => CoverLift.id (T.level k)
  | m + 1 => (T.down (k + m)).comp (T.projUp k m)

/-- Equivariance preservation across arbitrary covering-tower lift depths `m`. -/
theorem CoveringTower.projUp_runWord_equivariant {Act : Type} (T : CoveringTower Act)
    (k m : Nat) (w : List Act) (s : (T.level (k + m)).State) :
    (T.projUp k m).proj ((T.level (k + m)).runWord w s) =
      (T.level k).runWord w ((T.projUp k m).proj s) :=
  (T.projUp k m).runWord_equivariant w s

/-- Compatible cone over a covering tower (analogue of `Chain.Cone`). -/
structure TowerCone {Act : Type} (T : CoveringTower Act) (Lim : RevSystem Act) where
  toLevel : ∀ k : Nat, CoverLift Lim (T.level k)
  compatible : ∀ k s, (T.down k).proj ((toLevel (k + 1)).proj s) = (toLevel k).proj s

/-- Cone compatibility extends automatically to arbitrary multi-step tower projections. -/
theorem TowerCone.compatible_projUp {Act : Type} {T : CoveringTower Act} {Lim : RevSystem Act}
    (c : TowerCone T Lim) (k m : Nat) (s : Lim.State) :
    (T.projUp k m).proj ((c.toLevel (k + m)).proj s) = (c.toLevel k).proj s := by
  induction m with
  | zero => rfl
  | succ m ih =>
    change (T.projUp k m).proj ((T.down (k + m)).proj ((c.toLevel (k + m + 1)).proj s)) =
      (c.toLevel k).proj s
    rw [c.compatible (k + m) s]
    exact ih

/-- Deck automorphism of a covering lift `π : Top → Base`:
    an equivariant bijection of `Top` preserving every fiber of `π`. -/
structure DeckAut {Act : Type} {Top Base : RevSystem Act} (π : CoverLift Top Base) where
  toFun : Top.State → Top.State
  invFun : Top.State → Top.State
  left_inv : ∀ s, invFun (toFun s) = s
  right_inv : ∀ s, toFun (invFun s) = s
  equivariant : ∀ a s, toFun (Top.step a s) = Top.step a (toFun s)
  fiber_preserving : ∀ s, π.proj (toFun s) = π.proj s

def DeckAut.id {Act : Type} {Top Base : RevSystem Act} (π : CoverLift Top Base) : DeckAut π where
  toFun := fun s => s
  invFun := fun s => s
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl
  equivariant := fun _ _ => rfl
  fiber_preserving := fun _ => rfl

def DeckAut.comp {Act : Type} {Top Base : RevSystem Act} {π : CoverLift Top Base}
    (σ τ : DeckAut π) : DeckAut π where
  toFun := fun s => σ.toFun (τ.toFun s)
  invFun := fun s => τ.invFun (σ.invFun s)
  left_inv := fun s => by rw [σ.left_inv, τ.left_inv]
  right_inv := fun s => by rw [τ.right_inv, σ.right_inv]
  equivariant := fun a s => by rw [τ.equivariant, σ.equivariant]
  fiber_preserving := fun s => by rw [σ.fiber_preserving, τ.fiber_preserving]

def DeckAut.symm {Act : Type} {Top Base : RevSystem Act} {π : CoverLift Top Base}
    (σ : DeckAut π) : DeckAut π where
  toFun := σ.invFun
  invFun := σ.toFun
  left_inv := σ.right_inv
  right_inv := σ.left_inv
  equivariant := fun a s => by
    have h := σ.equivariant a (σ.invFun s)
    rw [σ.right_inv] at h
    have h2 := congrArg σ.invFun h
    rw [σ.left_inv] at h2
    exact h2.symm
  fiber_preserving := fun s => by
    have h := σ.fiber_preserving (σ.invFun s)
    rw [σ.right_inv] at h
    exact h.symm

theorem DeckAut.runWord_equivariant {Act : Type} {Top Base : RevSystem Act}
    {π : CoverLift Top Base} (σ : DeckAut π) (w : List Act) (s : Top.State) :
    σ.toFun (Top.runWord w s) = Top.runWord w (σ.toFun s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord]
    rw [ih (Top.step a s), σ.equivariant]

/-- Reachability connectedness: every state is reachable from every other via a word. -/
def RevSystem.Connected {Act : Type} (S : RevSystem Act) : Prop :=
  ∀ s₁ s₂ : S.State, ∃ w : List Act, S.runWord w s₁ = s₂

/-- Regular (Galois) covering: the deck group acts transitively on every fiber. -/
def CoverLift.Regular {Act : Type} {Top Base : RevSystem Act} (π : CoverLift Top Base) : Prop :=
  ∀ s₁ s₂ : Top.State, π.proj s₁ = π.proj s₂ → ∃ σ : DeckAut π, σ.toFun s₁ = s₂

/-- Any two equivariant maps agreeing at a basepoint agree on its entire word orbit. -/
theorem cover_map_determined_on_orbit {Act : Type} {Top₁ Top₂ : RevSystem Act}
    (φ ψ : Top₁.State → Top₂.State)
    (hφ : ∀ a s, φ (Top₁.step a s) = Top₂.step a (φ s))
    (hψ : ∀ a s, ψ (Top₁.step a s) = Top₂.step a (ψ s))
    (s₀ : Top₁.State) (h0 : φ s₀ = ψ s₀) :
    ∀ w : List Act, φ (Top₁.runWord w s₀) = ψ (Top₁.runWord w s₀) := by
  intro w
  induction w generalizing s₀ with
  | nil => exact h0
  | cons a w ih =>
    simp only [RevSystem.runWord]
    apply ih (Top₁.step a s₀)
    rw [hφ, hψ, h0]

/-- Freeness of deck action on connected covers: a deck automorphism with a fixed point
    is pointwise the identity. -/
theorem deck_aut_free_of_connected {Act : Type} {Top Base : RevSystem Act}
    {π : CoverLift Top Base} (hconn : Top.Connected) (σ : DeckAut π)
    (s₀ : Top.State) (hfix : σ.toFun s₀ = s₀) :
    ∀ s : Top.State, σ.toFun s = s := by
  intro s
  rcases hconn s₀ s with ⟨w, rfl⟩
  rw [σ.runWord_equivariant, hfix]

/-- Two deck automorphisms of a connected cover agreeing at one state agree everywhere. -/
theorem deck_aut_unique_of_connected {Act : Type} {Top Base : RevSystem Act}
    {π : CoverLift Top Base} (hconn : Top.Connected) (σ₁ σ₂ : DeckAut π)
    (s₀ : Top.State) (heq : σ₁.toFun s₀ = σ₂.toFun s₀) :
    ∀ s : Top.State, σ₁.toFun s = σ₂.toFun s := by
  intro s
  rcases hconn s₀ s with ⟨w, rfl⟩
  rw [σ₁.runWord_equivariant, σ₂.runWord_equivariant, heq]

/-- Between any two states in the same fiber of a connected regular cover, there is a
    pointwise-unique deck automorphism mapping one to the other. -/
theorem deck_aut_exists_unique_on_fiber {Act : Type} {Top Base : RevSystem Act}
    {π : CoverLift Top Base} (hconn : Top.Connected) (hreg : π.Regular)
    (s₁ s₂ : Top.State) (hfiber : π.proj s₁ = π.proj s₂) :
    ∃ σ : DeckAut π, σ.toFun s₁ = s₂ ∧
      ∀ τ : DeckAut π, τ.toFun s₁ = s₂ → ∀ s, τ.toFun s = σ.toFun s := by
  rcases hreg s₁ s₂ hfiber with ⟨σ, hσ⟩
  refine ⟨σ, hσ, fun τ hτ => deck_aut_unique_of_connected hconn τ σ s₁ (by rw [hτ, hσ])⟩

/-- Isomorphism between two covering lifts over the same base system
    (finite-state analogue of `Lift.Isomorphic`). -/
structure CoverIso {Act : Type} {Top₁ Top₂ Base : RevSystem Act}
    (π₁ : CoverLift Top₁ Base) (π₂ : CoverLift Top₂ Base) where
  toFun : Top₁.State → Top₂.State
  invFun : Top₂.State → Top₁.State
  left_inv : ∀ s, invFun (toFun s) = s
  right_inv : ∀ s, toFun (invFun s) = s
  equivariant : ∀ a s, toFun (Top₁.step a s) = Top₂.step a (toFun s)
  proj_compat : ∀ s, π₂.proj (toFun s) = π₁.proj s

/-- Uniqueness of compatible covering lifts up to a unique deck automorphism:
    given any two covering isomorphisms `φ, ψ : CoverIso π₁ π₂` over a connected
    regular target cover `π₂` (with a basepoint `s₀`), there is a pointwise-unique
    `σ : DeckAut π₂` such that `ψ = σ ∘ φ`. -/
theorem cover_iso_unique_up_to_deck_aut {Act : Type} {Top₁ Top₂ Base : RevSystem Act}
    {π₁ : CoverLift Top₁ Base} {π₂ : CoverLift Top₂ Base}
    (hconn₁ : Top₁.Connected) (hconn₂ : Top₂.Connected) (hreg₂ : π₂.Regular)
    (φ ψ : CoverIso π₁ π₂) (s₀ : Top₁.State) :
    ∃ σ : DeckAut π₂,
      (∀ s, ψ.toFun s = σ.toFun (φ.toFun s)) ∧
      (∀ τ : DeckAut π₂, (∀ s, ψ.toFun s = τ.toFun (φ.toFun s)) →
        ∀ t, τ.toFun t = σ.toFun t) := by
  have hfiber : π₂.proj (φ.toFun s₀) = π₂.proj (ψ.toFun s₀) := by
    rw [φ.proj_compat, ψ.proj_compat]
  rcases hreg₂ (φ.toFun s₀) (ψ.toFun s₀) hfiber with ⟨σ, hσ⟩
  refine ⟨σ, ?_, ?_⟩
  · intro s
    rcases hconn₁ s₀ s with ⟨w, rfl⟩
    have hcomp : ∀ a u, σ.toFun (φ.toFun (Top₁.step a u)) = Top₂.step a (σ.toFun (φ.toFun u)) := by
      intro a u
      rw [φ.equivariant, σ.equivariant]
    exact cover_map_determined_on_orbit ψ.toFun (fun u => σ.toFun (φ.toFun u))
      ψ.equivariant hcomp s₀ hσ.symm w
  · intro τ hτ
    apply deck_aut_unique_of_connected hconn₂ τ σ (φ.toFun s₀)
    rw [← hτ s₀, hσ]

/-- An observable `obs : Top.State → Out` factors through `Base` via `π`. -/
def FactorsThrough {Act Out : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (obs : Top.State → Out) : Prop :=
  ∃ readout : Base.State → Out, ∀ s, obs s = readout (π.proj s)

/-- Exact observable-quotient factorization: if `obs` factors through `Base` via `readout`,
    then running any word `w` on `Top` produces the exact same observable as projecting
    to `Base` and running `w` there, with zero distortion. -/
theorem observable_factors_lifts_losslessly {Act Out : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (obs : Top.State → Out) (readout : Base.State → Out)
    (hfac : ∀ s, obs s = readout (π.proj s)) (w : List Act) (s : Top.State) :
    obs (Top.runWord w s) = readout (Base.runWord w (π.proj s)) := by
  rw [hfac, π.runWord_equivariant]

/-- Lossless observable lifting across arbitrary covering-tower depth `m`:
    any observable defined at level `k` lifts to level `k + m` with zero
    transient or multi-step distortion. -/
theorem tower_observable_lifts_losslessly {Act Out : Type} (T : CoveringTower Act)
    (k m : Nat) (readout : (T.level k).State → Out)
    (w : List Act) (s : (T.level (k + m)).State) :
    readout ((T.projUp k m).proj ((T.level (k + m)).runWord w s)) =
      readout ((T.level k).runWord w ((T.projUp k m).proj s)) := by
  rw [T.projUp_runWord_equivariant]

/-- Any observable factoring through `Base` is strictly invariant under all deck
    automorphisms, both before and after executing arbitrary action words. -/
theorem factored_observable_deck_invariant {Act Out : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (obs : Top.State → Out) (readout : Base.State → Out)
    (hfac : ∀ s, obs s = readout (π.proj s)) (σ : DeckAut π)
    (w : List Act) (s : Top.State) :
    obs (Top.runWord w (σ.toFun s)) = obs (Top.runWord w s) := by
  rw [observable_factors_lifts_losslessly π obs readout hfac,
      observable_factors_lifts_losslessly π obs readout hfac,
      σ.fiber_preserving]

/-- Iterate a deterministic endomap `k` times. -/
def iterFn {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | k + 1, x => f (iterFn f k x)

theorem iterFn_succ_eq {X : Type} (f : X → X) (k : Nat) (x : X) :
    iterFn f (k + 1) x = iterFn f k (f x) := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change f (iterFn f (m + 1) x) = f (iterFn f m (f x))
    rw [ih]

/-- Equivariant retractions intertwine arbitrary iteration counts `t`. -/
theorem iterFn_retraction_equivariant {X Y : Type} (f : X → X) (g : Y → Y)
    (r : X → Y) (heq : ∀ x, r (f x) = g (r x)) (t : Nat) (x : X) :
    r (iterFn f t x) = iterFn g t (r x) := by
  induction t with
  | zero => rfl
  | succ m ih =>
    change r (f (iterFn f m x)) = g (iterFn g m (r x))
    rw [heq, ih]

/-- Lifting a `TGR-LATENT-FACTOR-01` eventual reversible retraction through a covering lift
    incurs zero additional transient delay: if `r : X → Base.State` is an equivariant
    retraction predicting `obsX (f^t x) = readout (r (f^t x))` for all `t ≥ T_x`, then any
    lifted cover state `s` with `π.proj s = r x` matches `obsX (f^t x)` for the exact same
    threshold `t ≥ T_x` (zero extra delay). -/
theorem eventual_retraction_lifts_zero_extra_delay {X Out : Type}
    {Top Base : RevSystem Unit} (π : CoverLift Top Base)
    (f : X → X) (r : X → Base.State) (obsX : X → Out) (readout : Base.State → Out)
    (heq : ∀ x, r (f x) = Base.step () (r x))
    (x : X) (Tx : Nat)
    (hevent : ∀ t, Tx ≤ t → obsX (iterFn f t x) = readout (r (iterFn f t x)))
    (s : Top.State) (hlift : π.proj s = r x) :
    ∀ t, Tx ≤ t → obsX (iterFn f t x) = readout (π.proj (iterFn (Top.step ()) t s)) := by
  intro t ht
  rw [hevent t ht,
      iterFn_retraction_equivariant f (Base.step ()) r heq t x,
      iterFn_retraction_equivariant (Top.step ()) (Base.step ()) π.proj (π.equivariant ()) t s,
      hlift]

/-! ============================================================================
    PART B2: Verified 3-Level Metabelian Covering Tower (M16 → Z2×Z4 → Z4)
    ============================================================================ -/

/-- The 16-element metabelian group `M₁₆ = ℤ/4ℤ ⋊ ℤ/4ℤ` with twisted sign action
    `(a₁, c₁) · (a₂, c₂) = (a₁ + (-1)^{c₁} a₂ mod 4, c₁ + c₂ mod 4)`.
    Matches the 16-state coordinate space of `TGR-LATENT-FACTOR-01` with
    phase-controlled nuisance inversion, and realizes a 3-level metabelian cover
    over the cyclic quotient `ℤ/4ℤ` (`S₂ = M₁₆ → S₁ = M₁₆/[M₁₆,M₁₆] ≅ ℤ/2ℤ×ℤ/4ℤ → S₀ = ℤ/4ℤ`). -/
structure M16 where
  a : Fin 4
  c : Fin 4
deriving DecidableEq, Repr

/-- Intermediate abelianization `S₁ = ℤ/2ℤ × ℤ/4ℤ` (8 states). -/
structure Ab8 where
  b : Fin 2
  c : Fin 4
deriving DecidableEq, Repr

/-- Cyclic base quotient `S₀ = ℤ/4ℤ` (4 states). -/
abbrev Cyc4 := Fin 4

def sign4 (c : Fin 4) (a : Fin 4) : Fin 4 :=
  if c.val % 2 = 0 then a else ⟨(4 - a.val) % 4, Nat.mod_lt _ (by decide)⟩

def M16.mul (x y : M16) : M16 :=
  let sa := sign4 x.c y.a
  ⟨⟨(x.a.val + sa.val) % 4, Nat.mod_lt _ (by decide)⟩,
   ⟨(x.c.val + y.c.val) % 4, Nat.mod_lt _ (by decide)⟩⟩

/-- Witness that `M₁₆` is genuinely non-abelian (metabelian of derived length 2). -/
theorem m16_nonabelian :
    M16.mul ⟨1, 0⟩ ⟨0, 1⟩ ≠ M16.mul ⟨0, 1⟩ ⟨1, 0⟩ := by
  decide

/-- Primitive instruction alphabet generating `M₁₆`:
    `genA` = nuisance increment `(1, 0)`,
    `genC` = phase increment with nuisance sign twist `(0, 1)`. -/
inductive MetAct where
  | genA
  | genC
deriving DecidableEq, Repr

def m16Step : MetAct → M16 → M16
  | .genA, s => M16.mul ⟨1, 0⟩ s
  | .genC, s => M16.mul ⟨0, 1⟩ s

def m16InvStep : MetAct → M16 → M16
  | .genA, s => M16.mul ⟨3, 0⟩ s
  | .genC, s => M16.mul ⟨0, 3⟩ s

def ab8Step : MetAct → Ab8 → Ab8
  | .genA, s => ⟨⟨(s.b.val + 1) % 2, Nat.mod_lt _ (by decide)⟩, s.c⟩
  | .genC, s => ⟨s.b, ⟨(s.c.val + 1) % 4, Nat.mod_lt _ (by decide)⟩⟩

def ab8InvStep : MetAct → Ab8 → Ab8
  | .genA, s => ⟨⟨(s.b.val + 1) % 2, Nat.mod_lt _ (by decide)⟩, s.c⟩
  | .genC, s => ⟨s.b, ⟨(s.c.val + 3) % 4, Nat.mod_lt _ (by decide)⟩⟩

def cyc4Step : MetAct → Cyc4 → Cyc4
  | .genA, c => c
  | .genC, c => ⟨(c.val + 1) % 4, Nat.mod_lt _ (by decide)⟩

def cyc4InvStep : MetAct → Cyc4 → Cyc4
  | .genA, c => c
  | .genC, c => ⟨(c.val + 3) % 4, Nat.mod_lt _ (by decide)⟩

def sysM16 : RevSystem MetAct where
  State := M16
  step := m16Step
  invStep := m16InvStep
  left_inv := by
    intro act ⟨a, c⟩
    cases act <;> revert a c <;> decide
  right_inv := by
    intro act ⟨a, c⟩
    cases act <;> revert a c <;> decide

def sysAb8 : RevSystem MetAct where
  State := Ab8
  step := ab8Step
  invStep := ab8InvStep
  left_inv := by
    intro act ⟨b, c⟩
    cases act <;> revert b c <;> decide
  right_inv := by
    intro act ⟨b, c⟩
    cases act <;> revert b c <;> decide

def sysCyc4 : RevSystem MetAct where
  State := Cyc4
  step := cyc4Step
  invStep := cyc4InvStep
  left_inv := by
    intro act c
    cases act <;> revert c <;> decide
  right_inv := by
    intro act c
    cases act <;> revert c <;> decide

/-- Covering lift `π₂₁ : M₁₆ → ℤ/2ℤ × ℤ/4ℤ` (2-to-1 abelianization cover). -/
def liftM16ToAb8 : CoverLift sysM16 sysAb8 where
  proj := fun s => ⟨⟨s.a.val % 2, Nat.mod_lt _ (by decide)⟩, s.c⟩
  surj := fun ⟨⟨b, hb⟩, c⟩ =>
    ⟨⟨⟨b, by omega⟩, c⟩, by
      cases b with
      | zero => rfl
      | succ b' =>
        cases b' with
        | zero => rfl
        | succ _ => omega⟩
  equivariant := by
    intro act ⟨a, c⟩
    dsimp only [sysM16, sysAb8]
    cases act <;> revert a c <;> decide

/-- Covering lift `π₁₀ : ℤ/2ℤ × ℤ/4ℤ → ℤ/4ℤ` (2-to-1 cyclic quotient cover). -/
def liftAb8ToCyc4 : CoverLift sysAb8 sysCyc4 where
  proj := fun s => s.c
  surj := fun c => ⟨⟨0, c⟩, rfl⟩
  equivariant := by
    intro act ⟨_, _⟩
    cases act <;> rfl

/-- Composite 4-to-1 metabelian covering lift `π₂₀ : M₁₆ → ℤ/4ℤ`. -/
def liftM16ToCyc4 : CoverLift sysM16 sysCyc4 :=
  liftM16ToAb8.comp liftAb8ToCyc4

/-- Helper: repeating an action `n` times. -/
def repeatAct (a : MetAct) : Nat → List MetAct
  | 0 => []
  | n + 1 => a :: repeatAct a n

private theorem m16_step_genA_iter (n : Nat) (s : M16) :
    sysM16.runWord (repeatAct .genA n) s =
      ⟨⟨(s.a.val + n) % 4, Nat.mod_lt _ (by decide)⟩, s.c⟩ := by
  induction n generalizing s with
  | zero =>
    rcases s with ⟨⟨a, ha⟩, c⟩
    simp only [repeatAct, RevSystem.runWord, Nat.add_zero, Nat.mod_eq_of_lt ha]
    rfl
  | succ k ih =>
    simp only [repeatAct, RevSystem.runWord]
    rw [ih (sysM16.step .genA s)]
    rcases s with ⟨⟨a, ha⟩, ⟨c, hc⟩⟩
    simp only [sysM16, m16Step, M16.mul, sign4, M16.mk.injEq, Fin.mk.injEq]
    constructor
    · change ((1 + a) % 4 + k) % 4 = (a + (k + 1)) % 4
      omega
    · omega

private theorem m16_step_genC_iter (n : Nat) (a : Fin 4) (c : Fin 4) :
    (sysM16.runWord (repeatAct .genC n) ⟨a, c⟩).c =
      ⟨(c.val + n) % 4, Nat.mod_lt _ (by decide)⟩ := by
  induction n generalizing a c with
  | zero =>
    rcases c with ⟨cv, hcv⟩
    simp only [repeatAct, RevSystem.runWord, Nat.add_zero, Nat.mod_eq_of_lt hcv]
  | succ k ih =>
    simp only [repeatAct, RevSystem.runWord]
    have hstep : sysM16.step .genC ⟨a, c⟩ =
        ⟨⟨(4 - a.val) % 4, Nat.mod_lt _ (by decide)⟩,
         ⟨(c.val + 1) % 4, Nat.mod_lt _ (by decide)⟩⟩ := by
      dsimp only [sysM16]
      revert a c
      decide
    rw [hstep, ih]
    rcases c with ⟨cv, hcv⟩
    simp only [Fin.mk.injEq]
    omega

/-- `M₁₆` is word-connected under `{genA, genC}`. -/
theorem sysM16_connected : sysM16.Connected := by
  intro ⟨a1, c1⟩ ⟨a2, c2⟩
  let dc : Nat := (c2.val + 4 - c1.val) % 4
  let mid : M16 := sysM16.runWord (repeatAct .genC dc) ⟨a1, c1⟩
  let da : Nat := (a2.val + 4 - mid.a.val) % 4
  refine ⟨repeatAct .genC dc ++ repeatAct .genA da, ?_⟩
  have happ : sysM16.runWord (repeatAct .genC dc ++ repeatAct .genA da) ⟨a1, c1⟩ =
      sysM16.runWord (repeatAct .genA da) mid :=
    sysM16.runWord_append (repeatAct .genC dc) (repeatAct .genA da) ⟨a1, c1⟩
  refine happ.trans ?_
  rw [m16_step_genA_iter]
  have hmidc : mid.c = c2 := by
    change (sysM16.runWord (repeatAct .genC dc) ⟨a1, c1⟩).c = c2
    rw [m16_step_genC_iter]
    rcases c1 with ⟨c1v, hc1⟩
    rcases c2 with ⟨c2v, hc2⟩
    simp only [dc, Fin.mk.injEq]
    omega
  have hmida : (mid.a.val + da) % 4 = a2.val := by
    have hma := mid.a.isLt
    have ha2 := a2.isLt
    dsimp only [da]
    omega
  cases hmid : mid with
  | mk ma mc =>
    have hmc : mc = c2 := by simpa [hmid] using hmidc
    have hma' : (ma.val + da) % 4 = a2.val := by simpa [hmid] using hmida
    cases a2 with
    | mk a2v ha2 =>
      subst hmc
      change M16.mk ⟨(ma.val + da) % 4, _⟩ mc = M16.mk ⟨a2v, ha2⟩ mc
      simp only [M16.mk.injEq, Fin.mk.injEq, and_true]
      exact hma'

/-- Explicit deck automorphism of `liftM16ToCyc4` given by right multiplication
    by `(d, 0) ∈ ℤ/4ℤ × {0}` (the normal fiber subgroup). -/
def m16DeckAut (d : Fin 4) : DeckAut liftM16ToCyc4 where
  toFun := fun s => M16.mul s ⟨d, 0⟩
  invFun := fun s => M16.mul s ⟨⟨(4 - d.val) % 4, Nat.mod_lt _ (by decide)⟩, 0⟩
  left_inv := by
    intro ⟨a, c⟩
    change M16.mul (M16.mul ⟨a, c⟩ ⟨d, 0⟩) ⟨⟨(4 - d.val) % 4, _⟩, 0⟩ = ⟨a, c⟩
    revert d a c
    decide
  right_inv := by
    intro ⟨a, c⟩
    change M16.mul (M16.mul ⟨a, c⟩ ⟨⟨(4 - d.val) % 4, _⟩, 0⟩) ⟨d, 0⟩ = ⟨a, c⟩
    revert d a c
    decide
  equivariant := by
    intro act ⟨a, c⟩
    dsimp only [sysM16]
    change M16.mul (m16Step act ⟨a, c⟩) ⟨d, 0⟩ = m16Step act (M16.mul ⟨a, c⟩ ⟨d, 0⟩)
    cases act <;> revert d a c <;> decide
  fiber_preserving := by
    intro ⟨a, c⟩
    change (M16.mul ⟨a, c⟩ ⟨d, 0⟩).c = c
    revert d a c
    decide

/-- The 4-to-1 metabelian covering `M₁₆ → ℤ/4ℤ` is regular (Galois):
    its 4-element deck group acts transitively on every fiber. -/
theorem liftM16ToCyc4_regular : liftM16ToCyc4.Regular := by
  intro ⟨a1, c1⟩ ⟨a2, c2⟩ hfiber
  have hc : c1 = c2 := hfiber
  subst hc
  let d : Fin 4 :=
    if c1.val % 2 = 0 then
      ⟨(a2.val + 4 - a1.val) % 4, Nat.mod_lt _ (by decide)⟩
    else
      ⟨(a1.val + 4 - a2.val) % 4, Nat.mod_lt _ (by decide)⟩
  refine ⟨m16DeckAut d, ?_⟩
  change M16.mul ⟨a1, c1⟩ ⟨d, 0⟩ = ⟨a2, c1⟩
  dsimp only [d]
  clear hfiber
  revert a1 a2 c1
  decide

/-- Instantiated lossless lifting: any cyclic observable on `S₀ = ℤ/4ℤ`
    lifts losslessly through `M₁₆ → ℤ/2ℤ × ℤ/4ℤ → ℤ/4ℤ` with exact deck invariance. -/
theorem m16_cyclic_observable_lossless (readout : Cyc4 → Bool)
    (w : List MetAct) (s : M16) (d : Fin 4) :
    readout (liftM16ToCyc4.proj (sysM16.runWord w ((m16DeckAut d).toFun s))) =
      readout (sysCyc4.runWord w (liftM16ToCyc4.proj s)) := by
  rw [factored_observable_deck_invariant liftM16ToCyc4
        (fun u => readout (liftM16ToCyc4.proj u)) readout (fun _ => rfl) (m16DeckAut d) w s,
      observable_factors_lifts_losslessly liftM16ToCyc4
        (fun u => readout (liftM16ToCyc4.proj u)) readout (fun _ => rfl) w s]

/-- Instantiated uniqueness of compatible covering isomorphisms on `M₁₆ → ℤ/4ℤ`
    up to a unique deck automorphism. -/
theorem m16_cover_iso_unique_up_to_deck
    (φ ψ : CoverIso liftM16ToCyc4 liftM16ToCyc4) :
    ∃ σ : DeckAut liftM16ToCyc4,
      (∀ s, ψ.toFun s = σ.toFun (φ.toFun s)) ∧
      (∀ τ : DeckAut liftM16ToCyc4, (∀ s, ψ.toFun s = τ.toFun (φ.toFun s)) →
        ∀ t, τ.toFun t = σ.toFun t) :=
  cover_iso_unique_up_to_deck_aut sysM16_connected sysM16_connected
    liftM16ToCyc4_regular φ ψ ⟨0, 0⟩

end TGR.RamanujanCover
