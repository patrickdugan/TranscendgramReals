/-
  TGR-RAMANUJAN-REAL-02:
  Schur-Triangular / Normal-Plus-Nilpotent Transient Bounds,
  Kreiss-Corrected Certified Early-Exit Gates, and
  Approximate Covering-Tower Defect Propagation.

  Pure Lean 4.35.0 (Init-only, zero external dependencies, zero `sorry`,
  zero `admit`, zero custom axioms).

  Extends `TGR-RAMANUJAN-COVER-01/RamanujanCover.lean` and grounds
  `TranscendgramReals` Benchmark 1 (Schur/Henrici-regularized tied-core training
  & early exit) and Benchmark 2 (approximate covering-tower quotient sieve on
  real looped-model activation trajectories).

  Grounded in `constantterm/gln` theorems:
  - `Results.cusp_forms_are_covers` (`Results/Main.lean:122-125`)
  - `Results.ramanujan_selberg` (`Results/Main.lean:127-130`)
  - `FiniteCoverTheory.Main.coversHaveVanishingQuadraticPart`
      (`GaussianModel/FiniteCovers/MainTheoremPart01.lean:25`)
  - `FiniteCoverTheory.Plane.noDiffusion`
      (`GaussianModel/FiniteCovers/Diffusion/Main.lean:13`)
  - `MainClauses.AnabelianReciprocity.Tower.{Extension.Surjection, Level, Lift,
      Chain, Chain.Cone, LimitTheorem}` (`AnabelianGeometry/CoveringTowers/Statement.lean`)
-/

set_option autoImplicit false

namespace TGR.SchurKreissEarlyExit

/-! ============================================================================
    SECTION 0: Elementary Integer & Natural-Number Arithmetic Helpers
    ============================================================================ -/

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

private theorem int_abs_le_iff (x b : Int) :
    -b ≤ x ∧ x ≤ b ↔ x.natAbs ≤ b.toNat ∧ 0 ≤ b := by
  omega

private theorem int_sq_le_sq_of_abs_le {x b : Int} (hb : 0 ≤ b)
    (hlo : -b ≤ x) (hhi : x ≤ b) : x * x ≤ b * b := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_le_mul hhi hhi hx hb
  · have hnx : 0 ≤ -x := by omega
    have hnb : -x ≤ b := by omega
    have hmul : (-x) * (-x) ≤ b * b := Int.mul_le_mul hnb hnb hnx hb
    rw [Int.neg_mul_neg] at hmul
    exact hmul

private theorem int_two_mul_le_sum_sq (x y : Int) :
    2 * (x * y) ≤ x * x + y * y ∧ -(x * x + y * y) ≤ 2 * (x * y) := by
  have h1 : 0 ≤ (x - y) * (x - y) := int_sq_nonneg (x - y)
  have h2 : 0 ≤ (x + y) * (x + y) := int_sq_nonneg (x + y)
  have he1 : (x - y) * (x - y) = x * x - 2 * (x * y) + y * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y x]
    omega
  have he2 : (x + y) * (x + y) = x * x + 2 * (x * y) + y * y := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm y x]
    omega
  omega

private theorem int_mul_abs_le_mul {x y a b : Int} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx1 : -a ≤ x) (hx2 : x ≤ a) (hy1 : -b ≤ y) (hy2 : y ≤ b) :
    -(a * b) ≤ x * y ∧ x * y ≤ a * b := by
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have h1 : 0 ≤ x * y := Int.mul_nonneg hx hy
    have h2 : x * y ≤ a * b := Int.mul_le_mul hx2 hy2 hy ha
    have hab : 0 ≤ a * b := Int.mul_nonneg ha hb
    omega
  · have hny : 0 ≤ -y := by omega
    have hnyb : -y ≤ b := by omega
    have h1 : 0 ≤ x * (-y) := Int.mul_nonneg hx hny
    have h2 : x * (-y) ≤ a * b := Int.mul_le_mul hx2 hnyb hny ha
    have heq : x * (-y) = -(x * y) := Int.mul_neg x y
    have hab : 0 ≤ a * b := Int.mul_nonneg ha hb
    omega
  · have hnx : 0 ≤ -x := by omega
    have hnxa : -x ≤ a := by omega
    have h1 : 0 ≤ (-x) * y := Int.mul_nonneg hnx hy
    have h2 : (-x) * y ≤ a * b := Int.mul_le_mul hnxa hy2 hy ha
    have heq : (-x) * y = -(x * y) := Int.neg_mul x y
    have hab : 0 ≤ a * b := Int.mul_nonneg ha hb
    omega
  · have hnx : 0 ≤ -x := by omega
    have hny : 0 ≤ -y := by omega
    have hnxa : -x ≤ a := by omega
    have hnyb : -y ≤ b := by omega
    have h1 : 0 ≤ (-x) * (-y) := Int.mul_nonneg hnx hny
    have h2 : (-x) * (-y) ≤ a * b := Int.mul_le_mul hnxa hnyb hny ha
    rw [Int.neg_mul_neg] at h1 h2
    have hab : 0 ≤ a * b := Int.mul_nonneg ha hb
    omega

private theorem int_pow_abs_le {x rho : Int} (hrho : 0 ≤ rho)
    (hlo : -rho ≤ x) (hhi : x ≤ rho) :
    ∀ t : Nat, -(rho ^ t) ≤ x ^ t ∧ x ^ t ≤ rho ^ t := by
  intro t
  induction t with
  | zero =>
    simp
  | succ k ih =>
    rw [Int.pow_succ x k, Int.pow_succ rho k]
    exact int_mul_abs_le_mul (Int.pow_nonneg hrho) hrho ih.1 ih.2 hlo hhi

private theorem nat_pow_le_pow {a b : Nat} (hab : a ≤ b) : ∀ t : Nat, a ^ t ≤ b ^ t := by
  intro t
  induction t with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul ih hab

/-! ============================================================================
    SECTION 1: Exact Nonnegative Rationals (`QNN`) & Cleared-Denominator Series
    ============================================================================ -/

/-- Exact nonnegative rational `num / den` (`den > 0`), without requiring GCD
    reduction for exact order proofs. -/
structure QNN where
  num : Nat
  den : Nat
  den_pos : 0 < den
deriving Repr

def QNN.zero : QNN := ⟨0, 1, by omega⟩
def QNN.one : QNN := ⟨1, 1, by omega⟩
def QNN.ofNat (n : Nat) : QNN := ⟨n, 1, by omega⟩

def QNN.mkPos (p q : Nat) (hq : 0 < q) : QNN := ⟨p, q, hq⟩

def QNN.add (a b : QNN) : QNN :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QNN.mul (a b : QNN) : QNN :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QNN.pow (a : QNN) : Nat → QNN
  | 0 => QNN.one
  | k + 1 => QNN.mul (a.pow k) a

def QNN.le (a b : QNN) : Prop :=
  a.num * b.den ≤ b.num * a.den

def QNN.lt (a b : QNN) : Prop :=
  a.num * b.den < b.num * a.den

def QNN.eqv (a b : QNN) : Prop :=
  a.num * b.den = b.num * a.den

theorem QNN.le_refl (a : QNN) : a.le a :=
  Nat.le_refl _

theorem QNN.le_trans {a b c : QNN} (hab : a.le b) (hbc : b.le c) : a.le c := by
  unfold QNN.le at *
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Nat.mul_le_mul_right a.den hbc
  have hr1 : b.num * a.den * c.den = b.num * c.den * a.den := by
    rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
  have hr2 : a.num * b.den * c.den = (a.num * c.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den c.den, ← Nat.mul_assoc]
  have hr3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den a.den, ← Nat.mul_assoc]
  have hcomb : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    rw [← hr2, ← hr3]
    exact Nat.le_trans h1 (by rw [hr1]; exact h2)
  exact Nat.le_of_mul_le_mul_right hcomb b.den_pos

theorem QNN.add_le_add {a b c d : QNN} (hac : a.le c) (hbd : b.le d) :
    (a.add b).le (c.add d) := by
  unfold QNN.le QNN.add at *
  dsimp only
  have h1 : a.num * b.den * (c.den * d.den) ≤ c.num * d.den * (a.den * b.den) := by
    have t1 : (a.num * c.den) * (b.den * d.den) ≤ (c.num * a.den) * (b.den * d.den) :=
      Nat.mul_le_mul_right (b.den * d.den) hac
    have e1 : a.num * b.den * (c.den * d.den) = (a.num * c.den) * (b.den * d.den) := by
      calc
        a.num * b.den * (c.den * d.den)
            = a.num * (b.den * (c.den * d.den)) := Nat.mul_assoc _ _ _
        _ = a.num * ((c.den * b.den) * d.den) := by
              rw [← Nat.mul_assoc b.den c.den d.den, Nat.mul_comm b.den c.den]
        _ = a.num * (c.den * (b.den * d.den)) := by rw [Nat.mul_assoc c.den b.den d.den]
        _ = (a.num * c.den) * (b.den * d.den) := (Nat.mul_assoc _ _ _).symm
    have e2 : c.num * d.den * (a.den * b.den) = (c.num * a.den) * (b.den * d.den) := by
      calc
        c.num * d.den * (a.den * b.den)
            = c.num * (d.den * (a.den * b.den)) := Nat.mul_assoc _ _ _
        _ = c.num * ((a.den * d.den) * b.den) := by
              rw [← Nat.mul_assoc d.den a.den b.den, Nat.mul_comm d.den a.den]
        _ = c.num * (a.den * (d.den * b.den)) := by rw [Nat.mul_assoc a.den d.den b.den]
        _ = c.num * (a.den * (b.den * d.den)) := by rw [Nat.mul_comm d.den b.den]
        _ = (c.num * a.den) * (b.den * d.den) := (Nat.mul_assoc _ _ _).symm
    rw [e1, e2]
    exact t1
  have h2 : b.num * a.den * (c.den * d.den) ≤ d.num * c.den * (a.den * b.den) := by
    have t2 : (b.num * d.den) * (a.den * c.den) ≤ (d.num * b.den) * (a.den * c.den) :=
      Nat.mul_le_mul_right (a.den * c.den) hbd
    have e1 : b.num * a.den * (c.den * d.den) = (b.num * d.den) * (a.den * c.den) := by
      calc
        b.num * a.den * (c.den * d.den)
            = b.num * (a.den * (c.den * d.den)) := Nat.mul_assoc _ _ _
        _ = b.num * ((a.den * c.den) * d.den) := by rw [← Nat.mul_assoc a.den c.den d.den]
        _ = b.num * (d.den * (a.den * c.den)) := by rw [Nat.mul_comm (a.den * c.den) d.den]
        _ = (b.num * d.den) * (a.den * c.den) := (Nat.mul_assoc _ _ _).symm
    have e2 : d.num * c.den * (a.den * b.den) = (d.num * b.den) * (a.den * c.den) := by
      calc
        d.num * c.den * (a.den * b.den)
            = d.num * (c.den * (a.den * b.den)) := Nat.mul_assoc _ _ _
        _ = d.num * ((c.den * a.den) * b.den) := by rw [← Nat.mul_assoc c.den a.den b.den]
        _ = d.num * (b.den * (a.den * c.den)) := by
              rw [Nat.mul_comm c.den a.den, Nat.mul_comm (a.den * c.den) b.den]
        _ = (d.num * b.den) * (a.den * c.den) := (Nat.mul_assoc _ _ _).symm
    rw [e1, e2]
    exact t2
  rw [Nat.add_mul, Nat.add_mul]
  exact Nat.add_le_add h1 h2

theorem QNN.mul_le_mul {a b c d : QNN} (hac : a.le c) (hbd : b.le d) :
    (a.mul b).le (c.mul d) := by
  unfold QNN.le QNN.mul at *
  dsimp only
  have h := Nat.mul_le_mul hac hbd
  have e1 : a.num * b.num * (c.den * d.den) = (a.num * c.den) * (b.num * d.den) := by
    calc
      a.num * b.num * (c.den * d.den)
          = a.num * (b.num * (c.den * d.den)) := Nat.mul_assoc _ _ _
      _ = a.num * ((c.den * b.num) * d.den) := by
            rw [← Nat.mul_assoc b.num c.den d.den, Nat.mul_comm b.num c.den]
      _ = a.num * (c.den * (b.num * d.den)) := by rw [Nat.mul_assoc c.den b.num d.den]
      _ = (a.num * c.den) * (b.num * d.den) := (Nat.mul_assoc _ _ _).symm
  have e2 : c.num * d.num * (a.den * b.den) = (c.num * a.den) * (d.num * b.den) := by
    calc
      c.num * d.num * (a.den * b.den)
          = c.num * (d.num * (a.den * b.den)) := Nat.mul_assoc _ _ _
      _ = c.num * ((a.den * d.num) * b.den) := by
            rw [← Nat.mul_assoc d.num a.den b.den, Nat.mul_comm d.num a.den]
      _ = c.num * (a.den * (d.num * b.den)) := by rw [Nat.mul_assoc a.den d.num b.den]
      _ = (c.num * a.den) * (d.num * b.den) := (Nat.mul_assoc _ _ _).symm
  rw [e1, e2]
  exact h

theorem QNN.zero_add_le (a : QNN) : (QNN.zero.add a).le a := by
  unfold QNN.le QNN.add QNN.zero
  simp

theorem QNN.add_zero_le (a : QNN) : (a.add QNN.zero).le a := by
  unfold QNN.le QNN.add QNN.zero
  simp

theorem QNN.one_mul_le (a : QNN) : (QNN.one.mul a).le a := by
  unfold QNN.le QNN.mul QNN.one
  simp

theorem QNN.le_one_mul (a : QNN) : a.le (QNN.one.mul a) := by
  unfold QNN.le QNN.mul QNN.one
  simp

theorem QNN.mul_add_right_le (a b c : QNN) :
    ((a.add b).mul c).le ((a.mul c).add (b.mul c)) := by
  unfold QNN.le QNN.add QNN.mul
  dsimp only
  have hl :
      (a.num * b.den + b.num * a.den) * c.num * (a.den * c.den * (b.den * c.den)) =
        (a.num * c.num * (b.den * c.den) + b.num * c.num * (a.den * c.den)) *
          (a.den * b.den * c.den) := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
    congr 1
    · calc
        a.num * b.den * c.num * (a.den * c.den * (b.den * c.den))
            = a.num * c.num * b.den * (a.den * c.den * (b.den * c.den)) := by
                rw [Nat.mul_assoc a.num b.den c.num, Nat.mul_comm b.den c.num,
                    ← Nat.mul_assoc a.num c.num b.den]
        _ = (a.num * c.num) * (b.den * (a.den * c.den * (b.den * c.den))) := Nat.mul_assoc _ _ _
        _ = (a.num * c.num) * ((b.den * c.den) * (a.den * b.den * c.den)) := by
              congr 1
              calc
                b.den * (a.den * c.den * (b.den * c.den))
                    = (b.den * (a.den * c.den)) * (b.den * c.den) := (Nat.mul_assoc _ _ _).symm
                _ = (b.den * c.den) * (b.den * (a.den * c.den)) := Nat.mul_comm _ _
                _ = (b.den * c.den) * (a.den * b.den * c.den) := by
                      congr 1
                      rw [← Nat.mul_assoc, Nat.mul_comm b.den a.den]
        _ = a.num * c.num * (b.den * c.den) * (a.den * b.den * c.den) := (Nat.mul_assoc _ _ _).symm
    · calc
        b.num * a.den * c.num * (a.den * c.den * (b.den * c.den))
            = b.num * c.num * a.den * (a.den * c.den * (b.den * c.den)) := by
                rw [Nat.mul_assoc b.num a.den c.num, Nat.mul_comm a.den c.num,
                    ← Nat.mul_assoc b.num c.num a.den]
        _ = (b.num * c.num) * (a.den * (a.den * c.den * (b.den * c.den))) := Nat.mul_assoc _ _ _
        _ = (b.num * c.num) * ((a.den * c.den) * (a.den * b.den * c.den)) := by
              congr 1
              calc
                a.den * (a.den * c.den * (b.den * c.den))
                    = a.den * ((a.den * c.den) * (b.den * c.den)) := rfl
                _ = (a.den * c.den) * (a.den * (b.den * c.den)) := by
                      rw [← Nat.mul_assoc a.den (a.den * c.den), Nat.mul_comm a.den (a.den * c.den),
                          Nat.mul_assoc (a.den * c.den) a.den]
                _ = (a.den * c.den) * (a.den * b.den * c.den) := by
                      rw [← Nat.mul_assoc a.den b.den c.den]
        _ = b.num * c.num * (a.den * c.den) * (a.den * b.den * c.den) := (Nat.mul_assoc _ _ _).symm
  rw [hl]
  exact Nat.le_refl _

theorem QNN.add_mul_right_le (a b c : QNN) :
    ((a.mul c).add (b.mul c)).le ((a.add b).mul c) := by
  unfold QNN.le QNN.add QNN.mul
  dsimp only
  have hl :
      (a.num * c.num * (b.den * c.den) + b.num * c.num * (a.den * c.den)) *
          (a.den * b.den * c.den) =
        (a.num * b.den + b.num * a.den) * c.num * (a.den * c.den * (b.den * c.den)) := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
    congr 1
    · calc
        a.num * c.num * (b.den * c.den) * (a.den * b.den * c.den)
            = (a.num * c.num) * ((b.den * c.den) * (a.den * b.den * c.den)) := Nat.mul_assoc _ _ _
        _ = (a.num * c.num) * (b.den * (a.den * c.den * (b.den * c.den))) := by
              congr 1
              calc
                (b.den * c.den) * (a.den * b.den * c.den)
                    = (b.den * c.den) * (b.den * (a.den * c.den)) := by
                        congr 1
                        rw [Nat.mul_comm a.den b.den, Nat.mul_assoc]
                _ = (b.den * (a.den * c.den)) * (b.den * c.den) := Nat.mul_comm _ _
                _ = b.den * (a.den * c.den * (b.den * c.den)) := Nat.mul_assoc _ _ _
        _ = a.num * c.num * b.den * (a.den * c.den * (b.den * c.den)) := (Nat.mul_assoc _ _ _).symm
        _ = a.num * b.den * c.num * (a.den * c.den * (b.den * c.den)) := by
              rw [Nat.mul_assoc a.num c.num b.den, Nat.mul_comm c.num b.den,
                  ← Nat.mul_assoc a.num b.den c.num]
    · calc
        b.num * c.num * (a.den * c.den) * (a.den * b.den * c.den)
            = (b.num * c.num) * ((a.den * c.den) * (a.den * b.den * c.den)) := Nat.mul_assoc _ _ _
        _ = (b.num * c.num) * (a.den * (a.den * c.den * (b.den * c.den))) := by
              congr 1
              calc
                (a.den * c.den) * (a.den * b.den * c.den)
                    = (a.den * c.den) * (a.den * (b.den * c.den)) := by rw [Nat.mul_assoc a.den b.den c.den]
                _ = a.den * ((a.den * c.den) * (b.den * c.den)) := by
                      rw [← Nat.mul_assoc (a.den * c.den) a.den, Nat.mul_comm (a.den * c.den) a.den,
                          Nat.mul_assoc a.den (a.den * c.den)]
        _ = b.num * c.num * a.den * (a.den * c.den * (b.den * c.den)) := (Nat.mul_assoc _ _ _).symm
        _ = b.num * a.den * c.num * (a.den * c.den * (b.den * c.den)) := by
              rw [Nat.mul_assoc b.num c.num a.den, Nat.mul_comm c.num a.den,
                  ← Nat.mul_assoc b.num a.den c.num]
  rw [hl]
  exact Nat.le_refl _

theorem QNN.mul_comm_le (a b : QNN) : (a.mul b).le (b.mul a) := by
  unfold QNN.le QNN.mul
  dsimp only
  rw [Nat.mul_comm a.num b.num, Nat.mul_comm b.den a.den]
  exact Nat.le_refl _

theorem QNN.mul_assoc_le (a b c : QNN) : ((a.mul b).mul c).le (a.mul (b.mul c)) := by
  unfold QNN.le QNN.mul
  dsimp only
  rw [Nat.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]
  exact Nat.le_refl _

theorem QNN.pow_num_den (a : QNN) (t : Nat) :
    (a.pow t).num = a.num ^ t ∧ (a.pow t).den = a.den ^ t := by
  induction t with
  | zero =>
    simp [QNN.pow, QNN.one]
  | succ k ih =>
    simp [QNN.pow, QNN.mul, ih.1, ih.2, Nat.pow_succ]

/-- Finite sum `∑_{k=0}^{n-1} f k` in `QNN`. -/
def qnnSum (f : Nat → QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (qnnSum f n).add (f n)

/-- Geometric partial sum `∑_{k=0}^{n-1} r^k`. -/
def geomSum (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (geomSum r n).add (r.pow n)

/-- Positive-index geometric partial sum `∑_{k=1}^{n} r^k`. -/
def geomSumPos (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (geomSumPos r n).add (r.pow (n + 1))

/-- Arithmetico-geometric partial sum `∑_{k=1}^{n} k · r^{k-1}`. -/
def arithGeomSum (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (arithGeomSum r n).add ((QNN.ofNat (n + 1)).mul (r.pow n))

/-- Cleared-denominator numerator for `q^m · ∑_{k=0}^{m-1} (p/q)^k`. -/
def geomNum0 (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * geomNum0 p q m + p ^ m * q

/-- Cleared-denominator numerator for `q^m · ∑_{k=1}^{m} (p/q)^k`. -/
def geomNum1 (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * geomNum1 p q m + p ^ (m + 1)

/-- Cleared-denominator numerator for `q^m · ∑_{k=1}^{m} k · (p/q)^{k-1}`. -/
def arithGeomNum (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * arithGeomNum p q m + (m + 1) * p ^ m * q

/-- Exact cleared-denominator geometric identity:
    `(q - p) · geomNum0(p, q, m) + p^m · q = q^{m+1}`. -/
theorem geomNum0_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat, (q - p) * geomNum0 p q m + p ^ m * q = q ^ (m + 1) := by
  intro m
  induction m with
  | zero =>
    simp [geomNum0]
  | succ k ih =>
    simp only [geomNum0]
    have hmul : (q - p) * (q * geomNum0 p q k + p ^ k * q) =
        q * ((q - p) * geomNum0 p q k) + (q - p) * (p ^ k * q) := by
      rw [Nat.mul_add]
      congr 1
      rw [← Nat.mul_assoc, Nat.mul_comm (q - p) q, Nat.mul_assoc]
    have hstep : (q - p) * (p ^ k * q) + p ^ (k + 1) * q = p ^ k * q * q := by
      have hp1 : p ^ (k + 1) * q = p * (p ^ k * q) := by
        rw [Nat.pow_succ, Nat.mul_comm (p ^ k) p, Nat.mul_assoc]
      rw [hp1, ← Nat.add_mul, Nat.sub_add_cancel hpq, Nat.mul_comm q (p ^ k * q)]
    have hpow : q ^ (k + 2) = q * q ^ (k + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hmul, Nat.add_assoc, hstep]
    have hqih : q * ((q - p) * geomNum0 p q k) + p ^ k * q * q = q * q ^ (k + 1) := by
      have hpq2 : p ^ k * q * q = q * (p ^ k * q) := Nat.mul_comm _ _
      rw [hpq2, ← Nat.mul_add, ih]
    rw [hqih, ← hpow]

/-- Exact cleared-denominator positive-index geometric identity:
    `(q - p) · geomNum1(p, q, m) + p^{m+1} = p · q^m`. -/
theorem geomNum1_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat, (q - p) * geomNum1 p q m + p ^ (m + 1) = p * q ^ m := by
  intro m
  induction m with
  | zero =>
    simp [geomNum1]
  | succ k ih =>
    simp only [geomNum1]
    have hmul : (q - p) * (q * geomNum1 p q k + p ^ (k + 1)) =
        q * ((q - p) * geomNum1 p q k) + (q - p) * p ^ (k + 1) := by
      rw [Nat.mul_add]
      congr 1
      rw [← Nat.mul_assoc, Nat.mul_comm (q - p) q, Nat.mul_assoc]
    have hstep : (q - p) * p ^ (k + 1) + p ^ (k + 2) = q * p ^ (k + 1) := by
      have hp2 : p ^ (k + 2) = p * p ^ (k + 1) := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [hp2, ← Nat.add_mul, Nat.sub_add_cancel hpq]
    rw [hmul, Nat.add_assoc, hstep, ← Nat.mul_add, ih]
    rw [Nat.pow_succ, Nat.mul_comm q (p * q ^ k), Nat.mul_assoc]

/-- Exact cleared-denominator arithmetico-geometric identity:
    `(q - p)^2 · arithGeomNum(p, q, m) + (m + 1) · p^m · q^2 = q^{m+2} + m · p^{m+1} · q`. -/
theorem arithGeomNum_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat,
      (q - p) * (q - p) * arithGeomNum p q m + (m + 1) * p ^ m * (q * q) =
        q ^ (m + 2) + m * p ^ (m + 1) * q := by
  intro m
  induction m with
  | zero =>
    simp [arithGeomNum, Nat.pow_succ]
  | succ k ih =>
    simp only [arithGeomNum]
    -- Work in Int so ring rearrangement is immediate and verified cleanly.
    have ihI :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int) +
          ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * ((q : Int) * (q : Int)) =
        (q : Int) ^ (k + 2) + (k : Int) * ((p : Int) ^ (k + 1)) * (q : Int) := by
      have hcast := congrArg (Int.ofNat) ih
      simp only [Int.ofNat_eq_natCast, Int.natCast_add, Int.natCast_mul, Int.natCast_pow,
        Int.natCast_sub hpq] at hcast
      exact hcast
    suffices hgoal :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          ((q : Int) * (arithGeomNum p q k : Int) + ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * (q : Int)) +
          ((k + 2 : Nat) : Int) * ((p : Int) ^ (k + 1)) * ((q : Int) * (q : Int)) =
        (q : Int) ^ (k + 3) + ((k + 1 : Nat) : Int) * ((p : Int) ^ (k + 2)) * (q : Int) by
      have hnat :
          (((q - p) * (q - p) * (q * arithGeomNum p q k + (k + 1) * p ^ k * q) +
              (k + 2) * p ^ (k + 1) * (q * q) : Nat) : Int) =
          ((q ^ (k + 3) + (k + 1) * p ^ (k + 2) * q : Nat) : Int) := by
        simp only [Int.natCast_add, Int.natCast_mul, Int.natCast_pow, Int.natCast_sub hpq]
        exact hgoal
      exact Int.ofNat.inj hnat
    have h1 :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          ((q : Int) * (arithGeomNum p q k : Int)) =
        (q : Int) * (((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int)) := by
      rw [← Int.mul_assoc, Int.mul_comm (((q : Int) - (p : Int)) * ((q : Int) - (p : Int))) (q : Int),
          Int.mul_assoc]
    have hsq : ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) =
        (q : Int) * (q : Int) - 2 * ((q : Int) * (p : Int)) + (p : Int) * (p : Int) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (p : Int) (q : Int)]
      omega
    have hfrom_ih :
        (q : Int) * (((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int)) =
        (q : Int) ^ (k + 3) + (k : Int) * ((p : Int) ^ (k + 1)) * ((q : Int) * (q : Int)) -
          ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * ((q : Int) * (q : Int) * (q : Int)) := by
      have hqmul := congrArg (fun x => (q : Int) * x) ihI
      rw [Int.mul_add, Int.mul_add] at hqmul
      have hq3 : (q : Int) * (q : Int) ^ (k + 2) = (q : Int) ^ (k + 3) := by
        rw [Int.pow_succ (q : Int) (k + 2), Int.mul_comm]
      have ht1 : (q : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int))) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) := by
        rw [Int.mul_comm (q : Int), Int.mul_assoc]
      have ht2 : (q : Int) * ((k : Int) * (p : Int) ^ (k + 1) * (q : Int)) =
          (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) := by
        rw [Int.mul_comm (q : Int), Int.mul_assoc]
      rw [hq3, ht1, ht2] at hqmul
      omega
    have hterm2 :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
        ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) -
          2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) +
          ((k + 1 : Nat) : Int) * (p : Int) ^ (k + 2) * (q : Int) := by
      rw [hsq, Int.add_mul, Int.sub_mul]
      have eA : (q : Int) * (q : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) := by
        calc
          (q : Int) * (q : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int))
              = (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) * ((q : Int) * (q : Int)) := Int.mul_comm _ _
          _ = ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * ((q : Int) * (q : Int))) := Int.mul_assoc _ _ _
          _ = ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) := by
                rw [Int.mul_assoc (q : Int) (q : Int) (q : Int)]
      have eB : 2 * ((q : Int) * (p : Int)) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.mul_assoc 2 ((q : Int) * (p : Int))]
        congr 1
        have hp1 : (p : Int) ^ (k + 1) = (p : Int) ^ k * (p : Int) := Int.pow_succ _ _
        rw [hp1]
        calc
          (q : Int) * (p : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int))
              = (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) * ((q : Int) * (p : Int)) := Int.mul_comm _ _
          _ = (((k + 1 : Nat) : Int) * (p : Int) ^ k) * ((q : Int) * ((q : Int) * (p : Int))) := Int.mul_assoc _ _ _
          _ = (((k + 1 : Nat) : Int) * (p : Int) ^ k) * ((p : Int) * ((q : Int) * (q : Int))) := by
                congr 1
                rw [← Int.mul_assoc (q : Int) (q : Int) (p : Int), Int.mul_comm ((q : Int) * (q : Int)) (p : Int)]
          _ = ((k + 1 : Nat) : Int) * ((p : Int) ^ k * (p : Int)) * ((q : Int) * (q : Int)) := by
                rw [← Int.mul_assoc, Int.mul_assoc ((k + 1 : Nat) : Int)]
      have eC : (p : Int) * (p : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ (k + 2) * (q : Int) := by
        have hp2 : (p : Int) ^ (k + 2) = (p : Int) ^ k * ((p : Int) * (p : Int)) := by
          rw [Int.pow_succ, Int.pow_succ, Int.mul_assoc]
        rw [hp2]
        calc
          (p : Int) * (p : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int))
              = ((p : Int) * (p : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k)) * (q : Int) := (Int.mul_assoc _ _ _).symm
          _ = ((((k + 1 : Nat) : Int) * (p : Int) ^ k) * ((p : Int) * (p : Int))) * (q : Int) := by
                rw [Int.mul_comm ((p : Int) * (p : Int))]
          _ = ((k + 1 : Nat) : Int) * ((p : Int) ^ k * ((p : Int) * (p : Int))) * (q : Int) := by
                rw [Int.mul_assoc ((k + 1 : Nat) : Int)]
      rw [eA, eB, eC]
    have hcoeff :
        (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) +
          ((k + 2 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) =
        2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
      have hc1 : ((k + 1 : Nat) : Int) = (k : Int) + 1 := Int.natCast_succ k
      have hc2 : ((k + 2 : Nat) : Int) = (k : Int) + 2 := by omega
      rw [hc1, hc2]
      have ha1 : ((k : Int) + 2) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) =
          (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) +
            2 * ((p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.add_mul, Int.add_mul]
        congr 1
        rw [Int.mul_assoc]
      have ha2 : 2 * (((k : Int) + 1) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) =
          2 * ((k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) +
            2 * ((p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.add_mul, Int.one_mul, Int.add_mul, Int.mul_add]
      omega
    rw [Int.mul_add, h1, hfrom_ih, hterm2]
    omega

/-- Upper bound `(q - p)^2 · arithGeomNum(p, q, m) ≤ q^{m+2}` for all `p ≤ q`. -/
theorem arithGeomNum_le (p q : Nat) (hpq : p ≤ q) (m : Nat) :
    (q - p) * (q - p) * arithGeomNum p q m ≤ q ^ (m + 2) := by
  have hid := arithGeomNum_identity p q hpq m
  have hcomp : m * p ^ (m + 1) * q ≤ (m + 1) * p ^ m * (q * q) := by
    have h1 : m * p ^ (m + 1) * q = m * p ^ m * (p * q) := by
      rw [Nat.pow_succ, ← Nat.mul_assoc m (p ^ m) p, Nat.mul_assoc (m * p ^ m) p q]
    have h2 : p * q ≤ q * q := Nat.mul_le_mul_right q hpq
    have h3 : m * p ^ m * (p * q) ≤ m * p ^ m * (q * q) := Nat.mul_le_mul_left _ h2
    have h4 : m * p ^ m ≤ (m + 1) * p ^ m := Nat.mul_le_mul_right (p ^ m) (Nat.le_succ m)
    have h5 : m * p ^ m * (q * q) ≤ (m + 1) * p ^ m * (q * q) := Nat.mul_le_mul_right (q * q) h4
    omega
  omega

/-- Bridge: `geomSum (p/q) m ≤ geomNum0(p,q,m) / q^m`. -/
theorem geomSum_le_geomNum0 (p q : Nat) (hq : 0 < q) (m : Nat) :
    (geomSum (QNN.mkPos p q hq) m).le
      (QNN.mkPos (geomNum0 p q m) (q ^ m) (Nat.pow_pos hq)) := by
  induction m with
  | zero =>
    unfold geomSum geomNum0 QNN.le QNN.zero QNN.mkPos
    simp
  | succ k ih =>
    have hterm :
        ((QNN.mkPos p q hq).pow k).le
          (QNN.mkPos (p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      have hpd := QNN.pow_num_den (QNN.mkPos p q hq) k
      unfold QNN.le
      rw [hpd.1, hpd.2]
      simp only [QNN.mkPos, Nat.pow_succ]
      have heq : p ^ k * (q ^ k * q) = p ^ k * q * q ^ k := by
        rw [Nat.mul_comm (q ^ k) q, ← Nat.mul_assoc]
      rw [heq]
      exact Nat.le_refl _
    have hscale :
        (QNN.mkPos (geomNum0 p q k) (q ^ k) (Nat.pow_pos hq)).le
          (QNN.mkPos (q * geomNum0 p q k) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      unfold QNN.le QNN.mkPos
      dsimp only
      rw [Nat.pow_succ]
      have heq : geomNum0 p q k * (q ^ k * q) = q * geomNum0 p q k * q ^ k := by
        rw [Nat.mul_comm (q ^ k) q, ← Nat.mul_assoc, Nat.mul_comm (geomNum0 p q k) q]
      rw [heq]
      exact Nat.le_refl _
    have h1 : (geomSum (QNN.mkPos p q hq) k).le
        (QNN.mkPos (q * geomNum0 p q k) (q ^ (k + 1)) (Nat.pow_pos hq)) :=
      QNN.le_trans ih hscale
    have hsum := QNN.add_le_add h1 hterm
    refine QNN.le_trans hsum ?_
    change (((QNN.mkPos (q * geomNum0 p q k) (q ^ (k + 1)) (Nat.pow_pos hq)).add
      (QNN.mkPos (p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq))).le
      (QNN.mkPos (q * geomNum0 p q k + p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq)))
    unfold QNN.le QNN.add QNN.mkPos
    dsimp only
    rw [← Nat.add_mul, Nat.mul_assoc]
    exact Nat.le_refl _

/-- Exact upper bound: for `ρ = p / q < 1`, `∑_{k=0}^{m-1} ρ^k ≤ 1 / (1 - ρ) = q / (q - p)`. -/
theorem geomSum_le_inv_one_sub (p q : Nat) (hpq : p < q) (m : Nat) :
    (geomSum (QNN.mkPos p q (by omega)) m).le (QNN.mkPos q (q - p) (by omega)) := by
  have h1 := geomSum_le_geomNum0 p q (by omega) m
  refine QNN.le_trans h1 ?_
  unfold QNN.le QNN.mkPos
  dsimp only
  have hid := geomNum0_identity p q (by omega) m
  rw [Nat.mul_comm (q - p) (geomNum0 p q m), Nat.pow_succ, Nat.mul_comm (q ^ m) q] at hid
  omega

/-- Bridge: `geomSumPos (p/q) m ≤ geomNum1(p,q,m) / q^m`. -/
theorem geomSumPos_le_geomNum1 (p q : Nat) (hq : 0 < q) (m : Nat) :
    (geomSumPos (QNN.mkPos p q hq) m).le
      (QNN.mkPos (geomNum1 p q m) (q ^ m) (Nat.pow_pos hq)) := by
  induction m with
  | zero =>
    unfold geomSumPos geomNum1 QNN.le QNN.zero QNN.mkPos
    simp
  | succ k ih =>
    have hterm :
        ((QNN.mkPos p q hq).pow (k + 1)).le
          (QNN.mkPos (p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      have hpd := QNN.pow_num_den (QNN.mkPos p q hq) (k + 1)
      unfold QNN.le
      rw [hpd.1, hpd.2]
      simp only [QNN.mkPos]
      exact Nat.le_refl _
    have hscale :
        (QNN.mkPos (geomNum1 p q k) (q ^ k) (Nat.pow_pos hq)).le
          (QNN.mkPos (q * geomNum1 p q k) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      unfold QNN.le QNN.mkPos
      dsimp only
      rw [Nat.pow_succ]
      have heq : geomNum1 p q k * (q ^ k * q) = q * geomNum1 p q k * q ^ k := by
        rw [Nat.mul_comm (q ^ k) q, ← Nat.mul_assoc, Nat.mul_comm (geomNum1 p q k) q]
      rw [heq]
      exact Nat.le_refl _
    have hsum := QNN.add_le_add (QNN.le_trans ih hscale) hterm
    refine QNN.le_trans hsum ?_
    change (((QNN.mkPos (q * geomNum1 p q k) (q ^ (k + 1)) (Nat.pow_pos hq)).add
      (QNN.mkPos (p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos hq))).le
      (QNN.mkPos (q * geomNum1 p q k + p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos hq)))
    unfold QNN.le QNN.add QNN.mkPos
    dsimp only
    rw [← Nat.add_mul, Nat.mul_assoc]
    exact Nat.le_refl _

/-- Exact upper bound: for `ρ = p / q < 1`, `∑_{k=1}^{m} ρ^k ≤ ρ / (1 - ρ) = p / (q - p)`. -/
theorem geomSumPos_le_rho_div_one_sub (p q : Nat) (hpq : p < q) (m : Nat) :
    (geomSumPos (QNN.mkPos p q (by omega)) m).le (QNN.mkPos p (q - p) (by omega)) := by
  have h1 := geomSumPos_le_geomNum1 p q (by omega) m
  refine QNN.le_trans h1 ?_
  unfold QNN.le QNN.mkPos
  dsimp only
  have hid := geomNum1_identity p q (by omega) m
  rw [Nat.mul_comm (q - p) (geomNum1 p q m)] at hid
  omega

/-- Bridge: `arithGeomSum (p/q) m ≤ arithGeomNum(p,q,m) / q^m`. -/
theorem arithGeomSum_le_arithGeomNum (p q : Nat) (hq : 0 < q) (m : Nat) :
    (arithGeomSum (QNN.mkPos p q hq) m).le
      (QNN.mkPos (arithGeomNum p q m) (q ^ m) (Nat.pow_pos hq)) := by
  induction m with
  | zero =>
    unfold arithGeomSum arithGeomNum QNN.le QNN.zero QNN.mkPos
    simp
  | succ k ih =>
    have hterm :
        ((QNN.ofNat (k + 1)).mul ((QNN.mkPos p q hq).pow k)).le
          (QNN.mkPos ((k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      have hpd := QNN.pow_num_den (QNN.mkPos p q hq) k
      unfold QNN.le QNN.mul QNN.ofNat
      dsimp only
      rw [hpd.1, hpd.2]
      simp only [QNN.mkPos, Nat.one_mul, Nat.pow_succ]
      have heq : (k + 1) * p ^ k * (q ^ k * q) = (k + 1) * p ^ k * q * q ^ k := by
        rw [Nat.mul_comm (q ^ k) q, ← Nat.mul_assoc]
      rw [heq]
      exact Nat.le_refl _
    have hscale :
        (QNN.mkPos (arithGeomNum p q k) (q ^ k) (Nat.pow_pos hq)).le
          (QNN.mkPos (q * arithGeomNum p q k) (q ^ (k + 1)) (Nat.pow_pos hq)) := by
      unfold QNN.le QNN.mkPos
      dsimp only
      rw [Nat.pow_succ]
      have heq : arithGeomNum p q k * (q ^ k * q) = q * arithGeomNum p q k * q ^ k := by
        rw [Nat.mul_comm (q ^ k) q, ← Nat.mul_assoc, Nat.mul_comm (arithGeomNum p q k) q]
      rw [heq]
      exact Nat.le_refl _
    have hsum := QNN.add_le_add (QNN.le_trans ih hscale) hterm
    refine QNN.le_trans hsum ?_
    change (((QNN.mkPos (q * arithGeomNum p q k) (q ^ (k + 1)) (Nat.pow_pos hq)).add
      (QNN.mkPos ((k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq))).le
      (QNN.mkPos (q * arithGeomNum p q k + (k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos hq)))
    unfold QNN.le QNN.add QNN.mkPos
    dsimp only
    rw [← Nat.add_mul, Nat.mul_assoc]
    exact Nat.le_refl _

/-- Exact Kreiss arithmetico-geometric upper bound:
    for `ρ = p / q < 1`, `∑_{k=1}^{m} k · ρ^{k-1} ≤ 1 / (1 - ρ)^2 = q^2 / (q - p)^2`. -/
theorem arithGeomSum_le_inv_one_sub_sq (p q : Nat) (hpq : p < q) (m : Nat) :
    (arithGeomSum (QNN.mkPos p q (by omega)) m).le
      (QNN.mkPos (q * q) ((q - p) * (q - p)) (Nat.mul_pos (by omega) (by omega))) := by
  have h1 := arithGeomSum_le_arithGeomNum p q (by omega) m
  refine QNN.le_trans h1 ?_
  unfold QNN.le QNN.mkPos
  dsimp only
  have hle := arithGeomNum_le p q (by omega) m
  have hpow : q ^ (m + 2) = q * q * q ^ m := by
    rw [Nat.pow_succ, Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm (q ^ m) (q * q)]
  rw [Nat.mul_comm ((q - p) * (q - p)) (arithGeomNum p q m), hpow] at hle
  exact hle

/-! ============================================================================
    SECTION 2: 2×2 Real Schur Matrices, Normality, Henrici Departure,
               `NormalZeroOvershoot`, and Exact `SchurPowerBound`
    ============================================================================ -/

structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

def Vec2.normSq (v : Vec2) : Int :=
  v.x * v.x + v.y * v.y

theorem Vec2.normSq_nonneg (v : Vec2) : 0 ≤ v.normSq := by
  unfold Vec2.normSq
  have hx := int_sq_nonneg v.x
  have hy := int_sq_nonneg v.y
  omega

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

def Mat2.transpose (M : Mat2) : Mat2 :=
  ⟨M.a, M.c, M.b, M.d⟩

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

def Mat2.sub (A B : Mat2) : Mat2 :=
  ⟨A.a - B.a, A.b - B.b, A.c - B.c, A.d - B.d⟩

def Mat2.add (A B : Mat2) : Mat2 :=
  ⟨A.a + B.a, A.b + B.b, A.c + B.c, A.d + B.d⟩

def Mat2.smul (s : Int) (A : Mat2) : Mat2 :=
  ⟨s * A.a, s * A.b, s * A.c, s * A.d⟩

def Mat2.eye : Mat2 := ⟨1, 0, 0, 1⟩
def Mat2.nilp : Mat2 := ⟨0, 1, 0, 0⟩

def Mat2.frobSq (M : Mat2) : Int :=
  M.a * M.a + M.b * M.b + M.c * M.c + M.d * M.d

/-- Normality predicate: `Mᵀ M = M Mᵀ`. -/
def Mat2.IsNormal (M : Mat2) : Prop :=
  M.transpose.mul M = M.mul M.transpose

/-- Squared Frobenius norm of the normality commutator `‖Mᵀ M - M Mᵀ‖_F²`
    (exact objective minimized by Benchmark 1's Schur/Henrici regularizer). -/
def Mat2.commutatorNormSq (M : Mat2) : Int :=
  ((M.transpose.mul M).sub (M.mul M.transpose)).frobSq

/-- Upper-triangular 2×2 real Schur matrix `[[a, eta], [0, d]]`. -/
structure Schur2 where
  a : Int
  eta : Int
  d : Int
deriving DecidableEq, Repr

def Schur2.toMat2 (T : Schur2) : Mat2 :=
  ⟨T.a, T.eta, 0, T.d⟩

/-- Squared Henrici departure from normality `Δ_F²(T) = ‖T‖_F² - ∑ |λ_i|²`. -/
def Schur2.henriciSq (T : Schur2) : Int :=
  T.toMat2.frobSq - (T.a * T.a + T.d * T.d)

/-- Exact identity: for an upper-triangular 2×2 Schur matrix, squared Henrici
    departure equals the squared off-diagonal shear `η²`. -/
theorem schur2_henrici_eq_shear_sq (T : Schur2) :
    T.henriciSq = T.eta * T.eta := by
  unfold Schur2.henriciSq Schur2.toMat2 Mat2.frobSq
  simp only
  omega

/-- A 2×2 upper-triangular real Schur matrix is normal (`Tᵀ T = T Tᵀ`)
    if and only if its off-diagonal shear vanishes (`η = 0`). -/
theorem schur2_normal_iff_zero_shear (T : Schur2) :
    T.toMat2.IsNormal ↔ T.eta = 0 := by
  unfold Mat2.IsNormal Schur2.toMat2 Mat2.transpose Mat2.mul
  simp only [Mat2.mk.injEq]
  constructor
  · intro ⟨h1, _, _, _⟩
    have hsq : T.eta * T.eta = 0 := by omega
    rcases Int.mul_eq_zero.mp hsq with h0 | h0 <;> exact h0
  · intro h0
    rw [h0]
    refine ⟨by omega, by omega, by omega, by omega⟩

/-- Exact commutator penalty identity:
    `‖Tᵀ T - T Tᵀ‖_F² = 2 η² (η² + (a - d)²)`. -/
theorem schur2_commutator_normSq_exact (T : Schur2) :
    T.toMat2.commutatorNormSq =
      2 * (T.eta * T.eta) * (T.eta * T.eta + (T.a - T.d) * (T.a - T.d)) := by
  unfold Mat2.commutatorNormSq Schur2.toMat2 Mat2.transpose Mat2.mul Mat2.sub Mat2.frobSq
  simp only
  have h11 : T.a * T.a + 0 * 0 - (T.a * T.a + T.eta * T.eta) = -(T.eta * T.eta) := by omega
  have h22 : T.eta * T.eta + T.d * T.d - (0 * 0 + T.d * T.d) = T.eta * T.eta := by omega
  have h12 : T.a * T.eta + 0 * T.d - (T.a * 0 + T.eta * T.d) = (T.a - T.d) * T.eta := by
    rw [Int.sub_mul, Int.mul_comm T.eta T.d]
    omega
  have h21 : T.eta * T.a + T.d * 0 - (0 * T.a + T.d * T.eta) = (T.a - T.d) * T.eta := by
    rw [Int.sub_mul, Int.mul_comm T.eta T.a]
    omega
  rw [h11, h12, h21, h22, Int.neg_mul_neg]
  have hp : ((T.a - T.d) * T.eta) * ((T.a - T.d) * T.eta) =
      ((T.a - T.d) * (T.a - T.d)) * (T.eta * T.eta) := int_mul_pair_comm (T.a - T.d) T.eta
  rw [hp, Int.mul_add, Int.mul_comm ((T.a - T.d) * (T.a - T.d)) (T.eta * T.eta)]
  have h2a : 2 * (T.eta * T.eta) * (T.eta * T.eta) =
      (T.eta * T.eta) * (T.eta * T.eta) + (T.eta * T.eta) * (T.eta * T.eta) := by
    rw [Int.mul_assoc]
    omega
  have h2b : 2 * (T.eta * T.eta) * ((T.a - T.d) * (T.a - T.d)) =
      (T.eta * T.eta) * ((T.a - T.d) * (T.a - T.d)) +
        (T.eta * T.eta) * ((T.a - T.d) * (T.a - T.d)) := by
    rw [Int.mul_assoc]
    omega
  rw [h2a, h2b]
  omega

/-- The commutator regularizer vanishes if and only if Schur shear vanishes (`η = 0`). -/
theorem schur2_commutator_zero_iff_zero_shear (T : Schur2) :
    T.toMat2.commutatorNormSq = 0 ↔ T.eta = 0 := by
  rw [schur2_commutator_normSq_exact]
  constructor
  · intro h
    have hsq1 := int_sq_nonneg T.eta
    have hsq2 := int_sq_nonneg (T.a - T.d)
    rcases Int.mul_eq_zero.mp h with hleft | hright
    · rcases Int.mul_eq_zero.mp hleft with h2 | he2
      · omega
      · rcases Int.mul_eq_zero.mp he2 with h0 | h0 <;> exact h0
    · have he2 : T.eta * T.eta = 0 := by omega
      rcases Int.mul_eq_zero.mp he2 with h0 | h0 <;> exact h0
  · intro h0
    rw [h0]
    simp

/-- Off-diagonal geometric convolution `∑_{j=0}^{t-1} a^j d^{t-1-j}` for `Schur2` powers. -/
def Schur2.offDiagSum (a d : Int) : Nat → Int
  | 0 => 0
  | t + 1 => a * Schur2.offDiagSum a d t + d ^ t

/-- Exact `t`-step trajectory of an arbitrary 2×2 upper-triangular Schur matrix. -/
theorem schur2_iter_exact (T : Schur2) (v : Vec2) :
    ∀ t : Nat,
      T.toMat2.iter t v =
        ⟨T.a ^ t * v.x + T.eta * Schur2.offDiagSum T.a T.d t * v.y, T.d ^ t * v.y⟩ := by
  intro t
  induction t with
  | zero =>
    simp [Mat2.iter, Schur2.offDiagSum]
  | succ k ih =>
    simp only [Mat2.iter]
    rw [ih]
    unfold Schur2.toMat2 Mat2.apply
    simp only [Schur2.offDiagSum, Vec2.mk.injEq]
    constructor
    · rw [Int.mul_add, Int.pow_succ T.a k, Int.mul_comm (T.a ^ k) T.a]
      have hx1 : T.a * (T.a ^ k * v.x) = T.a * T.a ^ k * v.x := (Int.mul_assoc _ _ _).symm
      have hx2 :
          T.a * (T.eta * Schur2.offDiagSum T.a T.d k * v.y) + T.eta * (T.d ^ k * v.y) =
            T.eta * (T.a * Schur2.offDiagSum T.a T.d k + T.d ^ k) * v.y := by
        rw [Int.mul_add, Int.add_mul]
        congr 1
        · calc
            T.a * (T.eta * Schur2.offDiagSum T.a T.d k * v.y)
                = (T.a * (T.eta * Schur2.offDiagSum T.a T.d k)) * v.y := (Int.mul_assoc _ _ _).symm
            _ = (T.eta * (T.a * Schur2.offDiagSum T.a T.d k)) * v.y := by
                  congr 1
                  rw [← Int.mul_assoc T.a T.eta, Int.mul_comm T.a T.eta, Int.mul_assoc]
        · exact (Int.mul_assoc T.eta (T.d ^ k) v.y).symm
      rw [hx1, Int.add_assoc, hx2]
    · rw [Int.pow_succ T.d k, Int.mul_comm (T.d ^ k) T.d, ← Int.mul_assoc]
      omega

/-- Exact nilpotent decomposition `J = λI + ηN` (`N² = 0`) and exact matrix power formula. -/
theorem jordan2_nilpotent_sq_zero :
    Mat2.nilp.mul Mat2.nilp = ⟨0, 0, 0, 0⟩ := by
  decide

theorem jordan2_offDiagSum_eq (lam : Int) :
    ∀ t : Nat, Schur2.offDiagSum lam lam t = (t : Int) * lam ^ (t - 1) := by
  intro t
  induction t with
  | zero =>
    simp [Schur2.offDiagSum]
  | succ k ih =>
    simp only [Schur2.offDiagSum]
    rw [ih]
    cases k with
    | zero =>
      simp
    | succ m =>
      have hm1 : m + 1 - 1 = m := by omega
      have hm2 : m + 1 + 1 - 1 = m + 1 := by omega
      rw [hm1, hm2]
      have hcast : ((m + 1 + 1 : Nat) : Int) = ((m + 1 : Nat) : Int) + 1 := Int.natCast_succ (m + 1)
      rw [hcast, Int.add_mul, Int.one_mul, Int.pow_succ lam m]
      have hterm : lam * (((m + 1 : Nat) : Int) * lam ^ m) =
          ((m + 1 : Nat) : Int) * (lam ^ m * lam) := by
        rw [Int.mul_comm lam (((m + 1 : Nat) : Int) * lam ^ m), Int.mul_assoc]
      rw [hterm]

/-- Exact trajectory of a Jordan block `J = λI + ηN`:
    `J^t (x, y) = (λ^t x + t λ^{t-1} η y, λ^t y)`. -/
theorem jordan2_iter_exact (lam eta : Int) (v : Vec2) (t : Nat) :
    (Schur2.mk lam eta lam).toMat2.iter t v =
      ⟨lam ^ t * v.x + (t : Int) * lam ^ (t - 1) * eta * v.y, lam ^ t * v.y⟩ := by
  rw [schur2_iter_exact, jordan2_offDiagSum_eq]
  simp only [Vec2.mk.injEq, and_true]
  rw [Int.mul_comm eta ((t : Int) * lam ^ (t - 1))]

/-- Bound on off-diagonal Schur convolution: `|offDiagSum a d t| ≤ t · ρ^{t-1}`
    whenever `|a| ≤ ρ` and `|d| ≤ ρ`. -/
theorem schur2_offDiagSum_abs_le {a d rho : Int} (hrho : 0 ≤ rho)
    (ha1 : -rho ≤ a) (ha2 : a ≤ rho) (hd1 : -rho ≤ d) (hd2 : d ≤ rho) :
    ∀ t : Nat,
      -((t : Int) * rho ^ (t - 1)) ≤ Schur2.offDiagSum a d t ∧
        Schur2.offDiagSum a d t ≤ (t : Int) * rho ^ (t - 1) := by
  intro t
  induction t with
  | zero =>
    simp [Schur2.offDiagSum]
  | succ k ih =>
    simp only [Schur2.offDiagSum]
    have hdk := int_pow_abs_le hrho hd1 hd2 k
    cases k with
    | zero =>
      simp only [Nat.zero_add, Nat.sub_self, Int.pow_zero, Int.natCast_one, Int.mul_one]
      have h0 : Schur2.offDiagSum a d 0 = 0 := rfl
      rw [h0]
      omega
    | succ m =>
      have hm1 : m + 1 - 1 = m := by omega
      have hm2 : m + 1 + 1 - 1 = m + 1 := by omega
      rw [hm1] at ih
      rw [hm2]
      have hkm_nn : 0 ≤ ((m + 1 : Nat) : Int) * rho ^ m :=
        Int.mul_nonneg (by omega) (Int.pow_nonneg hrho)
      have hprod := int_mul_abs_le_mul hrho hkm_nn ha1 ha2 ih.1 ih.2
      have hrho_mul : rho * (((m + 1 : Nat) : Int) * rho ^ m) =
          ((m + 1 : Nat) : Int) * rho ^ (m + 1) := by
        rw [Int.pow_succ rho m, Int.mul_comm rho (((m + 1 : Nat) : Int) * rho ^ m), Int.mul_assoc]
      have hcast : ((m + 1 + 1 : Nat) : Int) * rho ^ (m + 1) =
          ((m + 1 : Nat) : Int) * rho ^ (m + 1) + rho ^ (m + 1) := by
        have hc : ((m + 1 + 1 : Nat) : Int) = ((m + 1 : Nat) : Int) + 1 := Int.natCast_succ (m + 1)
        rw [hc, Int.add_mul, Int.one_mul]
      rw [hrho_mul] at hprod
      rw [hcast]
      omega

/-- **NormalZeroOvershoot** (Schur diagonal): when Schur shear vanishes (`T.eta = 0`)
    and `|T.a| ≤ ρ`, `|T.d| ≤ ρ`, the `t`-step squared norm contracts monotonically with
    zero transient overshoot: `‖T^t v‖² ≤ (ρ²)^t ‖v‖²`. -/
structure NormalZeroOvershoot (T : Schur2) (rho : Int) : Prop where
  rho_nonneg : 0 ≤ rho
  zero_shear : T.eta = 0
  diag_a_le : -rho ≤ T.a ∧ T.a ≤ rho
  diag_d_le : -rho ≤ T.d ∧ T.d ≤ rho

theorem normal_zero_overshoot_bound {T : Schur2} {rho : Int}
    (h : NormalZeroOvershoot T rho) (v : Vec2) (t : Nat) :
    (T.toMat2.iter t v).normSq ≤ (rho * rho) ^ t * v.normSq := by
  rw [schur2_iter_exact, h.zero_shear]
  unfold Vec2.normSq
  simp only [Int.zero_mul, Int.add_zero]
  have ha := int_pow_abs_le h.rho_nonneg h.diag_a_le.1 h.diag_a_le.2 t
  have hd := int_pow_abs_le h.rho_nonneg h.diag_d_le.1 h.diag_d_le.2 t
  have ha2 : (T.a ^ t) * (T.a ^ t) ≤ (rho ^ t) * (rho ^ t) :=
    int_sq_le_sq_of_abs_le (Int.pow_nonneg h.rho_nonneg) ha.1 ha.2
  have hd2 : (T.d ^ t) * (T.d ^ t) ≤ (rho ^ t) * (rho ^ t) :=
    int_sq_le_sq_of_abs_le (Int.pow_nonneg h.rho_nonneg) hd.1 hd.2
  have hrpow : ∀ n : Nat, (rho ^ n) * (rho ^ n) = (rho * rho) ^ n := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [Int.pow_succ rho k, Int.pow_succ (rho * rho) k, int_mul_pair_comm (rho ^ k) rho, ih]
  rw [hrpow t] at ha2 hd2
  rw [int_mul_pair_comm (T.a ^ t) v.x, int_mul_pair_comm (T.d ^ t) v.y]
  have hx := Int.mul_le_mul_of_nonneg_right ha2 (int_sq_nonneg v.x)
  have hy := Int.mul_le_mul_of_nonneg_right hd2 (int_sq_nonneg v.y)
  rw [Int.mul_add]
  omega

/-- **SchurPowerBound**: exact operator 2-norm bound for ANY 2×2 upper-triangular
    Schur matrix `T = [[a, η], [0, d]]` with `|a|, |d| ≤ ρ` and `|η| ≤ η_max`:
    `‖T^t v‖² ≤ (ρ^t + t · ρ^{t-1} · η_max)² · ‖v‖²` for all `t ≥ 1` and all `v ∈ ℤ²`. -/
structure SchurPowerBound (T : Schur2) (rho etaMax : Int) : Prop where
  rho_nonneg : 0 ≤ rho
  eta_nonneg : 0 ≤ etaMax
  diag_a_le : -rho ≤ T.a ∧ T.a ≤ rho
  diag_d_le : -rho ≤ T.d ∧ T.d ≤ rho
  shear_le : -etaMax ≤ T.eta ∧ T.eta ≤ etaMax

theorem schur_power_normSq_bound {T : Schur2} {rho etaMax : Int}
    (h : SchurPowerBound T rho etaMax) (v : Vec2) (t : Nat) :
    (T.toMat2.iter t v).normSq ≤
      (rho ^ t + (t : Int) * rho ^ (t - 1) * etaMax) *
        (rho ^ t + (t : Int) * rho ^ (t - 1) * etaMax) * v.normSq := by
  rw [schur2_iter_exact]
  unfold Vec2.normSq
  simp only
  let A : Int := rho ^ t
  let B : Int := (t : Int) * rho ^ (t - 1) * etaMax
  have hA_nn : 0 ≤ A := Int.pow_nonneg h.rho_nonneg
  have hB_nn : 0 ≤ B :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.pow_nonneg h.rho_nonneg)) h.eta_nonneg
  have ha := int_pow_abs_le h.rho_nonneg h.diag_a_le.1 h.diag_a_le.2 t
  have hd := int_pow_abs_le h.rho_nonneg h.diag_d_le.1 h.diag_d_le.2 t
  have hoff := schur2_offDiagSum_abs_le h.rho_nonneg h.diag_a_le.1 h.diag_a_le.2
    h.diag_d_le.1 h.diag_d_le.2 t
  let cOff : Int := T.eta * Schur2.offDiagSum T.a T.d t
  have hcOff : -B ≤ cOff ∧ cOff ≤ B := by
    have htr : 0 ≤ (t : Int) * rho ^ (t - 1) :=
      Int.mul_nonneg (by omega) (Int.pow_nonneg h.rho_nonneg)
    have hp := int_mul_abs_le_mul h.eta_nonneg htr h.shear_le.1 h.shear_le.2 hoff.1 hoff.2
    have hcomm : etaMax * ((t : Int) * rho ^ (t - 1)) = B := by
      dsimp only [B]
      exact Int.mul_comm etaMax ((t : Int) * rho ^ (t - 1))
    rw [hcomm] at hp
    exact hp
  have ha2 : (T.a ^ t) * (T.a ^ t) ≤ A * A := int_sq_le_sq_of_abs_le hA_nn ha.1 ha.2
  have hd2 : (T.d ^ t) * (T.d ^ t) ≤ A * A := int_sq_le_sq_of_abs_le hA_nn hd.1 hd.2
  have hc2 : cOff * cOff ≤ B * B := int_sq_le_sq_of_abs_le hB_nn hcOff.1 hcOff.2
  -- Expand LHS: (a^t x + cOff y)^2 + (d^t y)^2
  have hlhs_exp :
      (T.a ^ t * v.x + cOff * v.y) * (T.a ^ t * v.x + cOff * v.y) +
        (T.d ^ t * v.y) * (T.d ^ t * v.y) =
      (T.a ^ t * T.a ^ t) * (v.x * v.x) +
        2 * ((T.a ^ t * cOff) * (v.x * v.y)) +
        (cOff * cOff) * (v.y * v.y) +
        (T.d ^ t * T.d ^ t) * (v.y * v.y) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add,
        int_mul_pair_comm (T.a ^ t) v.x,
        int_mul_pair_comm cOff v.y,
        int_mul_pair_comm (T.d ^ t) v.y]
    have hcross1 : (T.a ^ t * v.x) * (cOff * v.y) = (T.a ^ t * cOff) * (v.x * v.y) := by
      calc
        (T.a ^ t * v.x) * (cOff * v.y)
            = T.a ^ t * (v.x * (cOff * v.y)) := Int.mul_assoc _ _ _
        _ = T.a ^ t * ((cOff * v.x) * v.y) := by
              rw [← Int.mul_assoc v.x cOff v.y, Int.mul_comm v.x cOff]
        _ = T.a ^ t * (cOff * (v.x * v.y)) := by rw [Int.mul_assoc cOff v.x v.y]
        _ = (T.a ^ t * cOff) * (v.x * v.y) := (Int.mul_assoc _ _ _).symm
    have hcross2 : (cOff * v.y) * (T.a ^ t * v.x) = (T.a ^ t * cOff) * (v.x * v.y) := by
      rw [Int.mul_comm (cOff * v.y) (T.a ^ t * v.x), hcross1]
    rw [hcross1, hcross2]
    omega
  -- Bound cross term: 2 * ((a^t * cOff) * (x * y)) ≤ 2 * (A * B) * (x^2 + y^2)
  have hcross_bound :
      2 * ((T.a ^ t * cOff) * (v.x * v.y)) ≤ 2 * (A * B) * (v.x * v.x + v.y * v.y) := by
    have hac := int_mul_abs_le_mul hA_nn hB_nn ha.1 ha.2 hcOff.1 hcOff.2
    have hxy := int_two_mul_le_sum_sq v.x v.y
    have hnorm_nn : 0 ≤ v.x * v.x + v.y * v.y := by
      have hx := int_sq_nonneg v.x
      have hy := int_sq_nonneg v.y
      omega
    have hprod := int_mul_abs_le_mul (Int.mul_nonneg hA_nn hB_nn) hnorm_nn
      hac.1 hac.2 hxy.2 hxy.1
    have hrew : (T.a ^ t * cOff) * (2 * (v.x * v.y)) =
        2 * ((T.a ^ t * cOff) * (v.x * v.y)) := by
      rw [← Int.mul_assoc, Int.mul_comm (T.a ^ t * cOff) 2, Int.mul_assoc]
    have hAB_norm : 0 ≤ (A * B) * (v.x * v.x + v.y * v.y) :=
      Int.mul_nonneg (Int.mul_nonneg hA_nn hB_nn) hnorm_nn
    have h2AB : 2 * (A * B) * (v.x * v.x + v.y * v.y) =
        (A * B) * (v.x * v.x + v.y * v.y) + (A * B) * (v.x * v.x + v.y * v.y) := by
      rw [Int.mul_assoc]
      omega
    omega
  -- Expand RHS: (A + B)^2 (x^2 + y^2)
  have hrhs_exp :
      (A + B) * (A + B) * (v.x * v.x + v.y * v.y) =
      (A * A) * (v.x * v.x) + (A * A) * (v.y * v.y) +
        2 * (A * B) * (v.x * v.x + v.y * v.y) +
        (B * B) * (v.x * v.x) + (B * B) * (v.y * v.y) := by
    have hab : (A + B) * (A + B) = A * A + 2 * (A * B) + B * B := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm B A]
      omega
    rw [hab, Int.add_mul, Int.add_mul, Int.mul_add (A * A), Int.mul_add (B * B)]
    omega
  have h1 := Int.mul_le_mul_of_nonneg_right ha2 (int_sq_nonneg v.x)
  have h2 := Int.mul_le_mul_of_nonneg_right hd2 (int_sq_nonneg v.y)
  have h3 := Int.mul_le_mul_of_nonneg_right hc2 (int_sq_nonneg v.y)
  have h4 : 0 ≤ (B * B) * (v.x * v.x) := Int.mul_nonneg (int_sq_nonneg B) (int_sq_nonneg v.x)
  change (T.a ^ t * v.x + cOff * v.y) * (T.a ^ t * v.x + cOff * v.y) +
      (T.d ^ t * v.y) * (T.d ^ t * v.y) ≤
    (A + B) * (A + B) * (v.x * v.x + v.y * v.y)
  rw [hlhs_exp, hrhs_exp]
  omega

/-- Specialization of `SchurPowerBound` to a Jordan block `J = λI + ηN` (`|λ| ≤ ρ`, `0 ≤ η`):
    `‖J^t v‖² ≤ (ρ^t + t · ρ^{t-1} · η)² · ‖v‖²`. -/
theorem jordan_power_normSq_bound (lam rho eta : Int) (hrho : 0 ≤ rho) (heta : 0 ≤ eta)
    (hlam1 : -rho ≤ lam) (hlam2 : lam ≤ rho) (v : Vec2) (t : Nat) :
    ((Schur2.mk lam eta lam).toMat2.iter t v).normSq ≤
      (rho ^ t + (t : Int) * rho ^ (t - 1) * eta) *
        (rho ^ t + (t : Int) * rho ^ (t - 1) * eta) * v.normSq := by
  have hsp : SchurPowerBound (Schur2.mk lam eta lam) rho eta :=
    ⟨hrho, heta, ⟨hlam1, hlam2⟩, ⟨hlam1, hlam2⟩, ⟨by dsimp only; omega, Int.le_refl eta⟩⟩
  exact schur_power_normSq_bound hsp v t

/-! ============================================================================
    SECTION 3: Certified Early-Exit Gates (`KreissEarlyExitGate`) &
               Jordan Failure of Naive Normal Certificates
    ============================================================================ -/

/-- Exact nonnegative-rational metric space abstraction for iterative trajectories. -/
class MetricSpaceQ (S : Type) where
  dist : S → S → QNN
  dist_self : ∀ x, dist x x = QNN.zero
  dist_symm : ∀ x y, (dist x y).le (dist y x)
  dist_triangle : ∀ x y z, (dist x z).le ((dist x y).add (dist y z))

/-- Multi-step triangle inequality along a discrete trajectory `x : Nat → S`:
    `dist(x(t0 + 1), x(t0 + 1 + m)) ≤ ∑_{k=0}^{m-1} dist(x(t0 + 1 + k), x(t0 + 2 + k))`. -/
theorem traj_dist_le_step_sum {S : Type} [MetricSpaceQ S]
    (x : Nat → S) (t0 : Nat) :
    ∀ m : Nat,
      (MetricSpaceQ.dist (x (t0 + 1)) (x (t0 + 1 + m))).le
        (qnnSum (fun k => MetricSpaceQ.dist (x (t0 + 1 + k)) (x (t0 + 2 + k))) m) := by
  intro m
  induction m with
  | zero =>
    simp only [Nat.add_zero, MetricSpaceQ.dist_self, qnnSum]
    exact QNN.le_refl _
  | succ k ih =>
    have htri := MetricSpaceQ.dist_triangle
      (x (t0 + 1)) (x (t0 + 1 + k)) (x (t0 + 1 + (k + 1)))
    have hidx : t0 + 1 + (k + 1) = t0 + 2 + k := by omega
    rw [hidx] at htri ⊢
    exact QNN.le_trans htri (QNN.add_le_add ih (QNN.le_refl _))

/-- Sum monotonicity in `QNN`. -/
theorem qnnSum_mono {f g : Nat → QNN} (h : ∀ k, (f k).le (g k)) :
    ∀ m : Nat, (qnnSum f m).le (qnnSum g m) := by
  intro m
  induction m with
  | zero => exact QNN.le_refl _
  | succ k ih => exact QNN.add_le_add ih (h k)

/-- Factor a constant multiplier `δ` out of a finite `QNN` sum. -/
theorem qnnSum_mul_right_le (f : Nat → QNN) (delta : QNN) :
    ∀ m : Nat, (qnnSum (fun k => (f k).mul delta) m).le ((qnnSum f m).mul delta) := by
  intro m
  induction m with
  | zero =>
    unfold qnnSum QNN.le QNN.mul QNN.zero
    simp
  | succ k ih =>
    simp only [qnnSum]
    exact QNN.le_trans (QNN.add_le_add ih (QNN.le_refl _)) (QNN.add_mul_right_le _ _ _)

/-- Bridge between `qnnSum (fun k => r^(k+1))` and `geomSumPos r`. -/
theorem qnnSum_pow_succ_le_geomSumPos (r : QNN) :
    ∀ m : Nat, (qnnSum (fun k => r.pow (k + 1)) m).le (geomSumPos r m) := by
  intro m
  induction m with
  | zero => exact QNN.le_refl _
  | succ k ih => exact QNN.add_le_add ih (QNN.le_refl _)

/-- Normal monotone contraction early-exit certificate:
    If stopping at `t0` observes residual `dist(x_{t0}, x_{t0+1}) ≤ δ` and every
    subsequent step contracts monotonically with rate `ρ = p/q < 1` (zero transient
    overshoot!), then:
    (1) the step upper bounds are strictly non-increasing (`ρ^{k+1} δ ≤ ρ^k δ`), and
    (2) for EVERY horizon `H ≥ 1`, returning `x_{t0+1}` certifies terminal error
        `dist(x_{t0+1}, x_{t0+H}) ≤ (ρ / (1 - ρ)) · δ`. -/
theorem normal_step_bound_monotone (p q : Nat) (hpq : p < q) (delta : QNN) (k : Nat) :
    (((QNN.mkPos p q (by omega)).pow (k + 1)).mul delta).le
      (((QNN.mkPos p q (by omega)).pow k).mul delta) := by
  apply QNN.mul_le_mul _ (QNN.le_refl _)
  let r : QNN := QNN.mkPos p q (by omega)
  change (r.pow (k + 1)).le (r.pow k)
  change ((r.pow k).mul r).le (r.pow k)
  unfold QNN.le QNN.mul
  dsimp only
  have hrp : r.num = p := rfl
  have hrq : r.den = q := rfl
  rw [hrp, hrq]
  have h1 : (r.pow k).num * p * (r.pow k).den ≤ (r.pow k).num * q * (r.pow k).den :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (by omega))
  have h2 : (r.pow k).num * ((r.pow k).den * q) = (r.pow k).num * q * (r.pow k).den := by
    rw [Nat.mul_comm (r.pow k).den q, ← Nat.mul_assoc]
  rw [h2]
  exact h1

/-- **Main Normal Early-Exit Soundness Theorem (`normal_monotone_early_exit_sound`)**:
    Under a normal contraction (`ρ = p/q < 1`, zero off-diagonal Schur shear),
    stopping at step `t0` when `dist(x_{t0}, x_{t0+1}) ≤ δ` certifies terminal error
    `dist(x_{t0+1}, x_{t0+H}) ≤ (p / (q - p)) · δ = (ρ / (1 - ρ)) · δ` for EVERY `H ≥ 1`. -/
theorem normal_monotone_early_exit_sound {S : Type} [MetricSpaceQ S]
    (x : Nat → S) (t0 p q : Nat) (hpq : p < q) (delta : QNN)
    (hres : (MetricSpaceQ.dist (x t0) (x (t0 + 1))).le delta)
    (hnormal : ∀ k : Nat,
      (MetricSpaceQ.dist (x (t0 + 1 + k)) (x (t0 + 2 + k))).le
        (((QNN.mkPos p q (by omega)).pow (k + 1)).mul
          (MetricSpaceQ.dist (x t0) (x (t0 + 1)))))
    (H : Nat) (hH : 1 ≤ H) :
    (MetricSpaceQ.dist (x (t0 + 1)) (x (t0 + H))).le
      ((QNN.mkPos p (q - p) (by omega)).mul delta) := by
  let m : Nat := H - 1
  have hHm : t0 + H = t0 + 1 + m := by omega
  rw [hHm]
  let rho : QNN := QNN.mkPos p q (by omega)
  have h1 := traj_dist_le_step_sum x t0 m
  have h2 : (qnnSum (fun k => MetricSpaceQ.dist (x (t0 + 1 + k)) (x (t0 + 2 + k))) m).le
      (qnnSum (fun k => (rho.pow (k + 1)).mul delta) m) := by
    apply qnnSum_mono
    intro k
    exact QNN.le_trans (hnormal k) (QNN.mul_le_mul (QNN.le_refl _) hres)
  have h3 := qnnSum_mul_right_le (fun k => rho.pow (k + 1)) delta m
  have h4 := QNN.mul_le_mul (qnnSum_pow_succ_le_geomSumPos rho m) (QNN.le_refl delta)
  have h5 := QNN.mul_le_mul (geomSumPos_le_rho_div_one_sub p q hpq m) (QNN.le_refl delta)
  exact QNN.le_trans h1 (QNN.le_trans h2 (QNN.le_trans h3 (QNN.le_trans h4 h5)))

/-- Companion bound measured from `x_{t0}` itself:
    `dist(x_{t0}, x_{t0+H}) ≤ (1 / (1 - ρ)) · δ = (q / (q - p)) · δ`. -/
theorem normal_monotone_early_exit_from_t0 {S : Type} [MetricSpaceQ S]
    (x : Nat → S) (t0 p q : Nat) (hpq : p < q) (delta : QNN)
    (hres : (MetricSpaceQ.dist (x t0) (x (t0 + 1))).le delta)
    (hnormal : ∀ k : Nat,
      (MetricSpaceQ.dist (x (t0 + 1 + k)) (x (t0 + 2 + k))).le
        (((QNN.mkPos p q (by omega)).pow (k + 1)).mul
          (MetricSpaceQ.dist (x t0) (x (t0 + 1)))))
    (H : Nat) (hH : 1 ≤ H) :
    (MetricSpaceQ.dist (x t0) (x (t0 + H))).le
      ((QNN.mkPos q (q - p) (by omega)).mul delta) := by
  have htri := MetricSpaceQ.dist_triangle (x t0) (x (t0 + 1)) (x (t0 + H))
  have htail := normal_monotone_early_exit_sound x t0 p q hpq delta hres hnormal H hH
  have hadd := QNN.add_le_add (QNN.le_trans hres (QNN.le_one_mul delta)) htail
  have hdist := QNN.add_mul_right_le QNN.one (QNN.mkPos p (q - p) (by omega)) delta
  have hcoeff : (QNN.one.add (QNN.mkPos p (q - p) (by omega))).le
      (QNN.mkPos q (q - p) (by omega)) := by
    unfold QNN.le QNN.add QNN.one QNN.mkPos
    dsimp only
    have hqp : (q - p) + p = q := Nat.sub_add_cancel (by omega)
    rw [Nat.one_mul, Nat.mul_one, hqp]
    exact Nat.le_refl _
  exact QNN.le_trans htri
    (QNN.le_trans hadd (QNN.le_trans hdist (QNN.mul_le_mul hcoeff (QNN.le_refl delta))))

/-- **KreissEarlyExitGate**: Shear-corrected certified early-exit gate for
    non-normal Schur operators with spectral radius `ρ = p / q < 1` and
    off-diagonal Schur norm `η = e / q`.
    Certifies terminal error `≤ (ρ / (1 - ρ) + η / (1 - ρ)²) · δ`. -/
structure KreissEarlyExitGate where
  p : Nat
  e : Nat
  q : Nat
  contracting : p < q

def KreissEarlyExitGate.rho (g : KreissEarlyExitGate) : QNN :=
  QNN.mkPos g.p g.q (by have := g.contracting; omega)

def KreissEarlyExitGate.eta (g : KreissEarlyExitGate) : QNN :=
  QNN.mkPos g.e g.q (by have := g.contracting; omega)

/-- Exact shear-corrected per-step amplification factor at offset `k ≥ 1`:
    `ρ^k + k · ρ^{k-1} · η` (indexed by `j = k - 1` so `k = j + 1`). -/
def KreissEarlyExitGate.stepFactor (g : KreissEarlyExitGate) (j : Nat) : QNN :=
  (g.rho.pow (j + 1)).add (((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta)

/-- Closed-form shear-corrected terminal error multiplier:
    `ρ / (1 - ρ) + η / (1 - ρ)² = p/(q-p) + (e·q)/(q-p)²`. -/
def KreissEarlyExitGate.certMultiplier (g : KreissEarlyExitGate) : QNN :=
  (QNN.mkPos g.p (g.q - g.p) (by have := g.contracting; omega)).add
    (QNN.mkPos (g.e * g.q) ((g.q - g.p) * (g.q - g.p))
      (Nat.mul_pos (by have := g.contracting; omega) (by have := g.contracting; omega)))

/-- Helper: splitting `qnnSum (fun j => f j + g j)` into `qnnSum f + qnnSum g`. -/
private theorem qnnSum_add_le (f h : Nat → QNN) :
    ∀ m : Nat, (qnnSum (fun j => (f j).add (h j)) m).le ((qnnSum f m).add (qnnSum h m)) := by
  intro m
  induction m with
  | zero =>
    unfold qnnSum QNN.le QNN.add QNN.zero
    simp
  | succ k ih =>
    simp only [qnnSum]
    have h1 := QNN.add_le_add ih (QNN.le_refl ((f k).add (h k)))
    refine QNN.le_trans h1 ?_
    -- ((A + B) + (C + D)) ≤ ((A + C) + (B + D))
    let A := qnnSum f k
    let B := qnnSum h k
    let C := f k
    let D := h k
    change ((A.add B).add (C.add D)).le ((A.add C).add (B.add D))
    unfold QNN.le QNN.add
    dsimp only
    -- Both sides equal the exact same expanded integer expression; prove via Int/Nat ring rearrangement.
    have hlhs :
        ((A.num * B.den + B.num * A.den) * (C.den * D.den) +
            (C.num * D.den + D.num * C.den) * (A.den * B.den)) *
          (A.den * C.den * (B.den * D.den)) =
        ((A.num * C.den + C.num * A.den) * (B.den * D.den) +
            (B.num * D.den + D.num * B.den) * (A.den * C.den)) *
          (A.den * B.den * (C.den * D.den)) := by
      have hden : A.den * C.den * (B.den * D.den) = A.den * B.den * (C.den * D.den) := by
        calc
          A.den * C.den * (B.den * D.den)
              = A.den * (C.den * (B.den * D.den)) := Nat.mul_assoc _ _ _
          _ = A.den * ((B.den * C.den) * D.den) := by
                rw [← Nat.mul_assoc C.den B.den D.den, Nat.mul_comm C.den B.den]
          _ = A.den * (B.den * (C.den * D.den)) := by rw [Nat.mul_assoc B.den C.den D.den]
          _ = A.den * B.den * (C.den * D.den) := (Nat.mul_assoc _ _ _).symm
      rw [hden]
      congr 1
      rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul]
      have t1 : A.num * B.den * (C.den * D.den) = A.num * C.den * (B.den * D.den) := by
        calc
          A.num * B.den * (C.den * D.den)
              = A.num * (B.den * (C.den * D.den)) := Nat.mul_assoc _ _ _
          _ = A.num * ((C.den * B.den) * D.den) := by
                rw [← Nat.mul_assoc B.den C.den D.den, Nat.mul_comm B.den C.den]
          _ = A.num * (C.den * (B.den * D.den)) := by rw [Nat.mul_assoc C.den B.den D.den]
          _ = A.num * C.den * (B.den * D.den) := (Nat.mul_assoc _ _ _).symm
      have t2 : B.num * A.den * (C.den * D.den) = B.num * D.den * (A.den * C.den) := by
        calc
          B.num * A.den * (C.den * D.den)
              = B.num * (A.den * (C.den * D.den)) := Nat.mul_assoc _ _ _
          _ = B.num * ((A.den * C.den) * D.den) := by rw [← Nat.mul_assoc A.den C.den D.den]
          _ = B.num * (D.den * (A.den * C.den)) := by rw [Nat.mul_comm (A.den * C.den) D.den]
          _ = B.num * D.den * (A.den * C.den) := (Nat.mul_assoc _ _ _).symm
      have t3 : C.num * D.den * (A.den * B.den) = C.num * A.den * (B.den * D.den) := by
        calc
          C.num * D.den * (A.den * B.den)
              = C.num * (D.den * (A.den * B.den)) := Nat.mul_assoc _ _ _
          _ = C.num * ((A.den * D.den) * B.den) := by
                rw [← Nat.mul_assoc D.den A.den B.den, Nat.mul_comm D.den A.den]
          _ = C.num * (A.den * (B.den * D.den)) := by
                rw [Nat.mul_assoc A.den D.den B.den, Nat.mul_comm D.den B.den]
          _ = C.num * A.den * (B.den * D.den) := (Nat.mul_assoc _ _ _).symm
      have t4 : D.num * C.den * (A.den * B.den) = D.num * B.den * (A.den * C.den) := by
        calc
          D.num * C.den * (A.den * B.den)
              = D.num * (C.den * (A.den * B.den)) := Nat.mul_assoc _ _ _
          _ = D.num * ((C.den * A.den) * B.den) := by rw [← Nat.mul_assoc C.den A.den B.den]
          _ = D.num * (B.den * (A.den * C.den)) := by
                rw [Nat.mul_comm C.den A.den, Nat.mul_comm (A.den * C.den) B.den]
          _ = D.num * B.den * (A.den * C.den) := (Nat.mul_assoc _ _ _).symm
      rw [t1, t2, t3, t4]
      omega
    rw [hlhs]
    exact Nat.le_refl _

/-- Bridge: `qnnSum (fun j => (j+1) * ρ^j) m ≤ arithGeomSum ρ m`. -/
private theorem qnnSum_arithGeom_le (r : QNN) :
    ∀ m : Nat,
      (qnnSum (fun j => (QNN.ofNat (j + 1)).mul (r.pow j)) m).le (arithGeomSum r m) := by
  intro m
  induction m with
  | zero => exact QNN.le_refl _
  | succ k ih => exact QNN.add_le_add ih (QNN.le_refl _)

/-- **Main Shear-Corrected Certified Early-Exit Theorem (`schur_corrected_early_exit_sound`)**:
    For ANY non-normal Schur operator with spectral radius `ρ = p/q < 1` and
    off-diagonal Schur norm `η = e/q`, if step increments obey the Schur power bound
    `dist(x_{t0+k}, x_{t0+k+1}) ≤ (ρ^k + k · ρ^{k-1} · η) · dist(x_{t0}, x_{t0+1})`
    and stopping at `t0` observes `dist(x_{t0}, x_{t0+1}) ≤ δ`, then for EVERY
    horizon `H ≥ 1`:
      `dist(x_{t0+1}, x_{t0+H}) ≤ (ρ / (1 - ρ) + η / (1 - ρ)²) · δ`. -/
theorem schur_corrected_early_exit_sound {S : Type} [MetricSpaceQ S]
    (g : KreissEarlyExitGate) (x : Nat → S) (t0 : Nat) (delta : QNN)
    (hres : (MetricSpaceQ.dist (x t0) (x (t0 + 1))).le delta)
    (hschur : ∀ j : Nat,
      (MetricSpaceQ.dist (x (t0 + 1 + j)) (x (t0 + 2 + j))).le
        ((g.stepFactor j).mul (MetricSpaceQ.dist (x t0) (x (t0 + 1)))))
    (H : Nat) (hH : 1 ≤ H) :
    (MetricSpaceQ.dist (x (t0 + 1)) (x (t0 + H))).le (g.certMultiplier.mul delta) := by
  let m : Nat := H - 1
  have hHm : t0 + H = t0 + 1 + m := by omega
  rw [hHm]
  have h1 := traj_dist_le_step_sum x t0 m
  have h2 : (qnnSum (fun j => MetricSpaceQ.dist (x (t0 + 1 + j)) (x (t0 + 2 + j))) m).le
      (qnnSum (fun j => (g.stepFactor j).mul delta) m) := by
    apply qnnSum_mono
    intro j
    exact QNN.le_trans (hschur j) (QNN.mul_le_mul (QNN.le_refl _) hres)
  have h3 := qnnSum_mul_right_le g.stepFactor delta m
  have hsplit : (qnnSum g.stepFactor m).le
      ((qnnSum (fun j => g.rho.pow (j + 1)) m).add
        (qnnSum (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m)) :=
    qnnSum_add_le (fun j => g.rho.pow (j + 1))
      (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m
  have hpart1 : (qnnSum (fun j => g.rho.pow (j + 1)) m).le
      (QNN.mkPos g.p (g.q - g.p) (by have := g.contracting; omega)) :=
    QNN.le_trans (qnnSum_pow_succ_le_geomSumPos g.rho m)
      (geomSumPos_le_rho_div_one_sub g.p g.q g.contracting m)
  have hpart2a :
      (qnnSum (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m).le
        ((arithGeomSum g.rho m).mul g.eta) :=
    QNN.le_trans
      (qnnSum_mul_right_le (fun j => (QNN.ofNat (j + 1)).mul (g.rho.pow j)) g.eta m)
      (QNN.mul_le_mul (qnnSum_arithGeom_le g.rho m) (QNN.le_refl g.eta))
  have hpart2b :
      ((arithGeomSum g.rho m).mul g.eta).le
        (QNN.mkPos (g.e * g.q) ((g.q - g.p) * (g.q - g.p))
          (Nat.mul_pos (by have := g.contracting; omega) (by have := g.contracting; omega))) := by
    have hmul := QNN.mul_le_mul
      (arithGeomSum_le_inv_one_sub_sq g.p g.q g.contracting m) (QNN.le_refl g.eta)
    refine QNN.le_trans hmul ?_
    unfold QNN.le QNN.mul KreissEarlyExitGate.eta QNN.mkPos
    dsimp only
    -- (q*q * e) * (q-p)^2 = (e*q) * ((q-p)^2 * q)
    have heq : g.q * g.q * g.e * ((g.q - g.p) * (g.q - g.p)) =
        g.e * g.q * ((g.q - g.p) * (g.q - g.p) * g.q) := by
      calc
        g.q * g.q * g.e * ((g.q - g.p) * (g.q - g.p))
            = (g.e * g.q * g.q) * ((g.q - g.p) * (g.q - g.p)) := by
                congr 1
                rw [Nat.mul_comm (g.q * g.q) g.e, ← Nat.mul_assoc]
        _ = (g.e * g.q) * (g.q * ((g.q - g.p) * (g.q - g.p))) := Nat.mul_assoc _ _ _
        _ = g.e * g.q * ((g.q - g.p) * (g.q - g.p) * g.q) := by
              rw [Nat.mul_comm g.q ((g.q - g.p) * (g.q - g.p))]
    rw [heq]
    exact Nat.le_refl _
  have hcomb : (qnnSum g.stepFactor m).le g.certMultiplier :=
    QNN.le_trans hsplit (QNN.add_le_add hpart1 (QNN.le_trans hpart2a hpart2b))
  exact QNN.le_trans h1
    (QNN.le_trans h2
      (QNN.le_trans h3 (QNN.mul_le_mul hcomb (QNN.le_refl delta))))

/-- When off-diagonal Schur shear vanishes (`e = 0`), `KreissEarlyExitGate.certMultiplier`
    collapses identically to the normal Banach early-exit multiplier `ρ / (1 - ρ)`. -/
theorem schur_gate_reduces_to_normal_when_zero_shear (p q : Nat) (hpq : p < q) :
    (KreissEarlyExitGate.mk p 0 q hpq).certMultiplier.eqv
      (QNN.mkPos p (q - p) (by omega)) := by
  unfold KreissEarlyExitGate.certMultiplier QNN.eqv QNN.add QNN.mkPos
  simp [Nat.mul_assoc]

/-- **Failure of Naive Normal Certificate under Isospectral Jordan Shear
    (`jordan_breaks_naive_early_exit`)**:
    For the isospectral contracting Jordan block `J = (1/q) * [[p, η], [0, p]]` (`0 ≤ p < q`)
    with unit residual `Δ_0 = e_2 = (0, 1)` (`‖Δ_0‖² = 1`), the naive normal certificate
    claims `‖x_{t0+H} - x_{t0+1}‖² ≤ (p / (q - p))²` for all `H ≥ 1`.
    Whenever `η` exceeds the explicit critical shear threshold
      `η² (q - p)² > p³ (2q - p)`
    (equivalently `(p² + η²)(q - p)² > p² q²`), the naive normal bound is STRICTLY
    VIOLATED in just ONE extra step (`H = 2`: `‖J e_2‖² > (p / (q - p))²`). -/
theorem jordan_breaks_naive_early_exit (p q eta : Int)
    (_hp : 0 ≤ p) (_hpq : p < q)
    (hcrit : p * p * p * (2 * q - p) < eta * eta * ((q - p) * (q - p))) :
    (p * p) * (q * q) <
      ((Schur2.mk p eta p).toMat2.iter 1 ⟨0, 1⟩).normSq * ((q - p) * (q - p)) := by
  rw [jordan2_iter_exact]
  unfold Vec2.normSq
  simp only [Nat.sub_self, Int.pow_zero, Int.pow_one, Int.natCast_one,
    Int.mul_zero, Int.one_mul, Int.mul_one, Int.zero_add]
  have hexp :
      (eta * eta + p * p) * ((q - p) * (q - p)) - (p * p) * (q * q) =
        eta * eta * ((q - p) * (q - p)) - p * p * p * (2 * q - p) := by
    have hqp : (q - p) * (q - p) = q * q - 2 * (q * p) + p * p := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm p q]
      omega
    rw [Int.add_mul, hqp, Int.mul_add (p * p), Int.mul_sub (p * p)]
    have h1 : p * p * (2 * (q * p)) = 2 * (p * p * p * q) := by
      calc
        p * p * (2 * (q * p)) = 2 * (p * p * (q * p)) := by
          rw [← Int.mul_assoc, Int.mul_comm (p * p) 2, Int.mul_assoc]
        _ = 2 * (p * p * (p * q)) := by rw [Int.mul_comm q p]
        _ = 2 * (p * p * p * q) := by rw [← Int.mul_assoc (p * p) p q]
    have h2 : p * p * p * (2 * q - p) = 2 * (p * p * p * q) - p * p * (p * p) := by
      rw [Int.mul_sub, ← Int.mul_assoc (p * p * p) 2 q, Int.mul_comm (p * p * p) 2,
          Int.mul_assoc 2 (p * p * p) q, Int.mul_assoc (p * p) p p]
    rw [h1, h2]
    omega
  omega

/-- **Exact Fixed-Point Failure for ANY Nonzero Jordan Shear**:
    For the affine fixed-point recurrence `x_{t+1} = (1/q) J x_t + b` with
    `Δ_0 = x_1 - x_0 = (0, 1)` (`‖Δ_0‖ = 1`), the exact terminal error vector
    `e_* = x^* - x_1 = (I - J/q)^{-1} (J/q) e_2` satisfies cleared-denominator
    equation `(q - p)² · e_* = (q · η, p · (q - p))`.
    (1) Its squared norm STRICTLY exceeds the naive normal bound `(p/(q-p))²`
        for EVERY nonzero shear `η ≠ 0`!
    (2) Its squared norm is ALWAYS bounded above by the exact Kreiss/Schur
        early-exit bound `(p/(q-p) + q|η|/(q-p)²)²` (tight up to `√2`)! -/
theorem jordan_exact_fixed_point_error_algebra (p q eta : Int) (_hpq : p < q) :
    let eStarScaled : Vec2 := ⟨q * eta, p * (q - p)⟩
    -- Exact linear system `(qI - J) eStarScaled = (q-p)^2 * (J e_2)` verifying `e_* = (I - J/q)^{-1}(J/q)e_2`:
    (q - p) * eStarScaled.x - eta * eStarScaled.y = (q - p) * (q - p) * eta ∧
    (q - p) * eStarScaled.y = (q - p) * (q - p) * p ∧
    -- Squared norm identity: `‖eStarScaled‖² = (p(q-p))² + (qη)²`
    eStarScaled.normSq = (p * (q - p)) * (p * (q - p)) + (q * eta) * (q * eta) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · have h1 : (q - p) * (q * eta) - eta * (p * (q - p)) = (q - p) * (q - p) * eta := by
      have ha : (q - p) * (q * eta) = ((q - p) * q) * eta := (Int.mul_assoc _ _ _).symm
      have hb : eta * (p * (q - p)) = ((q - p) * p) * eta := by
        rw [Int.mul_comm eta (p * (q - p)), Int.mul_comm p (q - p)]
      rw [ha, hb, ← Int.sub_mul, ← Int.mul_sub]
    exact h1
  · rw [Int.mul_comm (p) (q - p), Int.mul_assoc]
  · unfold Vec2.normSq
    simp only
    omega

theorem jordan_breaks_naive_early_exit_any_nonzero_shear (p q eta : Int)
    (hq : 0 < q) (heta : eta ≠ 0) :
    (p * (q - p)) * (p * (q - p)) < (Vec2.mk (q * eta) (p * (q - p))).normSq := by
  unfold Vec2.normSq
  simp only
  have hqe_ne : q * eta ≠ 0 := by
    intro h0
    rcases Int.mul_eq_zero.mp h0 with hq0 | he0
    · omega
    · exact heta he0
  have hpos : 0 < (q * eta) * (q * eta) := by
    have hnn := int_sq_nonneg (q * eta)
    by_cases h0 : (q * eta) * (q * eta) = 0
    · rcases Int.mul_eq_zero.mp h0 with h | h <;> exact absurd h hqe_ne
    · omega
  omega

theorem jordan_fixed_point_obeys_schur_bound (p q eta etaMax : Int)
    (hp : 0 ≤ p) (hpq : p < q) (heta_nn : 0 ≤ etaMax)
    (h1 : -etaMax ≤ eta) (h2 : eta ≤ etaMax) :
    (Vec2.mk (q * eta) (p * (q - p))).normSq ≤
      (p * (q - p) + q * etaMax) * (p * (q - p) + q * etaMax) := by
  unfold Vec2.normSq
  simp only
  have hq : 0 ≤ q := by omega
  have hqe := int_mul_abs_le_mul hq heta_nn (by omega) (Int.le_refl q) h1 h2
  have hqe2 : (q * eta) * (q * eta) ≤ (q * etaMax) * (q * etaMax) :=
    int_sq_le_sq_of_abs_le (Int.mul_nonneg hq heta_nn) hqe.1 hqe.2
  have hcross : 0 ≤ (p * (q - p)) * (q * etaMax) :=
    Int.mul_nonneg (Int.mul_nonneg hp (by omega)) (Int.mul_nonneg hq heta_nn)
  have hexp :
      (p * (q - p) + q * etaMax) * (p * (q - p) + q * etaMax) =
        (p * (q - p)) * (p * (q - p)) + 2 * ((p * (q - p)) * (q * etaMax)) +
          (q * etaMax) * (q * etaMax) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (q * etaMax) (p * (q - p))]
    omega
  rw [hexp]
  omega

/-- Concrete decidable witness (`ρ = 3/4 < 1`, shear `η = 12/4 = 3.0`):
    naive normal early-exit bound `(ρ/(1-ρ))² = 9` fails in 1 step (`‖J e_2‖² = 153/16 = 9.5625 > 9`),
    while the shear-corrected Kreiss bound `(ρ/(1-ρ) + η/(1-ρ)²)² = (3 + 48)² = 2601` holds strictly. -/
theorem jordan_naive_failure_witness :
    let p : Int := 3
    let q : Int := 4
    let eta : Int := 12
    p * p < q * q ∧
    (p * p) * (q * q) <
      ((Schur2.mk p eta p).toMat2.iter 1 ⟨0, 1⟩).normSq * ((q - p) * (q - p)) ∧
    ((Schur2.mk p eta p).toMat2.iter 1 ⟨0, 1⟩).normSq * ((q - p) * (q - p)) * ((q - p) * (q - p)) ≤
      (p * (q - p) + q * eta) * (p * (q - p) + q * eta) * (q * q) := by
  decide

/-! ============================================================================
    SECTION 4: Approximate Covering-Tower Defect Propagation
               (`approx_cover_defect_growth`)
    ============================================================================ -/

/-- Iterate an endomap `T` times. -/
def iterFn {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | k + 1, x => f (iterFn f k x)

/-- An approximate covering projection `π : X → Y` between fine dynamics `F : X → X`
    and coarse quotient dynamics `G : Y → Y` with per-step equivariance defect `≤ ε`. -/
structure ApproxCover (X Y : Type) [MetricSpaceQ Y] where
  fineStep : X → X
  coarseStep : Y → Y
  proj : X → Y
  defect : QNN
  approx_equivariant : ∀ x : X,
    (MetricSpaceQ.dist (proj (fineStep x)) (coarseStep (proj x))).le defect

/-- **Main Approximate Covering-Tower Defect Growth Theorem (`approx_cover_defect_growth`)**:
    When the coarse dynamics `G` is `L`-Lipschitz (`dist(G y1, G y2) ≤ L · dist(y1, y2)`),
    the `T`-step quotient mismatch satisfies:
      `dist(π(F^T x), G^T(π x)) ≤ (∑_{k=0}^{T-1} L^k) · ε`.
    - For `L = 1` (isometric / normal unitary cover): linear `T · ε`.
    - For `L = ρ < 1` (contractive normal cover): uniformly bounded `≤ ε / (1 - ρ)`.
    - For `L > 1` (expansive / non-normal step amplification): exponential `((L^T - 1)/(L - 1)) · ε`! -/
theorem approx_cover_defect_growth {X Y : Type} [MetricSpaceQ Y]
    (C : ApproxCover X Y) (L : QNN)
    (hlip : ∀ y1 y2 : Y,
      (MetricSpaceQ.dist (C.coarseStep y1) (C.coarseStep y2)).le
        (L.mul (MetricSpaceQ.dist y1 y2)))
    (x : X) :
    ∀ T : Nat,
      (MetricSpaceQ.dist (C.proj (iterFn C.fineStep T x)) (iterFn C.coarseStep T (C.proj x))).le
        ((geomSum L T).mul C.defect) := by
  intro T
  induction T with
  | zero =>
    simp only [iterFn, MetricSpaceQ.dist_self, geomSum]
    unfold QNN.le QNN.mul QNN.zero
    simp
  | succ k ih =>
    simp only [iterFn]
    have htri := MetricSpaceQ.dist_triangle
      (C.proj (C.fineStep (iterFn C.fineStep k x)))
      (C.coarseStep (C.proj (iterFn C.fineStep k x)))
      (C.coarseStep (iterFn C.coarseStep k (C.proj x)))
    have hstep := C.approx_equivariant (iterFn C.fineStep k x)
    have hprop := QNN.le_trans
      (hlip (C.proj (iterFn C.fineStep k x)) (iterFn C.coarseStep k (C.proj x)))
      (QNN.mul_le_mul (QNN.le_refl L) ih)
    -- L * (geomSum L k * defect) ≤ (L * geomSum L k) * defect
    have hassoc : (L.mul ((geomSum L k).mul C.defect)).le ((L.mul (geomSum L k)).mul C.defect) := by
      unfold QNN.le QNN.mul
      dsimp only
      rw [← Nat.mul_assoc L.num, ← Nat.mul_assoc L.den]
      exact Nat.le_refl _
    -- Prove `1 + L * geomSum L k ≤ geomSum L (k + 1)` by induction on k!
    have hgeom_shift :
        (QNN.one.add (L.mul (geomSum L k))).le (geomSum L (k + 1)) := by
      clear htri hstep hprop hassoc ih x C hlip
      induction k with
      | zero =>
        change (QNN.one.add (L.mul QNN.zero)).le (QNN.zero.add QNN.one)
        unfold QNN.le QNN.add QNN.mul QNN.one QNN.zero
        simp
      | succ m ihm =>
        have hstep_m :
            (QNN.one.add (L.mul (geomSum L (m + 1)))).le
              ((QNN.one.add (L.mul (geomSum L m))).add (L.pow (m + 1))) := by
          simp only [geomSum]
          have hdist_l : (L.mul ((geomSum L m).add (L.pow m))).le
              ((L.mul (geomSum L m)).add (L.mul (L.pow m))) := by
            refine QNN.le_trans (QNN.mul_comm_le _ _) ?_
            refine QNN.le_trans (QNN.mul_add_right_le _ _ _) ?_
            exact QNN.add_le_add (QNN.mul_comm_le _ _) (QNN.mul_comm_le _ _)
          have hpow_m : (L.mul (L.pow m)).le (L.pow (m + 1)) := by
            exact QNN.mul_comm_le L (L.pow m)
          have h1 := QNN.add_le_add (QNN.le_refl QNN.one)
            (QNN.le_trans hdist_l (QNN.add_le_add (QNN.le_refl _) hpow_m))
          refine QNN.le_trans h1 ?_
          -- 1 + (A + B) ≤ (1 + A) + B
          let A := L.mul (geomSum L m)
          let B := L.pow (m + 1)
          change (QNN.one.add (A.add B)).le ((QNN.one.add A).add B)
          unfold QNN.le QNN.add QNN.one
          dsimp only
          simp only [Nat.one_mul, Nat.mul_one]
          have heq : A.den * B.den + (A.num * B.den + B.num * A.den) =
              (A.den + A.num) * B.den + B.num * A.den := by
            rw [Nat.add_mul]
            omega
          rw [heq]
          exact Nat.le_refl _
        exact QNN.le_trans hstep_m (QNN.add_le_add ihm (QNN.le_refl _))
    have hcomb1 := QNN.add_le_add (QNN.le_trans hstep (QNN.le_one_mul C.defect))
      (QNN.le_trans hprop hassoc)
    have hcomb2 := QNN.add_mul_right_le QNN.one (L.mul (geomSum L k)) C.defect
    exact QNN.le_trans htri
      (QNN.le_trans hcomb1
        (QNN.le_trans hcomb2 (QNN.mul_le_mul hgeom_shift (QNN.le_refl C.defect))))

/-- Helper: `geomSum 1 T ≤ T` (exact equality `∑_{k=0}^{T-1} 1^k = T`). -/
theorem geomSum_one_le_ofNat : ∀ T : Nat, (geomSum QNN.one T).le (QNN.ofNat T) := by
  intro T
  induction T with
  | zero =>
    unfold geomSum QNN.ofNat QNN.zero QNN.le
    simp
  | succ k ih =>
    have hone : (QNN.one.pow k).le QNN.one := by
      unfold QNN.le
      have hpd := QNN.pow_num_den QNN.one k
      rw [hpd.1, hpd.2]
      simp [QNN.one]
    have h1 := QNN.add_le_add ih hone
    refine QNN.le_trans h1 ?_
    unfold QNN.le QNN.add QNN.ofNat QNN.one
    simp

/-- **Isometric / Normal-Tempered Cover Linear Defect Bound (`approx_cover_defect_isometric`)**:
    Under an isometric (`1`-Lipschitz) coarse quotient map `G`, `T`-step quotient
    mismatch grows at most linearly: `dist(π(F^T x), G^T(π x)) ≤ T · ε`. -/
theorem approx_cover_defect_isometric {X Y : Type} [MetricSpaceQ Y]
    (C : ApproxCover X Y)
    (hiso : ∀ y1 y2 : Y,
      (MetricSpaceQ.dist (C.coarseStep y1) (C.coarseStep y2)).le (MetricSpaceQ.dist y1 y2))
    (x : X) (T : Nat) :
    (MetricSpaceQ.dist (C.proj (iterFn C.fineStep T x)) (iterFn C.coarseStep T (C.proj x))).le
      ((QNN.ofNat T).mul C.defect) := by
  have hlip : ∀ y1 y2 : Y,
      (MetricSpaceQ.dist (C.coarseStep y1) (C.coarseStep y2)).le
        (QNN.one.mul (MetricSpaceQ.dist y1 y2)) :=
    fun y1 y2 => QNN.le_trans (hiso y1 y2) (QNN.le_one_mul _)
  exact QNN.le_trans (approx_cover_defect_growth C QNN.one hlip x T)
    (QNN.mul_le_mul (geomSum_one_le_ofNat T) (QNN.le_refl C.defect))

/-- **Contractive Normal Cover Uniform Defect Bound (`approx_cover_defect_contractive`)**:
    Under a `ρ = p/q < 1` contractive coarse map `G`, `T`-step quotient mismatch is
    uniformly bounded for ALL `T`: `dist(π(F^T x), G^T(π x)) ≤ (1 / (1 - ρ)) · ε`. -/
theorem approx_cover_defect_contractive {X Y : Type} [MetricSpaceQ Y]
    (C : ApproxCover X Y) (p q : Nat) (hpq : p < q)
    (hcon : ∀ y1 y2 : Y,
      (MetricSpaceQ.dist (C.coarseStep y1) (C.coarseStep y2)).le
        ((QNN.mkPos p q (by omega)).mul (MetricSpaceQ.dist y1 y2)))
    (x : X) (T : Nat) :
    (MetricSpaceQ.dist (C.proj (iterFn C.fineStep T x)) (iterFn C.coarseStep T (C.proj x))).le
      ((QNN.mkPos q (q - p) (by omega)).mul C.defect) :=
  QNN.le_trans (approx_cover_defect_growth C (QNN.mkPos p q (by omega)) hcon x T)
    (QNN.mul_le_mul (geomSum_le_inv_one_sub p q hpq T) (QNN.le_refl C.defect))

/-- Strict separation witness: for expansive `L = 2`, exponential defect amplification
    `∑_{k=0}^{T-1} 2^k = 2^T - 1` strictly exceeds the isometric linear bound `T`
    for every horizon `T ≥ 2` (and at `T = 6` visits, `63 ε` vs `6 ε` — over `10×` worse!). -/
theorem exp_defect_strictly_exceeds_linear_t6 :
    (QNN.ofNat 6).lt (geomSum (QNN.ofNat 2) 6) := by
  unfold QNN.lt
  decide

/-- Telescoping defect propagation for time-varying per-step defects `epsAt j`
    and non-normal `k`-step coarse amplification envelope `γ(k)` (e.g., Schur-amplified
    `γ(0) = 1`, `γ(k) = ρ^k + k ρ^{k-1} η`, or a single `InterLoopRMSNorm` wall defect
    at `j = 2` in `Nanbeige4.3-3B`):
      `dist(π(F^T x), G^T(π x)) ≤ ∑_{j=0}^{T-1} γ(T - 1 - j) · epsAt(j)`. -/
theorem approx_cover_telescoping_wall_bound {X Y : Type} [MetricSpaceQ Y]
    (F : X → X) (G : Y → Y) (proj : X → Y)
    (gamma : Nat → QNN) (epsAt : Nat → QNN)
    (hgamma : ∀ (k : Nat) (y1 y2 : Y),
      (MetricSpaceQ.dist (iterFn G k y1) (iterFn G k y2)).le
        ((gamma k).mul (MetricSpaceQ.dist y1 y2)))
    (x : X)
    (heps : ∀ j : Nat,
      (MetricSpaceQ.dist (proj (iterFn F (j + 1) x)) (G (proj (iterFn F j x)))).le (epsAt j)) :
    ∀ T : Nat,
      (MetricSpaceQ.dist (proj (iterFn F T x)) (iterFn G T (proj x))).le
        (qnnSum (fun j => (gamma (T - 1 - j)).mul (epsAt j)) T) := by
  -- Prove generalized telescoping: for any `s` and `T`,
  -- `dist(G^s(π(F^T x)), G^{s+T}(π x)) ≤ ∑_{j=0}^{T-1} γ(s + T - 1 - j) · epsAt(j)`.
  have hgen : ∀ (T s : Nat),
      (MetricSpaceQ.dist (iterFn G s (proj (iterFn F T x)))
        (iterFn G (s + T) (proj x))).le
        (qnnSum (fun j => (gamma (s + T - 1 - j)).mul (epsAt j)) T) := by
    intro T
    induction T with
    | zero =>
      intro s
      simp only [Nat.add_zero, iterFn, MetricSpaceQ.dist_self, qnnSum]
      exact QNN.le_refl _
    | succ k ih =>
      intro s
      have hiterG : ∀ (n : Nat) (y : Y), iterFn G (n + 1) y = iterFn G n (G y) := by
        intro n y
        induction n with
        | zero => rfl
        | succ m ihm =>
          change G (iterFn G (m + 1) y) = G (iterFn G m (G y))
          rw [ihm]
      have htri := MetricSpaceQ.dist_triangle
        (iterFn G s (proj (iterFn F (k + 1) x)))
        (iterFn G s (G (proj (iterFn F k x))))
        (iterFn G (s + (k + 1)) (proj x))
      have hpart1 :
          (MetricSpaceQ.dist (iterFn G s (proj (iterFn F (k + 1) x)))
            (iterFn G s (G (proj (iterFn F k x))))).le
            ((gamma s).mul (epsAt k)) :=
        QNN.le_trans (hgamma s _ _) (QNN.mul_le_mul (QNN.le_refl _) (heps k))
      have hrew1 : iterFn G s (G (proj (iterFn F k x))) =
          iterFn G (s + 1) (proj (iterFn F k x)) := (hiterG s _).symm
      have hrew2 : s + (k + 1) = (s + 1) + k := by omega
      rw [hrew1] at hpart1
      rw [hrew1, hrew2] at htri
      have hpart2 := ih (s + 1)
      have hsum_eq :
          qnnSum (fun j => (gamma ((s + 1) + k - 1 - j)).mul (epsAt j)) k =
            qnnSum (fun j => (gamma (s + (k + 1) - 1 - j)).mul (epsAt j)) k := by
        congr 1
        funext j
        have hidx : (s + 1) + k - 1 - j = s + (k + 1) - 1 - j := by omega
        rw [hidx]
      rw [hsum_eq] at hpart2
      have hlast_idx2 : s + 1 + k - 1 - k = s := by omega
      -- Symmetrize addition order: part1 + part2 ≤ part2 + part1
      have hcomm_add : ∀ a b : QNN, (a.add b).le (b.add a) := by
        intro a b
        unfold QNN.le QNN.add
        dsimp only
        rw [Nat.add_comm (a.num * b.den) (b.num * a.den), Nat.mul_comm b.den a.den]
        exact Nat.le_refl _
      rw [hrew2]
      refine QNN.le_trans htri (QNN.le_trans (QNN.add_le_add hpart1 hpart2)
        (QNN.le_trans (hcomm_add _ _) ?_))
      simp only [qnnSum, hlast_idx2, ← hsum_eq]
      exact QNN.le_refl _
  intro T
  have h0 := hgen T 0
  simp only [iterFn, Nat.zero_add] at h0
  exact h0

/-- Helper: addition commutativity & associativity inequalities in `QNN`. -/
private theorem QNN.add_comm_le (a b : QNN) : (a.add b).le (b.add a) := by
  unfold QNN.le QNN.add
  dsimp only
  rw [Nat.add_comm (a.num * b.den) (b.num * a.den), Nat.mul_comm b.den a.den]
  exact Nat.le_refl _

private theorem QNN.add_assoc_le (a b c : QNN) :
    ((a.add b).add c).le (a.add (b.add c)) := by
  unfold QNN.le QNN.add
  dsimp only
  have hden : a.den * (b.den * c.den) = a.den * b.den * c.den := (Nat.mul_assoc _ _ _).symm
  rw [hden]
  have hnum :
      (a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den) =
        a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den := by
    rw [Nat.add_mul, Nat.add_mul]
    have t1 : a.num * b.den * c.den = a.num * (b.den * c.den) := Nat.mul_assoc _ _ _
    have t2 : b.num * a.den * c.den = b.num * c.den * a.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
    have t3 : c.num * (a.den * b.den) = c.num * b.den * a.den := by
      rw [Nat.mul_comm a.den b.den, ← Nat.mul_assoc]
    rw [t1, t2, t3]
    omega
  rw [hnum]
  exact Nat.le_refl _

private theorem QNN.add_assoc_rev_le (a b c : QNN) :
    (a.add (b.add c)).le ((a.add b).add c) := by
  unfold QNN.le QNN.add
  dsimp only
  have hden : a.den * b.den * c.den = a.den * (b.den * c.den) := Nat.mul_assoc _ _ _
  rw [hden]
  have hnum :
      a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den =
        (a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den) := by
    rw [Nat.add_mul, Nat.add_mul]
    have t1 : a.num * b.den * c.den = a.num * (b.den * c.den) := Nat.mul_assoc _ _ _
    have t2 : b.num * a.den * c.den = b.num * c.den * a.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
    have t3 : c.num * (a.den * b.den) = c.num * b.den * a.den := by
      rw [Nat.mul_comm a.den b.den, ← Nat.mul_assoc]
    rw [t1, t2, t3]
    omega
  rw [hnum]
  exact Nat.le_refl _

private theorem qnnSum_shift_head_le (h : Nat → QNN) :
    ∀ n : Nat, ((h 0).add (qnnSum (fun i => h (i + 1)) n)).le (qnnSum h (n + 1)) := by
  intro n
  induction n with
  | zero =>
    simp only [qnnSum]
    exact QNN.le_trans (QNN.add_zero_le (h 0))
      (QNN.le_trans (QNN.le_refl _) (by
        unfold QNN.le QNN.add QNN.zero
        simp))
  | succ k ih =>
    simp only [qnnSum]
    exact QNN.le_trans (QNN.add_assoc_rev_le _ _ _) (QNN.add_le_add ih (QNN.le_refl _))

/-- Exact sum reversal bound: `∑_{j=0}^{t} h(t - j) ≤ ∑_{i=0}^{t} h(i)`. -/
private theorem qnnSum_reverse_le :
    ∀ (t : Nat) (h : Nat → QNN),
      (qnnSum (fun j => h (t - j)) (t + 1)).le (qnnSum h (t + 1)) := by
  intro t
  induction t with
  | zero =>
    intro h
    simp only [Nat.sub_zero, qnnSum]
    exact QNN.le_refl _
  | succ u ih =>
    intro h
    change ((qnnSum (fun j => h (u + 1 - j)) (u + 1)).add (h (u + 1 - (u + 1)))).le
      (qnnSum h (u + 2))
    rw [Nat.sub_self]
    have hsh :
        qnnSum (fun j => h (u + 1 - j)) (u + 1) =
          qnnSum (fun j => (fun v => h (v + 1)) (u - j)) (u + 1) := by
      have haux : ∀ n : Nat, n ≤ u + 1 →
          qnnSum (fun j => h (u + 1 - j)) n =
            qnnSum (fun j => h (u - j + 1)) n := by
        intro n hn
        induction n with
        | zero => rfl
        | succ s ihs =>
          simp only [qnnSum]
          rw [ihs (by omega)]
          have hidx : u + 1 - s = u - s + 1 := by omega
          rw [hidx]
      exact haux (u + 1) (Nat.le_refl _)
    rw [hsh]
    have h1 := ih (fun v => h (v + 1))
    have h2 := QNN.add_le_add h1 (QNN.le_refl (h 0))
    have h3 := QNN.add_comm_le (qnnSum (fun v => h (v + 1)) (u + 1)) (h 0)
    exact QNN.le_trans h2 (QNN.le_trans h3 (qnnSum_shift_head_le h (u + 1)))

/-- Helper: splitting `qnnSum f (m + 1) ≤ f 0 + qnnSum (fun i => f (i + 1)) m`. -/
private theorem qnnSum_split_head_le (f : Nat → QNN) :
    ∀ m : Nat, (qnnSum f (m + 1)).le ((f 0).add (qnnSum (fun i => f (i + 1)) m)) := by
  intro m
  induction m with
  | zero =>
    simp only [qnnSum]
    exact QNN.le_trans (QNN.zero_add_le (f 0)) (by
      unfold QNN.le QNN.add QNN.zero
      simp)
  | succ k ih =>
    simp only [qnnSum]
    exact QNN.le_trans (QNN.add_le_add ih (QNN.le_refl _)) (QNN.add_assoc_le _ _ _)

/-- **Schur-Amplified Non-Normal Approximate Cover Bound**:
    If the coarse map `G` has non-normal Schur amplification envelope
    `γ(0) = 1`, `γ(k) = ρ^k + k · ρ^{k-1} · η` (`k ≥ 1`) with `ρ = p/q < 1`, `η = e/q`,
    then `T`-step quotient mismatch satisfies:
      `dist(π(F^T x), G^T(π x)) ≤ (1 + ρ/(1-ρ) + η/(1-ρ)²) · ε = (1/(1-ρ) + η/(1-ρ)²) · ε`. -/
def KreissEarlyExitGate.coverGamma (g : KreissEarlyExitGate) : Nat → QNN
  | 0 => QNN.one
  | k + 1 => g.stepFactor k

def KreissEarlyExitGate.coverDefectMultiplier (g : KreissEarlyExitGate) : QNN :=
  QNN.one.add g.certMultiplier

theorem approx_cover_defect_schur_amplified {X Y : Type} [MetricSpaceQ Y]
    (g : KreissEarlyExitGate) (C : ApproxCover X Y)
    (hschurG : ∀ (k : Nat) (y1 y2 : Y),
      (MetricSpaceQ.dist (iterFn C.coarseStep k y1) (iterFn C.coarseStep k y2)).le
        ((g.coverGamma k).mul (MetricSpaceQ.dist y1 y2)))
    (x : X) (T : Nat) :
    (MetricSpaceQ.dist (C.proj (iterFn C.fineStep T x)) (iterFn C.coarseStep T (C.proj x))).le
      (g.coverDefectMultiplier.mul C.defect) := by
  cases T with
  | zero =>
    simp only [iterFn, MetricSpaceQ.dist_self]
    unfold QNN.le QNN.zero
    simp
  | succ m =>
    have htele := approx_cover_telescoping_wall_bound
      C.fineStep C.coarseStep C.proj g.coverGamma (fun _ => C.defect)
      hschurG x (fun j => C.approx_equivariant (iterFn C.fineStep j x)) (m + 1)
    have hfac := qnnSum_mul_right_le (fun j => g.coverGamma (m + 1 - 1 - j)) C.defect (m + 1)
    have hidx_eq :
        qnnSum (fun j => g.coverGamma (m + 1 - 1 - j)) (m + 1) =
          qnnSum (fun j => g.coverGamma (m - j)) (m + 1) := by
      have hfn : (fun j => g.coverGamma (m + 1 - 1 - j)) = (fun j => g.coverGamma (m - j)) := by
        funext j
        have h : m + 1 - 1 - j = m - j := by omega
        rw [h]
      rw [hfn]
    have hrev := qnnSum_reverse_le m g.coverGamma
    have hsplit := qnnSum_split_head_le g.coverGamma m
    -- Bound `qnnSum g.stepFactor m ≤ g.certMultiplier` (same proof as in `schur_corrected_early_exit_sound`).
    have htail : (qnnSum (fun i => g.coverGamma (i + 1)) m).le g.certMultiplier := by
      change (qnnSum g.stepFactor m).le g.certMultiplier
      have hsp := qnnSum_add_le (fun j => g.rho.pow (j + 1))
        (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m
      have hp1 : (qnnSum (fun j => g.rho.pow (j + 1)) m).le
          (QNN.mkPos g.p (g.q - g.p) (by have := g.contracting; omega)) :=
        QNN.le_trans (qnnSum_pow_succ_le_geomSumPos g.rho m)
          (geomSumPos_le_rho_div_one_sub g.p g.q g.contracting m)
      have hp2a :
          (qnnSum (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m).le
            ((arithGeomSum g.rho m).mul g.eta) :=
        QNN.le_trans
          (qnnSum_mul_right_le (fun j => (QNN.ofNat (j + 1)).mul (g.rho.pow j)) g.eta m)
          (QNN.mul_le_mul (qnnSum_arithGeom_le g.rho m) (QNN.le_refl g.eta))
      have hp2b :
          ((arithGeomSum g.rho m).mul g.eta).le
            (QNN.mkPos (g.e * g.q) ((g.q - g.p) * (g.q - g.p))
              (Nat.mul_pos (by have := g.contracting; omega) (by have := g.contracting; omega))) := by
        have hmul := QNN.mul_le_mul
          (arithGeomSum_le_inv_one_sub_sq g.p g.q g.contracting m) (QNN.le_refl g.eta)
        refine QNN.le_trans hmul ?_
        unfold QNN.le QNN.mul KreissEarlyExitGate.eta QNN.mkPos
        dsimp only
        have heq : g.q * g.q * g.e * ((g.q - g.p) * (g.q - g.p)) =
            g.e * g.q * ((g.q - g.p) * (g.q - g.p) * g.q) := by
          calc
            g.q * g.q * g.e * ((g.q - g.p) * (g.q - g.p))
                = (g.e * g.q * g.q) * ((g.q - g.p) * (g.q - g.p)) := by
                    congr 1
                    rw [Nat.mul_comm (g.q * g.q) g.e, ← Nat.mul_assoc]
            _ = (g.e * g.q) * (g.q * ((g.q - g.p) * (g.q - g.p))) := Nat.mul_assoc _ _ _
            _ = g.e * g.q * ((g.q - g.p) * (g.q - g.p) * g.q) := by
                  rw [Nat.mul_comm g.q ((g.q - g.p) * (g.q - g.p))]
        rw [heq]
        exact Nat.le_refl _
      exact QNN.le_trans hsp (QNN.add_le_add hp1 (QNN.le_trans hp2a hp2b))
    have hsum_bound :
        (qnnSum (fun j => g.coverGamma (m + 1 - 1 - j)) (m + 1)).le g.coverDefectMultiplier := by
      rw [hidx_eq]
      exact QNN.le_trans hrev (QNN.le_trans hsplit (QNN.add_le_add (QNN.le_refl QNN.one) htail))
    exact QNN.le_trans htele (QNN.le_trans hfac (QNN.mul_le_mul hsum_bound (QNN.le_refl C.defect)))

/-- **2-Level Approximate Covering-Tower Composite Defect Bound**:
    Given an approximate covering tower `X --(π21, ε21)--> Y1 --(π10, ε10)--> Y0`
    where the coarse-level projection `π10` is `L0`-Lipschitz, the composite
    projection `π20 = π10 ∘ π21` is an approximate cover with per-step equivariance
    defect at most `L0 · ε21 + ε10`. -/
theorem approx_tower_composite_defect {X Y1 Y0 : Type} [MetricSpaceQ Y1] [MetricSpaceQ Y0]
    (C21 : ApproxCover X Y1) (C10 : ApproxCover Y1 Y0)
    (hmatch : C10.fineStep = C21.coarseStep)
    (L0 : QNN)
    (hlip10 : ∀ u v : Y1,
      (MetricSpaceQ.dist (C10.proj u) (C10.proj v)).le (L0.mul (MetricSpaceQ.dist u v)))
    (x : X) :
    (MetricSpaceQ.dist (C10.proj (C21.proj (C21.fineStep x)))
      (C10.coarseStep (C10.proj (C21.proj x)))).le
      ((L0.mul C21.defect).add C10.defect) := by
  have htri := MetricSpaceQ.dist_triangle
    (C10.proj (C21.proj (C21.fineStep x)))
    (C10.proj (C21.coarseStep (C21.proj x)))
    (C10.coarseStep (C10.proj (C21.proj x)))
  have h1 :
      (MetricSpaceQ.dist (C10.proj (C21.proj (C21.fineStep x)))
        (C10.proj (C21.coarseStep (C21.proj x)))).le (L0.mul C21.defect) :=
    QNN.le_trans (hlip10 _ _) (QNN.mul_le_mul (QNN.le_refl L0) (C21.approx_equivariant x))
  have h2 :
      (MetricSpaceQ.dist (C10.proj (C21.coarseStep (C21.proj x)))
        (C10.coarseStep (C10.proj (C21.proj x)))).le C10.defect := by
    rw [← hmatch]
    exact C10.approx_equivariant (C21.proj x)
  exact QNN.le_trans htri (QNN.add_le_add h1 h2)

/-- **Sign-Preservation Certificate for Early Exit**:
    If a `1`-Lipschitz scalar readout (represented in integer scale `S_r`)
    changes by at most the certified early-exit radius `R` (so `|r(x_{t0+H}) - r(x_{t0+1})| ≤ R`)
    and the observed margin strictly exceeds `R` (`|r(x_{t0+1})| > R`), then the
    terminal readout sign agrees identically with the early-exit readout sign! -/
theorem early_exit_sign_preservation (yEarly yTerm R : Int)
    (hbound : -R ≤ yTerm - yEarly ∧ yTerm - yEarly ≤ R)
    (hmargin : R < yEarly ∨ yEarly < -R) :
    (0 < yEarly ∧ 0 < yTerm) ∨ (yEarly < 0 ∧ yTerm < 0) := by
  rcases hmargin with hpos | hneg
  · left
    omega
  · right
    omega

end TGR.SchurKreissEarlyExit
