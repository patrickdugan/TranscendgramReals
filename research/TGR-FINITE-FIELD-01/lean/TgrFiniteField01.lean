import Mathlib.FieldTheory.Finite.Basic
import Mathlib.FieldTheory.Minpoly.Field
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.RingTheory.PrincipalIdealDomain
import Mathlib.RingTheory.Ideal.Quotient.Operations
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Algebra.CharP.Lemmas

/-!
# TGR-FINITE-FIELD-01: Unconditional Algebraic Core of Finite-Field Operator Decomposition

This file kernel-checks the smallest independently formalizable lemmas connecting
Ye & Zhang (Dec 2026) `1_arithmetic/3_reduction.md` (`lem::queries`, Steps 1–2)
to exact primary block decomposition of finite-field linear operators and
zero-trust certificate soundness.

IMPORTANT SCOPE BOUNDARY:
- Ye & Zhang's main conditional theorem (`thm::factorization`, relying on `as::RH`
  for Dedekind zeta functions of `Q(ζ_ℓ, p^{1/ℓ})` and `Q(i, √p)` and the 134-module
  unformalized draft) is intentionally NOT formalized or axiomatized here.
- Every theorem below is unconditional, `sorry`-free, and uses only standard Lean axioms.
-/

open scoped Polynomial

namespace TgrFiniteField01

/-- Core nilpotent-fixed lemma used in Ye & Zhang `lem::queries` Step 1:
in any commutative semiring, if `q ≥ 2`, `n` is nilpotent, and `n ^ q = n`, then `n = 0`. -/
theorem nilpotent_fixed_eq_zero {R : Type*} [CommSemiring R] {q : ℕ} (hq : 2 ≤ q)
    {n : R} (hn : IsNilpotent n) (hfix : n ^ q = n) : n = 0 := by
  have hpow : ∀ k : ℕ, n ^ (q ^ k) = n := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      calc
        n ^ (q ^ (k + 1)) = n ^ (q ^ k * q) := by rw [pow_succ]
        _ = (n ^ (q ^ k)) ^ q := by rw [pow_mul]
        _ = n ^ q := by rw [ih]
        _ = n := hfix
  rcases hn with ⟨m, hm⟩
  have hle : m ≤ q ^ m := by
    calc
      m ≤ 2 ^ m := Nat.le_of_lt (Nat.lt_two_pow_self)
      _ ≤ q ^ m := Nat.pow_le_pow_left hq m
  calc
    n = n ^ (q ^ m) := (hpow m).symm
    _ = n ^ (q ^ m - m) * n ^ m := by rw [← pow_add, Nat.sub_add_cancel hle]
    _ = n ^ (q ^ m - m) * 0 := by rw [hm]
    _ = 0 := mul_zero _

/-- Ye & Zhang `lem::queries` Step 1 (primary local factor):
over a finite field `F` of order `q`, if `P : F[X]` is irreducible and `f : F[X]`
is fixed by `z ↦ z^q` modulo `P^a` (`a ≥ 1`), then `f` is congruent to a constant
scalar `c ∈ F` modulo `P^a`. -/
theorem fixed_poly_mod_irred_pow_const {F : Type*} [Field F] [Fintype F]
    {P f : F[X]} (hP : Irreducible P) {a : ℕ}
    (hfix : P ^ a ∣ f ^ Fintype.card F - f) :
    ∃ c : F, P ^ a ∣ f - Polynomial.C c := by
  classical
  set q := Fintype.card F
  have hq_ge : 2 ≤ q := Fintype.one_lt_card
  by_cases ha : a = 0
  · subst ha
    exact ⟨0, by simp⟩
  -- Step 1: Work in the residue field K = F[X] / (P).
  let I : Ideal F[X] := Ideal.span {P}
  have : I.IsMaximal := PrincipalIdealRing.isMaximal_of_irreducible hP
  let : Field (F[X] ⧸ I) := Ideal.Quotient.field I
  let π : F[X] →+* (F[X] ⧸ I) := Ideal.Quotient.mk I
  let ι : F →+* (F[X] ⧸ I) := π.comp Polynomial.C
  have hι_inj : Function.Injective ι := ι.injective
  -- Every element of `ι '' Set.univ` is a root of `T^q - T` in K.
  let g : (F[X] ⧸ I)[X] := Polynomial.X ^ q - Polynomial.X
  have hq_pos : 0 < q := by omega
  have hg_deg : g.natDegree = q := by
    have hlt : (Polynomial.X : (F[X] ⧸ I)[X]).natDegree < (Polynomial.X ^ q : (F[X] ⧸ I)[X]).natDegree := by
      simp; omega
    change ((Polynomial.X : (F[X] ⧸ I)[X]) ^ q - Polynomial.X).natDegree = q
    rw [Polynomial.natDegree_sub_eq_left_of_natDegree_lt hlt, Polynomial.natDegree_X_pow]
  have hg_ne : g ≠ 0 := by
    intro h0
    have : g.natDegree = 0 := by rw [h0, Polynomial.natDegree_zero]
    omega
  -- All q distinct images ι(c) lie in g.roots.toFinset.
  let S : Finset (F[X] ⧸ I) := Finset.univ.image ι
  have hS_sub : S ⊆ g.roots.toFinset := by
    intro y hy
    rcases Finset.mem_image.mp hy with ⟨c, _, rfl⟩
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hg_ne, Polynomial.IsRoot.def]
    simp only [g, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X, ← map_pow, ← map_sub]
    rw [FiniteField.pow_card, sub_self, map_zero]
  have hS_card : S.card = q := by
    rw [Finset.card_image_of_injective _ hι_inj, Finset.card_univ]
  have hroots_card_le : g.roots.toFinset.card ≤ q := by
    calc
      g.roots.toFinset.card ≤ g.roots.card := Multiset.toFinset_card_le _
      _ ≤ g.natDegree := Polynomial.card_roots' g
      _ = q := hg_deg
  have hS_eq : S = g.roots.toFinset :=
    Finset.eq_of_subset_of_card_le hS_sub (by omega)
  -- Since P ∣ P^a ∣ f^q - f, π(f) is a root of g, hence lies in S = ι '' univ.
  have hPf : P ∣ f ^ q - f := dvd_trans (dvd_pow_self P ha) hfix
  have hπ_root : π f ∈ g.roots.toFinset := by
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hg_ne, Polynomial.IsRoot.def]
    simp only [g, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X, ← map_pow, ← map_sub]
    exact Ideal.Quotient.eq_zero_iff_mem.mpr (Ideal.mem_span_singleton.mpr hPf)
  rw [← hS_eq] at hπ_root
  rcases Finset.mem_image.mp hπ_root with ⟨c, _, hc⟩
  have hdiv1 : P ∣ f - Polynomial.C c := by
    apply Ideal.mem_span_singleton.mp
    apply Ideal.Quotient.eq_zero_iff_mem.mp
    have : π f - ι c = 0 := sub_eq_zero.mpr hc.symm
    simpa [ι, map_sub] using this
  -- Step 2: Lift to F[X] / (P^a) and apply `nilpotent_fixed_eq_zero`.
  let Ia : Ideal F[X] := Ideal.span {P ^ a}
  let πa : F[X] →+* (F[X] ⧸ Ia) := Ideal.Quotient.mk Ia
  let n : F[X] ⧸ Ia := πa (f - Polynomial.C c)
  have hnil : IsNilpotent n := by
    refine ⟨a, ?_⟩
    rw [← map_pow]
    apply Ideal.Quotient.eq_zero_iff_mem.mpr
    exact Ideal.mem_span_singleton.mpr (pow_dvd_pow_of_dvd hdiv1 a)
  -- Frobenius additivity in characteristic p gives (f - C c)^q = f^q - C c.
  obtain ⟨p, hp⟩ := CharP.exists F
  have : CharP F p := hp
  have hp_ne : p ≠ 0 := by
    have hq_dvd : p ∣ q := (CharP.cast_eq_zero_iff F p q).mp (by simp [q])
    intro hp0
    subst hp0
    have hq0 : q = 0 := zero_dvd_iff.mp hq_dvd
    omega
  have : Fact p.Prime := ⟨(CharP.char_is_prime_or_zero F p).resolve_right hp_ne⟩
  obtain ⟨e, _, hcard⟩ := FiniteField.card F p
  have : CharP F[X] p := Polynomial.charP
  have hsub_pow : (f - Polynomial.C c) ^ q = f ^ q - Polynomial.C c := by
    have hq_eq : q = p ^ (e : ℕ) := by simpa [q] using hcard
    rw [hq_eq, sub_eq_add_neg, add_pow_char_pow]
    have hneg_pow : (-Polynomial.C c) ^ p ^ (e : ℕ) = -Polynomial.C c := by
      have hCc : (Polynomial.C c) ^ p ^ (e : ℕ) = Polynomial.C c := by
        rw [← map_pow, ← hq_eq, FiniteField.pow_card]
      by_cases hp2 : p = 2
      · subst hp2
        have hchar2 : (-1 : F[X]) = 1 := by
          have : (1 : F[X]) + 1 = 0 := by
            have := CharP.cast_eq_zero F[X] 2
            simpa [one_add_one_eq_two] using this
          exact (eq_neg_of_add_eq_zero_left this).symm
        calc
          (-Polynomial.C c) ^ 2 ^ (e : ℕ) = ((-1 : F[X]) * Polynomial.C c) ^ 2 ^ (e : ℕ) := by ring
          _ = (Polynomial.C c) ^ 2 ^ (e : ℕ) := by rw [hchar2, one_mul]
          _ = Polynomial.C c := hCc
          _ = -Polynomial.C c := by
                rw [eq_neg_iff_add_eq_zero]
                have h2 : (2 : F[X]) = 0 := by simpa using CharP.cast_eq_zero F[X] 2
                calc
                  Polynomial.C c + Polynomial.C c = (2 : F[X]) * Polynomial.C c := by ring
                  _ = 0 * Polynomial.C c := by rw [h2]
                  _ = 0 := zero_mul _
      · have hp_odd : Odd p := (Fact.out : p.Prime).odd_of_ne_two hp2
        have hpow_odd : Odd (p ^ (e : ℕ)) := hp_odd.pow
        rw [hpow_odd.neg_pow, hCc]
    rw [hneg_pow, ← sub_eq_add_neg]
  have hn_fix : n ^ q = n := by
    apply sub_eq_zero.mp
    rw [← map_pow, ← map_sub]
    apply Ideal.Quotient.eq_zero_iff_mem.mpr
    apply Ideal.mem_span_singleton.mpr
    have heq : (f - Polynomial.C c) ^ q - (f - Polynomial.C c) = f ^ q - f := by
      rw [hsub_pow]; ring
    rw [heq]
    exact hfix
  have hn0 : n = 0 := nilpotent_fixed_eq_zero hq_ge hnil hn_fix
  exact ⟨c, Ideal.mem_span_singleton.mp (Ideal.Quotient.eq_zero_iff_mem.mp hn0)⟩

/-- Ye & Zhang `lem::queries` Step 2 (unit separation on distinct primary blocks):
if `z` is congruent to distinct field scalars `c₁ ≠ c₂` modulo `P^a` and `Q^b`, then
`Q^b` is coprime to `z - C c₁`. -/
theorem coprime_separator_of_distinct_scalars {F : Type*} [Field F]
    {Q z : F[X]} {b : ℕ} {c₁ c₂ : F} (hne : c₁ ≠ c₂)
    (h₂ : Q ^ b ∣ z - Polynomial.C c₂) :
    IsCoprime (Q ^ b) (z - Polynomial.C c₁) := by
  have hd_ne : c₂ - c₁ ≠ 0 := sub_ne_zero.mpr hne.symm
  rcases h₂ with ⟨w, hw⟩
  refine ⟨-(Polynomial.C (c₂ - c₁)⁻¹ * w), Polynomial.C (c₂ - c₁)⁻¹, ?_⟩
  have hrel : (z - Polynomial.C c₁) - Q ^ b * w = Polynomial.C (c₂ - c₁) := by
    rw [← hw, map_sub]
    ring
  calc
    -(Polynomial.C (c₂ - c₁)⁻¹ * w) * Q ^ b + Polynomial.C (c₂ - c₁)⁻¹ * (z - Polynomial.C c₁)
      = Polynomial.C (c₂ - c₁)⁻¹ * ((z - Polynomial.C c₁) - Q ^ b * w) := by ring
    _ = Polynomial.C (c₂ - c₁)⁻¹ * Polynomial.C (c₂ - c₁) := by rw [hrel]
    _ = Polynomial.C ((c₂ - c₁)⁻¹ * (c₂ - c₁)) := by rw [← map_mul]
    _ = 1 := by rw [inv_mul_cancel₀ hd_ne, map_one]

/-- Exact operator splitting from an explicit Bezout witness (characteristic-free):
if `s * u + t * v = 1` in `R[X]` and `(u * v)(A) = 0` for `A ∈ End_R(M)`, then
`E₁ = (t * v)(A)` and `E₂ = (s * u)(A)` are complementary, commuting, orthogonal
idempotents yielding `M = ker u(A) ⊕ ker v(A)` and `A = A E₁ + A E₂`. -/
theorem coprime_factor_operator_split {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (A : Module.End R M) (u v s t : R[X])
    (hbez : s * u + t * v = 1)
    (hann : Polynomial.aeval A (u * v) = 0) :
    let E₁ : Module.End R M := Polynomial.aeval A (t * v)
    let E₂ : Module.End R M := Polynomial.aeval A (s * u)
    E₁ + E₂ = 1 ∧
    E₁ * E₁ = E₁ ∧
    E₂ * E₂ = E₂ ∧
    E₁ * E₂ = 0 ∧
    E₂ * E₁ = 0 ∧
    Polynomial.aeval A u * E₁ = 0 ∧
    Polynomial.aeval A v * E₂ = 0 ∧
    A * E₁ = E₁ * A ∧
    A * E₂ = E₂ * A ∧
    A = A * E₁ + A * E₂ ∧
    IsCompl (LinearMap.ker (Polynomial.aeval A u)) (LinearMap.ker (Polynomial.aeval A v)) := by
  intro E₁ E₂
  have hsum : E₁ + E₂ = 1 := by
    change Polynomial.aeval A (t * v) + Polynomial.aeval A (s * u) = 1
    rw [← map_add, add_comm, hbez, map_one]
  have h12 : E₁ * E₂ = 0 := by
    change Polynomial.aeval A (t * v) * Polynomial.aeval A (s * u) = 0
    rw [← map_mul]
    have : t * v * (s * u) = (t * s) * (u * v) := by ring
    rw [this, map_mul, hann, mul_zero]
  have h21 : E₂ * E₁ = 0 := by
    change Polynomial.aeval A (s * u) * Polynomial.aeval A (t * v) = 0
    rw [← map_mul]
    have : s * u * (t * v) = (s * t) * (u * v) := by ring
    rw [this, map_mul, hann, mul_zero]
  have h11 : E₁ * E₁ = E₁ := by
    calc
      E₁ * E₁ = E₁ * (E₁ + E₂) := by rw [mul_add, h12, add_zero]
      _ = E₁ * 1 := by rw [hsum]
      _ = E₁ := mul_one _
  have h22 : E₂ * E₂ = E₂ := by
    calc
      E₂ * E₂ = (E₁ + E₂) * E₂ := by rw [add_mul, h12, zero_add]
      _ = 1 * E₂ := by rw [hsum]
      _ = E₂ := one_mul _
  have hu1 : Polynomial.aeval A u * E₁ = 0 := by
    change Polynomial.aeval A u * Polynomial.aeval A (t * v) = 0
    rw [← map_mul]
    have : u * (t * v) = t * (u * v) := by ring
    rw [this, map_mul, hann, mul_zero]
  have hv2 : Polynomial.aeval A v * E₂ = 0 := by
    change Polynomial.aeval A v * Polynomial.aeval A (s * u) = 0
    rw [← map_mul]
    have : v * (s * u) = s * (u * v) := by ring
    rw [this, map_mul, hann, mul_zero]
  have hX : Polynomial.aeval A (Polynomial.X : R[X]) = A := Polynomial.aeval_X A
  have hc1 : A * E₁ = E₁ * A := by
    have hcomm : Polynomial.aeval A (Polynomial.X : R[X]) * Polynomial.aeval A (t * v) =
        Polynomial.aeval A (t * v) * Polynomial.aeval A (Polynomial.X : R[X]) := by
      rw [← map_mul, ← map_mul, mul_comm]
    rw [hX] at hcomm
    exact hcomm
  have hc2 : A * E₂ = E₂ * A := by
    have hcomm : Polynomial.aeval A (Polynomial.X : R[X]) * Polynomial.aeval A (s * u) =
        Polynomial.aeval A (s * u) * Polynomial.aeval A (Polynomial.X : R[X]) := by
      rw [← map_mul, ← map_mul, mul_comm]
    rw [hX] at hcomm
    exact hcomm
  have hA : A = A * E₁ + A * E₂ := by
    calc
      A = A * 1 := (mul_one A).symm
      _ = A * (E₁ + E₂) := by rw [hsum]
      _ = A * E₁ + A * E₂ := mul_add A E₁ E₂
  have hcompl : IsCompl (LinearMap.ker (Polynomial.aeval A u)) (LinearMap.ker (Polynomial.aeval A v)) := by
    refine ⟨?_, ?_⟩
    · rw [disjoint_iff]
      ext x
      simp only [Submodule.mem_inf, LinearMap.mem_ker, Submodule.mem_bot]
      constructor
      · rintro ⟨hux, hvx⟩
        have h1 : (Polynomial.aeval A (s * u + t * v)) x = x := by rw [hbez, map_one]; rfl
        rw [map_add, map_mul, map_mul] at h1
        change (Polynomial.aeval A s) ((Polynomial.aeval A u) x) +
          (Polynomial.aeval A t) ((Polynomial.aeval A v) x) = x at h1
        rw [hux, hvx, map_zero, map_zero, add_zero] at h1
        exact h1.symm
      · rintro rfl
        exact ⟨map_zero _, map_zero _⟩
    · rw [codisjoint_iff]
      ext x
      simp only [Submodule.mem_top, iff_true]
      have hx : E₁ x + E₂ x = x := by
        have := congrArg (fun T : Module.End R M => T x) hsum
        simpa using this
      have h1_mem : E₁ x ∈ LinearMap.ker (Polynomial.aeval A u) := by
        rw [LinearMap.mem_ker]
        have := congrArg (fun T : Module.End R M => T x) hu1
        simpa using this
      have h2_mem : E₂ x ∈ LinearMap.ker (Polynomial.aeval A v) := by
        rw [LinearMap.mem_ker]
        have := congrArg (fun T : Module.End R M => T x) hv2
        simpa using this
      rw [← hx]
      exact Submodule.add_mem_sup h1_mem h2_mem
  exact ⟨hsum, h11, h22, h12, h21, hu1, hv2, hc1, hc2, hA, hcompl⟩

/-- Soundness of pairwise coprimality verification on distinct irreducible factors:
if `P` and `Q` are coprime, then any prime-power factors `P ^ a` and `Q ^ b` are coprime. -/
theorem coprime_powers_of_bezout {R : Type*} [CommRing R] {P Q s t : R[X]}
    (hbez : s * P + t * Q = 1) (a b : ℕ) :
    IsCoprime (P ^ a) (Q ^ b) :=
  (show IsCoprime P Q from ⟨s, t, hbez⟩).pow

/-- Soundness of exact primary-block multiplicity check in `verify.py`:
for a monic irreducible `P : F[X]`, `a ≥ 1`, and `B ∈ End_F(V)`,
checking `P(B)^a = 0` and `P(B)^(a - 1) ≠ 0` uniquely certifies `minpoly F B = P^a`. -/
theorem minpoly_eq_irred_pow_of_bounds {F V : Type*} [Field F] [AddCommGroup V] [Module F V]
    [FiniteDimensional F V] (B : Module.End F V) {P : F[X]} (hP_monic : P.Monic)
    (hP_irred : Irreducible P) {a : ℕ} (ha : 1 ≤ a)
    (hzero : Polynomial.aeval B (P ^ a) = 0)
    (hnz : Polynomial.aeval B (P ^ (a - 1)) ≠ 0) :
    minpoly F B = P ^ a := by
  have hdvd : minpoly F B ∣ P ^ a := minpoly.dvd F B hzero
  have hm_monic : (minpoly F B).Monic := minpoly.monic (Algebra.IsIntegral.isIntegral (R := F) B)
  obtain ⟨k, hka, hassoc⟩ := (dvd_prime_pow hP_irred.prime a).mp hdvd
  have hk_eq : minpoly F B = P ^ k :=
    Polynomial.eq_of_monic_of_associated hm_monic (hP_monic.pow k) hassoc
  have hk_ge : a ≤ k := by
    by_contra hlt
    have hk_le : k ≤ a - 1 := by omega
    have hdiv : minpoly F B ∣ P ^ (a - 1) := by
      rw [hk_eq]
      exact pow_dvd_pow P hk_le
    rcases hdiv with ⟨q, hq⟩
    apply hnz
    rw [hq, map_mul, minpoly.aeval, zero_mul]
  have : k = a := le_antisymm hka hk_ge
  rw [hk_eq, this]

#print axioms nilpotent_fixed_eq_zero
#print axioms fixed_poly_mod_irred_pow_const
#print axioms coprime_separator_of_distinct_scalars
#print axioms coprime_factor_operator_split
#print axioms coprime_powers_of_bezout
#print axioms minpoly_eq_irred_pow_of_bounds

end TgrFiniteField01
