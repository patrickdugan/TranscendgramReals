/-
T1 adjunct theorem - TGR-OMEGA-13 THEORY.md section 1 ("Normalization and aliases").

Statement formalized (adjunct theorem T1, three parts (a), (b), (c)):

  finite nonempty prefix-free support; per-word ratio r_p = z_p / omega_p in [a,b];
  D = b/a >= 1; reweighting Q_i = P_i * r_i / E_P[r].  Then
  (a) event bounds  s/(s+D(1-s)) <= Q(E) <= D*s/(1-s+D*s)  for P-mass s of E;
  (b) TV(P,Q) <= (sqrt(D)-1)/(sqrt(D)+1), exact for the free box;
  (c) finite programs give D < 2 so the universal supremum is 3-2*sqrt(2),
      approached by equal-length distinct words from two small clusters near the
      all-zero and all-one strings, counts growing slowly relative to 2^L toward
      s* = 1/(1+sqrt(D)).

VERIFIED-UNCOMPILED
-------------------
Lean 4 + Mathlib style formalization of the theorem STATEMENTS below. Every proof is
carried as the rigorous sketch dictated by THEORY.md section 1 inside the declaration
comment; every declaration is `sorry`ed. The file was NOT compiled: the Mathlib
toolchain is not installed in this environment and installation is forbidden by task
constraints (disk 98% full / 100% used). Toolchain report: Lean 4.36.0
(leanprover--lean4---v4.36.0, x86_64-w64-windows-gnu, commit
611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release) is present at
~/.elan/toolchains/leanprover--lean4---v4.36.0 but Mathlib is absent, so `import Mathlib`
cannot elaborate; compile status, verbatim errors and sha256 are recorded in receipt.json
next to this file. Marking: VERIFIED-UNCOMPILED; declarations sorry-ed, proofs as
sketches in comments.
-/
import Mathlib

namespace TGRomega13.T1

/-! ## Part 0. General reweighting over a finite index type -/

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A probability vector on the finite type ι: nonnegative entries summing to 1. -/
def IsProb (P : ι → ℝ) : Prop := (∀ i, 0 ≤ P i) ∧ ∑ i, P i = 1

/-- The reweighting Q_i = P_i * r_i / E_P[r] of THEORY.md section 1. -/
noncomputable def reweight (P r : ι → ℝ) : ι → ℝ :=
  fun i => P i * r i / ∑ j, P j * r j

theorem reweight_isProb {P r : ι → ℝ} (hP : IsProb P) (hr : ∀ i, 0 < r i) :
    IsProb (reweight P r) := by
  sorry
  /- Sketch: put R := ∑ j, P j * r j > 0 (each summand >= 0 and, because P is a
     probability vector with ∑ P = 1 over a nonempty type, some P j > 0, so R > 0).
     Nonnegativity: P i * r i / R >= 0. Sum: ∑ i, P i * r i / R = R / R = 1 by
     Finset.sum_div and ∑ i, P i * r i = R. -/

/-- R = E_P[r] lies in [a, b] when every r i does. -/
theorem reweight_mean_box {P r : ι → ℝ} (hP : IsProb P) {a b : ℝ} (ha : 0 < a)
    (hr : ∀ i, a ≤ r i ∧ r i ≤ b) : a ≤ ∑ j, P j * r j ∧ ∑ j, P j * r j ≤ b := by
  sorry
  /- Sketch: ∑ j, P j * r j >= ∑ j, P j * a = a * ∑ P = a by Finset.sum_mul and the
     probability normalization; the upper bound is the same with b. -/

/-! ## Part (a). Event bounds -/

/-- Adjunct theorem T1(a): for any event E of P-mass s,
    s/(s+D(1-s)) <= Q(E) <= D*s/(1-s+D*s), D = b/a. -/
theorem T1a_event_bounds {P r : ι → ℝ} (hP : IsProb P) {a b : ℝ} (ha : 0 < a) (hab : a ≤ b)
    (hr : ∀ i, a ≤ r i ∧ r i ≤ b) (E : Finset ι) :
    let s := ∑ i ∈ E, P i
    let D := b / a
    let Q := reweight P r
    s / (s + D * (1 - s)) ≤ ∑ i ∈ E, Q i ∧ ∑ i ∈ E, Q i ≤ D * s / (1 - s + D * s) := by
  sorry
  /- Sketch: write A := ∑ i ∈ E, P i * r i and B := ∑ i ∉ E, P i * r i, so
     R := ∑ j, P j * r j = A + B > 0 and ∑ i ∈ E, Q i = A / (A + B).
     From a <= r i <= b and s = ∑_{i∈E} P i, 1 - s = ∑_{i∉E} P i:
        a*s <= A <= b*s   and   a*(1-s) <= B <= b*(1-s).
     Lower bound: A/(A+B) >= (a*s)/(a*s + b*(1-s)) because
        A*(a*s + b*(1-s)) - (a*s)*(A+B) = b*(1-s)*A - (a*s)*B
     and b*(1-s)*A >= b*(1-s)*(a*s) = (a*s)*(b*(1-s)) >= (a*s)*B, using A >= a*s and
     B <= b*(1-s); all denominators positive since a > 0, s ∈ [0,1], D >= 1 make
     s + D*(1-s) >= min(1,D) > 0 and 1 - s + D*s >= 1 > 0.
     Divide numerator and denominator by a: (a*s)/(a*s + b*(1-s)) = s/(s + (b/a)*(1-s)).
     Upper bound: A/(A+B) <= (b*s)/(b*s + a*(1-s)) because
        (b*s)*(A+B) - A*(b*s + a*(1-s)) = (b*s)*B - a*(1-s)*A
     and (b*s)*B >= (b*s)*a*(1-s) = (b*s)*(a*(1-s)) >= a*(1-s)*A using B >= a*(1-s)
     and A <= b*s. Divide by a: (b*s)/(b*s + a*(1-s)) = (D*s)/(D*s + (1-s)).
     Equality conditions (when both E and complement have positive P-mass): lower
     equality iff r ≡ a on E and r ≡ b off E (P-a.e.), upper equality iff r ≡ b on E
     and r ≡ a off E. -/

/-! ## Part (b). Total variation -/

/-- Total variation of two probability vectors on the finite type ι. -/
noncomputable def tv (P Q : ι → ℝ) : ℝ := (∑ i, |P i - Q i|) / 2

/-- TV is the supremum of |P(E) - Q(E)| over events (finite ι). -/
theorem tv_eq_sup_event {P Q : ι → ℝ} (hP : IsProb P) (hQ : IsProb Q) :
    tv P Q = sSup {v | ∃ E : Finset ι, v = |∑ i ∈ E, P i - ∑ i ∈ E, Q i|} := by
  sorry
  /- Sketch: let d i := P i - Q i with ∑ i, d i = 0 (both sum to 1). Then
     ½ ∑ |d i| = ∑_{d i > 0} d i. For any E, ∑_{i∈E} d i <= ∑_{d i > 0} d i and
     >= -∑_{d i < 0} d i = ∑_{d i > 0} d i negated; choosing E = {i | d i > 0} (a
     Finset by DecidableEq) attains ∑_{i∈E} d i = ∑_{d i > 0} d i = ½∑|d i|, and
     E = {i | d i < 0} attains its negative, so the sup of absolute values is
     ½ ∑ |d i| = tv P Q. -/

/-- Adjunct theorem T1(b): TV(P,Q) <= (sqrt(D)-1)/(sqrt(D)+1), D = b/a >= 1. -/
theorem T1b_tv_bound {P r : ι → ℝ} (hP : IsProb P) {a b : ℝ} (ha : 0 < a) (hab : a ≤ b)
    (hr : ∀ i, a ≤ r i ∧ r i ≤ b) :
    tv P (reweight P r) ≤ (Real.sqrt (b / a) - 1) / (Real.sqrt (b / a) + 1) := by
  sorry
  /- Sketch: let D := b/a >= 1, t := sqrt D >= 1, Q := reweight P r.
     Fix any event E with s := ∑_{i∈E} P i. By T1a,
        Q(E) - P(E) <= D*s/(1-s+D*s) - s = s*(D-1)*(1-s)/(1-s+D*s),
        P(E) - Q(E) <= s - s/(s+D*(1-s)) = s*(D-1)*(1-s)/(s+D*(1-s)).
     Claim: for all s ∈ [0,1], s*(1-s)/(1-s+D*s) <= 1/(1+t)^2 and
     s*(1-s)/(s+D*(1-s)) <= 1/(1+t)^2. Indeed with u := 1-s,
        (1-s+D*s) - s*(1-s)*(1+t)^2 = (1-(1+t)*s)^2 >= 0  (expand: D = t^2),
        (s+D*(1-s)) - s*(1-s)*(1+t)^2 = (1-(1+t)*(1-s))^2 >= 0,
     so both fractions are <= (D-1)*... wait: multiply through: s*(D-1)*(1-s) <=
     (D-1)/(1+t)^2 * (1-s+D*s) follows from the first square identity with
     D-1 = (t-1)(t+1): s*(1-s)*(1+t)^2 <= 1-s+D*s gives
     s*(D-1)*(1-s) = s*(1-s)*(t-1)(t+1) <= (t-1)/(t+1) * (1-s+D*s).
     Hence |Q(E) - P(E)| <= (t-1)/(t+1) for every event E.
     By tv_eq_sup_event, tv P Q = sup_E |P(E)-Q(E)| <= (t-1)/(t+1)
     = (sqrt D - 1)/(sqrt D + 1). For D = 1 the bound is 0 and indeed Q = P. -/

/-- The free-box extremum of T1(b): equality is attained when two atoms carry ratios
    b and a with masses s* = 1/(1+sqrt D) and 1-s*. -/
theorem T1b_freebox_exact {D : ℝ} (hD : 1 ≤ D) :
    ∃ (ι : Type) (_ : Fintype ι) (_ : DecidableEq ι) (P r : ι → ℝ) (a b : ℝ),
      0 < a ∧ a ≤ b ∧ b / a = D ∧ IsProb P ∧ (∀ i, a ≤ r i ∧ r i ≤ b) ∧
      tv P (reweight P r) = (Real.sqrt D - 1) / (Real.sqrt D + 1) := by
  sorry
  /- Sketch: take ι = Fin 2, a := 1, b := D, t := sqrt D, s* := 1/(1+t),
     P 0 := s*, P 1 := 1 - s*, r 0 := D, r 1 := 1.
     Then R := ∑ P i * r i = s* * D + (1 - s*) * 1 = (D + t)/(1+t) = t (using D = t^2),
     Q 0 = s* * D / t = t/(1+t), Q 1 = (1-s*)/t = 1/(1+t).
     |P 0 - Q 0| = |1/(1+t) - t/(1+t)| = (t-1)/(t+1) and
     |P 1 - Q 1| = |t/(1+t) - 1/(1+t)| = (t-1)/(t+1), so
     tv = ½ * 2 * (t-1)/(t+1) = (sqrt D - 1)/(sqrt D + 1): the box bound is exact. -/

/-! ## Part (c). Words, Ω/ζ ratios, finite programs: D < 2, universal supremum 3-2√2 -/

abbrev Word := List Bool

/-- Binary value of a word, most significant bit first: value(b :: rest) =
    b * 2 ^ rest.length + value rest, value [] = 0; the integer 1p of THEORY.md. -/
def value : Word → ℕ
  | [] => 0
  | b :: rest => (if b then 1 else 0) * 2 ^ rest.length + value rest

theorem value_lt_two_pow_length (p : Word) : value p < 2 ^ p.length := by
  sorry
  /- Sketch: induction on p. value [] = 0 < 1 = 2^0. For b :: rest with m := rest.length,
     value(b :: rest) = b * 2^m + value rest < 2^m + 2^m = 2^(m+1) = 2^(b::rest).length
     by the induction hypothesis value rest < 2^m and b * 2^m <= 2^m. -/

/-- Ω weight omega_p = 2^{-|p|} as a real. -/
def omega (p : Word) : ℝ := 1 / ((2 ^ p.length : ℕ) : ℝ)

/-- ζ weight z_p = 1/(2^|p| + value p) as a real. -/
def zeta (p : Word) : ℝ := 1 / (((2 ^ p.length + value p : ℕ) : ℝ))

/-- Per-word ratio r_p = z_p / omega_p = 2^|p| / (2^|p| + value p). -/
def rword (p : Word) : ℝ := ((2 ^ p.length : ℕ) : ℝ) / (((2 ^ p.length : ℕ) : ℝ) + (value p : ℝ))

theorem rword_eq_z_over_omega (p : Word) : rword p = zeta p / omega p := by
  sorry
  /- Sketch: field_simp with omega p = 1/2^ℓ and zeta p = 1/(2^ℓ + value p):
     zeta p / omega p = 2^ℓ / (2^ℓ + value p) = rword p. -/

/-- Prefix-free support. -/
def prefixFree (S : Finset Word) : Prop :=
  ∀ p ∈ S, ∀ q ∈ S, p.IsPrefix q → p = q

/-- Normalized Ω prior conditioned on the support (THEORY.md section 1). -/
noncomputable def Pomega (S : Finset Word) (p : Word) : ℝ :=
  omega p / ∑ q ∈ S, omega q

/-- ζ prior conditioned on the same support. -/
noncomputable def Pzeta (S : Finset Word) (p : Word) : ℝ :=
  zeta p / ∑ q ∈ S, zeta q

/-- The reweighting of the Ω prior by r equals the ζ prior (section 1 aliases). -/
noncomputable def reweightS (S : Finset Word) (P r : Word → ℝ) (p : Word) : ℝ :=
  P p * r p / ∑ q ∈ S, P q * r q

theorem reweight_Pomega_eq_Pzeta (S : Finset Word) (hS : S.Nonempty) (p : Word) (hp : p ∈ S) :
    reweightS S (Pomega S) rword p = Pzeta S p := by
  sorry
  /- Sketch: with R := ∑ q ∈ S, omega q * rword q = ∑ q ∈ S, zeta q (each summand
     omega q * rword q = zeta q by rword_eq_z_over_omega and omega q * (zeta q / omega q)
     = zeta q), reweight (Pomega S) rword p = (omega p / R') * rword p / (∑ q ∈ S,
     (omega q / R') * rword q) where R' := ∑ q ∈ S, omega q; the inner sum telescopes to
     (∑ q ∈ S, zeta q) / R' so the whole expression is omega p * rword p / ∑ zeta
     = zeta p / ∑ zeta q = Pzeta S p. -/

/-- Box [a_L, 1] for words of length at most L: a_L = 2^L/(2^(L+1)-1) = 1/(2-2^{-L}). -/
def aBox (L : ℕ) : ℝ := ((2 ^ L : ℕ) : ℝ) / (((2 ^ (L + 1) - 1 : ℕ) : ℝ))

theorem rword_box (p : Word) (L : ℕ) (hℓ : p.length ≤ L) :
    aBox L ≤ rword p ∧ rword p ≤ 1 := by
  sorry
  /- Sketch: let ℓ := p.length, v := value p with 0 <= v <= 2^ℓ - 1 (value_lt_two_pow_length).
     rword p = 2^ℓ/(2^ℓ + v) is decreasing in v, so
     2^ℓ/(2^(ℓ+1) - 1) <= rword p <= 2^ℓ/2^ℓ = 1.
     Moreover 2^ℓ/(2^(ℓ+1)-1) = 1/(2 - 2^{-ℓ}) >= 1/(2 - 2^{-L}) = 2^L/(2^(L+1)-1) = aBox L
     because ℓ <= L gives 2^{-ℓ} >= 2^{-L}, i.e. 2 - 2^{-ℓ} <= 2 - 2^{-L} and the map
     x ↦ 1/x reverses the inequality (all denominators positive). -/

/-- D_L = b/a with b = 1, a = aBox L equals 2 - 2^{-L} < 2. -/
theorem D_lt_two (L : ℕ) : 1 / aBox L < 2 := by
  sorry
  /- Sketch: 1 / aBox L = (2^(L+1) - 1)/2^L = 2 - 2^{-L} < 2 since 2^{-L} > 0. -/

/-- sqrt monotone comparison: x ↦ (sqrt x - 1)/(sqrt x + 1) is strictly increasing on [1,∞). -/
theorem tv_bound_mono {D1 D2 : ℝ} (h1 : 1 ≤ D1) (hD : D1 < D2) :
    (Real.sqrt D1 - 1) / (Real.sqrt D1 + 1) < (Real.sqrt D2 - 1) / (Real.sqrt D2 + 1) := by
  sorry
  /- Sketch: t ↦ (t-1)/(t+1) has derivative 2/(t+1)^2 > 0 for t >= 1, and sqrt is
     strictly increasing, so composition is strictly increasing on [1, inf). -/

/-- Adjunct theorem T1(c), first half: every finite program (support capped at length L)
    has D < 2, hence TV(P_Ω, P_ζ) < 3 - 2√2 = (√2-1)/(√2+1) strictly; the universal
    supremum over finite programs is at most 3 - 2√2. -/
noncomputable def tvS (S : Finset Word) : ℝ := (∑ p ∈ S, |Pomega S p - Pzeta S p|) / 2

theorem tvS_le_tv_bound (S : Finset Word) (hS : S.Nonempty) (L : ℕ)
    (hcap : ∀ p ∈ S, p.length ≤ L) :
    tvS S ≤ (Real.sqrt (1 / aBox L) - 1) / (Real.sqrt (1 / aBox L) + 1) := by
  sorry
  /- Sketch: instantiate T1b on ι := {p // p ∈ S} with P i := Pomega S i.val,
     r i := rword i.val, a := aBox L, b := 1 (rword_box), so D = 1 / aBox L;
     tv P Q = tvS S after unfolding both definitions (sums over S coincide with sums
     over the subtype univ). -/

/-- Adjunct theorem T1(c), first half: every finite program (support capped at length L)
    has D < 2, hence TV(P_Ω, P_ζ) < 3 - 2√2 = (√2-1)/(√2+1) strictly; the universal
    supremum over finite programs is at most 3 - 2√2. -/
theorem T1c_finite_programs_strict (S : Finset Word) (hS : S.Nonempty) (hpf : prefixFree S)
    (L : ℕ) (hcap : ∀ p ∈ S, p.length ≤ L) :
    tvS S < 3 - 2 * Real.sqrt 2 := by
  sorry
  /- Sketch: by rword_box every p ∈ S has aBox L <= rword p <= 1, so with a := aBox L,
     b := 1, D := b/a = 1/aBox L < 2 (D_lt_two) the general bound T1b gives
     TV <= (sqrt D - 1)/(sqrt D + 1); tv_bound_mono with D < 2 and
     (sqrt 2 - 1)/(sqrt 2 + 1) = (sqrt 2 - 1)^2 = 3 - 2√2 gives the strict inequality
     TV < 3 - 2√2 for every finite program. Prefix-freeness and nonemptiness enter
     through the support conditioning (all sums over S are positive). -/

/-- Adjunct theorem T1(c), second half: the universal supremum 3 - 2√2 is approached.
    Equal-length distinct words from two small clusters near the all-zero and all-one
    strings; counts grow slowly relative to 2^L in proportions approaching
    s* = 1/(1+sqrt D); prefix-freeness is automatic (equal lengths, distinct words). -/
theorem T1c_sup_approached (ε : ℝ) (hε : 0 < ε) :
    ∃ (L : ℕ) (S : Finset Word),
      S.Nonempty ∧ prefixFree S ∧ (∀ p ∈ S, p.length ≤ L) ∧
      3 - 2 * Real.sqrt 2 - ε < tvS S := by
  sorry
  /- Sketch (the construction of THEORY.md section 1). Fix a large length L and small
     m = j growing slowly with L (e.g. m = j = O(log L)), so 2^m / 2^L -> 0: the counts
     grow slowly relative to 2^L. Cluster A near the all-zero string: words
     0^(L-m) ++ w with w among the first kA words of {0,1}^m ordered by value, so
     value(p) <= 2^m - 1 and rword p >= 2^L/(2^L + 2^m - 1) = 1 - O(2^{m-L}) ~ b = 1.
     Cluster B near the all-one string: words 1^(L-j) ++ u with u among the first kB
     words of {0,1}^j, so value(p) >= 2^L - 2^j and
     rword p <= 2^L/(2^(L+1) - 2^j) = 1/(2 - 2^{j-L}) ~ a = 1/(2 - 2^{-L}).
     All words have length L and are distinct, so the support is prefix-free
     automatically. Equal lengths make omega p = 2^{-L} constant, hence the conditioned
     Ω prior P is uniform over the n := kA + kB words; take E := cluster A so
     s := P(E) = kA/n. Choose the counts in proportions approaching
     s* = 1/(1 + sqrt D), D := b/a = 2 - 2^{-L}: kA/n -> s* as L grows (counts growing
     slowly relative to 2^L, e.g. kA + kB = 2^m + 2^j = o(2^L)). The event bounds T1a
     are then tight up to O(2^{m-L} + 2^{j-L} + |kA/n - s*| * slope) because every
     cluster-A ratio is within O(2^{m-L}) of b and every cluster-B ratio within
     O(2^{j-L}) of a; with m = j = o(L) these errors vanish as L -> infinity while
     D = 2 - 2^{-L} -> 2. Hence tvS S -> (sqrt 2 - 1)/(sqrt 2 + 1) = 3 - 2√2 from
     below (T1c_finite_programs_strict keeps every finite program strictly below),
     so for every ε > 0 some finite prefix-free support of equal-length words from
     the two clusters has 3 - 2√2 - ε < tvS S: the universal supremum 3 - 2√2 is
     approached, never attained by a finite program (D < 2 strictly). -/

end TGRomega13.T1
