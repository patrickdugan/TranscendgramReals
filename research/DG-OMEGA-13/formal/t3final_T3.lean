/-
T3 adjunct theorem - TGR-OMEGA-13 THEORY.md section 4 ("Blind outcomes, exact
all-horizon value") and its two consequences.

VERIFIED-UNCOMPILED
-------------------
Lean 4 + Mathlib style formalization of the theorem STATEMENTS below. The proofs are
the sketches dictated by section 4 and are carried as comments; every declaration is
`sorry`ed and the file was NOT compiled: the Lean/Mathlib toolchain is unavailable in
this environment (task constraints: disk 98% full, installation forbidden). Status,
sha256 and the formal statement are recorded in receipt.json next to this file.
-/
import Mathlib

namespace TGRomega13.T3

/-! Parameters (section 4): unit price t > 0, p = 3/5, q = 2/5, x = 2^(-t). -/

def pp : ℝ := 3 / 5
def qq : ℝ := 2 / 5

def xx (t : ℝ) : ℝ := Real.rpow 2 (-t)

/-- P_s = p + q * x^s for real s (section 4). -/
def P (t s : ℝ) : ℝ := pp + qq * Real.rpow (xx t) s

/-- G_s = -log2 P_s (section 4). -/
def G (t s : ℝ) : ℝ := -(Real.logb 2 (P t s))

lemma P_pos (t s : ℝ) : 0 < P t s := by sorry
  /- Sketch: pp, qq > 0 and Real.rpow is positive. -/

lemma G_strictConcave (t : ℝ) (ht : 0 < t) : StrictConcaveOn (Set.univ : Set ℝ) (G t) := by
  sorry
  /- Sketch: write c := t * ln 2 > 0, so x^s = exp (-c*s) and P = p + q * exp(-c*s).
     Then G'' s = -(1 / ln 2) * p * q * (ln x)^2 * x^s / (p + q * x^s)^2 < 0
     because p, q > 0, x != 1 and x^s > 0. Strict concavity follows from the sign of
     the second derivative (second-derivative test). -/

lemma G_midpoint_strict (t : ℝ) (ht : 0 < t) (d : ℝ) :
    G t (d + 1 / 2) > (G t d + G t (d + 1)) / 2 := by
  sorry
  /- Sketch: strict concavity at the midpoint of the distinct points d and d + 1
     (weight 1/2 each). -/

/-! Linear interpolation on integer lengths ("tilde" in section 4). -/
def tildeJ (Jprev : ℕ → ℝ) (m : ℝ) : ℝ :=
  let d := Nat.floor m
  let f := m - d
  (1 - f) * Jprev d + f * Jprev (d + 1)

/-- Exact all-horizon value J(n,k), completely uninformative private bits, section 4:
    J(n,1) = G_n and J(n,k) = max_{1 <= s <= n-k+1} [G_s + J~(n-s, k-1)]. -/
noncomputable def J : ℝ → ℕ → ℕ → ℝ
  | t, 0, _ => 0
  | t, 1, n => G t n
  | t, (k + 2), n =>
      if n < k + 2 then 0
      else sSup { v | ∃ s : ℝ, 1 ≤ s ∧ s ≤ (n : ℝ) - (k + 2) + 1 ∧
                        v = G t s + tildeJ (fun j => J t (k + 1) j) ((n : ℝ) - s) }

/-! Continuous relaxation used by the sup-convolution route. -/
noncomputable def F (t : ℝ) (k : ℕ) (L : ℝ) : ℝ :=
  sSup { v | ∃ s : ℝ, 1 ≤ s ∧ s ≤ L - (k : ℝ) + 1 ∧
              v = G t s + tildeJ (fun j => J t (k - 1) j) (L - s) }

lemma F_eq_J (t : ℝ) (k n : ℕ) (hk : 1 ≤ k) (hkn : k ≤ n) :
    F t k (n : ℝ) = J t k n := by
  sorry
  /- Sketch: at the integer L = n the constraint sets coincide
     (s <= n - k + 1 iff 1 <= s and n - s >= k - 1), so the suprema agree; restriction
     to the integer lattice. -/

lemma F_concave (t : ℝ) (ht : 0 < t) (k : ℕ) (hk : 1 ≤ k) :
    ConcaveOn (Set.Ici (k : ℝ)) (F t k) := by
  sorry
  /- Sketch (sup-convolution, section 4): F t k L is the supremum over a + b = L with
     1 <= a and b >= k - 1 of G a + tildeJ_{k-1} b. Each summand is concave jointly in
     (a, b) (G concave by G_strictConcave; tildeJ_{k-1} concave on [k-1, inf) by
     induction on k via tilde_concave below). The feasible set is convex and the
     hyperplane a + b = L is convex, so sup-convolution of concave functions over a
     convex domain is concave in L. On each segment between integers the maximization
     is one-dimensional; the sup-convolution packages all segments at once, and
     restriction to the integer lattice preserves discrete concavity. -/

lemma tilde_concave (t : ℝ) (k : ℕ) (hk : 1 ≤ k)
    (hconc : ∀ n, k ≤ n → J t k (n + 1) + J t k (n - 1) ≤ 2 * J t k n) :
    ConcaveOn (Set.Ici (k : ℝ)) (tildeJ (fun j => J t k j)) := by
  sorry
  /- Sketch: the piecewise-linear interpolant of a discretely concave sequence is
     concave: the slopes J t k (j+1) - J t k j are nonincreasing in j by hconc, and a
     polygonal chain with nonincreasing slopes is concave on [k, inf). -/

/-! Adjunct theorem T3(a): the one-dimensional maximization of a concave function on
    each segment stays concave in n (sup-convolution, then restriction to the integer
    lattice). -/
theorem T3a_concavity_in_n (t : ℝ) (ht : 0 < t) (k n : ℕ) (hk : 1 ≤ k) (hkn : k + 1 ≤ n) :
    J t k (n + 1) + J t k (n - 1) ≤ 2 * J t k n := by
  sorry
  /- Sketch: induction on k. Base k = 1: J t 1 m = G t m and G is concave on RR
     (G_strictConcave), so the restriction to integers is discretely concave.
     Step: J t k n = F t k n (F_eq_J) and F t k is concave on [k, inf) by sup-convolution
     (F_concave, using tilde_concave with the induction hypothesis at k - 1).
     Restriction to the integer lattice of a concave function preserves discrete
     concavity: concavity at the midpoint of n - 1 and n + 1 gives exactly
     J(n+1) + J(n-1) <= 2 J(n). Hence the maximization stays concave in n. -/

/-! Adjunct theorem T3(b): blind timing ties equal replay if K divides N, since
    J <= K * G_{N/K} by concavity. -/
theorem T3b_divisible_tie (t : ℝ) (ht : 0 < t) (K m : ℕ) (hK : 1 ≤ K) (hm : 1 ≤ m) :
    J t K (K * m) = (K : ℝ) * G t m := by
  sorry
  /- Sketch: upper bound J t k n <= k * G t (n / k) for all n >= k >= 1 by induction on
     k (J_le below): J t k n = G s + tildeJ_{k-1} (n - s) <= G s + (k-1) * G((n-s)/(k-1))
     (induction hypothesis at integers, plus chord-below-graph for the concave function
     (k-1) * G(·/(k-1))), and Jensen with weights 1/k, (k-1)/k and s + (n - s) = n gives
     G s + (k-1) * G((n-s)/(k-1)) <= k * G (n / k) by concavity of G.
     With K | N, N = K * m: J t K N <= K * G (N / K) = K * G m by concavity.
     Lower bound: equal replay is feasible; take s = m so the continuation is the
     integer (K-1)*m, and induction gives J t K (K*m) >= G m + J t (K-1) ((K-1)*m)
     >= K * G m. Hence equality: blind timing ties equal replay when K divides N. -/

lemma J_le (t : ℝ) (ht : 0 < t) (k n : ℕ) (hk : 1 ≤ k) (hkn : k ≤ n) :
    J t k n ≤ (k : ℝ) * G t ((n : ℝ) / k) := by
  sorry
  /- Sketch: induction on k as in T3b; concavity of G gives the Jensen step. -/

/-! Adjunct theorem T3(c): if lengths differ, take two adjacent balanced lengths d, d+1
    first and randomize their order with a hidden coin; strict concavity gives
    G_{d+1/2} > (G_d + G_{d+1})/2, proving strict improvement for every nondivisible
    horizon and interior budget, even with no informative feedback. -/
theorem T3c_strict_improvement (t : ℝ) (ht : 0 < t) (N K : ℕ) (hK : 2 ≤ K) (hKN : K ≤ N - 1)
    (hnd : ¬ (K ∣ N)) :
    let d := N / K
    let r := N % K
    J t K N > ((K - r : ℕ) : ℝ) * G t ((d : ℕ) : ℝ) + ((r : ℕ) : ℝ) * G t ((d + 1 : ℕ) : ℝ) := by
  sorry
  /- Sketch (section 4): lengths differ, so take two adjacent balanced lengths d, d+1
     first and randomize their order with a hidden coin independent of the record.
     Strict concavity gives G_{d+1/2} > (G_d + G_{d+1})/2 (G_midpoint_strict), i.e. the
     interior balanced price of the pair beats the deterministic adjacent pair by
     2*G_{d+1/2} - (G_d + G_{d+1}) > 0. The other blocks contribute the average, so
     evaluating at the interior balanced price proves the strict improvement
     J t K N > (K - r)*G_d + r*G_{d+1} for every nondivisible horizon N and interior
     budget 2 <= K <= N - 1, even with completely uninformative private bits (the
     recursion of section 4). No universal positive cutoff can describe these
     schedules (remark of section 4; not formalized here). -/

end TGRomega13.T3
