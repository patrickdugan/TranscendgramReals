/-
T4 adjunct theorem - TGR-OMEGA-13 THEORY.md section 5 ("Divisible horizons and a
counterexample to rescaling"), the short-block Cesaro slope lemma.

VERIFIED-UNCOMPILED
-------------------
Lean 4 + Mathlib style formalization of the theorem STATEMENTS below. The proofs are the
sketches dictated by section 5 and are carried as comments; every declaration is `sorry`ed
and the file was NOT compiled: the Lean/Mathlib toolchain is not installed in this
environment and installation is forbidden by task constraints (disk 98% full). Status,
sha256 and the formal statements are recorded in receipt.json next to this file.
-/
import Mathlib

namespace TGRomega13.T4

/-! Parameters (OMEGA-12 section 2, reused by OMEGA-13 section 5): p = 3/5, q = 2/5,
unit price t > 0, x = 2^(-t) in (0,1), block length d >= 2. -/

def pp : ℝ := 3 / 5
def qq : ℝ := 2 / 5

lemma pp_pos : 0 < pp := by norm_num [pp]
lemma qq_pos : 0 < qq := by norm_num [qq]

/-- x = 2^(-t), the per-use success factor (OMEGA-12 section 2: x = 2^(-t)). -/
def xx (t : ℝ) : ℝ := Real.rpow 2 (-t)

lemma xx_pos (t : ℝ) : 0 < xx t := by sorry
  /- Sketch: Real.rpow with positive base 2 is positive (`Real.rpow_pos`). -/

lemma xx_lt_one (t : ℝ) (ht : 0 < t) : xx t < 1 := by sorry
  /- Sketch: 2 ^ u is strictly increasing in u for base 2 > 1 (`Real.rpow_lt_rpow`),
     and -t < 0 with 2 ^ 0 = 1, so 2 ^ (-t) < 1. -/

lemma logb_xx (t : ℝ) (ht : 0 < t) : Real.logb 2 (xx t) = -t := by sorry
  /- Sketch: logb 2 (2 ^ u) = u * logb 2 2 = u because logb 2 2 = 1
     (`Real.logb_rpow`, `Real.logb_self`), and u = -t here. -/

/-- P_s = p + q * x^s for real s (OMEGA-12 section 2: P_j = p + q x^j). -/
def P (t s : ℝ) : ℝ := pp + qq * Real.rpow (xx t) s

lemma P_pos (t s : ℝ) (ht : 0 < t) : 0 < P t s := by sorry
  /- Sketch: pp > 0 and qq * x^s > 0 (rpow positive), so the sum is positive. -/

/-- y_s = q * x^s / P_s, the tilted favorable probability (OMEGA-12 section 2). -/
def y (t s : ℝ) : ℝ := qq * Real.rpow (xx t) s / P t s

lemma y_pos (t s : ℝ) (ht : 0 < t) : 0 < y t s := by sorry
lemma y_lt_one (t s : ℝ) (ht : 0 < t) : y t s < 1 := by sorry
  /- Sketch: y < 1 iff qq * x^s < pp + qq * x^s iff pp > 0, which holds. -/

lemma y_strictAnti (t : ℝ) (ht : 0 < t) : StrictAntiOn (y t) (Set.univ : Set ℝ) := by
  sorry
  /- Sketch: write c := -t * ln 2 < 0 so x^s = exp (c * s) (rpow_eq_exp_log_mul_log,
     log (xx t) = -t * ln 2). Then y s = qq * exp (c*s) / (pp + qq * exp (c*s)) and
     y' s = pp * qq * c * exp (c*s) / (pp + qq * exp (c*s))^2 < 0 because pp, qq > 0,
     c < 0, exp > 0. A negative derivative on all of RR gives strict decrease
     (Convex/MVT argument, or `HasDerivAt` + mean value theorem). -/

/-- G_s = -log2 P_s, the per-block cost (OMEGA-12 section 2: G_j = -log2 P_j). -/
def G (t s : ℝ) : ℝ := -(Real.logb 2 (P t s))

lemma deriv_logP (t s : ℝ) (ht : 0 < t) :
    HasDerivAt (fun u => Real.logb 2 (P t u)) (y t s * Real.logb 2 (xx t)) s := by
  sorry
  /- Sketch: logb 2 (P u) = log (P u) / log 2; P u = pp + qq * exp (c*u) with
     c = log (xx t) < 0, so d/du log P = qq * c * exp (c*u) / P u = y u * c and
     d/du logb 2 (P u) = y u * c / log 2 = y u * logb 2 (xx t). Chain rule. -/

lemma logP_secant (t d a : ℝ) (ht : 0 < t) (ha : a < d) :
    Real.logb 2 (P t a / P t d) = t * ∫ s in a..d, y t s := by
  sorry
  /- Sketch: by the fundamental theorem of calculus on [a, d],
     ∫ s in a..d, HasDerivAt-derivative = logb 2 (P t d) - logb 2 (P t a)
     (integral FTC / `intervalIntegral.integral_deriv_eq_sub`). The derivative is
     y s * logb 2 (xx t) = -t * y s (logb_xx), so
     -t * ∫ y = logb 2 (P t d) - logb 2 (P t a) = -logb 2 (P t a / P t d).
     Rearranging gives the claim (divide by -t, t > 0). -/

/-! Short block exponents s_j = d - 1/j for j = 1, 2, ... (section 5). -/
def s_j (d : ℝ) (j : ℕ) : ℝ := d - 1 / (j : ℝ)

def L (t d : ℝ) (j : ℕ) : ℝ := Real.logb 2 (P t (s_j d j) / P t d)

/-- Secant slope of G over [d - 1/j, d], times j: secSlope_j = j * log2(P_{d-1/j} / P_d)
    (section 5: the log ratio terms). -/
def secSlope (t d : ℝ) (j : ℕ) : ℝ := (j : ℝ) * L t d j

/-- Each term is the average of y_s over [d - 1/j, d]: barY_j = secSlope_j / t. -/
def barY (t d : ℝ) (j : ℕ) : ℝ := secSlope t d j / t

lemma barY_avg (t d : ℝ) (j : ℕ) (ht : 0 < t) (hj : 1 ≤ j) :
    barY t d j = (j : ℝ) * ∫ s in (s_j d j)..d, y t s := by
  sorry
  /- Sketch: by logP_secant with a = d - 1/j < d,
     logb 2 (P_{d-1/j} / P_d) = t * ∫ y, so secSlope_j / t = j * ∫_{d-1/j}^{d} y;
     dividing the interval integral by its length 1/j gives exactly the average of y
     over [d - 1/j, d] (integral_mul_div / interval length). -/



/-- C_J = prod_{j=1}^J (P_{d-1/j} / P_d)^(j/J), the exponential cost of hiding one short
    block uniformly among J blocks, divided by P_d^J (section 5). -/
def C (t d : ℝ) (J : ℕ) : ℝ :=
  ∏ j ∈ Finset.Icc 1 J, Real.rpow (P t (s_j d j) / P t d) ((j : ℝ) / (J : ℝ))

lemma C_one (t d : ℝ) (ht : 0 < t) : C t d 1 = P t (s_j d 1) / P t d := by
  sorry
  /- Sketch: Finset.Icc 1 1 = {1}, the single factor has exponent 1/1 = 1 and
     s_j d 1 = d - 1, so C_1 = P_{d-1} / P_d ("starting with P_{d-1} / P_d"). -/

lemma logC_sum (t d : ℝ) (J : ℕ) (ht : 0 < t) (hJ : 1 ≤ J) :
    Real.logb 2 (C t d J) = ∑ j ∈ Finset.Icc 1 J, ((j : ℝ) / (J : ℝ)) * L t d j := by
  sorry
  /- Sketch: every factor P_{d-1/j}/P_d is positive (P_pos), so logb 2 of the product
     is the sum of logb 2 of the factors (`Real.logb_prod`), and for a positive base
     logb 2 (a ^ r) = r * logb 2 a (`Real.logb_rpow`); (j/J) * logb 2 (P_{d-1/j}/P_d)
     = ((j:ℝ)/(J:ℝ)) * L t d j by definition of L. -/

/-! Adjunct theorem T4(a): the log ratio recursion of section 5. -/
theorem T4a_logratio_recursion (t d : ℝ) (J : ℕ) (ht : 0 < t) (hd : 2 ≤ d) (hJ : 2 ≤ J) :
    Real.logb 2 (C t d J)
      = L t d J + (1 - 1 / (J : ℝ)) * Real.logb 2 (C t d (J - 1)) := by
  sorry
  /- Sketch (section 5: "the log ratio is the sum of log2(P_{d-1/J}/P_d) and
     (1-1/J) log2 C_{J-1}, starting with P_{d-1}/P_d"). By logC_sum,
     log2 C_J = sum_{j=1}^{J} (j/J) L_j. Split off j = J: since J >= 2,
     Finset.Icc 1 J = insert J (Finset.Icc 1 (J-1)) and (J/J) L_J = L_J.
     For j <= J-1 rewrite (j:ℝ)/(J:ℝ) = ((J-1)/J) * ((j:ℝ)/((J-1:ℝ))), so the
     remaining sum equals ((J-1)/J) * sum_{j=1}^{J-1} (j/(J-1)) L_j
     = (1 - 1/J) * log2 C_{J-1} by logC_sum at J-1 (needs 1 <= J-1). Base case
     J = 1 is C_one. Algebra of finite sums (`Finset.sum_insert`, `Finset.sum_congr`,
     `div_div`, `ring`). -/

/-- theta_J = log2(C_J)/t, the price slope of the short-block scheme (section 5). -/
def theta (t d : ℝ) (J : ℕ) : ℝ := Real.logb 2 (C t d J) / t

/-! Adjunct theorem T4(b): theta_J is the Cesaro average of the secant slopes divided by
    t, each term the average of y_s over [d - 1/j, d]. -/
theorem T4b_cesaro (t d : ℝ) (J : ℕ) (ht : 0 < t) (hJ : 1 ≤ J) :
    theta t d J = (∑ j ∈ Finset.Icc 1 J, barY t d j) / (J : ℝ) := by
  sorry
  /- Sketch (section 5: "Its price slope theta_J = log2(C_J)/t is a Cesaro average of
     secant slopes divided by t. Each term is the average of y_s over [d-1/j,d]").
     logC_sum gives log2 C_J = sum_j (j/J) L_j = (1/J) sum_j secSlope_j because
     secSlope_j = j * L_j. Dividing by t: theta_J = (1/J) sum_j (secSlope_j / t)
     = (1/J) sum_j barY_j, using barY_avg (each term the average over [d-1/j,d]).
     Finite-sum algebra (`Finset.sum_div`, `div_div`, `mul_div`). -/

lemma barY_strictAnti (t d : ℝ) (ht : 0 < t) {j j' : ℕ} (hj : 1 ≤ j) (hjj : j < j') :
    barY t d j' < barY t d j := by
  sorry
  /- Sketch: put a := d - 1/j < a' := d - 1/j' < d (j < j' gives 1/j > 1/j').
     I := [a, d] splits into L := [a, a'] and I' := [a', d]. By barY_avg each barY is
     j * (integral over its interval) = the average of y over that interval
     (interval length 1/j). y is strictly decreasing (y_strictAnti), so on L,
     y_s > y_{a'} for s < a', while on I', y_u <= y_{a'} with strict inequality on
     (a', d]. Hence avg_L > y_{a'} > avg_{I'} (integrals of the positive continuous
     gaps y_s - y_{a'} over L and y_{a'} - y_u over I' are positive). The average over
     the union I equals (|L| * avg_L + |I'| * avg_{I'}) / |I| with |I| = |L| + |I'| > 0,
     so avg_I - avg_{I'} = (|L| / |I|) * (avg_L - avg_{I'}) > 0: barY_j = avg_I > avg_{I'}
     = barY_{j'}. Interval-integral additivity (`intervalIntegral.integral_add`),
     positivity of integrals of positive continuous functions, division by lengths. -/

lemma barY_gt_yd (t d : ℝ) (j : ℕ) (ht : 0 < t) (hj : 1 ≤ j) :
    y t d < barY t d j := by
  sorry
  /- Sketch: barY_j is the average of y_s over [d - 1/j, d]; y is strictly decreasing
     so y_s > y_d for every s < d, and the open part [d - 1/j, d) has positive length
     where y_s - y_d > 0 continuously; the integral of y - y_d over the interval is
     therefore positive and the average strictly exceeds y_d. -/

lemma barY_lt_one (t d : ℝ) (j : ℕ) (ht : 0 < t) (hj : 1 ≤ j) :
    barY t d j < 1 := by
  sorry
  /- Sketch: y_s < 1 everywhere (y_lt_one), so the average over any interval is < 1
     (integral bound `intervalIntegral.integral_lt_integral` / measure argument). -/

lemma barY_limit (t d : ℝ) (ht : 0 < t) :
    Tendsto (fun j : ℕ => barY t d j) atTop (𝓝 (y t d)) := by
  sorry
  /- Sketch: y is continuous at d (exponential/rpow continuity). Given eps > 0 pick
     delta > 0 with |y_s - y_d| <= eps whenever |s - d| <= delta. For j > 1/delta the
     whole interval [d - 1/j, d] lies within [d - delta, d], so every value y_s there
     is within eps of y_d and the average barY_j = j * ∫ y satisfies
     |barY_j - y_d| <= eps (integral triangle inequality, interval length 1/j).
     Hence barY_j -> y_d as j -> infinity along atTop. -/

/-! Adjunct theorem T4(c): the secant-slope terms decrease, stay above y_d, below 1,
    and converge to y_d. -/
theorem T4c_term_limits (t d : ℝ) (ht : 0 < t) (hd : 2 ≤ d) :
    (∀ j j' : ℕ, 1 ≤ j → j < j' → barY t d j' < barY t d j) ∧
    (∀ j : ℕ, 1 ≤ j → y t d < barY t d j ∧ barY t d j < 1) ∧
    Tendsto (fun j : ℕ => barY t d j) atTop (𝓝 (y t d)) := by
  sorry
  /- Sketch: conjunction of barY_strictAnti, barY_gt_yd / barY_lt_one (needs j >= 1)
     and barY_limit. -/

/-! Adjunct theorem T4(d): theta_J strictly decreases to y_d from above. -/
theorem T4d_theta_slope (t d : ℝ) (ht : 0 < t) (hd : 2 ≤ d) (J : ℕ) (hJ : 1 ≤ J) :
    y t d < theta t d J ∧ theta t d (J + 1) < theta t d J ∧
    Tendsto (fun n => theta t d n) atTop (𝓝 (y t d)) := by
  sorry
  /- Sketch (section 5: "Thus theta_J decreases to y_d"): by T4b_cesaro theta_J is the
     Cesaro average (1/J) * sum_{j=1}^{J} barY_j.
     (i) Strict decrease: S_{J+1} = S_J + barY_{J+1}, so
     theta_{J+1} = S_{J+1}/(J+1) = (J * theta_J + barY_{J+1})/(J+1). Every barY_j with
     j <= J exceeds barY_{J+1} (T4c strict decrease), hence theta_J = (1/J) S_J >
     barY_{J+1}, and theta_{J+1} < (J * theta_J + theta_J)/(J+1) = theta_J.
     (ii) Above y_d: every barY_j > y_d strictly (T4c), so the Cesaro average of J >= 1
     terms each strictly above y_d is strictly above y_d.
     (iii) Limit: barY_j -> y_d (T4c) implies the Cesaro averages converge to the same
     limit: |theta_J - y_d| <= (1/J) * sum_{j=1}^{J} |barY_j - y_d| -> 0; split the sum
     at a large index where the tail terms are within eps (convergence of barY) and
     bound the fixed head by J * eps / J after J large. Stolz/Cesaro standard argument. -/

/-! Adjunct theorem T4(e): the enclosure 1 < C_J < 1/x of section 5. -/
theorem T4e_enclosure (t d : ℝ) (J : ℕ) (ht : 0 < t) (hd : 2 ≤ d) (hJ : 1 ≤ J) :
    1 < C t d J ∧ C t d J < 1 / (xx t) := by
  sorry
  /- Sketch (section 5: "1 < C_J < 1/x", used by the checker's require
     1 < left <= right < 1/x). theta_J > y_d > 0 and theta_J < 1 (Cesaro of terms in
     (y_d, 1) via T4b_cesaro and T4c), so log2 C_J = t * theta_J satisfies
     0 < t * y_d < t * theta_J < t. Hence C_J = 2^(log2 C_J) lies strictly between
     2^0 = 1 and 2^t. Finally 1/x = 1 / 2^(-t) = 2^t (rpow inverse, `Real.rpow_neg`,
     `inv_inv` style identities), so 1 < C_J < 1/x. Positivity of C_J factors from
     P_pos keeps logb 2 (C_J) = t * theta_J well defined (logC_sum). -/

/-! Adjunct theorem T4 (section 5, "Thus theta_J decreases to y_d and 1 < C_J < 1/x"). -/
theorem T4 (t d : ℝ) (J : ℕ) (ht : 0 < t) (hd : 2 ≤ d) (hJ : 1 ≤ J) :
    (2 ≤ J → Real.logb 2 (C t d J)
        = L t d J + (1 - 1 / (J : ℝ)) * Real.logb 2 (C t d (J - 1))) ∧
    theta t d J = (∑ j ∈ Finset.Icc 1 J, barY t d j) / (J : ℝ) ∧
    y t d < theta t d J ∧ theta t d (J + 1) < theta t d J ∧
    Tendsto (fun n => theta t d n) atTop (𝓝 (y t d)) ∧
    1 < C t d J ∧ C t d J < 1 / (xx t) := by
  sorry
  /- Sketch: conjunction of T4a (recursion), T4b (Cesaro/secant form), T4d (strict
     decrease to y_d from above) and T4e (enclosure 1 < C_J < 1/x), each instantiated
     at the given J (and J+1 where needed); T4d needs J >= 1 for the Cesaro average. -/

end TGRomega13.T4
