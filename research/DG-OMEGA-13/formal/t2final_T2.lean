/-
T2 adjunct theorem - TGR-OMEGA-13 THEORY.md section 2 ("Compound examples versus anchors").

VERIFIED-UNCOMPILED
-------------------
Lean 4 + Mathlib style formalization of the theorem STATEMENTS below. The proofs are
the sketches dictated by section 2 and are carried as comments; every declaration is
`sorry`ed and the file was NOT compiled: the Lean/Mathlib toolchain with a usable local
Mathlib build is not obtainable in this environment without installing it (task
constraints: disk ~100% full, installation forbidden), so status, sha256 and the formal
statements are recorded in receipt.json next to this file.
-/
import Mathlib

namespace TGRomega13.T2

/-! Setup (section 2): p in [l,u] is the probability that the missing skill is compound
rather than primitive; the interval [l,u] comes from the finite priors, allowed recodings,
alias edits and shifts. Two equal-cost actions earn one for serving the correct need.
A controller choosing compound with probability x has value min_{p in [l,u]} (1-x)+(2x-1)p.
Choosing the anchor action with probability 1-x and the compound action with probability x,
the expected correct service is x*p*1 + (1-x)*(1-p)*1 = (1-x)+(2x-1)p (payoff_identity). -/

def compoundPayoff (x p : ℝ) : ℝ := (1 - x) + (2 * x - 1) * p

lemma payoff_identity (x p : ℝ) : compoundPayoff x p = x * p * 1 + (1 - x) * (1 - p) * 1 := by
  sorry
  /- Sketch: expand (1-x)+(2x-1)p = 1 - x - p + 2*x*p = x*p + (1-x)*(1-p); ring. -/

/-- Minimax value of the controller: worst case over the ambiguity interval [l,u]. -/
def V (l u x : ℝ) : ℝ := ⨅ p ∈ Set.Icc l u, compoundPayoff x p

lemma inf_endpoints (l u x : ℝ) (h : l ≤ u) :
    ⨅ p ∈ Set.Icc l u, compoundPayoff x p = min (compoundPayoff x l) (compoundPayoff x u) := by
  sorry
  /- Sketch: p |-> compoundPayoff x p is affine in p with slope 2x-1. If 2x-1 >= 0 then
     compoundPayoff x l <= compoundPayoff x p <= compoundPayoff x u on [l,u] and the
     infimum is the left endpoint value; if 2x-1 <= 0 reverse the roles. Either way the
     infimum over the interval equals min of the two endpoint values (also the degenerate
     l = u case). -/

lemma V_eq_min (l u x : ℝ) (h : l ≤ u) :
    V l u x = min (compoundPayoff x l) (compoundPayoff x u) := inf_endpoints l u x h

/-! Case 1: u < 1/2 makes the anchor (x = 0) optimal, uniquely. -/
theorem anchor_optimal_strict {l u : ℝ} (hl : l ≤ u) (hu : u < 1 / 2) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, x ≠ 0 → V l u x < V l u 0 := by
  sorry
  /- Sketch: by V_eq_min, V l u x = min((1-x)+(2x-1)l, (1-x)+(2x-1)u). On [0,1/2] the
     slope in x of the u-line is 2u-1 < 0 and of the l-line is 2l-1 <= 2u-1 < 0, so both
     endpoint lines strictly decrease; on [1/2,1] both slopes are still <= 2u-1 < 0.
     At x = 1/2 both lines equal 1/2. Hence V is strictly decreasing on [0,1] and the
     unique maximizer is x = 0 (the anchor), with V l u 0 = 1 - u. -/

/-! Case 2: l > 1/2 makes the compound (x = 1) optimal, uniquely. -/
theorem compound_optimal_strict {l u : ℝ} (hl : l ≤ u) (hl2 : 1 / 2 < l) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, x ≠ 1 → V l u x < V l u 1 := by
  sorry
  /- Sketch: mirror of anchor_optimal_strict. On [1/2,1] both endpoint lines have slope
     2l-1 > 0 and 2u-1 >= 2l-1 > 0, strictly increasing; on [0,1/2] both slopes are
     >= 2l-1 > 0. V is strictly increasing on [0,1], unique maximizer x = 1 (compound),
     with V l u 1 = l. -/

/-! Case 3: l < 1/2 < u makes x = 1/2 the unique optimum. -/
theorem straddle_unique_optimum {l u : ℝ} (hl : l ≤ u) (h1 : l < 1 / 2) (h2 : 1 / 2 < u) :
    (∀ x ∈ Set.Icc (0 : ℝ) 1, x ≠ 1 / 2 → V l u x < V l u (1 / 2)) ∧ V l u (1 / 2) = 1 / 2 := by
  sorry
  /- Sketch: on [0,1/2] the worst case sits at p = u (slope 2x-1 <= 0), where the line
     (1-x)+(2x-1)u has slope 2u-1 > 0, so V strictly increases up to x = 1/2; on
     [1/2,1] the worst case sits at p = l with slope 2l-1 < 0, so V strictly decreases
     from x = 1/2. At x = 1/2 the payoff (1-x)+(2x-1)p = 1/2 for every p, so V l u
     (1/2) = 1/2 and the optimum x = 1/2 is unique. -/

/-! Endpoint cases: the same optimality holds with weak inequalities, and ties equalize. -/
theorem anchor_endpoint_weak_ties {l u : ℝ} (hl : l ≤ u) (hu : u = 1 / 2) :
    (∀ x ∈ Set.Icc (0 : ℝ) 1, V l u x ≤ V l u 0) ∧
      ∀ x ∈ Set.Icc (0 : ℝ) (1 / 2), V l u x = V l u 0 := by
  sorry
  /- Sketch: u = 1/2 (so l <= 1/2). On [0,1/2] the worst case sits at p = u = 1/2 where
     (1-x)+(2x-1)/2 = 1/2 is constant: every x in [0,1/2] ties at 1/2, including the
     anchor x = 0 (weak inequality, equalizing ties). On [1/2,1] the worst case sits at
     p = l with slope 2l-1 <= 0, nonincreasing, so no x beats the tie value. If l = 1/2
     as well the value is 1/2 on all of [0,1] and every x ties. -/

theorem compound_endpoint_weak_ties {l u : ℝ} (hl : l ≤ u) (hl2 : l = 1 / 2) :
    (∀ x ∈ Set.Icc (0 : ℝ) 1, V l u x ≤ V l u 1) ∧
      ∀ x ∈ Set.Icc (1 / 2) 1, V l u x = V l u 1 := by
  sorry
  /- Sketch: mirror of anchor_endpoint_weak_ties with l = 1/2 (so u >= 1/2). On
     [1/2,1] the worst case sits at p = l = 1/2 where the line is constant 1/2: every
     x in [1/2,1] ties at 1/2 including the compound action x = 1. On [0,1/2] the worst
     case sits at p = u with slope 2u-1 >= 0, nondecreasing below the tie value. -/

/-! Unequal verified payoffs with token opportunity costs.
Net payoff model: the anchor action serving the primitive need earns verified vA, the
compound action serving the compound need earns verified vC, a mismatched pair earns
nothing verified; each action still pays its token opportunity cost (tA anchor, tC
compound per use). Expected net payoff under compound-probability p and mix x:
vA*(1-x)*(1-p) + vC*x*p - (tA*(1-x) + tC*x). Section 2: evaluate the two affine endpoint
lines (at p = l and p = u) and maximize their lower envelope at 0, 1 or their intersection. -/

def unequalPayoff (vA vC tA tC x p : ℝ) : ℝ :=
  vA * (1 - x) * (1 - p) + vC * x * p - (tA * (1 - x) + tC * x)

def lineL (vA vC tA tC l : ℝ) : ℝ → ℝ := fun x => unequalPayoff vA vC tA tC x l

def lineU (vA vC tA tC u : ℝ) : ℝ → ℝ := fun x => unequalPayoff vA vC tA tC x u

lemma unequal_inf_endpoints {vA vC tA tC l u x : ℝ} (h : l ≤ u) :
    ⨅ p ∈ Set.Icc l u, unequalPayoff vA vC tA tC x p
      = min (lineL vA vC tA tC l x) (lineU vA vC tA tC u x) := by
  sorry
  /- Sketch: unequalPayoff is affine in p with slope vC*x - vA*(1-x); the infimum over
     [l,u] of an affine function is the min of its endpoint values (same rearrangement as
     inf_endpoints). -/

/-! Recipe: the lower envelope of two affine lines on an interval is maximized at an
endpoint or at a crossing of the two lines ("at 0, 1 or their intersection"). -/
theorem lower_envelope_max_candidates {f g : ℝ → ℝ}
    (hf : ∃ a b : ℝ, ∀ x, f x = a * x + b) (hg : ∃ c d : ℝ, ∀ x, g x = c * x + d)
    {α β : ℝ} (hαβ : α ≤ β) :
    ∃ x₀ ∈ insert α (insert β {γ : ℝ | γ ∈ Set.Icc α β ∧ f γ = g γ}),
      ∀ x ∈ Set.Icc α β, min (f x) (g x) ≤ min (f x₀) (g x₀) := by
  sorry
  /- Sketch: h := fun x => min (f x) (g x) is concave, being the pointwise min of two
     affine functions. A concave function on the compact interval Icc α β attains its
     maximum at an extreme point or at a kink, and the only kinks of a min of two affine
     lines are crossings f γ = g γ. Concretely, if the argmax avoided both endpoints and
     every crossing, h would be locally affine (equal to the strictly smaller line) on a
     neighborhood of an interior maximizer, forcing a flat piece whose endpoints attain
     the same maximum and lie strictly between α and β or coincide with them; iterating
     (there is at most one crossing for two distinct lines, none when parallel or
     coincident) reaches an endpoint or the crossing. Hence some maximizer x₀ lies in
     {α, β} union {crossings inside Icc α β}. -/

/-! Unequal payoffs: same recipe on x in [0,1] at 0, 1 or the intersection; the token
opportunity costs cancel in the crossing equation, so the intersection is
x* = vA/(vA+vC) (equal payoffs vA = vC = 1 give x* = 1/2, tying T2 case 3). -/
theorem unequal_payoffs_recipe {vA vC tA tC l u : ℝ} (hlu : l ≤ u) :
    ∃ x₀ ∈ insert (0 : ℝ) (insert 1
        {γ : ℝ | γ ∈ Set.Icc (0 : ℝ) 1 ∧ lineL vA vC tA tC l γ = lineU vA vC tA tC u γ}),
      ∀ x ∈ Set.Icc (0 : ℝ) 1,
        min (lineL vA vC tA tC l x) (lineU vA vC tA tC u x)
          ≤ min (lineL vA vC tA tC l x₀) (lineU vA vC tA tC u x₀) := by
  sorry
  /- Sketch: lineL and lineU are affine in x (vA*(1-x)*(1-p) expands linearly in x and the
     token terms -(tA*(1-x)+tC*x) are affine in x), so lower_envelope_max_candidates with
     α = 0, β = 1 applies: a maximizer of the lower envelope min(lineL x, lineU x) - which
     equals the worst-case value by unequal_inf_endpoints - lies in {0, 1} or at a crossing
     γ in [0,1] with lineL γ = lineU γ. Solving lineL γ = lineU γ gives
     (l - u) * (vC*γ - vA*(1-γ)) = 0; for l ≠ u the unique crossing is γ = vA/(vA+vC)
     (when vA + vC ≠ 0), independent of the token opportunity costs tA, tC, and the
     recipe keeps exactly the three candidates 0, 1 and that intersection (clipped to
     [0,1] if outside). -/

/-! Exposure floor: x restricted to an interval [xlo, xhi] keeps the same recipe
(endpoints of the allowed interval or the intersection inside it). Equal-payoff case. -/
theorem exposure_floor_equal_payoff {l u xlo xhi : ℝ} (hlu : l ≤ u) (hlo : (0 : ℝ) ≤ xlo)
    (hle : xlo ≤ xhi) (hhi : xhi ≤ 1) :
    ∃ x₀ ∈ insert xlo (insert xhi
        {γ : ℝ | γ ∈ Set.Icc xlo xhi ∧ compoundPayoff γ l = compoundPayoff γ u}),
      ∀ x ∈ Set.Icc xlo xhi, V l u x ≤ V l u x₀ := by
  sorry
  /- Sketch: by V_eq_min the restricted value is min(compoundPayoff x l, compoundPayoff x u),
     the lower envelope of two affine lines in x crossing at 1/2 (equal payoffs: the
     crossing equation (2γ-1)*(l-u) = 0). lower_envelope_max_candidates with α = xlo,
     β = xhi gives a maximizer among {xlo, xhi} union crossings inside - the same recipe
     as on [0,1], with the allowed interval's endpoints replacing 0 and 1. For unequal
     payoffs the same instantiation of lower_envelope_max_candidates applies to lineL,
     lineU with α = xlo, β = xhi. -/

/-! Remark (section 2, not formalized): a generic larger ambiguity set alone does not
imply that more compound data is valuable; the recipe above is what the affine endpoint
lines determine. -/

end TGRomega13.T2
