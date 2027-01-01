# Ω-28 · Certifying all legal responses at 0.35 bits

## From a uniform moment bound to a leakage guarantee

Freeze the [Ω-23 draw](../TGR-OMEGA-23/REPORT.md) \(D\). Write \(t\) for the template, \(P_t\) for its probability and \(f_a(D)\) for the credited root-checkpoint margin against response \(a\), less the [Ω-22 optimum](../TGR-OMEGA-22/REPORT.md) of 3,663. A response chooses a complete reference and a feasible common label assignment. Define
\[
 V(R)=3663+\min_{I(D;A)\le R} E f_A(D),\qquad
 R_*=\min_{E f_A(D)\le0}I(D;A).
\]
The adversary can generate any signal and then randomize. Sending the resulting action directly preserves the payoff and cannot cost more information. The [Ω-24 reduction](../TGR-OMEGA-24/THEORY.md) gives a minimizing response for each posterior with at most one hit per moving root, plus static choices. Replacing the response by such a minimizer and merging repeated outputs can only decrease cost and information. This is why covering a posterior-complete set suffices.

For positive \(w_t\), \(s>0\), suppose every response in that set satisfies
\[
 \sum_t w_t E[\exp(-s f_a(D))\mid t]\le L.
\]
Here the conditional expectation uses the **prior phases for a fixed response**. The response ultimately chosen can depend on those phases. The measure with density \((w_t/P_t)\exp(-s f_a)/L\) relative to the draw prior has mass at most one. Its divergence from the posterior, with the posterior as the first argument, is nonnegative by normalization. Template identity is recoverable from the draw as checked by Ω-24. Averaging over responses gives
\[
 I(D;A)+\frac{s}{\ln 2}E f_A(D) \ge
 r=\sum_t P_t\log_2(w_t/P_t)-\log_2 L .
\]
Consequently \(R_*\ge r\) and \(V(R)\ge3663+(r-R)\ln 2/s\). Equality in this divergence step needs mass one and the corresponding tilted posterior on every active response. A gap in the moment estimates can make the bound strict.

## Compressing the coupled choices without losing a response

We keep \(s=0.032\), the 77 weights and the cycle certificates of [Ω-27](../TGR-OMEGA-27/THEORY.md). The [Ω-25 design](../../experiments/tgr25_moments.py) rechecks the static exchanges, isolated cycle bounds and joint chord domination for class 17. Every interior allocation is dominated in exponential coordinates by a common convex combination of the two endpoints across both duration patterns. Multiplying by the remaining nonnegative factors preserves domination. Reference 2 reuses reference 0 only after the reduced rows, cardinalities and eligible root blocks compare equal.

The first 175 binary variables \(x\) retain their four disjoint cardinality equalities. For the remaining columns, the verifier checks that every eligible member of a given cycle has the same affine coefficient in each template and that dummy columns vanish. Write \(h=(h_{37},\ldots,h_{42})\) for the six counts and \(n=(4,9,9,5,4,43)\) for the cycle sizes. **Only the affine term and count penalties are functions of counts alone.** The harmonic term still depends on the actual positions chosen.

Process the shared roots one at a time. For each reachable five-tuple \(u\) store the greatest attainable last count \(K(u)\). Initially only the zero tuple is present with value zero. For each old entry and root:

* Keep \(u\) with unchanged value, or increase the value by one if the root offers a cycle-42 member.
* For each eligible smaller cycle \(j\), offer \(u+e_j\) with the old value.
* Take the maximum at duplicate keys. Read only from the old table at this step.

These alternatives exhaust the root's choices, so induction proves the maxima. Dropping any cycle-42 selection to the outside option preserves the first five counts, giving every integer from zero to the maximum. This describes the projection of the retained root-choice system. Earlier relaxations may admit extra actions.

For each endpoint the verifier intersects each published box with every such interval and checks an exact tiling, detecting missing counts, overlaps and empty boxes. To bound a linear form on a cell it enumerates the remaining first-five tuples and takes the appropriate endpoint of the clipped final interval according to the sign of its coefficient.

## Pricing all six counts in the harmonic bound

Let \(z=\sum_{i\in S_{42}}e^{2\pi \mathrm i i/43}\), \(\rho=13.7\) and \(H=1-|z|^2/\rho^2\). The Ω-27 direction and norm checks certify \(|z|<\rho\). For any six signed prices \(p\), use directions \(\phi=l\pi/43\), \(0\le l<86\), and radii \(\beta=j/20\), \(0\le j\le20\). Let \(\sigma=1.00067\) and define the reward
\[
 b_{\beta,\phi}(c,i)=p_c+
 {\bf1}_{c=42}\frac{2\beta\sigma}{\rho}\cos(2\pi i/43-\phi).
\]
Then every eligible selection satisfies
\[
 H\ge d(p)+p\cdot h,\quad
 d(p)=\min_{\beta,\phi}\left[
 1+\beta^2-\frac1{1600}
 -\sum_{\text{roots }B}\max\left(\{0\}\cup\{b_{\beta,\phi}(c,i):(c,i)\in B\}\right)
 \right].
\]
Indeed choose the nearest radius to \(|z|/\rho\), whose squared error is at most \(1/1600\), and a nearest direction to \(z\), whose projection times \(\sigma\) is at least \(|z|\). Expanding the square gives the inequality for that pair after subtracting the price sum and maximizing independently at each root. Taking the minimum is safe. The projection of an individual position can be negative. It is added to the sixth price **before** comparing against the other members and the zero option. The code rounds the rewards up and the intercept down. It recomputes every intercept from the supplied prices.

## A quadratic bound on each cell

For each template the inherited centered log-moment bound has an affine part, a nonnegative harmonic deduction \(\gamma H\) and a count deduction
\[
 g=\sum_j r_j((2h_j-n_j)^2-(n_j\bmod 2)).
\]
The centered moment is at least one, so \(0\le g\le B\) for the sum \(B\) of centered log caps, before substituting the plane. Subtracting \(\gamma(d(p)+p\cdot h)\) in place of \(\gamma H\) yields an affine upper bound \(b+Ux+Mh\) before deducting \(g\). Rounding each subtracted product down is safe because counts are nonnegative. A negative plane value is allowed.

For a stored center \(c\), write \(v=b+Ux+Mh-c\). Bound \(v\) above by \(q\ge10^{-4}\) using the exact mixed-count maximum, the largest coefficients required by each isolated quota and the positive free coefficients. The [Ω-26 quadratic inequality](../TGR-OMEGA-26/THEORY.md) gives
\[
 e^{c+v-g}\le e^c(1+v+A v^2-mg),\qquad
 A=(e^q-1-q)/q^2,\quad
 m=\max(0,1-B/2-B/[4(A-1/2)]).
\]
Write \(x_i=(1+z_i)/2\), insert a constant sign one, and use
\(2h_j=l_j+u_j+(u_j-l_j)y_j\) on the box \([l_j,u_j]\). Here \(|y_j|\le1\), including the choice zero when the endpoints coincide. The vector has 182 coordinates. For the weighted sum of these quadratics use arbitrary diagonal prices on signs, nonnegative diagonal prices on the six bounded coordinates and nonpositive prices on squares of signed triples of distinct **signs only**. Each priced square is bounded above by its price. This last assertion for triples uses the odd integer sum, and would fail for continuous coordinates.

The [checker](../../experiments/tgr28_bound.py) rounds the squared coefficient up, the count discount down, and pays the worst absolute linear rounding error over the coordinate cube. It moves the constant to the last position for [integer Schur elimination](../../experiments/tgr25_bound.py). Positive pivots after quota substitution and conservative rounding prove that the priced squares dominate the quadratic part. Hence the constant plus all prices bounds the cell. Taking the maximum across cells and endpoints gives \(L\). The receipt retains the exact fractions for every cell.

## Witness format and search

Each key in [proof.json.gz](proof.json.gz) is a reference and class-17 endpoint. Each cell contains six inclusive count ranges, six harmonic prices, 77 centers, a vector of 182 diagonal prices followed by one price per triple, and signed one-based triples. Prices and centers are integers in units of \(10^{-14}\). The constant sign is index 176. The proof depends on the pinned parent certificate for the tilt, weights and centered cycle data.

The CPU search began by halving the two nine-member count ranges. It used small linear programs to propose harmonic planes, a log-determinant barrier on the quota subspace to price squares, and violated signed triples to refine the bound. Cells that missed the target were split further, first at cycle-42 counts 17 and 24. The search retained numerical slack before rounding. The independent standard-library verifier needs only the witnesses. It never uses a solver tolerance to decide the sign.
