# Ω-25 · Bounding the first tie under arbitrary information leakage

## 1. Game and exact algebraic condition

Use the [Ω-24 game](../TGR-OMEGA-24/THEORY.md) with the [Ω-23 law](../TGR-OMEGA-23/lottery.json.gz) frozen. Let \(D\) be the schedule and \(A\) the adversary's response. The latter consists of one complete reference and feasible labels applied to both plans. For response \(a\), define \(f_a(D)\) as its credited root-checkpoint margin **minus 3,663**. Its sign measures advantage over the globally optimal deterministic guarantee. The adversary sees a signal before choosing both parts of the response.

The critical rate is \(R_*=\min_{W:E f_A(D)\le0}I(D;A)\) in bits. Any signal can be replaced by the resulting action at no higher information cost, and directly sending an action is allowed. Complete disclosure gives a strict negative excess while zero leakage has positive excess. Compactness gives attainment. At the first tie the constraint binds, since otherwise mixing with an independent response would reduce information. The [Ω-24 dual](../TGR-OMEGA-24/THEORY.md) follows by convex duality, with a finite positive multiplier.

### Reduce the state space before forming equations

The Ω-24 root check proves a response can always be chosen with singletons on moving roots plus fixed padding on static roots. Thus each such action has a fixed term and a sum of selected moving durations. The check is uniform over posteriors. Cycles on isolated classes permute exchangeable roots, or equivalent members of one root. Averaging a channel over these symmetries preserves cost and cannot increase information by convexity. Equivalently, averaging the action marginal over these symmetries improves or preserves the dual inner objective by convexity of minus log. The six cycles 37–42 touch competing choices on shared roots and remain coupled.

Keep states \(x\) consisting of the template and the distinct joint duration phases of the six coupled cycles. All isolated phases can be integrated given an orbit of actions. The [structural checker](../../experiments/tgr25_exact.py) counts 71 templates with 278,640 phase combinations and six with 69,660, hence **20,201,400 rows**. The original latent generator has \(77\prod_j n_j\) outcomes counting multiplicities. These counts are not the entropy. The rows have rational probabilities \(p_x\). Redundant rows need not be merged.

For each action orbit \(a\), use the Laurent polynomial \(G_{xa}(z)=E[z^{f_a(D)}\mid x]\), averaging relative isolated phases uniformly. Equivalently translate the action uniformly on those cycles at a fixed draw. Let \(q\) be orbit probabilities and \(Z_x=\sum_a q_a G_{xa}(z)\). The complete saddle conditions at the first tie are

\[
0<z<1,\quad q\ge0,\quad \sum_a q_a=1,\qquad
\sum_x p_x G_{xa}(z)/Z_x\le1\quad \text{for every }a,
\qquad
\sum_x p_x\frac{\sum_a q_a zG'_{xa}(z)}{Z_x}=0.
\]

The inequalities are the first-order conditions for minimizing \(-\sum_x p_x\log Z_x\) over the simplex. Equality holds for positive \(q_a\) because the weighted sum is one. The last equation is stationarity in the positive multiplier \(-\log z\). Concavity in the multiplier and convexity in the marginal make the conditions sufficient. Conversely the optimal channel and its marginal satisfy the conditions by the Gibbs row formula. For a fixed multiplier, preserving the vector of \(Z_x\) and the single scalar stationarity equation takes at most the number of rows plus two orbits by convex hull reduction.

If \(N\) clears all \(p_x\) denominators, every solution has the same
\[
 U=\prod_x Z_x^{Np_x},\qquad R_*=-\log_2(U)/N .
\]
The equations and inequalities can be cleared of denominators with positive multipliers. Projection onto \(U\) gives a singleton semialgebraic over the rationals. Consequently \(U\) is algebraic. The [rational saddle check](../../experiments/tgr25_exact.py) evaluates these conditions for supplied finite rational examples. On a uniform five-state fixture with matching cost −1 and mismatch cost +1 it gives \(z=1/2\), \(U=(4/5)^5\) and \(R_*=\log_2(5/4)\). The large Distillfall system has **not** been solved by this characterization. In particular a search restricted to nine action orbits cannot certify all its inequalities.

## 2. Lower bound against every channel

Work in nats except where bits are specified. For any \(s>0\) and positive template weights \(w_t\), suppose
\[
 \sum_t w_t E[e^{-s f_a(D)}\mid t]\le L
\]
for every action in the posterior-complete family. Here all phases including the six coupled phases are averaged **for a fixed action**. No invariance of the adversary is required. Apply the KL inequality to the law of the draw conditional on each action, using the tilted measure with density \((w_t/P_t)e^{-s f_a}/L\) relative to the prior. Its mass is at most one. With \(P_t\) denoting template probabilities, averaging yields
\[
 I(D;A)\ln 2\ \ge\ \sum_t P_t\ln(w_t/P_t)-\ln L-s E f_A.
\]
Template identity is recoverable from the draw by the checked signatures. Alternatively one can lift a channel to the generator without changing its information. This gives a zero-excess lower certificate \(r\) in bits. At budget \(R\), the expected margin is at least \(3663+(\ln 2)(r-R)/s\). This affine bound can be combined with Ω-24's unconditional full-disclosure floor. It need not be sharp away from the crossing.

### Turning all label choices into binary variables

The [moment code](../../experiments/tgr25_moments.py) constructs an upper bound \(b_t+U_t h\) on the conditional **log** moment for common binary choices \(h\) across templates. For each cycle a subset of size \(k\) is represented by the first \(k\) indicators set to one. Adjacent differences of upper log moments telescope. For the final bound only the cardinality equalities are retained. Dropping prefix ordering can only enlarge the bound.

* Isolated moving classes use the order in the pinned Ω-24 response model. Class 0 can fill its upper count with nonpositive items. Class 5 takes a fixed −1 anchor before 18 moving choices. Classes 19 and 20 have moving costs between zero and one and can fill their demand after the static zero entries. These exchanges hold pointwise. Class 23 has two rotating members at one root, so one cheapest member suffices. Other free subsets or fixed choices follow by sign and comparison with the next static cost. The code checks the exchange conditions. Fixed comparator costs remain attached to their complete reference.
* For isolated cycles of length at most 11 enumerate all subsets up to translation, maximizing separately per template at each size. For the two large cycles in class 17 the duration sequence consists of two contiguous levels. Overlap of a selected set with a sliding window changes by at most one per step around the circle. An interval of the same size gives the widest possible range and visits each strict interior level exactly twice. Every other selection visits each level strictly between its own extrema at least twice. The difference of the two histograms therefore has nonnegative tails and a nonpositive middle, with equal mass and mean. The chord inequality for convex functions proves interval maximality for the exponential moment.
* In class 17, fixed zero and one costs can be chosen before moving costs in \([1,2]\), and any static two after them. The remaining quota is 208 or 209 across cycles 14 and 15. There are only two joint duration patterns. For each interior allocation the checker finds a common convex combination of the two endpoint exponential bounds that dominates in both patterns. This works after multiplication by arbitrary nonnegative factors from all other choices. It suffices to price the two endpoints for each reference. The checker verifies identical designs for references 0 and 2.
* On moving mixed roots only one moving member can be selected after the Ω-24 reduction. At each such root the code retains the fixed outside option and competing cycle choices as a single binary choice block. A singleton alternative uses one free binary indicator. Static costs are handled before centering the selected cycle durations. A member can be discarded if every possible realization is at least the fixed outside cost. Unrotated choices may be minimized separately in each template for an upper moment bound.

### Centered moments of the six shared cycles

Given the template, different shifts are independent. Keep the means for selected members. To each cycle add a uniform upper bound on the log moment of its centered sum. For the five small cycles use enumeration. The 43-member cycle requires a separate argument.

Write \(u\) for its duration vector, \(\bar u\) for its mean, and \(K(j)=\sum_i u_i u_{i+j}\) for its circular autocorrelation. Subtracting any common offset before computing these quantities is harmless. Use the nonincreasing radial majorant \(H(j)=\max_{j\le l\le21}K(l)\) on shorter circular distances. For a subset of \(k\le21\) members the centered sum times \(-s\) has variance bounded by
\[
 v=s^2\left(\frac{kH(0)+2\sum_{i=1}^{k-1}(k-i)H(i)}{43}-(k\bar u)^2\right).
\]
Indeed the uncentered second moment sums the autocorrelation over pairs. For the majorant this pair sum is maximal on consecutive vertices. To see this, reflect the circle and move singly occupied reflected pairs to the side containing a fixed pole. Two vertices on that side are at most as far apart as one is from the reflection of the other. Doubly occupied pairs contribute unchanged. Each polarization thus preserves or increases the sum. Choose a pole with distinct vertex distances. Whenever a closer vertex is empty and a farther one occupied, their exchanging reflection strictly reduces the sum of distances to the pole. Finiteness gives a consecutive set.

The complement negates the centered sum, so the smaller size suffices with a two-sided bound \(h\) from the \(k\) smallest and largest entries. For any centered \(X\le h\) of variance at most \(v\),
\[
 E e^X\le \frac{v e^h+h^2e^{-v/h}}{v+h^2}.
\]
Use the quadratic touching the exponential at \(-v/h\) with equal derivative and interpolating at \(h\). Its quadratic coefficient is positive and the interpolation remainder has the sign of \((X+v/h)^2(X-h)\). Taking expectations gives the formula, attained by the corresponding two-point distribution. This moment inequality need not be attained by the actual rotation.

### Integer verification of the quadratic majorant

For each template, take the maximum of its affine bound under the relaxed cardinalities and subtract the stored expansion center \(c\). Round this radius upward to at least \(10^{-4}\), calling the result \(r\). For \(z\le r\),
\[
 e^{c+z}\le e^c(1+z)+
 \frac{e^{c+r}-(1+r)e^c}{r^2}z^2 .
\]
The ratio of the exponential remainder to \(z^2\) increases by the integral remainder formula. Multiply by the weights and add. The [integer verifier](../../experiments/tgr25_bound.py) writes the resulting quadratic in signs \(2h_i-1\) with a final coordinate one. For matrix \(M\), diagonal prices \(d\) and homogeneous cardinality rows \(F\), the certificate verifies
\[
 \operatorname{diag}(d)-M\succeq0\quad\text{on }\ker F .
\]
Every sign squares to one, giving the upper bound by the sum of prices plus the constant. Eliminate one pivot in each disjoint equality. Each subsequent integer Schur step rounds entries down and debits the dimension on the diagonal. The debit dominates the rounding error by diagonal dominance, so positive pivots certify the original restriction. The verifier rounds log moments upward before differencing, uses a positive exponential series with explicit tail bounds, compensates for either sign of the linear term, and encloses logarithms with Ω-09's rational series. No floating-point optimizer status enters this argument.

## 3. Feasible channel under the unrestricted bit budget

The [attack](../../experiments/tgr25_channel.py) uses nine responses, each one complete reference plus an item-label bitmap. The checker enforces all pooled counts, shared labels, no replay labels and at most one hit per moving root. Uniformly translating selected offsets within isolated cycles preserves legality, the reference maximum and the static padding. Use the published response probabilities normalized from integer weights and independent uniform translations as the comparison law \(Q\) on messages.

For a template and realized phase of cycle 42, the stored construction first chooses response probabilities \(q_a\) by integer tickets. Ticket proposals use a decimal exponential tilt. All bounds condition on the resulting integer tickets. For each isolated cycle of a selected response, let \(c(k)\) be the sum of its selected durations at relative shift \(k\). Given realized phase \(j\), send a translation \(l\) with probability proportional to \(z^{-c(j+l)}\) for \(z=1.0410501882\). This is a rational distribution and its normalizer does not depend on \(j\). The checker computes its exact mean cost and upper divergence from uniform using the cost histogram. With \(b=\min c\), \(Z=\sum_k z^{b-c(k)}\) and tilted mean \(m\), that divergence is \((b-m)\log_2 z+\log_2(n/Z)\). These translations are conditionally independent.

### A correction using the remaining five shifts

Let \(H_a\) be the sum of centered selected costs in cycles 37–41 for response \(a\). Each has mean zero conditional on the template and phase 42. They can be correlated **across responses**. Write \(\bar H=\sum_a q_a H_a\) and change the tickets to probabilities
\[
 q'_a=q_a[1-\gamma(H_a-\bar H)].
\]
This change is made before sampling a response. The probabilities sum to one and have conditional expectation \(q_a\). The checker bounds the absolute relative change by \(\rho<1\) using maximum pairwise differences over all phases. Mean excess drops by exactly \(\gamma V\) with
\[
 V=E\sum_{a<b}q_a q_b (H_a-H_b)^2.
\]
This follows by expanding the weighted variance. Within each pair, shift independence permits summing centered second moments across cycles. The code computes them using the common duration denominator 180. It rounds the conditional variances down on a \(10^{-12}\) grid, so the averaged value is between the stored lower estimate and that estimate plus one grid unit. Choose \(\gamma\) equal to the baseline upper excess divided by this lower estimate.

The new KL cost against \(Q\) increases by \(E\,\mathrm{KL}_2(q'\Vert q)\). All terms linear in the conditional probabilities average unchanged, including the separate translation divergences. For \(|t|\le\rho\), the power series gives
\[
 (1+t)\ln(1+t)\le t+
 \left(\frac12+\frac{\rho}{6(1-\rho)}\right)t^2 .
\]
Consequently the debit in bits is bounded by the parenthesized factor times \(\gamma^2 V/\ln2\). The checker rounds it upward. Mutual information is at most average divergence to the fixed comparison law because the excess is the output marginal's divergence to that law. If several latent generators yield the same schedule, simulate the latent variables conditional on that schedule. This preserves joint payoff and cannot increase the information cost.

The resulting channel reaches expected excess at most zero. Its rate is an upper certificate, with no assertion that this channel is optimal.

## 4. Why the two bounds still differ

The lower proof maximizes some subset moments separately by template, bounds coupled fluctuations by variance and relaxes prefix order before the quadratic check. The channel uses a small response family and pays an upper bound on information. Neither calculation proves the other's equality conditions. The algebraic system gives an exact matching test. The current numerical witnesses leave an interval.
