# Ω-26 · A universal information floor and a test for missing responses

## The crossing

Freeze the [Ω-23 lottery](../TGR-OMEGA-23/REPORT.md). Let \(D\) be its draw and \(a\) a complete reference and feasible common label assignment. Let \(f_a(D)\) be the credited root-checkpoint margin minus the [Ω-22 optimum](../TGR-OMEGA-22/REPORT.md) of 3,663. The information required for the first tie is
\[
 R_*=\min_{W:\ E_W f_A(D)\le 0} I_W(D;A).
\]
Information is in bits per draw. By data processing the adversary may send its response directly. The finite problem attains its minimum. At zero information the advantage is positive. At full disclosure it is negative. Mixing any strictly negative feasible channel with an independent action decreases the required information up to the tie.

We retain the posterior reduction and cycle symmetries proved in [Ω-24](../TGR-OMEGA-24/THEORY.md) and [Ω-25](../TGR-OMEGA-25/THEORY.md). A response can be taken to have at most one hit at each moving root. Its excess is then an integer constant plus selected durations. In the six shared cycles, indexed 37 through 42, translating a response can violate competing choices. We integrate the draw phases of these cycles jointly. In isolated cycles, translating selected offsets preserves the labels' legality and the reference cost.

## Two certificates from one finite family

Take a family \(F\) of response patterns. Include every isolated translation of each pattern. Let \(Q\) assign positive mass \(q_a\) to each pattern and distribute that mass uniformly over its translations. Below \(b\) indexes individual translated responses, with duplicates permitted. For rational \(z>1\), define
\[
 Z(D)=\sum_b Q_b z^{-f_b(D)},\quad
 W(b\mid D)=Q_b z^{-f_b(D)}/Z(D),\quad
 g_b=E_D[z^{-f_b(D)}/Z(D)].
\]
This uses the reciprocal of the tilt convention in Ω-25's saddle equations. Write \(J=-E\log_2 Z\), \(e=E_W f\), and \(M=\max_b g_b\). For the threshold \(R_F\) restricted to the family, whenever \(e\le0\),
\[
 \boxed{J-\log_2 M\ \le\ R_F\ \le\ J-e\log_2 z.}
\]
The upper endpoint also bounds \(R_*\) from above. The lower endpoint applies to \(F\) alone.

For the upper bound, the expected divergence of \(W(\cdot\mid D)\) from \(Q\) is \(J-e\log_2 z\). It exceeds mutual information by the divergence of the output marginal from \(Q\). For the lower bound, each prior tilted by \(z^{-f_b}/(ZM)\) has mass at most one. Apply nonnegativity of relative entropy to each posterior against this subprobability and average. This gives \(I\ge J-\log_2 M-(E f)\log_2 z\) for any channel using these responses. Since \(\sum Q_b g_b=1\), \(M\ge1\). Equality of the displayed endpoints holds precisely when \(e=0\) and every positive-mass response has \(g_b=1\). To extend equality to the whole game requires \(g_b\le1\) also for **every omitted response**. This is the missing global check.

In particular if a second feasible channel costs less than \(J-\log_2 M\) for the first family, every globally optimal channel must use at least one response outside the first family. This conclusion allows arbitrary conditional probabilities and correlations on the first family. It is stronger than comparing two particular channels.

### Joint-phase evaluation

The [verifier](../../experiments/tgr26_gibbs.py) checks pooled counts and membership using the [Ω-25 compiler](../../experiments/tgr25_channel.py). Isolated translations factor into one-dimensional histograms. Their normalizers and their tilted mean costs depend only on the template. The partition \(Z\) is invariant under isolated phase shifts, and the prior is uniform on these shifts, so all translates have the same \(g_b\). Thus the ratio of the marginal probability of a pattern to its proposed mass is exactly its \(g_b\).

For every template, convolve the six joint histograms of **vectors** of selected durations across responses, preserving multiplicities. Each component fits in one byte on this ledger. Adding packed vectors is valid because the selected durations are nonnegative, bounded by four and the total stays below 256. Multiplicities account for full periods, including any repeated phases. Two rows are merged only when every pattern has the same mixed cost for both. The normalizer, its cost numerator and each marginal numerator then agree. This aggregation is family dependent. It gives no equivalence for a new action.

Each pattern's partition contribution and signed cost numerator are rational. With \(G=2^{72}\), round each down in units of \(1/G\). For \(n\) patterns the exact totals in grid units lie between the computed sums and those sums plus \(n\). Ratio bounds account for the numerator sign. If the lower denominator is \(x>0\), the log adjustment is at most \(n/x\) in natural units. To bound \(\ln(x/G)\), extract \(k=\lfloor\log_2 x\rfloor\), retain the leading 11 bits as \(m\), and use
\[
 (k-72)\ln 2+\ln(m/1024)+\ln(1+t),\qquad 0\le t<1/1024 .
\]
The [rational log routine](../../experiments/omega_rate.py) bounds the first two constants to less than two grid units apiece after truncation. There are at most 62 copies of the first. For the last term the seven-term alternating series has tail below one grid unit. Truncating \(t\) costs at most one unit in the log. Successive power errors from the product floors alone are below two units each by geometric decay. With seven divisions the total error is below 200 units in either direction. All final bit endpoints are rounded outward.

## A lower bound valid for all responses

Let \(P_t\) be the template probabilities. As in Ω-25, choose positive weights \(w_t\), a multiplier \(s>0\) and certify
\[
 L\ge\max_a \sum_t w_t E[\exp(-s f_a)\mid t].
\]
Apply the same posterior argument to density \((w_t/P_t)\exp(-s f_a)/L\). Thus
\[
 r=\sum_t P_t\log_2(w_t/P_t)-\log_2 L\le R_*,
 \qquad V(R)\ge3663+(\ln 2)(r-R)/s.
\]
Here \(V(R)\) is the worst expected margin at budget \(R\). The certificate uses the [previous affine design](../../experiments/tgr25_moments.py) with the same complete references, pointwise exchanges, two endpoint allocations, binary prefix indicators and cardinality constraints. We replace the mixed-cycle bonuses before bounding its exponential. All selected counts below are counts within a **single response**.

### A conditional moment bound retaining the selected count

For a cycle of length \(n\), let \(k\) be its selected count and
\(D_n(k)=(n-2k)^2-(n\bmod 2)\ge0\).
For durations \(d_i\) with any common offset removed, consider the centered log tilt \(X=s\sum_i(\bar d-d_i)y_i\), with \(y\) a uniform rotation of the selected binary mask. We certify
\[
 \log E e^X\le B-\rho D_n(k).
\]
For the five small cycles the [checker](../../experiments/tgr26_triples.py) computes an upper bound \(b_k\) by enumerating subsets at each size up to translation. Take \(B=\max b_k\) and the minimum of \((B-b_k)/D_n(k)\) over positive denominators, rounded down.

For \(n=43\) set \(h=s\sum_i(d_i-\bar d)_+\), so \(|X|\le h\). Interpolate at \(-h,0,0,h\), including the derivative at zero. The remainder has the sign of \(X^2(X^2-h^2)\), hence
\[
 e^X\le1+X+\frac{\cosh h-1}{h^2}X^2+\frac{\sinh h-h}{h^3}X^3 .
\]
The linear expectation vanishes. Expand the next two powers using \(y_i^j=y_i\) for \(j\ge1\). Expectations of products agree under rotation. Since 43 is prime each nonempty subset of size at most three has orbit size 43. The 310 coordinates correspond to the empty set, one singleton orbit, 21 pair distances and 287 triple orbits. For each triple and each of its eight binary patterns, expand the probability \(E[\prod_{i\in S}y_i\prod_{j\in T}(1-y_j)]\) by inclusion-exclusion. All 2,296 linear forms are nonnegative.

Add \(\lambda D_{43}(k)\) to the cubic expectation with \(\lambda\ge0\), using
\(D_{43}(k)=1848-168k+8\binom{k}{2}\).
Add nonnegative multiples of the pattern probabilities and bound the remaining linear form on the coordinate cube with empty coordinate fixed to one. Call the result \(U\). Thus \(1\le E e^X\le U-\lambda D_{43}(k)\). The tangent to the logarithm at \(U\) proves the desired inequality with \(B=\log U\), \(\rho=\lambda/U\). Coefficient enclosures respect the sign of each cubic term.

### Keeping the discount in a quadratic certificate

For a template let \(b+Uh\) now denote the adjusted affine log bound in the binary choices \(h\) before deducting \(g=\sum_j\rho_jD_{n_j}(k_j)\). Independence of phases justifies addition. Jensen's inequality on each centered cycle gives \(0\le g\le B=\sum_j B_j\). Put \(d=b+Uh-c\) for a stored center \(c\). Compute a positive upper radius \(r_0\ge d\) using the cardinalities. Set
\[
 A=(e^{r_0}-1-r_0)/r_0^2,\qquad
 m=\max\{0,1-B/2-B/[4(A-1/2)]\}.
\]
Then
\[
 e^{c+d-g}\le e^c(1+d+A d^2-mg).
\]
Indeed \(A>1/2\) and the exponential integral remainder gives \(1+d+Ad^2\ge e^d\) throughout the range. For \(d\ge0\) the gain \(e^d(1-e^{-g})\) is at least \(g(1-B/2)\). For \(d<0\) the Taylor slack is at least \((A-1/2)d^2\). Also \(e^d(1-e^{-g})\ge g-g^2/2+dg\) by \(1-e^{-g}\le g\) and \(e^d\ge1+d\). Completing the square costs at most \(g^2/[4(A-1/2)]\). These estimates and the zero-discount fallback prove the claim.

Sum the envelopes with template weights. The [matrix checker](../../experiments/tgr26_bound.py) uses signs \(u_i=2h_i-1\) and final coordinate one. Count discounts are squares of affine forms minus parity. For each of the two nine-member groups 38 and 39, \(k\le4\) or \(k\ge5\). With sign \(\sigma=-1,+1\) respectively,
\[
 |2k-9-5\sigma|/4\le1.
\]
The hardest endpoint uses all four combinations. The others need only a single matrix each. Each signed sum of three distinct sign coordinates has square at least one. Thus a nonnegative price on a squared branch form and a nonpositive price on a squared triple each contribute at most their price. Add diagonal prices, since individual signs square to one. Certify that these priced forms dominate the quadratic on the homogeneous cardinality subspace by [integer Schur elimination](../../experiments/tgr25_bound.py). This yields an upper bound by the constant plus all prices. The verifier checks every branch, takes the largest bound, and rechecks coefficient equality before reusing the first reference for the third.

The cubic envelope, subset relaxation, template-only weights and quadratic bounds all allow slack. Neither optimizing over a finite response family nor certifying the template moment inequalities eliminates that slack. The unrestricted threshold requires matching witnesses or the full saddle test above.
