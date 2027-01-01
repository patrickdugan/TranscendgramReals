# Astra TGR-OMEGA-09 · Optimal selection against a channel chosen by nature

[Findings](REPORT.md) · [Rational certificates](receipt.json) · [Structural proof](../../experiments/omega_leakage_proof.py) · [Information bounds](../../experiments/omega_rate.py)

## 1. A general finite-game formula

Use the [OMEGA-08 actions and task laws](../TGR-OMEGA-08/THEORY.md#1-the-information-available-to-each-side). The selector chooses a distribution $\pi$ on attainable Ω curricula $a$. Nature knows $\pi$ and chooses a channel $K(y\mid a)$ **before** the draw. On observing $y$, nature selects a primitive-optimal comparator $B_y$ and a task law $Q_y$. Each signal separately permits any convex mixture of normalized recoded language laws followed by a TV shift of radius $\rho$. The same $Q_y$ scores both curricula. The payoff to the selector is

$$
c_{ar}=\langle Q,z_a-z_B\rangle,\qquad r=(B,Q),
$$

where $z$ is the binary vector of exact task successes. The information constraint is $I_\pi(A;Y)\le R$ bits, including any side information about the actual draw. Only this constraint is averaged across signals. The guarantee is the worst expected payoff.

**Theorem 1.** Let $r$ range over comparators and vertices of the feasible deployment polytope. For $t>0$, form a finite matrix and solve an ordinary zero-sum game

$$
M_{ar}(t)=2^{-t c_{ar}},\qquad
D(t)=\min_{p\in\Delta(\mathcal A)}\max_r \sum_a p_a M_{ar}(t).
$$

Then the sharp transfer guarantee is

$$
V(R,\rho)=\sup_{t>0}\frac{-\log_2 D(t)-R}{t}.
$$

At a maximizing finite $t$, an optimal row distribution in the transformed game is a minimax selector. Endpoint limits cover zero information and saturation. The formula holds for any finite benchmark and any radius. The five-coordinate construction below evaluates it without listing deployment vertices.

**Proof.** Replace the signal by the response itself. This can only decrease its information about the draw, since the response depends on the signal alone. A nonvertex law can be randomized into vertices conditionally on that response, preserving the payoff and introducing no further information about the draw. Conversely any response channel is a valid signal. The conditional response probabilities $W(r\mid a)$ now form a compact simplex product.

For fixed $\pi$, minimizing the cost over these channels with $I\le R$ is a convex problem. Convexity of information follows by mixing channels with an independent tag, then forgetting the tag. For $R>0$ the independent channel is strictly feasible. A supporting line to the convex nonincreasing value as a function of $R$ gives the supremum of $\inf_W [E c+(I-R)/t]$ over $t>0$. A zero price is a limit. Compactness and continuity give the zero-budget limit. The two suprema over $\pi$ and $t$ commute. This step does not assume concavity in the input distribution for a fixed budget.

For any reference distribution $v$ on responses,

$$
\sum_a \pi_a D_{\rm KL}(W_a\Vert v)
= I_\pi(A;Y)+D_{\rm KL}(\pi W\Vert v),
$$

with divergences in bits. Minimize the left side over $v$ to recover $I$. For fixed $v$, completing the relative entropy against weights proportional to $v_r M_{ar}(t)$ gives

$$
\inf_W [E c+I/t]
=\min_v\sum_a\pi_a\frac{-\log_2\sum_r v_r M_{ar}(t)}{t}.
$$

If $\pi$ minimizes the transformed game, Jensen's inequality bounds this expression below by $-\log_2 D(t)/t$. The dual matrix strategy $v$ has $\sum_r v_rM_{ar}\ge D(t)$ for every $a$, giving the matching upper bound for any $\pi$. Subtract $R/t$ and optimize. At $R=0$ use the ordinary private game. At sufficiently large $R$ take a best public action.

## 2. The selector and the benchmark

There are two rows of five primitive tables $L_i,R_i$ and five ordered compositions $C_i=L_iR_i$. A test is a same-row primitive pair, an ordered pair of macros in different columns, or a macro followed by an isolated primitive in a different column. There are 40, 20 and 40 such tests. Given its first class, each corresponding test has probability $8/32$, $6/32$ or $1/32$. A record directly witnesses semantic classes. Composition is allowed for transfer.

Individual records cost one 11-entry table each, with a budget of four. All $\binom{15}{4}=1365$ sets are eligible. The ring budget is three two-table records. Its 90 attainable sets and the individual actions include every optimum of any positive semantic prior, retaining distinct record ties. A positive prior rules out every strictly contained support, and weights 16 on a maximal support and 1 elsewhere expose it. The prior below therefore competes even with randomized changes of prior.

Fix weights 3 for each macro, 2 for $L_0,R_0$ and 1 for other primitives. Normalize by 27. The [compiler](../../experiments/omega_reference.py) gives raw Kraft mass $27/32$, preserving class mass as equivalent implementations change. Four macros maximize covered mass on individuals. **Omit one column uniformly.** On the ring take records $(0,6,8)$, demonstrating $L_0,R_0$ and two edges covering macros 1 through 4. The selector controls tied optima.

**Theorem 2.** On the five families below, these policies are minimax for every $R\ge0$ and $0\le\rho\le3/64$. The results also hold if the adversary must satisfy the stronger constraint $\sup_\pi I_\pi(A;Y)\le R$.

Here $S$ and $T$ name two possible responses. Each is specified by a nominal gap $d$ for omission 0, an extra gap $e$ for each other omission, a donor capacity $a$, and a primitive comparator. The straight comparator uses $L_0,\dots,L_3$. The paired one uses both primitive rows in columns 0 and 1.

| Family | Response | $d$ | $e$ | $a$ | Comparator |
|---|---|---:|---:|---:|---|
| Specialist | S | 13/50 | 0 | 3/50 | Paired |
| Specialist ±1 | S | 3/40 | 0 | 3/80 | Straight |
| Specialist ±1 | T | 1/26 | 27/208 | 3/104 | Paired |
| Direct | S | 1/5 | 0 | 1/20 | Straight |
| Direct extension | S | 3/40 | 0 | 3/80 | Straight |
| Direct extension | T | 3/44 | 9/176 | 3/88 | Straight |
| Direct ±1 | S | −1/14 | 0 | 1/28 | Straight |

Use the smallest header in the family. Give primitives their shortest and macros their longest allowed lengths. For $T$ shorten macro 0 to its shortest length. In direct ±1 only the four comparator primitives get their shortest lengths, with all other classes at their longest. The [language definitions](../../experiments/omega_reference.py) include a common pad bit for Kraft feasibility.

Each response yields an ordered cost vector. Write $u=d-2\rho$, $v=u+e$, $f=\min(a,\rho)$. Then

$$
c(\rho)=(u,\ v,\ v+\rho-f,\ v+f,\ v+\rho).
$$

Indeed, send $\rho$ to the comparator-only pair $L_0L_1$. Take the first $f$ from both directions of the join of columns 3 and 4, then the remainder from the join of 2 and 4. Each pair has total mass $a$. The allowed range ensures $\rho\le2a$. A join skipped by the selector already contributed zero, so removing it costs one unit less per unit of mass for each incident omitted column.

In **direct extension alone**, if $b=a_T<\rho<a=a_S$, also include

$$
c_M(\rho)=\frac{\rho-b}{a-b}c_S(a)+\frac{a-\rho}{a-b}c_T(b).
$$

These two responses have the same comparator. Interpolate the nominal laws and the shifted laws with the same weights **inside one signal**. TV convexity gives feasibility at $\rho$. Exposing the two components separately could exceed the per-signal radius.

## 3. Sharp posterior cost for any observation

Let $w_0\ge\cdots\ge w_4$ be the posterior probabilities of the five omissions after sorting the column labels. Under the proposed policy the conditional success of a join $i,j$ is $1-w_i-w_j$, and other tasks fail. Write $m$ for a response in Section 2. We prove that the exact worst conditional expected gap is

$$
h_\rho(w)=\min_m w\cdot c_m(\rho).
$$

The constructions already give the upper bound. For the reverse inequality put $\delta=w_2-w_3$, $t_0=1-w_3-w_4$ and clip the posterior gap vector $d_B$ from above at $t_0-u$ for $0\le u\le\delta$. All coordinates are at least $-1$. The shift can reduce the clipped expectation by at most $\rho(1+t_0-u)$. Only the two 3,4 joins can exceed the cutoff, and only when the comparator fails them. Thus for each comparator the clipped coordinates are affine in $(w,u)$ throughout this region.

**Finite lower certificates.** Write $S_0=d_S$, $T_0=d_T+e_T(1-w_0)$ and $a=a_S,\ b=a_T$ when both exist. The following bounds hold on the nominal clipped expectation for every allowed source.

| Case | Lower bound |
|---|---|
| Single response | $S_0-au$ |
| Specialist ±1, comparator solves a join | $\min(S_0,T_0)-bu$ |
| Specialist ±1, comparator solves no join | $\min(S_0,T_0+(a-b)\delta)-au$ |
| Direct extension | $\min(S_0-au,T_0-bu)$ |

Here is a finite proof of the inequalities, implemented in `lower` in the [structural checker](../../experiments/omega_leakage_proof.py).

1. The ordered probability simplex has vertices uniform on the first $j$ labels for $j=1,\ldots,5$. The additional interval $0\le u\le\delta$ lifts only the third vertex into two endpoints, since only there is $\delta$ nonzero. For the first three rows checking the two faces $u=0,\delta$ suffices by affinity. For the last row use the whole lifted simplex.
2. Split each simplex by the equality of the two lower planes, adding all intersections of opposite-sign vertex pairs. Each resulting cell has an affine target. It suffices to check its vertices for every comparator and recoding.
3. For each vertex and comparator let $g_i$ be 32 times the expected clipped gap conditional on starting class $i$. For desired bound $l$, base masses $p_i$ and extreme edit multiplier ratio $F$, check
$$
\sum_i p_i\min\{g_i-32l,\ F(g_i-32l)\}\ge0.
$$
Multiplying by the positive normalizer gives this exact sign test. Each class can independently select either extreme, and mixtures preserve the inequality. Integer scaling clears denominators. The receipt records the vertices, and replay recomputes 12,390 comparator and vertex checks across the five families, each covering every base and allowed recoding.

Subtract the shift penalty and choose $u$. In the single-response case use $u=\delta$ above capacity and zero below. In specialist ±1 use the same rule with capacity $b$ for a comparator solving a join, and $a$ otherwise. Since $a\ge b$, both results dominate the smaller of the two constructed costs. For direct extension maximize

$$
\min(S_0-au,T_0-bu)+\rho u-\rho(1+t_0),\qquad 0\le u\le\delta.
$$

The endpoints suffice outside $b<\rho<a$. Inside, the increasing and decreasing lines meet at the optimum if they intersect in the interval. Equivalently the maximum is the minimum of the two individual line maxima and their zero-slope convex combination. These are exactly the three listed costs. This proves the posterior formula, including arbitrary language mixtures.

All the optimized clipping thresholds are nonnegative and at most 1. The optimal posterior cost therefore drops by between one and two units per unit of TV. For specialist ±1 the two comparator groups supply the two respective slopes after optimizing their clipping bounds, or one can inspect the two attainable lines directly. This property is preserved by taking expectations and infima over the same information-feasible channels. It justifies strict first-tie bracketing.

## 4. Sharpness against every selector and every channel

For a sorted posterior $w$, set $J(w)=\sum_i w_i\log_2(5w_i)$, taking $0\log 0=0$. Under the uniform omission prior, the information of any channel is the average of $J$ over its posteriors. Consequently the guarantee of this selector is bounded below by the following optimization over probability mixtures of pairs $(m,w)$:

$$
\mathcal V(R,\rho)=\min\left\{\sum_s\alpha_s w_s\cdot c_{m_s}(\rho):
\quad\sum_s\alpha_s J(w_s)\le R\right\}.
$$

Randomly permuting the labels of each posterior gives uniform mean, so these mixtures are realizable. The lower boundary of the convex hull of the points $(J(w),w\cdot c_m)$ uses at most two points per budget. A single supporting line touches either one point or a segment between two. This gives a constructive optimal channel for the uniform policy.

**A channel that bounds all competing selectors.** The remaining question is whether another input distribution, possibly supported on nonmacro curricula, does better. We construct one channel whose capacity is at most $R$ and whose expected cost is at most $\mathcal V$ on every input.

The 240 column permutations and primitive-row exchanges act on individual records. In tasks a macro is relabeled as a unit and primitive-row exchange acts on isolated primitives. The [OMEGA-08 tests](../../experiments/test_omega_randomized.py) check the generators on every success table. The uncertainty set is invariant. The 1,365 actions partition into 25 orbits, each with size $5n$ for some $n$.

For a canonical response, order the actions of each orbit into five buckets of equal size. Write $d_j$ for the mean gap in bucket $j$, with $j$ starting at zero. We certify

$$
\sum_{j<k}d_j\le\sum_{j<k}c_{mj},\qquad k=1,\ldots,5.
$$

On each side of a donor capacity the checker sorts actions by the right endpoint cost, then the left endpoint cost, and verifies all five inequalities at **both** endpoints with the same order. Interpolating laws extends the inequalities throughout each interval. For the pooled response the first $T$ order is checked at both capacity endpoints before interpolating. The receipt records the orders. Summation by parts gives $w\cdot d\le w\cdot c_m$ for every nonincreasing probability vector $w$.

For one pair $(m,w)$ choose a bucket $j$ with probabilities $w$. Given input $a$, draw a relabeling $g$ uniformly among those sending $a$ into bucket $j$ of its orbit. Exactly 48 relabelings qualify for each bucket, by transitivity. Emit the relabeling and the response mode. **Keep the bucket private.** Nature pulls the canonical comparator and law back by $g$. Its expected cost on that input is $w\cdot d$. The [sampler](../../experiments/omega_channel.py) implements this channel and returns the actual response in original task order.

For every input the conditional distribution over relabelings has divergence $J(w)$ from the uniform law on all 240 labels. Mix modes with the prescribed independent probabilities $\alpha_s$. Even if the mixture index is revealed, conditional divergence from the corresponding mixture of uniform references is $\sum_s\alpha_sJ(w_s)$. Section 1's divergence identity bounds the mutual information for **every input law** by this quantity. Thus the upper bound holds even under a channel capacity constraint. For uniform macro omissions the bucket means equal the listed costs and the output reference law is attained. This proves Theorem 2 for individuals and yields $V=\mathcal V$.

**Ring.** For the five families in table order, the gap is $d-2\rho$ with

$$
(d_1,d_2,d_3,d_4,d_5)=(3/5,\ 51/160,\ 19/40,\ 51/160,\ 13/80)
$$

respectively. The sign test against all ten primitive optima proves the nominal lower bound for records $(0,6,8)$. Every gap lies in $[-1,1]$, giving the stated TV penalty. For a matching upper use the smallest header, shortest primitive lengths and longest macro lengths, comparator $(0,1,2)$, and move mass from ordered joins to $L_0L_1$. Average with the reflection fixing column 0. At zero and $3/64$ the checker verifies the upper bound on all 48 ring orbits. Interpolation gives it everywhere between. This response uses zero information and works for every budget.

## 5. Information phases and numerical certification

The supporting-line formula for Section 4 is

$$
V(R,\rho)=\sup_{t>0}
\frac{-R-\log_2\left(\max_m Z_m(t)\right)}{t},
\qquad
Z_m(t)=\frac15\sum_{j=0}^4 2^{-t c_{mj}(\rho)}.
$$

For fixed $t$, minimizing $w\cdot c_m+J(w)/t$ gives the normalized Gibbs probabilities proportional to $2^{-t c_{mj}}$. A maximizing $Z_m$ is active. At a crossing two active posteriors can be mixed to meet the budget. With zero bits take the smallest mean cost. The public value is reached once the bit budget allows a posterior supported on the cheapest coordinates of a best response. If the largest such multiplicity is $k$, the exact saturation rate is $\log_2(5/k)$, by the maximum entropy of a distribution supported on $k$ points.

**Specialist ±1 at TV $1/64$.** In units of $1/4160$ the two cost vectors are $(182,182,182,247,247)$ and $(30,570,570,635,635)$. With $x=2^{-t/4160}$, their partition functions cross at the interior root of

$$
1-3x^{152}-2x^{217}+2x^{540}+2x^{605}=0.
$$

The derivative divided by $x^{216}$ is strictly increasing on $(0,1)$ and changes sign once. The polynomial is positive at zero, vanishes at one and has positive derivative there. It has exactly one interior root. Applying $J$ to the two normalized vectors of powers at this root gives the transition budgets, approximately **0.054316648495** and **2.128447191477** bits. Between them the optimal gap is affine in bits. Below the first transition the straight response alone suffices, and above the second the paired response suffices. Full exposure of the omitted label costs $\log_2 5$ bits.

**Rational checks of real-valued bounds.** The [rate solver](../../experiments/omega_rate.py) uses Decimal arithmetic to propose positive reference distributions $p_m$, inverse price $t$ and a feasible channel. The verifier uses integer and rational arithmetic. For any such references, $J(w)\ge\sum_j w_j\log_2(5p_{mj})$ by nonnegative relative entropy. A lower certificate is therefore

$$
\min_{m,j}\left[c_{mj}+\frac{\log_2(5p_{mj})-R}{t}\right].
$$

A primal upper certificate gives at most two rational ticket vectors, their modes and rational mixture weights. Check the weighted upper information bound against $R$ and evaluate the expected cost exactly. At zero bits independence gives the exact mean, and at saturation the smallest coordinate gives the lower bound.

To enclose $\log_2 x$, remove an integer power of two, leaving $y\in[1,2]$. Put $z=(y-1)/(y+1)\le1/3$. For $\ln y$ floor each of the first 32 terms of $2\sum_{j\ge0} z^{2j+1}/(2j+1)$ at scale $2^{94}$. The remaining tail is at most $2(1/3)^{65}/(65(1-1/9))<2^{-94}$. Adding 33 scaled units covers all rounding and the tail. Enclose $\ln 2$ similarly and divide outward. Powers of two are exact. Integer polynomial bisection and outward power bounds also enclose the two transition budgets.

The [runner](../../experiments/omega_leakage.py) accepts a value only when the certified upper and lower endpoints are at most $10^{-12}$ apart. For a first tie it checks exact equality or opposite strict signs less than $10^{-10}$ TV apart. These are enclosures of the mathematical optimum. The proposed finite ticket distributions can differ from the exact Gibbs distributions.
