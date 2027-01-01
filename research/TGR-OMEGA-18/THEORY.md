# Direct profile optimization with calibrated counts

[Report](REPORT.md) · [Envelope and exposure oracle](../../experiments/tgr18_bounds.py) · [Search](../../experiments/tgr18_search.py) · [Tests](../../experiments/test_tgr18.py)

## 1. Optimal curve under the inherited score constraints

In one length group of $n$ words with total mass $M$, set $\mu=M/n$. For decreasing nonnegative weights $w$ define $D_k=\sum_{i\le k}(w_i-\mu)$, $D_0=D_n=0$. Keep the [OMEGA-17](../TGR-OMEGA-17/THEORY.md) variation $T=\max D_k$ and score scale $s$ fixed. The original scale is the largest absolute deviation from uniform of the six Ω-17 shapes in that group. On the pinned dictionary $0<s<\mu$. Expected deviations $x_i$ enter the planner at the group midrank plus the half-width times $x_i/s$, so $|x_i|\le s$ preserves the length band. The band is a prior constraint. The scheduler also checks actual supervised charges, replay, floors and rotation.

**Theorem.** For feasible $T$ the pointwise largest curve satisfying $|w_i-\mu|\le s$ is
$$
U_k=\min\{ks,T,(n-k)s\},\qquad w^*_i=\mu+U_i-U_{i-1}.
$$
It maximizes the private minimax gain above uniform on every interval box. In fact the same optimum holds if only the **expected** deviations must respect the band and the raw weights can exceed it.

**Proof.** Summing forward from zero and backward from $n$ bounds every cumulative deviation by the first and third terms. The second term is the fixed variation. The minimum of the three affine functions is concave with increments bounded by $s$ in magnitude. It reaches $T$ precisely when $T\le s\lfloor n/2\rfloor$, which is necessary for a feasible raw profile with this band. The resulting weights are positive and nonincreasing. This condition holds in every tested block.

A mixture of permutations has total deviation zero and the sum of its largest $k$ deviations is at most $D_k$ by convexity of the sum of the largest $k$ coordinates. Thus even if only $x$ is bounded, the cumulative decreasing rearrangement of $x$ lies below $U$. Conversely, any such $x$ is implementable by a mixture of permutations of $w^*-\mu$ by the [prefix criterion](../TGR-OMEGA-16/THEORY.md#3-exact-minimax-policy). This proves equality of attainable expected-deviation sets. If strictly decreasing slots are required, the same supremum follows by mixing $w^*$ with the pinned strictly decreasing ζ sequence, which shares the variation but need not share a peak. To preserve exact $T$, use a maximizing index of ζ. At that index its own curve is $T$, hence so is $U$, and every convex combination also attains $T$ there.

For class intervals $[l_i,h_i]$, write $a(t)=\#\{i:l_i>t\}$ and $b(t)=\#\{i:h_i>t\}$. The [Ω-17 integral](../TGR-OMEGA-17/THEORY.md#1-arbitrary-payoff-intervals) now gives the sharp optimum
$$
V^*=\int_0^1\min\{U_{a(t)},U_{b(t)}\}\,dt
=\int_0^1\min\{s\,a(t),T,s(n-b(t))\}\,dt .
$$
An alternative profile ties exactly when its threshold minimum equals this integrand almost everywhere. Each group has a separate constraint, so the maxima add. The solver constructs the feasible lower policy and verifies the upper payoff witness in exact rational arithmetic. The deterministic planner uses expected scores. This value is a bound on **linear mass utility**. It does not imply that the downstream planner preserves the same order.

## 2. Exact bounds on a completed curriculum

Use the pinned split. For the evaluation roots, calibration gives integer bounds $L_c,H_c$ for the count of distinct roots with at least one recorded positive item of class $c$. Let $I_r$ be the task items on root $r$, and let $z_i\in\{0,1\}$ be a possible positive-join flag. Restrict the completion to
$$
L_c\le\sum_r \mathbf1\{\exists i\in I_r:\ c(i)=c,\ z_i=1\}\le H_c .
$$
Nothing else restricts the flags in this model. It is conservative about which rows can receive credit. It treats them as unknown before evaluation. The objective is never fed the evaluation join flags. For schedule $A$, $d^A_i$ counts checkpoints at or after its first exposure to item $i$. Credited exposure in root-checkpoint units is
$$
E_A(z)=\sum_r\max_{i\in I_r} d^A_i z_i.
$$
A root spanning several classes contributes at most once per checkpoint. Repeated rows receive no additional credit but consume their full supervised cost.

**Sharp robust values.** Define $W_A=\min_z E_A(z)$ and $G_{AB}=\min_z(E_A(z)-E_B(z))$. One shared completion grades both arms. The sharp difference interval is $[G_{AB},-G_{BA}]$. It need not equal an interval made from separately optimized endpoints. In particular $W_A>W_B$ does not imply $G_{AB}>0$.

For each root enumerate the possible subsets of positive items. A subset contributes a mask $m$ of classes it hits and a cost equal to that root's duration or duration difference, using zero for an empty maximum. Retain the least cost $c_r(m)$ per mask. Starting at $F_0(0)=0$ with all other states infinite, update
$$
F_j(v)=\min_m \{F_{j-1}(v-m)+c_{r_j}(m)\}.
$$
Here $v$ is the vector of counts and masks are binary increment vectors. Discard counts above upper bounds. Minimize the final layer over the allowed count box. Every label completion traces a path and every finite path can be realized by choosing the stored minimizing subsets independently across roots. Induction proves exactness. The tests check both objectives and the upper difference endpoint against exhaustive item-label enumeration.

The following reductions preserve that value.

- For $W_A$, deleting positive labels cannot increase cost. Remove excess positive class-root pairs until every count equals its lower bound. Classes with zero lower bounds then disappear.
- For $G_{AB}$, roots with identical duration vectors cost zero for every labeling. If class $c$ occurs in $N$ roots and only $m$ remain, the reduced interval is $[\max(0,L_c-(N-m)),\min(H_c,m)]$. Removed roots can complete residual counts independently for each class, even on overlapping roots, because each item has one class.
- Drop vacuous count dimensions while retaining their contribution to the root's duration. Split the bipartite root-class graph into components and add their optima. For a single class, sort the differences of the hit and miss costs and select the cheapest feasible prefix.

The resulting extrema are sharp **conditional on the count box**. The pinned hypergeometric calibration gives simultaneous design coverage for the class counts. The event that the actual counts satisfy the box protects all schedules at once. The adversary can still choose different counterfactual completions when computing different extrema.

## 3. Optimizing through the scheduler

Let $A(p)$ be the deterministic masked planner applied to a profile choice per length. It must satisfy all four wave budgets, the task/replay split, the 15 skill minima, the within-half no-repeat condition and full-support rotation. Let $\mathcal P$ consist of products of ζ, linear and the optimized band profile, retaining only feasible schedules. The two searched values are
$$
\max_{p\in\mathcal P} W_{A(p)},\qquad
\max_{p\in\mathcal P}\min\{G_{A(p),\zeta},G_{A(p),\mathrm{linear}}\}.
$$
In the second expression the inner minimum equals $\min_z [E_{A(p)}(z)-\max(E_\zeta(z),E_{\rm linear}(z))]$ since the two minima commute. A positive value is necessary and sufficient for a deterministic policy in the family to beat both on every allowed completion. We break ties by the other robust objective, then greater linear mass guarantee, lower prompt total and finally the first combination enumerated in ζ, linear, band order.

The last two length groups have identical neutral scores under all three choices on both folds. Enumerating the remaining $3^4$ combinations therefore gives exact finite optima. This is a product of per-length profiles. It does not exhaust all continuous profiles, possible item orders or randomized schedule policies. Only the mass-game optimum above is global over the continuous band-constrained set.

The masked priority on an item with novelty bits $a,b$, class score $r$ and running class count $c$ is proportional to $(8+a+b+r)(c+5)/(c+1)$. Its sort buckets use the floor after multiplying by $2^{48}$, computed with integers. Unequal buckets preserve order. Every collision is resolved by exact fractions and the inherited item identifier tie-break. This is an acceleration without a change in rank. Both reference schedules match Ω-17 wave hashes, and the slow inherited planner reconstructs all selected schedules.

## 4. Two different uncertainties

Before evaluation, only the calibration counts restrict possible **recorded** joins. After selection, the [paired missing-label calculation](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds) fixes the recorded positives and allows unjoined rows to carry unobserved value, shared across the two schedules. These are different sets of labels. The narrower post-selection interval cannot be used as an ex ante guarantee. Each root is evaluated only in its held-out direction. Sums across folds describe the two fixed decisions on disjoint roots, without simulating a single combined deployment.
