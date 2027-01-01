# Permuting a semantic language

[Report](REPORT.md) · [Exact games](../../experiments/tgr15_game.py) · [Ledger replay](../../experiments/tgr15.py)

## 1. Information and the object being permuted

Fix $n$ semantic classes and a prefix-free dictionary of $n$ distinct codewords. On the **slots** let $p_j$ and $q_j$ be the normalized $2^{-|w_j|}$ and $1/(2^{|w_j|}+\mathrm{value}(w_j))$. A bijection $\pi$ assigns slot $\pi(i)$ to semantic class $i$. The item, class membership, developer feedback, token cost and any verified labels stay put. This is a fixed reassignment for the entire horizon. It preserves prefix-freeness and the weight multisets. Complementing bits need not preserve the dictionary.

Take either all $n!$ bijections or the product of symmetric groups on specified blocks. The length blocks in this study preserve each class's original length. The unrestricted case permutes Ω and ζ **together**. Holding the old Ω fixed while moving ζ between lengths would change two different conventions.

We distinguish three objectives.

1. **Revaluation.** For one fixed vector of class utilities $u$, how much can $q_\pi\cdot u-p_\pi\cdot u$ change?
2. **Selection.** A policy commits to a distribution over feasible curricula before nature assigns slots. Which policy maximizes the worst weighted utility? A private draw is made after assignment. The policy may be sequential internally but cannot use $\pi$ for this game.
3. **Revealed assignment.** A controller can use the realized codebook before scheduling. Does switching rules improve a common metric on every assignment? Comparing two schedules on one fixed metric is essential. Merely changing the weights used to grade a fixed schedule measures revaluation.

The first two games use an assignment-independent vector for each action. These formulas also cover expected utilities of adaptive trees with assignment-independent observation laws. If nature can change feedback, or reassign at each wave, that is a different game.

## 2. Sharp bounds for one fixed schedule

For any slot vector $w$, possibly signed, write $L_w(u)$ and $H_w(u)$ for the minimum and maximum under the allowed assignments. In each block $B$ sort the two arrays independently. Then
$$
L_w(u)=\sum_B\sum_{j=1}^{|B|}u_{B,j}^{\uparrow}w_{B,j}^{\downarrow},\qquad
H_w(u)=\sum_B\sum_{j=1}^{|B|}u_{B,j}^{\uparrow}w_{B,j}^{\uparrow}.
$$
An exchange of two paired entries changes the sum by the product of the two differences, with sign set by the initial order. Swapping all inversions proves the result, including ties. Sorting constructs the endpoints. For a uniformly random legal permutation the expectation is $\sum_B\bar w_B\sum_{i\in B}u_i$.

**No positive unconditional premium.** Use $d=q-p$. Under all permutations its mean is zero. Therefore $L_d(u)\le0\le H_d(u)$ and both inequalities are strict if $u$ and $d$ are nonconstant. Indeed in that case swapping a pair gives distinct payoffs, ruling out equality with the average. Randomizing a schedule privately just replaces $u$ by its expectation. If arbitrary vectors in $[0,1]^n$ are allowed, the maximin signed premium is exactly zero, attained by any constant vector. With feasibility constraints and nonzero $d$, equality requires a constant vector in the convex hull of achievable exposures for a finite menu.

**What length preservation leaves.** The block average of $d$ need not be zero. Define $C=\sum_B\bar d_B\sum_{i\in B}u_i$. The worst premium is exactly $C-(C-L_d(u))$. Thus strict improvement requires the between-block term to exceed the within-block sorting loss. If ζ is rescaled within each block to match its Ω mass, $C=0$ and the impossibility result applies again. Without rescaling, a positive premium is possible. With words 00, 01 and 1 the two long words receive a combined $27/47$ under ζ and $1/2$ under Ω. Crediting just those long words yields the same strict improvement for both admissible assignments.

For a common evaluation law $w$ and **two fixed schedules**, apply the same formula to their difference vector. The sharp paired lower bound is $L_w(u^B-u^A)$. A difference of separately minimized values need not be the value against one shared assignment.

## 3. Exact selector game

For feasible schedules $a=1,\dots,m$ with utility vectors $u^a$, the private and public values are
$$
V_{\rm private}=\max_{\lambda\in\Delta_m}L_w\!\left(\sum_a\lambda_a u^a\right),
\qquad
V_{\rm public}=\max_a L_w(u^a).
$$
For public draws, nature sees the chosen schedule before assigning the slots. Its best response separates by draw, so randomization cannot help. For a private draw, the first expression follows by linearity and sorting. The equivalent finite LP maximizes $v$ subject to $\sum_a\lambda_a u^a\cdot w_\pi\ge v$ for every admissible $\pi$. Its dual minimizes the best pure schedule payoff against a distribution on assignments.

**Proof certificates.** Start with one assignment, solve the restricted matrix game by rational simplex and sort against its expected utility vector. A violating permutation is added as a new constraint. Each new constraint is distinct, so the procedure terminates for a finite dictionary. The final selector distribution gives an exact lower certificate by sorting against **all** assignments. The stored adversary mixture makes every row worth at most that same number, an upper certificate even allowing all row mixtures. The code checks feasibility, support, normalization and equality of the two bounds. The internal simplex adds 2 to every payoff so the positive matrix transformation is valid. For shifted matrix $A$, maximize $\mathbf1^Ty$ over $y\ge0,Ay\le\mathbf1$. Dividing the primal and dual vectors by that optimum gives column and row probabilities. Its reciprocal minus 2 is the unshifted game value.

These guarantees cover every legal permutation and all mixtures of the stated schedules. They are conditional on the menu and its utility definition. Optimizing over arbitrary token-feasible schedules would require an additional row optimization oracle.

## 4. What changes if the codebook is revealed?

For any finite policy menu and assignment-dependent payoff $g(a,\pi)$ known at selection time, the revealed value is $\min_\pi\max_a g(a,\pi)$. The upper bound follows by choosing the least favorable column. Choosing a best response separately for each column attains it. Sorting a **fixed** exposure vector cannot certify this expression when the selected rows themselves depend on the permutation.

**Exact equal-cost benchmark.** Choose $k$ distinct classes and evaluate captured ζ mass under the full group. A blind deterministic choice guarantees the bottom $k$ weights. A private uniform subset guarantees $k/n$. Uniform assignment gives an upper bound of $k/n$ for any blind randomized selector. After revelation the top $k$ weights are attainable on every assignment. With quotas $k_B$ inside fixed blocks the same arguments apply blockwise, replacing $k/n$ by $\sum_B(k_B/|B|)\sum_{j\in B}q_j$. Deterministic and revealed values sum the corresponding bottom and top masses per block.

A shorter word always beats a longer word under both priors, because the ζ denominator is the binary integer with a leading 1. Consequently the only revealed gain against Ω with **uniform tie-breaking**, on the common ζ objective, comes at the cutoff length. If $s$ of the $b$ tied slots are needed, the exact premium is
$$
\sum_{j=1}^s q_{B,j}^{\downarrow}-\frac{s}{b}\sum_{j=1}^b q_{B,j}.
$$
It is positive precisely for a partial, nonconstant tie block. A ζ-aware tie-break among Ω optimizers attains the same top subset. The premium is not evidence of a gain against every Ω optimizer, nor of external utility.

## 5. Invariant scores and a guarded switch

Averaging a vector over all legal assignments gives the block means. Each slot occurs equally often at each recipient in its block. This is the unique least-squares invariant approximation since squared error separates by block. It is also minimax for worst squared distance to the orbit. Averaging the squared distance gives the orbit variance plus squared distance to the mean, and the mean has the same error on every assignment. This statement concerns the scores. The nonlinear scheduler need not maximize a game simply because it receives averaged scores.

For a canonical dictionary use increasing dense Ω ranks $r_j$ for groups ordered longest to shortest, normalized to $[0,1]$. A group of size $b$ with $a$ strictly longer words takes the ζ ranks $k/(n-1)$ for $a\le k<a+b$ in some order. Therefore the invariant ζ and joint scores within that group are
$$
\frac{2a+b-1}{2(n-1)},\qquad
\frac1b\sum_{k=a}^{a+b-1}\min(r_j,k/(n-1)).
$$
These depend **only on the lengths**. The first is the normalized Ω midrank. Under arbitrary permutations all classes receive one common score, equal to one half for ζ alone. Its magnitude can still alter the relative influence of the other terms in the scheduler. Matching the constant removes this effect exactly. With unchanged feedback and deterministic ties, identical score maps imply identical schedules by induction over waves.

**Guarded switch.** On a revealed assignment let $A$ be the matched Ω schedule and $B$ a candidate. Use the [sharp paired interval](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds) $[l_\pi,h_\pi]$ for $B-A$ on historical root exposure with shared unknown item labels. The decision is taken before missing labels are completed. Use $B$ only if $l_\pi>0$. If the candidate cannot be scheduled, retain $A$. If the matched Ω schedule itself is unavailable, use the verified neutral schedule for both. This defines a feasible fallback even for untested assignments. The exact worst gain for the two-option rule is $\min_\pi\max(0,l_\pi)$. On a given assignment, mixing $B$ with probability $t$ has worst difference $t l_\pi$, proving optimality over these two choices. A single fallback witness certifies that the global value is exactly zero. This guard uses offline, available credit records and protects only that exposure proxy. It provides no guarantee for post-training outcomes, prompt costs or new labels outside the specified completion model.
