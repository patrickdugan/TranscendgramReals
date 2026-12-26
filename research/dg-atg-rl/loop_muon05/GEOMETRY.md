# What the sham removes

At one model state, let $D_1,D_2$ be the Muon bands. For sampled example $n$ and visit $r$, let $Y_{rn}$ be the two-column terminal logit response to the two directions injected **only** at $r$, propagated through all subsequent visits. Whiten each response at its original example by subtracting its probability-weighted logit mean and multiplying by the square roots of that example's softmax probabilities. Its Euclidean Gram is the softmax Gauss–Newton Gram. Define $Y_r$ by stacking the $N=32$ example blocks.

The three estimators are

$$
K_A = N^{-1}(\sum_r Y_r)^\top (\sum_r Y_r),\qquad
K_I = N^{-1}\sum_r Y_r^\top Y_r,\qquad
K_S = N^{-1}(\sum_r P_rY_r)^\top(\sum_r P_rY_r).
$$

Each $P_r$ permutes example blocks, keeping logits and both bands together. In particular $Y_r^\top P_r^\top P_rY_r=Y_r^\top Y_r$ **for every draw**. All three estimates retain the full cross-band entry within each visit. All are positive semidefinite. For any two coefficients, Cauchy–Schwarz across the four response vectors gives $0\preceq K_A,K_S\preceq4K_I$. The tests check these relations. The three matrices in each step log are evaluated on the **same** current weights and rows, even after the optimizer trajectories diverge.

## Why shuffling visit order would fail

Reordering the four terms of the sum leaves it unchanged. Instead randomly order the examples once and use distinct cyclic shifts of that order across visits. Every output slot pairs two **distinct** original examples for each pair of visits. The resulting ordered pair is uniform without replacement. This destroys same-example alignment while keeping both the within-visit outer products and the per-visit means.

For distinct visits define $C_{rs}=N^{-1}\sum_n Y_{rn}^\top Y_{sn}$ and $\mu_r=N^{-1}\sum_nY_{rn}$. Conditional on the sampled responses, the expected cross term is

$$
\mathbb E\,[N^{-1}Y_r^\top P_r^\top P_sY_s]
=\frac{\sum_{i\ne j} Y_{ri}^\top Y_{sj}}{N(N-1)}
=\frac{N\mu_r^\top\mu_s-C_{rs}}{N-1}.
$$

The first equality follows by counting ordered pairs. The second subtracts the excluded diagonal from the unrestricted product of sums. Even for zero sample means this equals $-C_{rs}/31$. The sham tests mispairing and the independent control tests deleting the cross terms entirely. They provide distinct comparisons. An exhaustive four-example unit test integrates this identity over permutations.

## Identical work and rate freedom

Every adaptive arm propagates all four visit responses for two directions once on 32 whole examples, constructs **all** three Grams and consumes the same number of random draws. At a common step, the seed and draw order are shared. No arm can select among the estimates using loss. Selection is fixed by arm and only one two-variable quadratic is solved. For four visits, each band uses four injections, six subsequent transitions and four readout multiplies, or 28 small dense matrix products across both bands. The production tied tangent could sum injections as it goes and cost less. That shortcut is intentionally disabled to isolate curvature in this study.

The common full-batch slope is $b_i=\langle g,D_i\rangle$. With positive multiplier $m$ the objective on $[0,0.25]^2$ is $m b^\top a - a^\top K a /2$. Dividing by $m$ shows this is equivalent to using $K/m$ and the original gradient slope. Multiplying the slope before the box solve allows a scalar calibration to change which constraints bind. The same 12 choices are available separately to every arm in each regime. The development-selected choices can differ. Thus the experiment compares three equally tunable estimators and does not force mismatched curvature scales to share a numerical learning rate.

For each saved step, the audit reconstructs $d=mb-Ka$ from the recorded slopes, assigned Gram and multiplier. It verifies $0.25\sum_i\max(d_i,0)-d^\top a\le10^{-10}$. The left side maximizes $d^\top(v-a)$ over feasible $v$, giving a first-order optimality check for this concave problem independent of the box solver.
