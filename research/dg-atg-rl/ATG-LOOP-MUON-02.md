# ATG-LOOP-MUON-02 · Terminal curvature of a tied core

**Astra · CPU research note**

[Protocol](loop_muon02/PROTOCOL.md) · [Results and decision](loop_muon02/RESULTS.md) · [Implementation](loop_muon02/curvature.py) · [Tests](loop_muon02/test_curvature.py)

**Question.** Can a small estimate of cross-visit curvature buy more *predicted terminal loss reduction per second* than ordinary Muon? The earlier LOOP-MUON-01 result is taken as supplied. Its simultaneous-descent argument and negative learning result are separate from this question. No intermediate loss appears here.

**Answer in principle.** Keep Muon's singular directions. Give two groups of them separate step sizes. Estimate just three curvature entries by propagating two tangents through a small common sample of whole trajectories. Solve a two-variable box problem. In the interior, a relative time premium $\delta$ is affordable exactly when the squared angle cosine in §4 is below $1/(1+\delta)$ for the exact solve. A sample must pay for its estimation error as well. A large cross term by itself is insufficient.

## 1. Shared weights and the forward/adjoint pairing

Write $h_r=\Phi_r(h_{r-1},W)$ for $r=1,\ldots,R$ and $z=\psi(h_R)$, with fixed input and readout parameters. Work at the current weights and a fixed batch. Let $F_r=\partial_h\Phi_r$, $B_r=\partial_W\Phi_r$ and $C=\partial_h\psi$. A matrix perturbation $D$ produces

$$
v_0=0,\quad v_r=F_r v_{r-1}+B_r[D],\qquad
AD=Cv_R=\sum_r A_rD,\qquad A_r=C F_R\cdots F_{r+1}B_r.
$$

For a terminal covector $u$, let $\lambda_R=C^*u$ and $\lambda_{r-1}=F_r^*\lambda_r$. Subtract adjacent pairings and telescope to get

$$
\langle u,AD\rangle
=\sum_r\langle\lambda_r,B_r[D]\rangle
=\left\langle\sum_r B_r^*\lambda_r,D\right\rangle_F .
$$

This is the **forced** version of Positron's forward/adjoint identity. A shared-weight variation injects a new term at each visit. The same terminal covector runs back through every visit. With $u=HAD_j$ the left side gives a projected curvature entry for $D=D_i$. The identity holds even for singular transitions. It gives no inverse, semantic guarantee or learned observer. See BPD commit `be90b2fb10050a9a1693ae4078c79274c176976d`, `mechinterp/bpd/experiments/positron01/THEORY_NOTE.md` §1. The local ATG `recurrent.py` already propagates tied tangents. The change here is how to size a terminal update and test its cost.

For a twice differentiable terminal loss with output Hessian $H\succeq0$, use $G=A^*HA$ and $g=A^*\nabla_z\ell$. Write $Y_r=H^{1/2}A_rD$. Then

$$
\langle D,GD\rangle=\left\|\sum_r Y_r\right\|^2
=\sum_r\|Y_r\|^2+2\sum_{r<s}\langle Y_r,Y_s\rangle .
$$

The independent-visit surrogate $G_0=\sum_r A_r^*HA_r$ deletes the second sum. Cauchy–Schwarz gives $0\preceq G\preceq R G_0$. Equal responses attain the upper bound and opposite responses can cancel completely. There is no positive uniform lower factor for $R\ge2$. A zero total response also has zero linear gain in that direction when $AD=0$. Never count cancellation alone as evidence for a productive step.

## 2. Three numbers from two tangents

Use the Nesterov matrix $M$ only to pick directions. On its positive singular support $M=U\Sigma V^\top$, split the leading quarter and the rest, keeping tied modes together. Define $D_i=U_iV_i^\top$ and $P=D_1+D_2$. For $0\le a_i\le\rho$ take $W^+=W-\sum_i a_iD_i$. Orthogonality makes the step operator norm the largest coefficient on a nonempty band. Setting $a_1=a_2$ recovers ordinary polar Muon. A zero matrix gives a zero step. This is a rank-at-most-two **restriction of the search**, with no assertion that $G$ has rank two.

For $b_i=\langle g,D_i\rangle_F$ and $K_{ij}=\langle AD_i,HAD_j\rangle$, the predicted decrease is

$$
q_K(a)=b^\top a-\tfrac12 a^\top K a .
$$

Use the **current gradient** for $b$, including when momentum is misaligned. Zero lies in the box, so the exact optimum cannot have negative predicted decrease. An interior stationary point solves $Ka=b$. On an edge, maximize the scalar quadratic, clipping to the interval and taking the appropriate endpoint if curvature vanishes. Evaluate all four edge optima and any feasible nonsingular stationary point. A singular interior maximum extends along a null direction until it meets the boundary, so enumeration is complete. The code is a floating-point implementation, with no interval arithmetic guarantee.

For a mean loss over independent examples, sample $s$ of the $N$ whole examples uniformly without replacement **after** choosing the basis. Propagate both tangents via §1 on those rows. At each sampled example form the two terminal responses first, then their $2\times2$ Gram in its output metric, then average. For softmax cross-entropy use $H_n=\mathrm{diag}(p_n)-p_np_n^\top$. Subtract the probability-weighted mean from each logit tangent and multiply by $\sqrt{p_n}$ before dot products. No per-visit Jacobian, dense parameter Hessian, extra reverse pass or list of visit pairs is needed.

For the square dense CPU core, each direction needs $R$ local injections, $R-1$ transitions and one readout multiply on $s$ rows. For two directions this costs $4Rsd^2$ multiply-accumulates. The common forward, backward and gradient cost $(3R+1)Nd^2$ when skipping the unneeded input adjoint. At $R=4,s=32,N=1024$ the tangent matrix products add **3.85%** of those common products. This omits pointwise work, SVD, memory traffic, sampling, indexing and solver costs. The measured end-to-end time governs the decision. Two band products have the same summed inner dimension as one full polar product. Against polynomial Muon a full SVD may be a substantial additional expense. Extra tangent workspace scales as $O(sd)$ for fixed band count, plus the sample of cached states and the band matrices.

**Controls.** Multiplying each injection by an independent random sign, shared by both directions for a given example and visit, kills off-visit terms in expectation while preserving the two within-visit bands. Explicit separate propagation computes the independent Gram without sign noise. Both retain the same full tied gradient. Generally $K_{12}$ is a cross-*band* entry. Deleting only that entry does **not** remove cross-*visit* terms, which also affect both diagonals.

## 3. Approximation error

Condition on the batch, history, and basis. Write $K_n$ for an example Gram, $\widehat K$ for the sample mean and $E=\widehat K-K$. Then $\widehat K\succeq0$, $\mathbb E\widehat K=K$ and for $N>1$

$$
\mathbb E\|E\|_F^2 =
\frac{1-s/N}{s(N-1)}\sum_n\|K_n-K\|_F^2 = V_s .
$$

This follows by expanding the squared norm of the centered sample sum using inclusion probabilities $s/N$ and $s(s-1)/(N(N-1))$. The centered population sums to zero. For a single row take $s=N=1$ and $V_s=0$. Dependence across examples in the model requires a sampling unit that contains the coupled computation. Sampling separate visits independently would change the target.

Let $a_*$ maximize $q_K$ and $\hat a$ maximize $q_{\widehat K}$ over the box. From sample optimality,

$$
0\le q_K(a_*)-q_K(\hat a)
\le \tfrac12(a_*^\top Ea_*-\hat a^\top E\hat a)
\le 2\rho^2\|E\|_{\rm op}.
$$

Thus expected regret is at most $2\rho^2\sqrt{V_s}$. With probability at least $1-\eta$ the bound is $2\rho^2\sqrt{V_s/\eta}$ by Markov on the squared norm. Population variance is a theoretical input, not a free online certificate. Unbiased curvature does not imply unbiased coefficients or a safe step. The benchmark scores every emitted update with full-row curvature.

## 4. Exactly when extra compute pays

Let $e=(1,1)^\top$. The best ordinary polar ray uses $t_*=\mathrm{clip}(e^\top b/(e^\top K e),0,\rho)$ for positive denominator, otherwise $\rho$ for positive slope and zero otherwise. Put $Q_M=q_K(t_*e)$, $Q_*=q_K(a_*)$ and $c=T_{\rm new}/T_M>0$, including **all** update work. With regret $L=Q_*-q_K(\hat a)$ the necessary and sufficient condition, including active bounds and $Q_M=0$, is

$$
Q_*-Q_M>(c-1)Q_M+L.
$$

The left side is the improvement available beyond scalar tuning. Substitute the bound from §3 for $L$ for a sufficient condition at a fixed cost ratio. For fixed ordinary Muon replace $Q_M$ by its actual score. For a collection of states use sums of scores and a ratio of total times. Averaging ratios of tiny scores can reverse the ranking.

If $K\succ0$, $b\ne0$ and both optima are interior, complete the square to obtain

$$
Q_*=\tfrac12 b^\top K^{-1} b,\quad
Q_M=\frac{(e^\top b)^2}{2e^\top K e},\quad
\frac{Q_M}{Q_*}
=\cos^2\angle(K^{-1/2}b,K^{1/2}e).
$$

In this case $L=\tfrac12\|\hat a-a_*\|_K^2$. The sampled step wins iff $c\cos^2\theta+L/Q_*<1$. In particular, if $b$ is a positive multiple of $Ke$ with feasible scalar optimum, there is no gain to fund any overhead. At a boundary use the general condition. If one compares with an arbitrary *fixed* direction, its measured slope, curvature and cost must replace the polar quantities.

## 5. Constructive CPU witnesses

1. **Same first-order and independent curvature data, opposite decisions.** Two occurrences give terminal residual $TW+W-Y$ with half squared Frobenius loss. At $W=0$ choose $T=\pm\mathrm{diag}(3/4,-3/4)$ and $Y=-(T+I)^{-\top}\mathrm{diag}(1,3/4)$. Both give $b=(1,3/4)$ on the coordinate bands and $K_0=(25/16)I$. For the positive sign $K=\mathrm{diag}(49/16,1/16)$, for the negative sign the diagonal reverses. The unique optima at cap one prefer opposite bands. No rule seeing just $b,K_0$ can always choose correctly. For the positive sign the following reductions are **exact realized** reductions because the output is affine.

   | Rule | Coefficients | Reduction |
   |---|---|---:|
   | Independent visits | $(16/25,12/25)$ | 0.365600 |
   | Best polar ray | $(14/25,14/25)$ | 0.490000 |
   | Tied bands | $(16/49,1)$ | 0.882015 |

   The last step wins per compute for $c<(8/49+23/32)/0.49\approx1.80003$. This is an analytic break-even point, not a measured speedup.

2. **No room.** Keep $b$ and set $K=2\,\mathrm{diag}(b)$. Both optima use $(1/2,1/2)$. Any positive premium loses.
3. **Rare curvature.** Of 100 example Grams take 99 identities and one $\mathrm{diag}(9901,1)$. The mean is $\mathrm{diag}(100,1)$. Missing the exceptional row yields $(1,3/4)$ and negative true predicted gain, while the best scalar step is positive.
4. **Nonlinear reversal.** For $z=w^2$, $\ell=(z-0.09)^2/2$ at $w=0.1$, Gauss–Newton chooses $+0.4$, predicts a reduction of 0.0032 and actually increases loss by 0.0096. The neglected term is $\sum_j(\partial_j\ell)\nabla^2 z_j$. If the full loss Hessian is $L_H$-Lipschitz along the step $\Delta$, the prediction error is bounded by half the operator norm of that omitted term times $\|\Delta\|_F^2$ plus $L_H\|\Delta\|_F^3/6$, by Taylor's theorem. The experiment assumes no such bound.

The accompanying tests check these examples, rank deficiency, singular box problems, explicit softmax Hessians, finite differences for each untied occurrence, signed expectations and adjoint pairing. These are local numerical and exact-arithmetic arguments. They imply no generalization advantage.
