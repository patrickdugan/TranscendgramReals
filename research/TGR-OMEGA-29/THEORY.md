# Ω-29 · Splitting isolated choices and bounding the template dual

## The unrestricted game

Keep the [Ω-28 definitions](../TGR-OMEGA-28/THEORY.md). For a realized schedule \(D\), a response \(a\) selects a complete reference and legal common labels. Let \(f_a(D)\) be the credited margin minus 3,663. The first tie costs
\[
 R_*=\min_{E f_A(D)\le0} I(D;A).
\]
Sending the final response directly suffices by data processing. This allows arbitrary conditional distributions of responses. All expectations in the moment test below hold the response fixed while integrating the prior phases.

## Certified lower bound

Let \(P_t\) be the template probabilities and \(M_{ta}(s)=E[e^{-s f_a}\mid t]\). If \(\sum_t w_t M_{ta}(s)\le L\) uniformly over the posterior-complete choices, nonnegative posterior divergence relative to the tilted subprobability from Ω-28 gives
\[
 I(D;A)+\frac{s}{\ln 2} E f_A(D)\ge
 r=\sum_t P_t\log_2(w_t/P_t)-\log_2 L .
\]
Thus \(R_*\ge r\), and the expected excess at budget \(R\) is at least \((r-R)\ln 2/s\).

The [new checker](../../experiments/tgr29_bound.py) retains the Ω-28 reference reductions, shared-root count coverage and six-price harmonic planes. It recomputes centered moments and the class-17 endpoint domination at \(s=0.036\). The new splits act on the 175 isolated binary variables \(x\) with four disjoint quotas.

For each stored integer vector \(d\), maximize \(d^\top x\) under the quotas by taking the largest required coefficients in each block and all positive free coefficients. Negating gives the minimum. With these global bounds \(a,b\), a split at integer \(k\) covers both \([a,k]\) and \([k+1,b]\). Each descendant retains all earlier conditions. Using global extrema again can include impossible values but cannot omit a feasible point.

For each restriction \(l_j\le d_j^\top x\le u_j\), use arbitrary signed multipliers \(p_j\) per template. A valid bound for the linear part of the Taylor radius is
\[
 U^\top x\le \max_{x'\text{ satisfying quotas}}
 (U-\sum_j p_j d_j)^\top x' +\sum_j\max(p_j l_j,p_j u_j).
\]
This follows by adding and subtracting the priced projections. For signs \(z=2x-1\) the same restriction implies
\[
 (d_j^\top z+\sum_i d_{ji}-l_j-u_j)^2\le(u_j-l_j)^2.
\]
A nonnegative price on the square divided by the squared width contributes at most its price. The [matrix checker](../../experiments/tgr28_bound.py) rounds this coefficient down before testing domination on the quota subspace by integer Schur elimination. This makes the domination test stricter. The objective charges the entire price. With no restrictions the prior computation is unchanged.

Each proof box stores its six ranges and a binary tree. Internal nodes encode direction, pivot and two child trees. Leaves encode the four Ω-28 arrays followed by per-ancestor multiplier rows and square prices. All prices and centers use the inherited grid of \(10^{-14}\). CPU search used numerical moment and covariance estimates to propose splits and witnesses. Only the rational verifier determines acceptance.

## Upper bound and separation

For a marginal \(q\) on responses, including uniform isolated translations, write \(Z(D)=\sum_a q_a z^{-f_a(D)}\) with \(z>1\). At the supplied tilt a missing response with \(E[z^{-f_a}/Z]>1\) gives a negative derivative of \(-E\log_2 Z\) toward its point mass. The [separation test](../../experiments/tgr27_price.py) recomputes the grouped phase table including the probe while keeping the old denominator. The probe uses reference 0, all four cycle-37 members, positions 7 and 8 in cycle 38, and positions 2–4 and 6–22 in cycle 42, using zero-based indices. Its full label assignment is in the witness.

The new marginal uses 13 patterns at \(z=1.040904829738178\). The channel sends action \(a\) with probability \(q_a z^{-f_a}/Z\). The [Ω-26 checker](../../experiments/tgr26_gibbs.py) verifies legality, integrates phases jointly and bounds the excess above by a negative number. Its expected divergence from \(q\) is \(-E\log_2 Z-(E f_A)\log_2 z\), an upper bound on mutual information. The lower endpoint for this family uses its maximum normalization ratio. That endpoint does not constrain omitted responses.

## A ceiling valid for every template weighting and tilt

Consider any template-only certificate of the displayed form that controls every legal response, or at least the five in the relaxed witness. Fix any probability vector \(q\) over these responses and define \(B_t(s)=\sum_a q_a M_{ta}(s)\). Then \(L\ge\sum_t w_t B_t(s)\). Jensen's inequality gives
\[
 r\le -\sum_t P_t\log_2 B_t(s)=J_q(s).
\]
Indeed, the difference between the right side and the certificate is at least the divergence from \(P\) to the normalized vector \(w_t B_t\). For this averaged constraint alone equality is possible with \(w_t\propto P_t/B_t\). The full maximum over responses can lower the attainable certificate.

Set \(v=s/\ln 2\), so the kernel is \(2^{-v f}\). As a function of \(v\), \(J_q\) is concave. Its derivative is the template-weighted mean excess under each template's normalized tilt and its second derivative is minus \(\ln 2\) times the corresponding average variance. If the derivative at \(v_0>0\) is nonpositive, the tangent gives
\[
 \sup_{v\ge0}J_q(v\ln 2)\le J_q(v_0\ln 2)-v_0\,\frac{d}{dv}J_q(v\ln 2)\bigg|_{v_0}.
\]
The [ceiling checker](../../experiments/tgr29_ceiling.py) takes \(v_0=\log_2(1.039434294785025)\). It integrates all phases of each individual fixed response by independence, then averages over the five responses before taking the logarithm. The derivative is enclosed in \([-8.4875,-8.4874]\times10^{-11}\). The tangent upper bound is 0.372677824067898 bits.

The order of operations matters. A legal Gibbs channel must normalize at the actual draw. Averaging the phases first gives a certificate ceiling and supplies no feasible attack at that rate. The ceiling lies strictly below the restricted 13-pattern lower bound. Therefore template reweighting alone cannot certify that family's crossing as the unrestricted optimum. Neither global optimality nor a strict gap between the template ceiling and the unrestricted optimum follows.
