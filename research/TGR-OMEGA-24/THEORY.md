# Ω-24 · Value of disclosure in the fixed Distillfall game

## Timing and the response oracle

Freeze the [Ω-23 law](../TGR-OMEGA-23/THEORY.md) of the whole draw \(D\). It has template \(T\) and independent uniform cyclic shifts \(S_j\). From a signal \(Y\) the adversary chooses one action \(a\), consisting of one complete reference and a pooled feasible labeling. Let \(f_a(D)\) be the sum over task roots of the maximum selected duration minus the corresponding reference maximum. Duration is five minus the first wave, and empty maxima are zero. Both sides see the same labels. With prior \(P\) and posterior \(Q\), write
\[
 g(Q)=\min_a E_Q f_a,\qquad V(K)=E_Y g(P_{D|Y}),\qquad V_0=g(P).
\]
The minimax guarantee for a channel class is the infimum of \(V(K)\) in that class. The fixed Ω-22 schedule scores \(B=3663\) for every channel. No schedule changes after a signal. The question concerns this particular optimal private lottery. Other private optima could have different leakage costs.

The function \(g\) is concave, being a minimum of linear functions. On this support it can be computed exactly from posterior mean durations \(x_i\). That simplification requires proof because a root can contain many labeled items.

* On an isolated root, a nonempty label set costs at least \(\min_i(x_i-b_i)\) by taking the item attaining the reference maximum. A singleton attains equality. For each isolated class sort these costs and take the negative prefix with length clipped to its count interval.
* For classes touching mixed roots, allow the empty option and minimize independently over singletons. Some fixed roots also permit marking every member at the same minimum. The [checker](../../experiments/tgr24_response.py) marks such fixed roots where a positive demand is involved, and takes a cheapest singleton on other strictly negative fixed roots. It verifies that these fixed choices alone meet every lower bound and that even counting **every** moving root against each of its classes cannot exceed an upper bound. Thus the unconstrained root minima are jointly feasible at every posterior. Empty and singleton choices suffice on moving roots. This proves equality even for signals that correlate shifts.
* Consequently one can restrict all posterior responses to actions with a fixed contribution plus a sum of individual durations of the chosen moving members. This fact also justifies the information estimates below. Without the static slack checks the reduction need not hold.

### Exact integration

All 77 templates are distinguishable from the draw by unswapped durations and sorted durations per cycle. The checker verifies this. Conditional on a template, every cycle in an isolated class permutes either singleton roots or members of one root. Reference durations and prior means agree within each such cycle. Thus the sorted costs are invariant under those shifts at \(Q=(1-q)P+q\delta_D\).

Among moving mixed roots, 63 have reference-independent minima. The checker groups members of each such root by cycle. It enumerates a **common** shift for members in the same cycle, combines independent cycle minima by multiplying their multiplicities, then sums expected root costs. No independence between roots is assumed. Just one other moving root has a reference-dependent minimum. It contains one moving item. Add that cost to each complete reference total **before** taking the minimum, and average over that item's shifts. The same algorithm with cycle means gives the template-only case. This avoids enumerating the Cartesian product of all rotations.

## Two sharp disclosure bounds

Let \(X=D\) for disclosure of the draw, or \(X=T\) for a channel that can access only the template. Put \(V_X=E_X g(P_{D|X})\). Let \(K_x\) denote the signal law given \(x\). All quantities below can be computed with finite output alphabets since the final action itself can serve as signal.

**Common mass.** Define leakage \(q(K)=1-\sum_y\min_x K_x(y)\). For every channel with \(q(K)\le q\),
\[
 \boxed{\inf_K V(K)=(1-q)V_0+qV_X.}
\]
Indeed the row minima supply an input-independent subchannel of mass at least \(1-q\). On that portion the adversary cannot improve on the prior optimum. The residual is no more useful than observing \(X\). An independent coin revealing \(X\) with probability \(q\) and a visible erasure otherwise attains both bounds. The formula includes input-dependent channels satisfying the common-mass constraint. A mere average publication frequency without restrictions on the hidden event does not imply this constraint.

**Pointwise posterior floor.** Now require \(P(X=x\mid Y=y)\ge(1-q)P(X=x)\) at every positive-probability output. This stronger condition limits every posterior's departure from the prior in separation distance. The sharp general answer is
\[
 \inf_K V(K)=E_{x\sim P_X}g((1-q)P+qP_{D|x}).
\]
For \(q>0\), subtract the prior floor and divide by \(q\). These residual posteriors are probabilities averaging to \(P_X\). Concavity bounds the score from below by the expression shown. Equality follows by reporting the true \(X\) with probability \(q\) and otherwise reporting an independent prior sample, hiding the coin. The zero case follows by independence.

For this ledger **both curves coincide**. For each report \(x\) the posterior optimum lies above the chord between its two endpoint values. At the midpoint the checker takes a minimizing action and evaluates that same action at both endpoints. The averaged endpoint scores match \(V_0,V_X\) exactly. All individual slacks are nonnegative, so every positive-mass report has a simultaneous endpoint optimizer. This optimizer supplies the opposite inequality along the whole segment. Coincidence is special to the instance. The posterior-floor constraint can give a stronger guarantee elsewhere.

In either case the first tie is
\[
 q_X^*=(V_0-B)/(V_0-V_X).
\]
Strict advantage holds below the tie. If redesigning the schedule were allowed, the full-draw erasure game would have value between \(\max(B,(1-q)V_0+qV_D)\) and \((1-q)V_0+qB\) by Ω-22 and Ω-23. The fixed-lottery crossing does not settle that different optimization.

## A sharp binary information frontier

The first wave contains either 2 or 43 members of the 47-item rule-switching group at zero-based cycle index 14. Write \(H=1\) for 43 and \(p=P(H=1)\). Restrict signals to pass through this bit. The conditional value as a function of posterior \(P(H=1\mid Y)\) is linear on each side of \(p\), again certified by exact midpoint equality. For row laws \(K_0,K_1\), remove the common mass at each output. Its posterior is the prior, and the remainder at that output is pure. Linearity on that segment gives
\[
 V(K)=V_0-\operatorname{TV}(K_0,K_1)(V_0-V_H).
\]
This also proves that the critical symmetric flip probability in \([0,1/2]\) is \((1-q_H^*)/2\).

For any TV distance \(d\), merging outputs according to the sign of \(K_1(y)-K_0(y)\) preserves TV and cannot increase mutual information. Thus the least bit cost is exactly
\[
 J_p(d)=\min_{0\le u\le1-d}
 h_2(u+pd)-(1-p)h_2(u)-p h_2(u+d).
\]
Here \(h_2\) is binary entropy. The binary rows report one with probabilities \(u,u+d\). Convexity in the channel follows from the log-sum inequality. Mixing with a constant channel reduces TV and cannot increase information. The sharp threshold is \(J_p(q_H^*)\). The [information checker](../../experiments/tgr24_info.py) bisects the derivative using rational logarithm bounds and a supporting line to enclose the minimum. A binary output based on the whole draw is a different channel class.

## Arbitrary signals under mutual information

There is a sharp finite variational characterization for the unrestricted threshold. Let \(A\) be the response, \(W(a|d)\) its channel and \(P_d=P(D=d)\). By data processing and direct reporting of the action,
\[
 R_*=\min_{W:E f_A(D)\le B}I(D;A)
 =\sup_{\beta\ge0}\left[-\beta B+
 \min_{v\in\Delta(A)}-\sum_d P_d\log_2\sum_a v_a 2^{-\beta f_a(d)}\right].
\]
For the second equality use \(I=\min_v E_D\,\mathrm{KL}_2(W_D\|v)\), whose excess at any \(v\) is the marginal divergence. The row minimizer for a fixed multiplier is proportional to \(v_a2^{-\beta f_a(d)}\). Convex duality has no gap because complete disclosure gives strict feasibility and can be mixed with a small full-support law. This is an exact formula. The numerical certificates below bound it without solving the entire channel program.

### Universal lower certificate

Fix any response after any signal. Compare its expected payoff under independence with its correlated payoff. The former is at least \(V_0\). First replace the prior template distribution by its posterior while retaining uniform shifts. Then replace each conditional shift marginal. The payoff is additive on the restricted responses proved above, so only these marginals matter.

For a template pair \(t,u\), bound the change of every action by summing the largest item differences in each isolated class with the feasible number of moving-root hits, plus each mixed root's largest nonnegative difference. The fixed parts cancel. Denote the resulting directed bound by \(H_{tu}\). Subtracting a template-only constant \(c_t\) from every action leaves the average information gain unchanged. The code verifies \(H_{tu}-c_t+c_u\le L\) for every pair by integer difference constraints. Thus every centered template payoff has range at most \(L\).

At fixed template \(t\) each cycle \(j\) has range bounded by \(r_{tj}\). Compare every relative shift, summing positive duration differences. For a cycle of isolated singleton roots, total differences sum to zero, and at most \(N-l\) roots in that class can be omitted. The largest \(N-l\) positive differences also bound the gain by taking the complement and reversing the shift. Use the maximum over shifts. No truncation is needed for mixed roots.

For any variable the change in a bounded payoff is at most its range times posterior TV. Apply Pinsker's inequality in bits, then Cauchy–Schwarz over signals, templates and cycles. Conditional independence before disclosure gives
\[
 I(T;Y)+\sum_j I(S_j;Y\mid T)\le I(T,S;Y)=I(D;Y).
\]
The last equality holds for channels from the draw. This proves
\[
 V(K)\ge\max\left(V_D,V_0-
 \sqrt{\tfrac{\ln 2}{2}\left(L^2+\sum_{tj}P_t r_{tj}^2\right)I(D;Y)}\right).
\]
The receipt rounds the coefficient upward. This lower certificate is conservative.

### Constructive upper certificate

Use the two binary midpoint responses. Conditional on template \(t\), draw one of the two with the integer tickets in the receipt. Within each partially selected isolated cycle, translate the selected offsets. For realized shift \(s\), translation \(k\) receives probability proportional to \(z^{-c(s+k)}\), where \(z=1.07309\) and \(c\) sums selected durations. Equal reference values and the verified root permutations preserve feasibility. Leave mixed choices unchanged. The signal consists of the response type and translations. The adversary can follow this feasible response even if a better one exists.

Bound information by expected divergence to a signal law with type probabilities 0.47 and 0.53 and independent uniform translations. Divergence to any such law equals mutual information plus nonnegative marginal divergence. If latent shifts are ambiguous given the plan, simulate their conditional law first. This preserves joint cost and cannot increase information. Each translation divergence computed from the histogram with minimum \(b\), mean tilted cost \(m\) and normalizer \(Z=\sum_k z^{b-c(k)}\) is
\[
 (b-m)\log_2 z+\log_2(n/Z).
\]
Ticket generation uses decimal arithmetic only to choose integers. Costs and logarithm enclosures are recomputed from those integers with outward rounding. The certified cost is below 3,663 at less than 0.6 bits. The channel gives an upper bound on \(R_*\). Its optimality remains open.
