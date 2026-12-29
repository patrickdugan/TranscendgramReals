# Astra TGR-OMEGA-12 · Private outcome feedback

[Results](REPORT.md) · [Controller](../../experiments/omega_noise_game.py) · [Converse](../../experiments/omega_noise_upper.py) · [Transition checker](../../experiments/omega_noise_phase.py) · [Receipt](receipt.json)

## 1. The game and the general sharp value

Keep the [OMEGA-11 task panel](../TGR-OMEGA-11/THEORY.md#1-timing-determines-the-answer), with $N$ uses, at most $K$ draws including the initial one and the same 44 supervised entries per use. At a refresh the selector discards the old tables. It can choose any of the 1,365 individual curricula. Controlling ties under a uniform semantic prior makes every four-record set available. Our lower policies use the more specific [OMEGA-09 prior](../TGR-OMEGA-09/THEORY.md#2-the-selector-and-the-benchmark).

The selector publicly commits to a causal policy. At use $i$ a channel may inspect $A^i$, the history of private record sets, and the previous public transcript $H_i$. It emits $Y_i$. Nature chooses a primitive-optimal comparator and a feasible deployment law from that transcript and signal. Include these choices and any decoding information in the signal. The expected gap is $c_i=Q_i(z_{A_i}-z_{B_i})$, using the same task law for both curricula. The objective is the worst expected mean gap.

Only the evaluator sees the sampled task. It draws one fresh task from $Q_i$, reads the binary success of the selector, and flips it independently with probability $e\in[0,1/2]$. The selector receives this one bit and knows its own records and history. It sees no signals, comparator, law, shift, task identity or comparator result. Neither channel nor responder sees the sampled bit. After observing it the selector makes the public refresh decision $F_i$. Set $H_i=(Y^{i-1},F^{i-1})$. The forward charge is

$$
I=\sum_i I(A^i;Y_i\mid H_i)\le B.
$$

Each flag gives nature free evidence about the private history. The terminal flag is omitted. All information and shift allowances are in expectation. The fixed game allows TV $r_i\le R$ on each conditional law. The pooled game also requires $E\sum r_i\le N\rho$, where $\rho=R(1-m/N)$ and $R=3/64$. Nominal laws are mixtures of the specified normalized languages. These assumptions exclude additional uncharged access to tests or controller randomness.

**General value.** Choose a centering constant $g$ and $R>0$. Put $T_i=(c_i-g+2r_i)/R$, $D_i=1-r_i/R$. For $t>0$, $w\le2t$ define

$$
H(t,w)=\max_\sigma\min_W
\left[I+t E\sum_i T_i+w(E\sum_i D_i-m)\right].
$$

Here $\sigma$ ranges over mixed deterministic selector trees and $W$ over causal response channels. Then the sharp mean is

$$
V=g-2\rho+\frac R N\sup_{t>0,\ w\le2t}\frac{H(t,w)-B}{t}.
$$

For fixed caps take $\rho=R$, $m=0$, $w=2t$. The formula is also a finite-dimensional characterization for larger horizons, though its tree size grows quickly. Its two multipliers in ordinary gap units are $R/t$ for information and $2-w/t$ for TV.

**Why the formula is exact.** For a given comparator, the feasible nominal law, shifted law and charged radius form a polytope using the linear inequalities for TV. A charge at least the actual TV is equivalent to exact TV since the budget is an upper bound and the controller never sees the charge. Split each response into vertices with the indicated barycentric probabilities. The sampled bit is affine in the law. The channel can retain the old labels and ignore the extra vertex in future decisions. Marginalizing the vertex recovers the old private outcome kernel, actions and flags. The extra label is independent of the inputs given the old transcript and current response. Previous vertex labels can only reduce future information charges here, since the channel ignores them given old labels and inputs.

It suffices now to keep just the vertex responses. To see this, telescope the forward charge into

$$
H(A_1)-H(A^N\mid Y^N,F^{N-1})
+\sum_{i<N}\left[H(F_i,A_{i+1}\mid A^i,Y^i,F^{i-1})-H(F_i\mid Y^i,F^{i-1})\right],
$$

where $H(\cdot)$ denotes entropy. With the selector fixed, the positive conditional kernels depend only on the inputs, flags and realized vertex responses. Indeed the controller's private coins and bits have a conditional law determined by those histories, since the channel factors cancel. Dropping extra labels keeps these kernels unchanged and increases the entropies carrying negative signs. Use the compressed conditional channel on each resulting history to realize the same joint law there.

For fixed selector, the set of achievable path laws has linear flow constraints, with the controller kernels fixed. The telescoped expression is convex in these laws by concavity of conditional entropy. Thus a supporting plane to the convex upper image of the resource and cost region gives the constrained minimum as the supremum of priced minima. Compactness and limits handle zero budgets and zero information price. The controller and price suprema commute. For fixed channel the original information expression is concave in the selector mixture because the channel rows are fixed. The numerical upper proofs below construct channels directly and do not require exchanging the selector and adversary.

## 2. Joint domination of outcomes and gaps

Use $p=3/5$, $q=2/5$. For direct references $g=1/5$, for specialist references $g=13/50$. Put $h=g+1/10$. Omit a uniformly chosen macro and teach the other four. At every unedited header the five omissions have identical nominal success at least $h$ and every primitive comparator has success at most $1/10$. The [checker](../../experiments/omega_noise_game.py) evaluates the original truth tables.

For a shift of size $r$, a task solved by an omission is a join of two macros. Removing one unit of mass from a join costs one success unit for three omissions and zero for the other two. Extend the donor list to total $r$ with arbitrary joins if needed. Ignoring helpful additions gives a vector $d$ in the convex hull of permutations of $(0,0,0,1,1)$ with simultaneous bounds

$$
s_i\ge h-r+rd_i,\qquad c_i\ge s_i-1/10-r\ge g-2r+rd_i .
$$

Here $i$ indexes omissions and $s_i$ is true success. The reported pass probability is $e+(1-2e)s_i$. Removing mass from one join and moving it to a comparator-only task attains the two levels, in every orientation, throughout $0\le r\le3/64$. The canonical comparator has success $1/10+r$. The [OMEGA-11 lift](../../experiments/omega_stopping.py) checks all 1,360 other actions have gap at most $g-2r$ against each canonical orientation.

Define

$$
x=2^{-t},\quad P_j=p+qx^j,\quad G_j=-\log_2 P_j,\quad
y_j=\frac{q x^j}{P_j},\quad
b=e+(1-2e)(h-R),\quad c=e+(1-2e)h .
$$

Now $b,c$ are the two **pass probabilities** at the cap. An adverse orientation is favorable to a given omission with probability $q$ under uniform relabeling. Nature can tilt that probability to $y$ at row divergence $D(y\Vert q)$ in bits, drawing uniformly within each group. On other inputs use a uniform orientation. Mutual information for any input prior is at most mean row divergence from the uniform reference. Reusing this response for $j$ uses costs at most $D(y\Vert q)+jty$, minimized at $y_j$ with value $G_j$. This proves the fresh-block converse. The fresh uniform selector matches it by the exponential calculation below. At $w=G_1$, zero shift has exponential factor $P_1$, already a mixture of the full-shift factors. For general pooled prices a fresh block has upper bound $\min(G_j,jw)$ by also allowing nominal play.

For $R=0$ the value is $g$ in the unedited games. For fixed positive $R$, zero information gives $g-2R+qR$ by uniform independent orientations each use against any controller and a balanced independent selector. At $B\ge K\log_2(1/p)$ nature can target a low score at each draw and reuse that orientation. This gives $g-2R$, attained by teaching four macros.

## 3. An attainable bound with just one bit per use

Take $N=3$ or 4 and two draws. Set $a=N-2$. Wait for $a$ outcomes, then keep the current draw for exactly one extra use with probability

$$
u=f+z\,\mathbf 1\{\text{all first }a\text{ bits are passes}\},\qquad
0\le f\le f+z\le1.
$$

Refresh for all remaining uses. The private coin is independent. In the pooled case fix $w=G_1$. Write $U=f+zb^a$, $V=f+zc^a$, $A=P_2$ and $P=P_1$. A certified lower bound on the priced total is

$$
-\log_2(A L)-mG_1,\qquad
L=p(P/A)^U+qx^a(xP/A)^V .
$$

The following sufficient checks are implemented in `achieved`.

1. Require $U(P/A)^U\ge Vx^{a-1}(xP/A)^V$.
2. For $a=2$ set $d=t$ under fixed TV and $d=G_1$ under pooling. Require $d>tzR$ and $0.69(d-tzR)^2\ge tzR^2$.
3. Under pooling require $P^a(P^2/A)^V\le L$.

**Derivation.** For input prior $\pi$, cost vector $k_{ir}$ in bits of price and an arbitrary response channel, the minimum of information plus expected cost is

$$
\min_\nu -\sum_i \pi_i\log_2\sum_r\nu_r 2^{-k_{ir}}.
$$

This follows by adding the output divergence to reference $\nu$, minimizing each channel row by exponential tilting and then minimizing over $\nu$. The analogous formula holds for a block of repeated inputs by grouping its signals. Extra information about other inputs only raises the charge. For $j$ uses without a choice, the exponential mean for uniform omissions is at most $P_j$ by Hölder's inequality applied to the single-use permutations. Jensen's inequality then gives the fresh guarantee $G_j$. This also works with pooled price $G_1$ since the nominal flat vector is their mean and intermediate laws are dominated by mixtures.

On refreshing immediately the remaining exponential cost is $A$. On keeping, the final fresh singleton costs $P$ and the retained use has a continuation vector $v$ in the convex hull of permutations of $(1,1,1,x,x)$. In particular $x\le v_i\le1$ and its mean is $P$. The reference for this vector may depend on the entire earlier signal history and the keep flag. For a first transcript let $M_{ji}=2^{-tT_{ji}-wD_j}$ for use $j$. Conditional on this transcript and omission $i$, the first outcomes are independent because no informative flag has yet been emitted. Write $u_i=f+z\prod_j\Pr(\mathrm{pass}_j\mid i,Y^a)$. Applying the preceding formula on retention, then the initial uniform information bound, leaves the following risk divided by $A$ to bound above:

$$
\max_{Y^a,v}\ \frac15\sum_i
\left(\prod_{j=1}^a M_{ji}\right)(P v_i/A)^{u_i}.
$$

In particular the average over the hidden decision is in the **exponent**. The retained posterior is proportional to the first posterior times $u_i$. Giving the flag to nature is why $v$ can be chosen after this event. Ignoring this update could overstate the guarantee.

Since $|\log_2(Pv_i/A)|\le t$, lowering true success to its joint lower bound can only raise the risk. A unit decrease saves $t/R$ in the cost exponent while changing the keep term by at most $t$. First apply the comparator bound. The resulting exponential is convex separately in each donor mixture and, holding the donor proportions fixed, each radius. Consequently it suffices to consider canonical orientations at the cap and, for pooling, the flat nominal response with factor $P$ and pass probability $c$.

For $a=2$ the product of two possibly different endpoint rows can be bounded by the average of the two repeated rows. For one coordinate interpolate the two log factors and pass rates linearly with parameters $s_1,s_2$. The risk integrand is

$$
F(s_1,s_2)=2^{l(s_1)+l(s_2)+[f+z b(s_1)b(s_2)]\log_2(Pv_i/A)} .
$$

If pass rates differ, the log factors differ by at least $d$ and the pass rates differ by at most $R$. Both first partials of the exponent have the same sign and magnitude at least $d-tzR$. Its mixed partial is at least $-tzR^2$. Check 2 and $\ln 2>0.69$ give $F_{12}\ge0$. With equal pass rates the same sign is automatic. Integrating over the unit square proves $2F(0,1)\le F(0,0)+F(1,1)$.

For a repeated canonical orientation the objective is concave in $v$. Check 1 is precisely the comparison of derivatives at $v=1$ on the low triple and $v=x$ on the favorable pair. A supporting plane proves this allocation maximizes the risk, giving $L$. On a repeated nominal row Jensen gives check 3. This completes the construction for arbitrary adaptive responses. After subtracting $B$, divide by $t$ and rescale as in Section 1.

## 4. An exact three-use formula at every fixed cap

For $N=3,K=2$ the following two-variable stopping optimization and one-dimensional adversary suffice for **every** $t>0$. Allow arbitrary keep probabilities $u_0,u_1$ following failure and pass. Let $U=(1-b)u_0+bu_1$, $V=(1-c)u_0+cu_1$. Define

$$
L_*=\min_{u_0,u_1\in[0,1]}\,
\max_{\substack{x\le l,h'\le1\\pl+qh'=P}}
\left[p(Pl/A)^U+qx(Ph'/A)^V\right].
$$

The sharp priced total is $-\log_2(A L_*)$. Use Section 1 to recover the sharp constrained mean. The lower proof is Section 3 with the continuation maximization left intact. It allows a signed difference of the two keep probabilities since its magnitude is at most one. Symmetrizing within the two groups can only raise a concave objective. All such pairs are attainable because the slice of the box with fixed sum has exactly the permutation vertices.

For the upper bound interchange min and max by convexity in the two probabilities and concavity in the continuation pair. Use the resulting common continuation pair for every initial orientation. Conditional on any private first curriculum, the controller has some pair of keep probabilities. It cannot see the orientation. Relative to uniform orientations tilt the first channel row by the product of the current exponential and the geometric continuation factor used in the display. Given a keep, the continuation pair is realized by a reference mixture of orientations. Tilt its channel rows by their exponential factors. On the last refresh use the fresh bound $G_1$. Given an immediate refresh use $G_2$ instead. Relative entropy against each reference dominates the actual information and cancels the corresponding exponential tilt. Hence the row cost is at most $-\log_2(A L_*)$. For nonmacro inputs the first factor is at least one and every retained continuation costs at most $G_1\le G_2$, since all orientations score at most the floor on such inputs. Also $L_*\le P$ by immediate refresh. This proves the bound even for controllers whose policy depends on the identity of their records. Nature can always start a fresh response on the final use if the controller has yet to refresh.

**Timing alone.** Set $u_0=u_1=u\in(0,1)$. Check 1 holds and $L=p(P/A)^u+qx(xP/A)^u$. This strictly convex function equals $P$ at both endpoints. Thus hidden random timing strictly improves on the fixed 1+2 or 2+1 partition at every interior fixed-cap budget $0<B<2\log_2(5/3)$. Evaluate at the interior balanced price. The effect survives $e=1/2$ and does not require the controller to see any outcome.

## 5. Upper certificates over all stopping rules

Here is a simpler converse for both horizons. Choose a common favorable probability $y$ as in Section 2, send one orientation at entry, and keep the response fixed until the first refresh. Starting at the refresh, or at the last use if no refresh has occurred, bound the remaining $j$ uses by the fresh-block bound. No additional decisions can affect that block with two draws. In particular, if a controller sometimes forgoes its second draw, nature can apply the same last-use bound to its old record set.

For each first omission and each deterministic binary stopping tree, the first length $d$ ranges from 1 through $N-1$. Let $l_d,h_d$ be its two length laws under independent passes at rates $b,c$ respectively. The selector sees only the bits, so the two laws must come from the **same** tree. Conditioning on all private selector coins only mixes trees. There are four such trees for three uses and 25 for four uses after removing unreachable branches. At fixed caps the upper bound is the larger of $G_{N-1}$ for other inputs and

$$
D(y\Vert q)+\max_{\rm tree}
\left[yt\sum_d d h_d+\sum_d((1-y)l_d+y h_d)G_{N-d}\right].
$$

It is valid for every $y$, regardless of the input distribution or correlations across draws. The lower proof allows the responder to change orientation on every use. Where bounds match, a persistent first response suffices for the converse.

**Pooled shift.** For $w<0$, playing nominal throughout gives a nonpositive upper bound since $m<N$. For $w\ge0$ substitute $\min(G_j,jw)$ for each final-block term and subtract $mw$. The nonmacro bound $G_{N-1}$ still suffices. For four uses the checker subtracts $m/j$ from the probability of the shortest final block of length $j$ in both duration laws, using $G_j$ on the remainder. The reserved probability contributes at most $mw$, which cancels the subtraction. This is an inequality for each tree, so nature need not see which tree was used.

With three uses the only necessary TV interval is $G_2/2\le w\le G_1$. Below it the objective increases in $w$ since the final block lasts at least one use and $m<1$. Above it only the penalty depends on $w$. Put $w=(1-r)G_1+rG_2/2$. In either duration law let $k$ be the probability of keeping once. The adjusted continuation becomes

$$
[1-k+r(k-m)/2]G_2+(1-r)(k-m)G_1 .
$$

Each nonzero $k$ is at least $m$ on the grid. On each of four subintervals take the lower $r$ endpoint for a tree permitting retention and the upper endpoint for immediate refresh. This bounds the entire interval. For a blind bit the two laws agree, so each tree expression is jointly convex in $(y,r)$ at fixed $t$. Interpolate the two endpoint channels to cover the whole TV interval.

**Covering every information price.** To prove a normalized upper bound $S$, the [checker](../../experiments/omega_noise_upper.py) covers the half-line by cells. At the two ends it verifies an upper bound on every tree minus $B+tS$. Across a cell of length $\Delta$ interpolate the favorable probabilities with difference $\Delta y$. The excess above the chord is at most

$$
(N-1)^2\Delta^2/32+N|\Delta y|\Delta/4 .
$$

Indeed binary divergence is convex. Each $G_j$ has derivative $j y_j$ and second derivative $-(\ln 2)j^2 y_j(1-y_j)$. Positive continuation weights sum to at most one. The only possible negative coefficient multiplies a concave term and is independent of $y$. The two conditional slopes, including first-block cost, differ by at most $N$. The second derivative bound and the quadratic interpolation error give the displayed allowance. This holds separately for each tree, hence across changes in the maximizing tree. For the unbounded tail use the always-low strategy costing at most $2\log_2(1/p)$. The price at zero is taken by continuity.

## 6. The four-use phase boundary

Take two draws, a positive fixed cap and $e<1/2$. Write $Y(y,k)=yk/(1-y+yk)$ and

$$
\theta_{12}(t)=(G_2-G_1)/t,\qquad
\theta_{23}(t)=(G_3-G_2)/t .
$$

Let $t_c$ solve
$$
Y(y_2,(c/b)^2)=\theta_{12}(t_c)
$$
with all functions on the left also evaluated at $t_c$. Define $y_c=y_2(t_c)$ and $B_c=2D(y_c\Vert q)$. On **each of the 20 certified parameter pairs and noise settings** adaptive refresh strictly beats balanced replay exactly when $0<B<B_c$. At and above $B_c$ balanced replay is minimax. At zero leakage it is also minimax. The strict side below holds generally. The converse uses explicit sufficient checks for the specified parameters.

**Uniqueness.** Extend $y_j$ to real $j$. Then $\theta_{12}=\int_1^2 y_j\,dj$. The ratio of its odds to those of $y_2$ increases strictly from one to infinity. In natural price $a=t\ln 2$ the derivative of the log ratio is

$$
2-\frac{\int_1^2 j y_j(1-y_j)\,dj}{\theta_{12}(1-\theta_{12})}>0
$$

by concavity of $y(1-y)$. The subinterval $[1,3/2]$ suffices to show divergence of the ratio. This proves the unique crossing.

**Strict side.** At any $0<t<t_c$ let $k$ lie strictly between the odds ratio just computed and $\min((c/b)^2,1/x)$. This is possible since $\theta_{12}<y_1$. Choose $f,z\ge0$ so that $(f+zc^2)/(f+zb^2)=k$ and scale both down together. Check 1 holds for small positive scale since $xk<1$. Check 2 also holds. At zero scale the sign of the derivative of $L$ from Section 3 is the sign of
$$
\theta_{12}-Y(y_2,k)<0 .
$$

Thus the priced bound strictly improves on $2G_2$. For $0<B<B_c$ use the balanced optimum $t$ satisfying $2D(y_2\Vert q)=B$, which lies strictly between zero and $t_c$. This proves a strict gain even where the numerical value of the gain is tiny.

**Converse.** With initial channel $y$, stopping after one observation instead of two gains at most $t(\theta_{23}-Y(y,(1-c)/(1-b)))$ conditionally. The smallest posterior favorable mass follows a failure. Extending to three uses gains at most $t(Y(y,(c/b)^2)-\theta_{12})$ conditionally, since two passes give the largest posterior. If both expressions are nonpositive no tree improves the upper bound for length two.

For $t\ge t_c$ take $y=y_2$. Uniqueness handles extension. The failure check uses $\theta_{23}\le(y_2+y_3)/2$ by convexity in $j$ and the fact that $y_3/y_2=xP_2/P_3$ decreases in $t$. The [phase verifier](../../experiments/omega_noise_phase.py) checks $(1+y_3/y_2)/2\le(1-c)/(1-b)$ at the crossing using outward bounds. Hence $H\le2G_2$ on this entire ray.

Just below the crossing, take $y=y_c$. Both thresholds decrease with $t$, so extension is unprofitable and checking the failure inequality at a certified left endpoint $t_0<t_c$ suffices throughout $[t_0,t_c]$. The priced total there is at most
$$
D(y_c\Vert q)+2t y_c+G_2\le B_c+4t y_c .
$$
The nonmacro term is at most $2G_2$ by concavity in length. For $0\le t\le t_0$ a finite price cover verifies the same tangent bound using lower endpoints of the enclosed $B_c,y_c$.

Finally $2G_2(t)$ is concave with derivative $4y_2$. Its supporting line at the balanced price for $B\ge B_c$ dominates the crossing tangent on $t\le t_c$ and dominates $2G_2$ elsewhere. The budget dual gives the balanced optimum, including saturation by limits. For $e=1/2$ both posteriors equal $y_2$ at every price and $\theta_{23}\le y_2\le\theta_{12}$, so balanced replay is always minimax on four uses.

## 7. Verification scope

The [runner](../../experiments/omega_noisy.py) rechecks the prior receipt hash, the task lift and the OMEGA-10 balanced certificates. The [proposal search](../../experiments/omega_noise_fit.py) uses floating arithmetic only to choose prices and policy probabilities. All reported inequalities are replayed with rational inputs, outward logarithm bounds and checked power enclosures. The upper meshes cover 3,422 finite price cells for the 60 games in addition to the threshold checks. The [tests](../../experiments/test_omega_noisy.py) independently enumerate Boolean stopping maps including unreachable branches, check the canonical task probabilities, exercise the private interface and reject incomplete or altered certificates.

The exact three-use reduction applies to fixed caps. For pooled shift the reported values are enclosed at the tested budgets. The general formula in Section 1 does not imply a single threshold for every horizon or every feedback model.
