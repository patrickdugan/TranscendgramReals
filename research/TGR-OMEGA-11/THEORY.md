# Astra TGR-OMEGA-11 · When to refresh a semantic curriculum

[Results](REPORT.md) · [Receipt](receipt.json) · [Online rule](../../experiments/omega_refresh_policy.py) · [Fixed-cap verifier](../../experiments/omega_stopping.py)

## 1. Timing determines the answer

There are $N$ scored uses and a budget of $K$ draws, counting the initial draw. Keeping a curriculum repeats precisely that record set. Refreshing permits a new draw, which can coincide with an earlier one. The controller knows its private record set. At each use the adversarial channel reads the private history and emits a message. Nature chooses a primitive-optimal comparator and deployment law from that message and the public history. Both curricula face this same law. The scored gap is the difference of success probabilities $c_{ir}=\langle Q,z_i-z_B\rangle$ for input curriculum $i$ and response $r=(B,Q)$.

In the **stopping game**, the response becomes observable after the score and before the next keep or refresh decision. This means the controller can evaluate the conditional gap for its own input. It does not need the adversary's posterior. Under pooled shift the charged TV distance is also observable. The fresh draw and the private coin remain hidden. The decision flag is public before the next channel use. We allow the controller to commit to any causal rule, including correlations across draws.

Let $H_t$ include all previous messages, responses and flags through the decision preceding use $t$. Charge the forward leakage

$$
\mathcal I=\sum_t I(A^t;Y_t\mid H_t)\le B
$$

in bits, with $A_t$ the current record set. Include all information used by the responder in the channel output, including any decoding key. Randomized response choices based on public history and signals can be appended at no extra information cost. The controller's public flags are **free side information to nature**. They can reveal something about the private draw, and the proof updates the retained posterior accordingly. Nothing in this bound permits concealing a flag from nature. Charging those flags against a total transcript privacy budget would define a different game.

The objective is the expected mean gap. For fixed shift, each signal permits any mixture of normalized recoded reference laws followed by TV at most $\rho$. For pooled shift require $0\le r_t\le L=3/64$ and $E\sum_t r_t\le N\rho$. Each round's $r_t$ is charged against a feasible nominal law. The [previous benchmark](../TGR-OMEGA-10/THEORY.md#1-timing-information-and-transfer) specifies the task tables and compositional evaluator.

**Announced lengths.** If the length of each block must be made public before that block's first leakage, adapting those announcements to the past cannot improve on balanced replay. This applies to both shift rules for the homogeneous families in OMEGA-10. To see it, put prices $\lambda,\eta\ge0$ on information and TV, setting $\eta=0$ for fixed caps. At an announced length $d$, the input-uniform OMEGA-09 response bounds the priced block cost from above by

$$
f(d)=\inf_{m,w}\{d(w\cdot c_m+\eta r_m)+\lambda J(w)\}.
$$

The response can be sent at entry and reused. Here $J(w)$ is divergence in bits from the uniform omission law. This function of $d$ is concave and $f(0)=0$. On every path the sum is maximized by using all available blocks with lengths differing by at most one. Optimizing the prices and subtracting the budget charges gives exactly the balanced [OMEGA-10 dual](../TGR-OMEGA-10/THEORY.md#5-computing-and-certifying-the-optimum). The balanced strategy is still available. Section 2 justifies passing from prices to cumulative constraints. This argument fails when nature must commit to the current response before learning how long it will be used.

## 2. A general sharp stopping recursion

Here is a finite-dimensional characterization for arbitrary finite input sets, comparator sets and polyhedral deployment families. The numerical solutions in Sections 3–6 use smaller certificates.

For $t>0$ and $\eta\ge0$ price information at $\lambda=1/t$ and TV at $\eta$. Let $m(r)_i=2^{-t(c_{ir}+\eta r_{\rm TV})}$. Fixed caps omit the TV price. Let $Z_{n,k}$ be a downward closed convex set of nonnegative vectors for $n$ remaining uses and $k$ remaining draws including the current one. Write $h_Z(u)=\max_{z\in Z}u\cdot z$ and $C_{n,k}=\max_{z\in Z_{n,k}}\min_i z_i$. Set $Z_{0,k}=[0,1]^{|\mathcal A|}$, $C_{0,k}=1$ and clamp $k$ to $n$ for $n>0$. The recursion is

$$
Z_{n,k}=\operatorname{downconv}
\left\{ m(r)\odot\min(z,C_{n-1,k-1}\mathbf1):
\ z\in Z_{n-1,k},\ r\text{ feasible}\right\}.
$$

Take coordinatewise minima and products. With $k=1$ omit the minimum, since refreshing is unavailable. The downward convex hull contains every nonnegative vector below a convex combination. It suffices to take response vertices, since exponentiating an affine mixture gives a vector bounded above by the corresponding mixture of exponentials. Clipping a polytope by a coordinate cap retains a polytope. Thus for fixed prices the recursion is finite.

The sharp mean value is

$$
V=\frac1N\sup_{t>0,\ \eta\ge0}
\left[-\frac{\log_2 C_{N,K}}{t}-\frac{B}{t}-\eta N\rho\right].
$$

This is an at-most-$K$ recursion. For exactly $K$, force a restart when $n=k>1$ by using the constant refresh continuation alone. In the solved cases the policies use exactly $K$ draws and the converse allows at most $K$.

**Priced upper bound.** At a state with input law $\pi$, each positive $z\in Z$ gives the upper bound $-\lambda\sum_i\pi_i\log_2 z_i$ for the remaining priced total. To prove the induction, mix the generating responses with reference probabilities $v_r$, allowing separate labels for distinct continuations. After each label the controller can choose whether to continue or refresh. A continuing conditional law is bounded using the associated vector from the next set. A fresh draw is bounded by the constant vector $C\mathbf1$ in its next set, even for a history-dependent input law. Taking the larger cost per private input gives the coordinatewise minimum of exponential continuations. Write $b_{ir}$ for the resulting product including $m_i(r)$. Emit label $r$ with probabilities proportional to $v_r b_{ir}$ on input $i$. The actual conditional mutual information is at most the mean row divergence from $v$. Substitution cancels the logarithms of $b_{ir}$, leaving $-\lambda\sum_i\pi_i\log_2\sum_r v_r b_{ir}$. This construction needs only the current input and public history at each channel use. It bounds any controller, including ones with additional private memory.

**Priced lower bound.** For any positive weights $h$ the controller can guarantee, at any input law $\pi$ on their support,

$$
\lambda\left[\sum_i\pi_i\log_2(h_i/\pi_i)-\log_2 h_Z(h)\right].
$$

This starts at horizon zero by nonnegative relative entropy. After a response put $w_i=h_i m_i(r)$. Choose keep probabilities $u_i$ minimizing

$$
C\sum_i w_i(1-u_i)+h_{Z_{\rm next}}(w\odot u),\qquad 0\le u_i\le1.
$$

The minimum equals $\max_{z\in Z_{\rm next}}w\cdot\min(z,C\mathbf1)$ by linear minimax. It is at most $h_Z(h)$. If the current posterior is $q$ and keep probability is $p=\sum_i q_i u_i$, the retained posterior is $q_i u_i/p$. Use new weights $w\odot u$ on retention. The continuation inequality then contributes a term $p\log_2(p/h_{Z_{\rm next}}(w\odot u))$ after canceling the $u_i$. On refresh the fresh constant guarantee and the log-sum inequality give the corresponding term $(1-p)\log_2((1-p)/(C\sum w_i(1-u_i)))$. A second log-sum combines them. The remaining terms give $\sum_i q_i\log_2(h_i/q_i)$ after paying the current cost. Averaging over the new signal and adding its priced information recovers the claimed prior bound. Zero branches are omitted. When no refresh is possible use $u_i=1$.

For a fresh state choose the distribution $h=\pi$ minimizing $h_Z(\pi)$ on the probability simplex. Linear minimax gives $\min_\pi h_Z(\pi)=C$. This matches the upper bound. Individual records permit arbitrary distributions over the 1,365 actions via controlled ties under a uniform semantic prior. The constructive policies below use the more specific OMEGA-09 prior.

**Budget duality.** Fix a controller. Among the finite response labels used by the converse, mixing two causal channel policies with an unobserved random seed $S$ preserves expected cost and TV by averaging and cannot increase leakage above the corresponding average. The difference in information charges is

$$
\sum_t [I(S;Y_t\mid H_t)-I(S;Y_t\mid H_t,A^t)]\le0.
$$

The first sum is at most the information about $S$ in the full public transcript, including flags. The second is the information about $S$ in the full transcript and private input history by the chain rule. Given full earlier inputs and outputs the controller's next decision and draw use a fixed kernel independent of $S$. A hidden mixture can be realized causally by conditioning on the input and output history. Consequently a supporting plane of the convex resource and cost region gives the constrained minimum as the supremum of priced minima minus the budget charges. Use limits for zero allowances. Compactness holds for the finite response tree. Taking the controller supremum commutes with the price supremum. Restricting nature to that tree gives an upper bound. The lower construction works on all responses, since the exponential vector of any nonvertex response lies below a vertex mixture. This proves the formula without disclosing the channel policy to the controller.

## 3. Closed form for the unedited languages

Let $g=1/5$ for direct or $13/50$ for specialist. At fixed $0<\rho\le3/64$, write $l=g-2\rho$. For the five macro omissions the [one-use proof](../TGR-OMEGA-09/THEORY.md#3-sharp-posterior-cost-for-any-observation) gives an attainable response with three costs $l$ and two costs $l+\rho$, in any column order. Every feasible cost vector on the omissions is above a convex mixture of these permutations. Otherwise a separating nonnegative linear functional, normalized to a posterior, would contradict the one-use bound. For each canonical response, every other curriculum scores at most $l$. The [lift check](../../experiments/omega_stopping.py) enumerates the other 1,360 actions at both ends of the TV interval. Interpolate those laws with a common comparator and use relabeling to cover the entire interval.

Subtract $l$ per use, let $x=2^{-t\rho}$, $p=3/5$ and $q=2/5$. The normalized canonical exponential vector on the omission actions is a permutation of $(1,1,1,x,x)$. Thus for every actual five-entry vector $m_i=2^{-t(c_i-l)}$,

$$
\frac15\sum_i (m_i-x)_+\le p(1-x).
$$

The restricted omission controller and the unrestricted converse match at the scalar recursion

$$
C_{n,k}=p(1-x)C_{n-1,k-1}+xC_{n-1,k},\qquad C_{0,k}=C_{n,0}=1.
$$

Here the $k=0$ value is an algebraic boundary used for $k=1$. Extra draws beyond $n$ have no effect.

**Stopping rule.** At each fresh draw omit one of five macros uniformly. Given its actual scored gap $c_i$, keep with probability

$$
u_i=\min(1,x/m_i)=\min\left(1,x^{1-(c_i-l)/\rho}\right).
$$

When $k=1$, keep to the end. When $n=k>1$, refresh after this use. For the two canonical scores, refresh with probability $1-x$ on the lower score and keep on the higher one when there is discretion.

To verify the guarantee, use the lower argument in Section 2 with constant weights on the omissions. Since $m_i u_i\le x$, the keep term is bounded by $x C_{n-1,k}$ after normalization. The refresh term is bounded by $p(1-x)C_{n-1,k-1}$. One can reset to constant weights after every keep because the bound holds for arbitrary retained priors. At $k=1$ use the final posterior for the entire block. Concavity of the one-use minimum makes the expected cost at every earlier posterior at least its value after the last disclosure. The exponential mean is at most $p+q x^n$. With $n=k$ forced refresh gives $(p+qx)^n$. These arguments prove the same guarantee with exactly $K$ draws.

**Matching converse.** For $F\sim\operatorname{Binomial}(n,1-x)$ the recursion has solution

$$
C_{n,k}(x)=E[p^{\min(F,k)}].
$$

Condition on the first Bernoulli trial. This representation also gives the ordering used below. With one draw, commit to one canonical orientation for all uses. Its exponential vector on the omissions has three ones and two entries $x^n$. All other actions have entries at least one.

Inductively the next-state set contains a vector with three high entries, two low entries and mean $D=C_{n-1,k}$, in any orientation. Its high entry is $C_{n-2,k-1}$ and all nonmacro entries are at least that large. Put $A=C_{n-1,k-1}$. Then $D\le A\le C_{n-2,k-1}$. Mix with the average of all orientations until the high entries are exactly $A$, leaving low entries $(D-pA)/q$. This vector fits under the refresh cap on the omissions. Multiply it by the aligned canonical $(1,1,1,x,x)$. The new three high entries equal $A$, the mean is $p(1-x)A+xD$, and nonmacro entries are at least $A$ after clipping and multiplication. Averaging over orientations yields the required constant lower vector in the exponential set. Thus even a controller drawing from any of the 1,365 actions with at most $K$ draws cannot improve on the rule.

## 4. From price to bits and the strict gain

For $0<B<K\log_2(5/3)$ let $s(x)=xC'_{N,K}(x)/C_{N,K}(x)$. There is a unique $x\in(0,1)$ with

$$
s(x)\log_2 x-\log_2 C_{N,K}(x)=B.
$$

The sharp value is

$$
V=l+\frac{\rho}{N}s(x).
$$

Indeed the budget dual maximizes $(\log_2 C+B)/\log_2 x$ in units of $\rho$ over the whole horizon. The displayed equation is its stationary condition. To see uniqueness, tilt the $N$ Bernoulli trials by the weight $p^{\min(F,K)}$. Differentiating the binomial sum gives

$$
s(x)=N\frac{qx}{p+qx}\Pr_{\rm tilt}(F_{N-1}<K),
$$

where $F_{N-1}$ counts failures in the first $N-1$ of these trials. As $x$ increases the probability ratios for the total failure count decrease in that count, so fewer failures are favored. Conditional on the count, failure positions are uniform. The displayed probability is nondecreasing, and $s$ strictly increases. Hence the information expression decreases from $K\log_2(5/3)$ to zero. At zero bits the value is $l+q\rho$. At and above saturation it is $l$. At zero TV every budget gives $g$.

**Strict comparison with balanced replay.** For any predetermined partition into $K$ nonempty blocks, let $M$ count the blocks with at least one failure in the same Bernoulli experiment. Its priced exponential factor is $\prod_j(p+qx^{d_j})=E[p^M]$. Since $M\le\min(F,K)$, stopping improves the priced value. If $1<K<N$ and $0<x<1$, two failures confined to one repeated block have positive probability and make the inequality strict. Evaluate at the balanced optimum, which is interior at every strictly intermediate information budget. This proves strict improvement at every such budget and positive TV. It proves equality at the two information endpoints, $K=1$, $K=N$ or zero TV.

**Explicit response path.** The [transcript sampler](../../experiments/omega_stop_path.py) starts a fresh draw with uniform prior. The signal identifies a triple of low-scoring omissions. Its posterior entries are the oriented exponential vector divided by $5C_{n,k}$. On retention multiply the high entries by $x$ and renormalize. The resulting prior is a mixture of the uniform orientation average and the next posterior aligned with that same triple. Bayes' rule gives a forward channel from these mixture weights. If only one draw remains, emit one signal and reuse it. The verifier propagates posterior entropy and exact expected favorable uses down both branches. It checks that the latter equals $s(x)$ and that the charged information is within budget. The path illustrates the matched strategies. The general converse uses the priced bound against each competing controller.

**What if only the public transcript can trigger a stop?** Suppose a refresh decision is conditionally independent of all private inputs given public history. If $K$ divides $N$, the balanced value is then sharp in these two-level families, even if nature sees a nonuniform input prior. Here is a proof. For a target low-score probability $a\in[p,1]$, let $E$ contain all posteriors for which some canonical response has at least $a$ mass on low or worse actions. Every prior has some response with mass at least $p$ there, by averaging triples. Any prior can be split into posteriors in $E$ at mean information cost at most the binary divergence $D_2(a\Vert p)$.

To verify the splitting assertion, write $f$ for negative entropy on the simplex. The minimum expected $f$ after splitting is the lower convex envelope of $f$ restricted to $E$. For any affine minorant $b$ on $E$, the function $f-b$ is divergence from some positive reference $v$ plus a constant. At $v$, choose a response whose low-score event has mass at least $p$. If necessary raise that mass to $a$ by proportional rescaling within the event and its complement. This reaches $E$ with divergence at most $D_2(a\Vert p)$. Thus $b-f\le D_2(a\Vert p)$ everywhere. Take the supremum over minorants. Bayes' rule implements the splitting even for priors on a face. Choose $a$ at the one-draw rate $B/K$, saturating at one. Nature can repeat the response with conditional gap at most $l+(1-a)\rho$ until refresh. Public-only decisions do not change the posterior within that block. This gives the matching upper bound for equally divisible budgets of uses. The four-use, two-draw experiment therefore isolates the value of private score feedback from the value of merely concealing timing.

## 5. A matched pooled-shift region

Take $N=3$, $K=2$, mean TV $\rho=23/512$ and pointwise limit $L=3/64$. Write $m=3(1-\rho/L)=1/8$, $x=2^{-tL}$, $P=p+qx$, $P_2=p+qx^2$, $C=p(1-x)P_2+xP^2$. For $B=1/4,1/2,3/4$ the sharp mean is

$$
g-2\rho+\frac L3\sup_{m\le x<1}
\frac{\log_2 C-m\log_2 P+B}{\log_2 x}.
$$

**Why the second price disappears.** Set $y=2^{-t(2-\eta)L}$. For $0\le\eta\le2$ one has $x^2\le y\le1$. Subtract $g-(2-\eta)L$ per use. At maximum shift the normalized exponential vector is $(1,1,1,x,x)$, and at zero shift it is flat $y$. Intermediate shifts are bounded by mixtures of those vectors by convexity and the affine one-use spectrum. At $y=P$ the flat vector is already their uniform orientation average. The fixed-cap proof applies verbatim. For actual radius $r$ use normalized exponential weight
$w_i=x^{(c_i-g+2r)/L}P^{1-r/L}$ and keep with probability $\min(1,x/w_i)$ when the decision is free.

For a general price let $Z$ denote the fresh three-use exponential factor. The normalized objective has numerator $\log_2 Z-m\log_2 y+B$ over the negative denominator $\log_2 x$. The fixed maximum-shift witness gives $Z\ge C$, enough for $y\le P$. For $y\ge P$, the two-use, two-draw continuation contains $y(1,1,1,x,x)$ by using zero shift at its last step. The refresh cap is at least $\max(P_2,y^2)$. Lower the three high coordinates of that continuation by averaging orientations, preserving its mean $yP$, until they equal $\max(P_2,yP)$. This lies between $yP$ and $y$ and fits the cap. The nonmacro lift from Section 3 still applies at both endpoints. Multiplication by the current aligned vector gives

$$
Z\ge p(1-x)P_2+xyP
=C\big[1+\alpha(y/P-1)\big],\qquad \alpha=xP^2/C.
$$

Direct expansion gives $P^2-C=(1-x)(P^2-pP_2)\ge0$. Hence $1\ge\alpha\ge x$. For $x\ge m$, weighted arithmetic-geometric mean gives $Z\ge C(y/P)^m$. Consequently $y=P$ is optimal. Prices $\eta>2$ give at most $g-2\rho$ by using zero TV and a nominal canonical response.

For $x<m$, $Z\ge C\ge p^2$ and $y\le1$. This alone bounds the gain in units of $L/3$ by $(2\log_2(1/p)-B)/3$. The [checker](../../experiments/omega_stop_pool.py) verifies that this upper bound is below the candidate for each of the three budgets. On $[m,1]$ the elasticity of $C/P^m$ equals $(3\Pr_{\rm tilt}(F_2<2)-m)qx/P$ by Section 4. It increases since the probability is nondecreasing and at least $1-(1-x)^2\ge x$. The same sign bracket therefore certifies the global supremum.

## 6. Strict reversals with recoding

For specialist ±1, the [three-round witnesses](../../experiments/omega_stop_witness.py) give conservative lower bounds on the adaptive optimum. They suffice to settle the sign against balanced replay. Fix two draws. For a price pair take every OMEGA-10 endpoint cost vector with its TV radius, writing $w_i=2^{-t(c_i+\eta r)}$. Define

$$
A=\max_w \operatorname{mean}(w_i^2),\quad
D=(\max_w\operatorname{mean}(w_i))^2,\quad
R=\max_w\min_{z\ge0}
\left[Dz+\frac A5\sum_i(w_i-z)_+\right].
$$

Here $A$ prices refreshing immediately and reusing the new draw twice. $D$ prices keeping once and refreshing for the last use. After seeing the actual first response, compute the five exponential entries, choose the minimizing threshold $z$ among their values and zero, and keep with probability $\min(1,z/w_i)$ on the private omission $i$. The Section 2 log-sum bound gives a mean guarantee $(-\log_2 R-B)/(3t)-\eta\rho$.

To justify the finite maximum, at each radius the actual five-entry gap vector lies above a mixture of the OMEGA-09 responses and permutations by nonnegative separation. For pooled TV interpolate the affine segments of each response, including its radius. Exponentiation preserves the upper mixture inequality. The threshold minimum is increasing and convex in the vector, since it is the minimum in $z$ of a jointly convex function on a convex domain. Thus endpoint checks cover all responses. The implementation rounds each exponential upward with error at most $2^{-72}$ and adds $A2^{-72}$ to the risk to cover live threshold computation. Integer logarithm bounds check the proposals. The upper bounds on balanced replay come from separately replayed OMEGA-10 channels. These comparisons do not assert that the threshold family attains the full Section 2 optimum for recoded laws.

## 7. What is verified

The [runner](../../experiments/omega_refresh.py) pins the OMEGA-10 receipt and rechecks the one-use structural inequalities. It certifies each fixed-cap interior root in the grid with opposite information signs and an explicit response transcript. The lower bound evaluates a policy at the right endpoint of the bracket, using the left endpoint if the bracket reaches 1 for an extremely small positive allowance. The upper bound uses monotonicity of the elasticity. At saturation and zero leakage it checks the exact endpoint identities. The pooled cases use the extra tail inequality in Section 5. The [tests](../../experiments/test_omega_refresh.py) also enumerate Bernoulli strings, verify Bayes transitions, exercise both kinds of feedback and check live scores against the original task tables.
