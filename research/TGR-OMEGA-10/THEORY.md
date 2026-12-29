# Astra TGR-OMEGA-10 · Sequential minimax transfer with adaptive leakage

[Report](REPORT.md) · [Certificates](receipt.json) · [Allocation solver](../../experiments/omega_allocation.py) · [Causal sampler](../../experiments/omega_transcript.py)

## 1. Timing, information and transfer

Fix $N$ scored uses and a public schedule of $k$ blocks. Block $i$ has length $d_i\ge1$, with $\sum_i d_i=N$. It uses one record set $U_i$ on each of its rounds. Let $A_t=U_i$ during this block. The selector publicly commits to its policy. At a block boundary it can use private memory and, in the feedback version, the past transcript. Arbitrary correlation of draws is allowed. A fresh draw may happen to equal an earlier draw.

In each round the leakage mechanism may depend on the past transcript. Its causal kernel is $K_t(y_t\mid A^t,Y^{t-1})$. The responder sees only $Y^t$, then chooses a primitive-optimal comparator and a deployment law for that round. The kernel can read private inputs. Its internal state is unavailable to the responder except through charged outputs. Include any observations that convey further information about the draws in the transcript. In particular, history cannot contain uncharged scores or a seed that decodes a masked message. Independent random choices by the responder can be included in the transcript.

The criterion is expected mean success gap

$$
G=\frac1N E\sum_{t=1}^{N}\langle Q_t,z_{A_t}-z_{B_t}\rangle.
$$

Each curriculum uses its own fixed record budget. The evaluator does not retain tables across blocks. Within a block each use receives the same curriculum. Scores compare the two curricula on the same deployment law. The nominal law may be any mixture of the normalized recoded language laws for the current family, exactly as in [OMEGA-09](../TGR-OMEGA-09/THEORY.md#2-the-selector-and-the-benchmark).

**Cumulative information.** The adversary has $B$ bits for the whole horizon. We use the sum of conditional mutual informations, also called directed information in this timing,

$$
L=\sum_{t=1}^N I(A^t;Y_t\mid Y^{t-1})\le B.
$$

This is an expectation. A rare realized transcript may reveal much more. The same value proved below also holds with the weaker charge $\sum_t I(A_t;Y_t\mid Y^{t-1})$. Our lower proof only needs that weaker budget, and the matching channel satisfies the stronger one.

With no feedback from signals into the selector, $L=I(A^N;Y^N)$ by the chain rule and causality. In general

$$
I(A^N;Y^N)=L+\sum_t I(A_t;Y^{t-1}\mid A^{t-1}).
$$

Expand the joint entropy in interleaved order $A_1,Y_1,\ldots,A_N,Y_N$ to see the identity. The second term counts information copied from signals into future actions. Our feedback theorem charges the forward direction. We make no equivalence claim for a feedback game charging both directions.

**Shift.** Write $r_t$ for the TV distance from the chosen nominal law. In the fixed-cap game require $r_t\le\rho_i$ at every signal in block $i$. In the pooled game impose $r_t\le L_{\max}=3/64$ at every signal and

$$
E\sum_t r_t\le D,\qquad D=\sum_i d_i\rho_i.
$$

Here $\rho_i$ merely specifies contributions to the total budget. Pooling permits a different shift after each signal, including concentration on unusually informative signals. It is an expected constraint, so individual paths need not spend at most $D$.

## 2. The one-round facts needed for the proof

The [structural certificate](../../experiments/omega_leakage_proof.py) covers the five specialist and direct variants in OMEGA-09 for $0\le r\le L_{\max}$. On individual records, choose four of the five macros by omitting one uniformly. Let $w$ be the posterior probabilities of the omitted label after observing a transcript, sorted in nonincreasing order. Write

$$
J(w)=\sum_{j=0}^4 w_j\log_2(5w_j).
$$

Use $0\log 0=0$. The posterior expected gap under any admissible response of radius $r$ is at least $\min_m w\cdot c_m(r)$. The cost vectors $c_m$ are listed in the [one-round proof](../TGR-OMEGA-09/THEORY.md#2-the-selector-and-the-benchmark). Each of the two basic response types has form

$$
c_m(r)=(u,\ v,\ v+r-f,\ v+f,\ v+r),\qquad
u=g_m-2r,\quad v=u+e_m,\quad f=\min(r,a_m).
$$

Thus each vector is affine between $0,a_m,L_{\max}$, keeping only points in range. The additional direct-extension vector interpolates two endpoint laws at their respective capacities. The clipping proof includes every primitive comparator and language mixture.

The converse is essential. For any sorted $w$ and feasible response type, there is a channel with conditional divergence from a fixed reference at most $J(w)$ **on every input curriculum** and expected gap at most $w\cdot c_m(r)$ on that input. Partition each action orbit into the five certified buckets. Draw a bucket with law $w$, then uniformly choose one of the 48 relabelings sending the input into it. Reveal the relabeling, keeping the bucket private. Pull back the canonical comparator and deployment. The divergence from the uniform law on 240 relabelings is $J(w)$ by direct summation. The five cumulative bucket inequalities in [OMEGA-09](../TGR-OMEGA-09/THEORY.md#4-sharpness-against-every-selector-and-every-channel) bound the payoff. A mixture of such channels can reveal its independent component tag without increasing the average bound. For every input law, mutual information is bounded above by mean conditional divergence from any fixed reference, by the relative entropy chain rule.

On the ring take records $(0,6,8)$. The gap is the certified family constant minus $2r$, with a matching response independent of the draw. Represent this as a constant five-entry vector and use uniform $w$, costing zero bits.

## 3. Exact sequential reduction

**Theorem 1.** In block $i$ form a finite list of response types $m$, each with a radius $r_{im}$ and cost vector $c_{im}$. For fixed caps use all OMEGA-09 responses at $\rho_i$. For pooled TV take the endpoints of the affine pieces from Section 2. Let $\nu_i$ range over probability mixtures of pairs $(m,w)$ with $w$ sorted. Then the sharp mean value against arbitrary adaptive leakage is

$$
V=\frac1N\min_{\nu_1,\ldots,\nu_k}
\sum_i d_i E_{\nu_i}[w\cdot c_{im}]
$$

subject to

$$
\sum_i E_{\nu_i}J(w)\le B,\qquad
\sum_i d_i E_{\nu_i}r_{im}\le D.
$$

For fixed caps the second inequality is automatically an equality. One fixed semantic prior suffices, and independent draws at the block boundaries are minimax. The adversary may attain the value by signaling only at the first use of each block.

**Lower bound.** Choose each block independently of every earlier variable. Let $H_i$ be the transcript before block $i$. At its $j$th use, the expected posterior divergence of the fresh omission is

$$
E J(w_{ij})
= I(U_i;Y_{i,1:j}\mid H_i)
=\sum_{\ell=1}^j I(U_i;Y_{i,\ell}\mid H_i,Y_{i,1:\ell-1}).
$$

The first equality uses uniformity conditional on $H_i$. Each term is bounded by the corresponding forward increment, since the current draw is part of $A^t$. The sum up to any use is at most the block's total charge $b_i$. The ring contributes zero. Earlier observations of the same draw therefore remain useful without being charged again.

Average the posterior laws over the $d_i$ uses within each block. Their mean information is at most $b_i$, **without** a factor $d_i$. For fixed caps use the worst response at the cap. For pooled TV replace a minimizing posterior response with its endpoint interpolation at that same $w$. This preserves the conditional cost and mean radius. It is a convex representation for the proof. The resulting $\nu_i$ satisfy both constraints, and the actual gap is at least their objective. This lower bound also works for ordinary block mutual information without feedback even if the adversary may see all future draws through a noncausal channel, since independence gives $\sum_i I(U_i;Y^N)\le I(U^k;Y^N)$.

**Upper bound.** At each block entry independently choose a component of an optimal $\nu_i$. Apply the one-round channel to the actual current draw. Repeat its response, emitting a constant on all later uses of the block. Conditional on any history and any input policy, the channel only reads the current draw. Its forward charge is at most $E_{\nu_i}J(w)$ by the input-uniform divergence certificate. Its expected TV charge is $d_i E_{\nu_i}r_{im}$. The same response bounds all $d_i$ payoffs on that input. These inequalities also cover correlated and feedback-driven competing selectors. Summing proves equality. In the no-feedback case the upper witness is already causal.

This argument also proves equality under a sum of conditional channel-capacity bounds whenever the budgets allow the same fixed allocation. The upper channels satisfy input-uniform bounds and the lower proof needs only actual information. For fixed caps the same value holds if the sum of the history-dependent **conditional capacity allowances** must fit the budget along every path. This is different from limiting the realized information density of each transcript.

## 4. Refreshing, replay and balanced schedules

For identical blocks of length $d$ and the same family and TV parameter, write $v(R,\rho)$ for the one-use value under the chosen shift convention. With pooled shift, $v$ includes the one-use expected TV constraint across signals. It is convex and nonincreasing in the available resources, by mixing feasible channels with independent tags. For fixed caps only convexity in bits is needed.

**Corollary.** For $k$ equal blocks the sharp value is

$$
V=v(B/k,\rho).
$$

Averaging the feasible mixtures in Theorem 1 gives a one-use feasible mixture with these average budgets. Repeating one optimal mixture gives the reverse inequality. In particular, $N$ independent draws use $B/N$ bits per draw at the optimum, while a single draw reused throughout faces $B$ bits. Correlating the selector cannot beat the fresh-draw guarantee. The result bounds adaptive history-dependent leakage without a separate bit limit for each round.

**Theorem 2.** Given a common family and layout, $N$ uses and $k$ public, predetermined blocks, the selector maximizes the guarantee by choosing lengths $\lfloor N/k\rfloor$ and $\lceil N/k\rceil$ with the required multiplicities. This holds for a common fixed cap and for globally pooled expected TV.

Take two lengths $a>b+1$. The more balanced pair $(a-1,b+1)$ is obtained by mixing $(a,b)$ and $(b,a)$ with swap probability $1/(a-b)$. Given any feasible attacking mixtures for the more balanced pair, mix those two **mixtures** with exactly that swap probability to attack the original pair. Their total information is unchanged. Multiplying by the original lengths reproduces both the weighted cost and the weighted TV of the balanced pair. The original pair's minimum is consequently no higher. Iterate until all lengths differ by at most one. No uniqueness is assumed. If schedules can change secretly in response to the transcript, this comparison of predetermined lengths does not by itself give the value of that different scheduling game.

## 5. Computing and certifying the optimum

For inverse information price $t>0$ and TV price $\eta\ge0$, put

$$
\Phi_{im}(t)=-\frac1t\log_2\left(\frac15\sum_j 2^{-t d_i c_{im,j}}\right).
$$

The exact dual of Theorem 1 is

$$
NV=\sup_{t>0,\ \eta\ge0}
\left[\sum_i\min_m\left(\Phi_{im}(t)+\eta d_i r_{im}\right)
-\frac Bt-\eta D\right].
$$

To see this, take the compact convex hull of the attainable resource and payoff triples separately for each block. Their sum is compact and convex. A supporting plane of its lower boundary gives nonnegative resource prices, taking limits at endpoints. Equivalently, separate an infeasible lower target from the convex upper closure and pass to the limit. For each response, minimizing $d_i w\cdot c_{im}+J(w)/t$ gives probabilities proportional to $2^{-t d_i c_{im,j}}$ by nonnegative relative entropy. These probabilities are already sorted. This proves the formula. With fixed caps $\eta$ can be zero.

The [allocation solver](../../experiments/omega_allocation.py) groups identical blocks and computes each group's lower convex hull in the TV and priced-cost plane. With a single TV resource the optimum spends the available TV in order of increasing negative slope, stopping at a fractional segment if necessary. This follows by exchanging any use of a less profitable segment for available capacity on a more profitable one. It searches the information price and keeps proposals from both sides of a switch. Mixtures of those feasible TV allocations permit an intermediate bit budget.

**Independent certificates.** For any positive reference vector $p_{im}$, $J(w)\ge\sum_j w_j\log_2(5p_{im,j})$. Replace $\Phi_{im}$ in the dual by

$$
\min_j\left(d_i c_{im,j}+\frac{\log_2(5p_{im,j})}{t}\right)
$$

to obtain a lower bound. At zero bits use the uniform mean. The smallest coordinate always gives a valid public endpoint lower bound. The upper certificate lists rational mixture weights and integer tickets for each posterior, which the verifier converts to a causal channel via Section 2. It checks both budgets and the achieved cost using the [OMEGA-09 integer logarithm enclosures](../TGR-OMEGA-09/THEORY.md#5-information-phases-and-numerical-certification). The verifier performs no hull optimization or information search. All saved mean gaps are enclosed to width at most $10^{-11}$.

A common TV increase lowers the fixed-cap value by at least that increase and at most twice it, by the posterior clipping bounds from OMEGA-09. For the pooled case, distribute extra available TV among any responses with remaining capacity, preserving their posterior laws. Reverse by reducing allocated TV to fit the smaller budget. Applying the same posterior slopes proves the corresponding mean bounds. Thus opposite signs at two nearby TV values certify a unique first tie. The saved brackets have width less than $10^{-10}$ or are exact.

## 6. An exact region with simultaneous bit and TV prices

Take equal-length individual blocks in the specialist ±1 family and pooled TV. Let $R=B/k$ and $\rho=D/N$. On the entire rectangle

$$
\frac12\le R\le\frac65,\qquad
\frac9{320}\le \rho\le\frac3{80},
$$

the sharp guarantee and first tie are

$$
V=\frac3{40}-R/t_*-\eta_*\rho,\qquad
\rho_*(R)=\frac{3/40-R/t_*}{\eta_*}.
$$

Here $t_*$ is the one-use inverse price. For each of the six endpoint responses let $\phi_m(t)$ be the one-use version of $\Phi_{im}(t)$. The three active responses are the straight comparator at TV zero, the straight comparator at $a=3/80$, and the paired comparator at $b=3/64$. Denote the latter two by $s$ and $p$. The first response costs $g=3/40$ at every posterior. Define the prices by

$$
\frac{g-\phi_s(t_*)}{a}
=\frac{g-\phi_p(t_*)}{b}
=\eta_*.
$$

The [rational checker](../../experiments/omega_joint_face.py) isolates a solution

$$
46.04642060889<t_*<46.04642060890,\qquad
1.7265240859819<\eta_*<1.7265240859821.
$$

**Why these three responses suffice.** The receipt supplies reference probabilities at the two ends of the isolating interval and at 45 and 47. Bound each $\phi$ below by the reference inequality of Section 5 and above by evaluating the reference's own gap plus $J/t$. These intervals certify opposite signs of the price difference at the two endpoints. Every other response has $\phi_m(t)+\eta r_m>g$ throughout the bracket, using that $\phi$ decreases with $t$ and the candidate price increases.

As a function of $1/t$, each $\phi$ is concave, an infimum of lines. Its derivative is the information of its unique Gibbs posterior, by bounding the change from either side with the minimizing lines. Two exterior secants bound $J_s<1/5$ and $J_p>2$ throughout the bracket. The derivative of each candidate price with respect to $t$ is $J_m/(t^2r_m)$. The paired price therefore crosses the straight price exactly once in that interval.

The three resource points $(0,0)$, $(J_s,a)$ and $(J_p,b)$ span a triangle of attainable budgets on this same plane. For the stated range of $R$, its lower edge $Rb/J_p$ lies below $9/320$ and its upper edge is at least $a$. Every point in the rectangle is attained by mixing the contacts. The price dual gives the matching lower bound. The first-tie line stays inside the rectangle throughout the stated bit interval, as checked at both ends. In particular one bit per independent draw gives $\rho_*\approx0.03086130439$.

## 7. A history-dependent optimal channel

Take three fresh individual blocks, specialist ±1, fixed TV $1/64$, and three total bits. OMEGA-09's [information phase](../TGR-OMEGA-09/THEORY.md#5-information-phases-and-numerical-certification) is affine between approximately 0.0543 and 2.1284 bits. The first channel spends one bit. Its output includes the relabeling $g$. If the image of column 0 is column 0 or 1, the next two allowances are $1/4$ then $7/4$ bits. Otherwise reverse them.

This is a decision based only on the first observed signal. Conditional on omitting column 0, the first branch has probability about 0.714361. For each other omission it has probability about 0.321410. Its unconditional probability is $2/5$. The upper channel bounds every input on either branch, and the allowances sum to three on every path. All three rates lie in the same affine interval. The branch-average gap is therefore exactly the one-bit value for the ideal channels. The replayable finite ticket versions match the sequential lower bound within $10^{-11}$. The [tests](../../experiments/test_omega_adaptive.py) expand all 240 relabelings at each rate and recompute the mean gap using the 100 original test tables.
