# Finite Ω–ζ uncertainty and sequential transfer

[Results](REPORT.md) · [Exact fixtures](../../experiments/tgr13_priors.py) · [Horizon checks](../../experiments/tgr13_horizons.py) · [Receipt](receipt.json)

## 1. Normalization and aliases

For a nonempty finite verified prefix-free support, put $\omega_p=2^{-|p|}$ and $z_p=1/(2^{|p|}+\operatorname{value}(p))$. The denominator is the binary integer $1p$, following [Calude and Stay, §2](https://arxiv.org/pdf/cs/0606033#page=3). All probabilities below condition on this support. Nothing requires a universal machine or an estimate of its halting probability.

For $\ell\le L$, $r_p=z_p/\omega_p$ belongs to $[a,b]=[1/(2-2^{-L}),1]$. Use the actual extreme ratios if known. The same interval holds after summing within each class or taking its arithmetic mean over a fixed set of distinct implementations. The class ratio is an Ω-weighted average. For a general reweighting $Q_i=P_i r_i/E_P r$, let $D=b/a$. Then $Q_i/P_i\in[1/D,D]$. More sharply, for any event of mass $s$,

$$
\frac{s}{s+D(1-s)}\le Q(E)\le\frac{Ds}{1-s+Ds},\qquad
\operatorname{TV}(P,Q)\le \frac{\sqrt D-1}{\sqrt D+1}.
$$

Put the largest factors on the event and the smallest outside, or reverse them. This proves both event bounds with equality conditions when both sides have positive mass. Maximizing the upper bound minus $s$ gives $s=1/(1+\sqrt D)$. The TV bound is exact for a free box. For finite programs $D<2$, so the universal supremum is $3-2\sqrt2$. To approach it, take equal-length distinct words from two small clusters near the all-zero and all-one strings. Grow both counts slowly relative to $2^L$ in proportions approaching that optimal $s$. Prefix-freeness is automatic. A fixed finite alphabet of admissible implementations need not attain the free-box extremum.

An independent TV shift of radius $\rho$ extends either event endpoint by $\rho$, clipped to $[0,1]$, provided the event and complement are both nonempty and arbitrary movement is feasible. For bounded payoffs the distortion scales by their range. For an actual finite family, retain each normalized prior separately. Compute a lower expectation by moving mass from the largest payoff atoms to the smallest until the TV budget or useful capacity is exhausted, then take the minimum over hypotheses. This is exact for a union of TV balls by an exchange argument. For a convex mixture chosen **before** the shift, use one LP over mixture weights, shifted probabilities and absolute deviations. Mixing after separate shifts and shifting after a mixture can differ.

**Multiplicity.** Repeating the same code has no effect after exact deduplication. For any class with count $n$, old mean $u$ and $k$ additional distinct codes of mean $v$, the new mean is $u+k(v-u)/(n+k)$. It is unchanged exactly when $k=0$ or $v=u$. Removing codes gives the reverse identity as long as support remains. Equal lengths guarantee this for Ω but can fail for ζ. For example adding 00 to the class containing 01 preserves its Ω mean and raises its ζ mean. Adding 000 instead lowers the Ω mean. A program-count sum responds even to same-length aliases. A canonical semantic code per class removes this dependency at the price of choosing a language.

**Combined envelope.** Suppose each of the original implementations is represented by between $m_-$ and $m_+$ copies with lengths perturbed by at most $h$ bits. Relative to the original Ω weights the program factors for the target language lie in $[\alpha,\beta]=[2^{-h}a,2^h b]$, allowing Ω itself by taking $b=1$. Put $M=m_+/m_-$. For class sums one may take $D=M\beta/\alpha$. For class means, replacing each copy by its local average gives the ratio
$$
\frac{\sum_i m_i\omega_i r_i}{\sum_i\omega_i}\ \frac{n}{\sum_i m_i}
\in[\alpha/M,\beta M].
$$
Thus $D=M^2\beta/\alpha$ suffices for arbitrary unequal lengths. With equal multiplicity within each class it reduces to $\beta/\alpha$. The broad endpoints are suprema for the unconstrained factor model when one implementation carries nearly all the class weight and has the opposite multiplicity extreme from the numerous negligible implementations. Actual code trees can couple these choices. A free box bounds them conservatively. If some implementations can disappear entirely, no positive $m_-$ is available. Even one deleted short word can leave a class of arbitrarily tiny mean mass. Enumerate the allowed replacements or impose a support condition. The real receipt uses fixed deduplicated membership, separate Ω and ζ priors, and a **class-weight** factor box $[1/2,2]$ as a sensitivity analysis.

## 2. Compound examples versus anchors

Let $p$ be the probability that the missing skill is compound rather than primitive. Let the interval $[l,u]$ come from the finite priors, allowed recodings, alias edits and shifts. Two equal-cost actions earn one for serving the correct need. A controller choosing compound with probability $x$ has value
$$
\min_{p\in[l,u]}(1-x)+(2x-1)p.
$$
If $u<1/2$ the anchor is optimal. If $l>1/2$ the compound is optimal. If $l<1/2<u$ the unique optimum is $x=1/2$. At endpoints use the same weak inequalities with any equalizing ties. For unequal verified payoffs, include token opportunity costs, evaluate the two affine endpoint lines and maximize their lower envelope at 0, 1 or their intersection. An exposure floor can instead restrict $x$ to an interval. A generic larger ambiguity set alone does not imply that more compound data is valuable.

**Controlled sequential test.** The fixture's verifier maps codewords beginning with 0 to C and 1 to A. On 0000, 00010, 1110 and 1111, class means give $p_\Omega=3/7$ but $p_\zeta=11625/19921>1/2$. The fixture also enumerates a one-bit extension and two alternative equivalent-code insertions. Each admissible support is prefix-free. The persistent latent need is sampled once from an uncertain prior, extended by TV $1/32$. A success is a match to that need. The controller observes only success XOR an independent Bernoulli error of rate $e$. It knows its action, so it can decode a noisy bit about the need. This observation kernel is action-independent after decoding. No training is involved.

For horizon $N$ with equal-cost choices, use the least-favorable prior $p_*=\operatorname{clip}(1/2,l,u)$. After $i$ observations of which $j$ favor C, choose C when
$$
p_*(1-e)^j e^{i-j}>(1-p_*)e^j(1-e)^{i-j}.
$$
Use A for the reverse inequality and split ties evenly. The Bayes upper bound at $p_*$ is attained by this rule. At $1/2$ symmetry equalizes conditional rewards. Above $1/2$ the rule shifts only toward C, so its affine payoff is increasing in the actual prior and is minimized at $l$. Below $1/2$ reverse the argument. This gives an exact minimax value by summing binomial probabilities. On the straddling fixture the majority rule is also robust for any unknown fixed noise in $[0,e_{\max}]$, since the correct-bit count is stochastically decreasing with noise. The five-step game uses fresh choices every step. The constrained stopping game below allows far fewer draws.

## 3. A sharp recursion for every horizon and draw budget

Use [OMEGA-12's information and timing convention](../TGR-OMEGA-12/THEORY.md#1-the-game-and-the-general-sharp-value). Private outcomes, public refresh flags, no other controller feedback. Nature's channel can read the record history but cannot read the outcomes. The forward cost is $\sum_i I(A^i;Y_i\mid Y^{i-1},F^{i-1})$ in bits. At most $K$ private draws are available for $N$ uses. All formulas allow the next draw to coincide with the previous one. The responder can choose a new admissible nominal law at every signal. A persistent latent language instead belongs in the state and cannot be reset at a refresh.

Let $H_{n,k}(t,\eta)$ denote the optimal **total** reward plus information charge, pricing one unit of gap at $t>0$ and one unit of TV at $\eta\ge0$. For fixed caps restrict the response set and omit the TV price. For pooled shift keep the pointwise cap and charge the realized radius. In both cases the exact mean value is

$$
V_{N,K}=\frac1N\sup_{t>0,\eta\ge0}
\frac{H_{N,K}(t,\eta)-B-\eta N\rho}{t}.
$$

The following recursion reduces the policy search to **one fresh block at a time**. Set $H_{0,k}=0$. Optimize a joint distribution over the first record set $A$ and a private binary stopping tree. If $k=1$ its length $\tau$ is $n$. Otherwise force a fresh decision by $n-k+1$ uses. Minimize over causal response kernels on the surviving branches. Maximize the resulting minimum of

$$
E\left[\sum_{i=1}^{\tau}(t c_i+\eta r_i)+H_{n-\tau,k-1}\right]
+\sum_i \Pr(\tau\ge i)\,I(A;Y_i\mid Y^{i-1},\tau\ge i).
$$

The continuation is zero when the block consumes all uses. The conditional information is averaged over surviving histories. Every flag updates the conditional distribution and is free to nature.

**Proof.** For the lower bound draw a fresh independent tree and records after each restart. Project any channel to the current input and public history. Earlier private inputs are independent of the fresh randomness at entry. Given the current input and response prefix, earlier inputs convey no additional evidence about the private tree beyond the flags because channel factors cancel. The projected kernel realizes the same law and its conditional information is no larger. Induct on remaining uses. For the upper bound condition on a public entry history, marginalize the controller's private memory into its joint law of initial record set and contingent tree, and let nature ignore earlier private inputs in this block. Its charge equals the current-input charge. At refresh the next conditional policy is one of those bounded by the inductive value. With $n=k$ fresh independent one-use policies are optimal since nature can apply the one-use upper bound at each step to any current conditional input law. This also justifies treating the last $k-1$ uses as fresh if the controller waited to the latest boundary. No extra observation of its decision is needed for that upper bound.

For finite feasible priors and polyhedral shift, the finite channel reduction and supporting-plane proof in OMEGA-12 §1 apply because the sampled bit depends affinely on the selected task law. Equivalently minimize over vertex-response path flows with the selector fixed. Information is convex in these flows by telescoping the entropy terms. The selector and price suprema commute. At zero budgets take limits. This is an exact characterization, not a claim that enumerating deep private trees is inexpensive. For arbitrary Ω–ζ families use their actual feasible nominal laws and attainable curricula. If the language or error parameter is fixed secretly across blocks, the full finite history game or a posterior over that parameter is required. The independent block reduction here assumes a specified sensor and rectangular response sets.

## 4. What survives from four uses

For unedited direct and specialist families at $0<R\le3/64$, shift by the common floor $g-2R$ and measure remaining gain in units of $R$. Use $t$ for the price of one such unit. Write $p=3/5,q=2/5,x=2^{-t},P_s=p+qx^s,G_s=-\log_2 P_s$, $y_s=qx^s/P_s$. The sharp mean is the floor plus $R/N$ times the supremum of $(H-B)/t$ in these units. Zero leakage gives floor plus $qR$. Saturation at $K\log_2(5/3)$ gives the floor. One draw, all-fresh schedules and zero TV leave no timing gain.

**Blind outcomes, exact all-horizon value.** Define $J(n,1)=G_n$. Write a tilde for linear interpolation on integer lengths. For completely uninformative private bits,

$$
J(n,k)=\max_{1\le s\le n-k+1}\left[G_s+\widetilde J(n-s,k-1)\right].
$$

This is a one-dimensional maximization of a concave function on each segment. It remains concave in $n$ by sup-convolution followed by restriction to the integer lattice. For an upper bound nature can hold one canonical orientation, tilted to favorable probability $y$, to the first refresh. The continuation is bounded by $J$. The priced bound is the minimum over $y$ of binary divergence $D(y\Vert q)$ plus $\max_d[dty+J(n-d,k-1)]$. Interchange the minimum and a mixture on lengths by convexity and linearity. At fixed mean length the best mixture uses adjacent integers by discrete concavity. Minimizing $D+sty$ gives $G_s$. Other input curricula score at most the floor under each canonical orientation so the same bound covers them.

For the matching lower bound wait $d=\lfloor s\rfloor$ uses, keep once more with hidden probability $u=s-d$ and take fresh optimal continuations. The first $d$ factors in the exponential risk are permutations of $(1,1,1,x,x)$ or dominated by mixtures. The one retained-use factor $v$ lies in their convex hull. After factoring out continuation constants, bound the mean of the product times $v^u$. Hölder on the $d$ initial factors with common weight $v^u$ reduces this to repeated identical factors. The concave maximization of $p v_L^u+qx^d v_H^u$ under $pv_L+qv_H=P_1$ is attained at $1,x$ since $x^{d+u-1}\le1$. This gives $P_s$ exactly. The fresh continuation costs interpolate in the exponent as in OMEGA-12 §3. The hidden coin is independent of the record, eliminating any information from this flag. This proves equality.

Consequently blind timing ties equal replay if $K$ divides $N$, since $J\le K G_{N/K}$ by concavity. If lengths differ, take two adjacent balanced lengths $d,d+1$ first and randomize their order with a hidden coin. Strict concavity gives $G_{d+1/2}>(G_d+G_{d+1})/2$. The other block contributes the average. Evaluate at the interior balanced price to prove strict improvement for **every nondivisible horizon and interior budget**, even with no informative feedback. No universal positive cutoff can describe these schedules.

## 5. Divisible horizons and a counterexample to rescaling

Fix $N=dK$, $d\ge2$, a positive finite per-draw budget strictly below saturation, and informative feedback $e<1/2$. Let $b<c$ be the two reported pass probabilities in [OMEGA-12 §2](../TGR-OMEGA-12/THEORY.md#2-joint-domination-of-outcomes-and-gaps). There is a strict improvement over equal replay for **all sufficiently large $K$**, even at leakage rates where two draws give no improvement.

Take the balanced optimum $t$ determined by $D(y_d\Vert q)=B/K$. With $J$ blocks and one use missing from $dJ$, hide the short block uniformly among them. Implement this sequentially by stopping at $d-1$ with probability $1/J$, otherwise using $d$ and recurring. By the blind lower argument the exponential cost divided by $P_d^J$ is
$$
C_J=\prod_{j=1}^J(P_{d-1/j}/P_d)^{j/J}.
$$
Indeed the log ratio is the sum of $\log_2(P_{d-1/J}/P_d)$ and $(1-1/J)\log_2 C_{J-1}$, starting with $P_{d-1}/P_d$. Its price slope $\theta_J=\log_2 C_J/t$ is a Cesàro average of secant slopes divided by $t$. Each term is the average of $y_s$ over $[d-1/j,d]$. Thus $\theta_J\downarrow y_d$ and $1<C_J<1/x$.

After $d$ uses keep one extra use with probability $f+z$ on all passes and $f$ otherwise. If kept, use the short-block scheme with $J=K-1$. Otherwise refresh and use equal lengths. Put $U=f+zb^d,V=f+zc^d$. The initial factor multiplying $P_d^{K-1}$ is at most
$$
L=p C_J^U+qx^d(xC_J)^V
$$
provided $UC_J^U\ge Vx^{d-1}(xC_J)^V$ and $(\ln 2)t(1-zR)^2\ge zR^2$.

To see this apply the joint success and gap bound of OMEGA-12 §3 to all $d$ initial responses. The absolute log factor for continuation is at most $t$, so reducing success to its adverse endpoint increases risk. Convexity separately in each donor mixture reduces to binary orientations. For fixed continuation coordinate each mixed second partial between different initial positions is nonnegative by the second inequality, since the other pass factors are at most one. This gives a supermodular function of the $d$ binary levels. For fixed coordinate it depends only on the count of favorable levels and is discretely convex in this count. Bound it by the chord joining all-low and all-high. Averaging yields the mean of repeated-orientation risks. The first inequality is the supporting derivative comparison for maximizing over $v$ as before. These checks include informative public retention flags.

Choose $V/U$ strictly between $\operatorname{odds}(\theta_J)/\operatorname{odds}(y_d)$ and $\min((c/b)^d,x^{1-d})$. For large $J$ the lower limit tends to one and both upper terms exceed one. Choose nonnegative $f,z$ attaining this ratio and scale down together. Both conditions hold for sufficiently small positive scale. At zero scale the derivative of $L$ has the sign of $\theta_J-Y(y_d,V/U)$ with $Y(y,k)=yk/(1-y+ky)$. It is strictly negative. Therefore the value strictly improves at the balanced price, proving the assertion. This is an existence result for finite $K$, with no uniform lower bound on the size of the gain.

**Numerical separation.** Use direct references, $R=1/32$, $e=0$, $B/K=1/8$. Four uses and two draws have $B=1/4$ above the certified cutoff. Six uses and three draws have $B=3/8$. At $x=311/500$, $f=0,z=1$, the certified mean exceeds 0.1439090354, while equal replay is below 0.1439077742. The [checker](../../experiments/tgr13_horizons.py) encloses $C_J$ and the powers outward and replays the OMEGA-10 balanced channel. The longer examples are strict witnesses, not numerical solutions of the full noisy tree game. The scalar blind recursion is also implemented as an illustrative floating calculation. The strict certificates rely only on rational enclosures.
