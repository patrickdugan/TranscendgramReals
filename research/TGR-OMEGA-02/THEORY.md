# Conditional algorithmic probability under distribution shift

[Experiment and findings](REPORT.md) · [Exact bounds](../../experiments/omega_bounds.py) · [Sequential certificates](../../experiments/omega_sequential.py)

## 1. What can an objective improve?

Fix a finite prefix-free grammar, verifier, semantic quotient, feasible budgets and evaluation procedure. Let $d_i$ be the conditional success of curriculum $A$ minus that of $B$ on task class $i$. These values can include averaging over a *specified* random tie rule, task continuation or training outcome. They must be fixed while varying the deployment law $q$. A selector that is refitted after seeing $q$ requires a new analysis.

**Refinement lemma.** Suppose verified primitive classes have common mass $a$ each, the combined verified mass of other classes is $b$, and the total unresolved mass is at most $\epsilon$. If $a>b+\epsilon$, then every selection covering more distinct primitives has strictly higher eventual covered mass. In particular every exact weighted maximizer maximizes primitive count. The gap in raw mass for an extra primitive is at least $a-b-\epsilon$.

*Proof.* One net primitive adds at least $a$. All other verified classes can subtract at most $b$. Each unresolved program can subtract its mass once in the difference. Conditioning on acceptance divides by the same positive total. The strict threshold is necessary for this worst-case argument since opposing contributions could tie at equality.

For [OMEGA-01](../TGR-OMEGA-01/REPORT.md) this margin is $1/16-33/1024-5/1024=13/512$. The weighted objective orders **ties** among primitive maximizers. There is no strictly positive advantage against *every* primitive-optimal selection, since the comparator can choose the identical maximizer. A fair comparison must name the tie rule or compare entire sets. A heuristic can also miss the optimum.

**Strict separation is possible under another code.** Consider the prefix codes 0, 100 and 101 for a macro and two primitives. One cost-two record repeats the macro and another demonstrates the two primitives. Exactly one record fits. Fixed class coverage selects the macro by mass and the other record by primitive count. For direct class success, $p=(2/3,1/6,1/6)$ and $d=(1,-1,-1)$. The sharp lower advantage is $1/3-2\rho$ up to $\rho=2/3$, then $-1$. The macro wins robustly exactly for $\rho<1/6$. This example uses no prerequisite effect. For transfer, the same conclusion requires the corresponding *transfer* vector $d$.

## 2. Sequential complementarity

### A batch changes the value of what comes next

Let history $h$ contain the current state, observations and actions. A latent class $i$ persists through the sequence. For each feasible batch $a$, let $K_{a,i}$ take conditional expectation over its transition and observation. Write $f_i(h)$ for current utility, and

$$
g_{a,i}(h)=(K_{a,i}-I)f_i(h),\qquad
M_a(h)=\sum_i q_i(h)g_{a,i}(h).
$$

Compare actions only where both are available before and after the intervening batch. Charge identical costs or explicitly add costs to the utility. No independence or commutation of the kernels is needed.

**Sequential interaction theorem.** The expected change in the marginal value of a later action $b$ caused by doing $a$ now is

$$
\mathbb E[M_b(H')\mid h,a]-M_b(h)
= \sum_i q_i(h)D_{a\to b,i}(h),\qquad
D_{a\to b,i}=(K_{a,i}-I)(K_{b,i}-I)f_i .
$$

*Proof.* Apply iterated expectation to the updated posterior at $H'$. The first term becomes $\sum_i q_i(h)K_{a,i}g_{b,i}(h)$. Subtract the current marginal. For a sequence of intervening batches, insert their kernels in temporal order. The identity $K_1\cdots K_t-I=\sum_{j=1}^t K_1\cdots K_{j-1}(K_j-I)$ decomposes the change into expected local interactions at the states actually reached. It also applies to a contingent policy with its choice encoded in each kernel.

Thus nonpositive conditional mean interactions at every reachable step are necessary and sufficient for the marginal to be a supermartingale along every feasible intervening policy. Necessity follows from one step. Sufficiency follows by conditioning and telescoping. **A positive lower expectation of $D$ certifies complementarity before the next observation.** A nonpositive upper expectation certifies diminishing returns in conditional mean. The two directed interactions differ by $(K_aK_b-K_bK_a)f$ in each class. For example, if a drill succeeds only after a prerequisite and failed drills are forgotten, reversing their order can erase the full reward.

### Exact characterization for acquired sets

Take deterministic accumulation $S\mapsto S\cup a$. For monotone Boolean task responses $f_i$, let $U$ contain classes unsolved at $S$ and by either batch alone but solved together. Let $R$ contain classes unsolved at $S$ and solved by *both* batches individually. Then

$$
D_i=f_i(S\cup a\cup b)-f_i(S\cup a)-f_i(S\cup b)+f_i(S)
=\mathbf1_U(i)-\mathbf1_R(i).
$$

*Proof.* A solved class contributes zero. For an unsolved class, examine zero, one or two successful singleton extensions. With zero, the union can unlock one task. With one, monotonicity forces a successful union and cancellation. With two, the second extension adds no further reward. If the two acquisitions independently succeed with probabilities $\alpha_i,\beta_i$ and failure is a no-op, the interaction becomes $\alpha_i\beta_i D_i$ by expanding the four outcomes. Class-dependent rates remain inside the expectation.

**Sharp condition.** A fixed nonnegative weighted sum of these monotone Boolean responses is submodular iff $w(U)\le w(R)$ at every state and pair of distinct remaining singleton actions. Indeed these are exactly the local diminishing-return inequalities. Telescoping along a chain proves global diminishing returns, and a single edge proves necessity. Uniform submodularity for an ambiguity set requires $\sup_q q\cdot D\le0$ at every such edge. This compares functions under each fixed law.

- Ordinary witnessed coverage has $U=\varnothing$. For a record $x$ its marginal is the weight of $C_x\setminus\bigcup_{y\in S}C_y$, which only shrinks. Fixed nonnegative utility multipliers preserve this conclusion.
- For **every** nonnegative weight vector, the condition is equivalent to every response being constant or an OR of singleton witnesses. Otherwise choose an inclusion-minimal successful set of size at least two. Remove two members to obtain the conditioning set, then put all weight on this task. Both removed members are jointly necessary and the interaction is $+1$. Conversely singleton witnesses give coverage. The tests exhaust all 20 monotone Boolean functions on three actions.
- An AND of two skills has marginal zero for the second skill at the empty set and one after the first. A pointwise worst case can do this even with modular components. The minimum of $\mathbf1\{A\in S\}$ and $\mathbf1\{B\in S\}$ is their AND. Robustifying the objective and checking submodularity for each law are different operations.

For fixed $p$, if $R$ is nonempty, the sharp TV lower interaction moves probability first from $U$ to $R$ and then from neutral classes to $R$. For $u=p(U),v=p(R)$ the value is
$u-v-2\min(\rho,u)-\min((\rho-u)_+,1-u-v)$.
Consequently an initial strict complement survives *all* shifts precisely for $\rho<(u-v)/2$ when $u>v$. If $R$ is empty but a neutral class exists, the value is $(u-\rho)_+$. If all classes unlock, it stays one. Section 4 handles uncertain $p$.

### Observed outcomes and adaptive diminishing returns

The preceding conditional-mean test does not govern each realized branch. At a fixed history let $\ell_i$ be the probability of one outcome of $a$, let $g_i$ be the old marginal of $b$ and $h_i$ its marginal after that outcome. For a parent belief $q$ with $s=q\cdot\ell>0$, the branch change is

$$
R(q)=\frac{q\cdot(\ell h)}{s}-q\cdot g
=\frac{q\cdot[\ell(h-g)]+\operatorname{Cov}_q(\ell,g)}{s}.
$$

The covariance term isolates the information gained by observing the batch. Adaptive diminishing returns for all comparable histories holds iff every reachable one-step branch has $R(q)\le0$, assuming feasible extensions can be linked by such edges. This follows by telescoping *on each branch*.

**Two-vertex test.** For a polytope $Q=\operatorname{conv}(V)$ of parent beliefs with $s>0$ throughout, there exists a branch increase above $c$ iff some segment between two vertices has

$$
N_c(q)=q\cdot(\ell h)-(q\cdot\ell)(q\cdot g+c)>0 .
$$

*Proof and dual.* Fix $s$. In mixture weights on vertices, maximize the linear functional $q\cdot(\ell h-sg)-sc$ subject to total weight one and likelihood $s$. There are two equality constraints, so an optimum has at most two positive weights. Equivalently the optimal value on that slice is

$$
\min_{\lambda\in\mathbb R}\left[
\lambda s+\max_{v\in V} v\cdot(\ell h-sg-\lambda\ell)-sc\right].
$$

This is the upper supporting line of the finite points at abscissae $v\cdot\ell$. Interpolating the two endpoints of the upper hull attains it. Finally maximize over attainable $s$. On each vertex segment $N_c$ is quadratic, so the exact sign test needs just the endpoints and an interior stationary point for a concave quadratic. A nonconvex union of possible belief polytopes requires separate tests on each component. Convexifying across mutually exclusive completions can change the answer.

**Counterexample to a vertex-only check.** Let $g=\ell=(3/4,1/4)$, $h=g-(1/16,1/16)$, with two possible classes. Batch $a$ gives utility $1/16$ and a noisy observation. Batch $b$ alone or both together give utility $g_i$ in class $i$. Every fixed-class interaction and the pre-observation expected change equal $-1/16$. Both pure beliefs show a decrease on the designated branch. At $q=(7/16,9/16)$ the signed numerator reaches $33/1024$ and the actual increase is $11/160$. This maximizes the numerator for threshold zero. It need not maximize the ratio.

### A complete conditional decision

The [sequential fixture](../../experiments/omega_sequential.py) has three classes. Codes 0, 100, 11 verify C, R, S. Code 101 may add another S or be rejected. The base laws are $(4,1,2)/7$ and $(4,1,3)/8$. Actions A, B, X, Y each cost two slots and supply `aa`, `bb`, `xy`, `zw`. C needs a and b, R needs either, S needs x and z. Select two distinct actions. AB maximizes weighted task success, XY maximizes the number of distinct primitives. In particular the marginal of B changes from $q_R$ to $q_C$ after A.

| Comparison | Class vector | First TV radius permitting a tie | Sharp minimum at $5/32$ |
|---|---|---:|---:|
| AB over XY | $(1,1,-1)$ | $1/8$ | $-1/16$ |
| Effect of A on B | $(1,-1,0)$ | $3/16$ | $1/16$ |
| Signal policy over XY | $(3/4,3/4,-1/4)$ | $3/8$ | $7/32$ |

For the last row **both sides** pay for the same two-slot initial observation, with likelihood $(1/4,1/4,3/4)$ for an S hint. Use XY on that hint and AB otherwise. All 36 deterministic mappings from two outcomes to six feasible pairs are checked under one common adverse law. This policy attains the largest worst-case advantage at $5/32$. At radius $1/32$, the conditional AB advantage ranges from $-10/29$ to $-2/169$ after a hint and from $22/35$ to $74/93$ otherwise. At $5/32$ A still increases the value of B for every admissible law, yet a fixed AB curriculum can lose to XY.

## 3. Sharp TV comparison at a known source

Write $\operatorname{TV}(p,q)=\frac12\|p-q\|_1$. Removing and adding the same mass costs at most $\rho(\max d-\min d)$ in expectation. Equality before saturation requires enough mass at the maximum and room at the minimum, or a constant payoff. Write $m=\min_i d_i$, sort in ascending order, and let $P_j$ be the cumulative probability through index $j$, $g_j=d_{j+1}-d_j$. For $0\le\rho\le1$ the sharp lower expectation is

$$
L_p(d,\rho)=m+\sum_{j<n}g_j(1-\rho-P_j)_+
=\max_{t\in\{d_i\}}\left[\sum_i p_i\min(d_i,t)-\rho(t-m)\right].
$$

*Primal proof.* Every deployment cumulative probability is at most $\min(1,P_j+\rho)$. Moving up to $\rho$ from the highest values to the first index attains these bounds simultaneously. Summation by parts gives the first expression.

*Dual proof.* Clipping $d$ from above at $t$ can only decrease deployment payoff. Apply the range bound to the clipped vector. The resulting lower line is tight at a cutoff separating removed and retained source mass. If all higher mass is removed use $t=m$. Piecewise linearity permits a data value as cutoff. The sharp upper bound is $-L_p(-d,\rho)$.

For $m\le0$ the first radius permitting nonpositive advantage is the maximum of zero and $\sum_i p_i\min(d_i,t)/(t-m)$ over $t>m$ in the data. This follows by requiring *all* dual lines to be nonpositive. If $m>0$ a reversal is impossible. A zero lower bound permits a tie.

## 4. Class intervals, unresolved programs and normalization

Let raw accepted masses obey $l_i\le x_i\le u_i$, $\sum(x_i-l_i)\le\epsilon$, with $L=\sum l_i>0$, $L+\epsilon\le1$, $H=\min(\sum u_i,L+\epsilon)$. The conditional source is $p=x/z$ with $z=\sum x_i$. Apply TV shift **after** conditioning. Treating raw mass as already normalized, or allocating $\epsilon$ independently to every class, loses this coupling. A conservative shortcut is to use the nominal law $l/L$ with radius $\min(1,\rho+\epsilon/(L+\epsilon))$, since extra mass mixes in a component of weight at most $\epsilon/(L+\epsilon)$.

**Sharp joint bound.** In the same sorted order write $L_j,U_j$ for cumulative lower and upper raw masses. Set $y=1/z$. Then the minimum over the continuous source set and its TV neighborhoods is

$$
\min_{1/H\le y\le1/L}\Phi(y),\qquad
\Phi(y)=m+\sum_{j<n} g_j\max\{0,\ 1-\rho-U_j y,\ (L-L_j)y-\rho\}.
$$

*Proof.* At fixed $z$, fill available increments in cheapest-first order. Every prefix simultaneously reaches its largest possible mass $\min(U_j,z-L+L_j)$. Substitute its normalized value into Section 3. The source and deployment constructions attain the expression. The remaining objective is convex piecewise affine. Interval endpoints and within-cut line intersections suffice.

**Dual certificate.** Let the three affine functions for cut $j$ have coefficients $(a_{jk},b_{jk})$ in slope-intercept order. Choose simplex weights $\lambda_{jk}$ independently per cut. Put $A=\sum g_j\lambda_{jk}a_{jk}$ and $B=m+\sum g_j\lambda_{jk}b_{jk}$ with sums over both indices. The dual is

$$
\max_{\lambda_j\in\Delta_3}\left[B+\min(A/H,A/L)\right].
$$

Every such line minorizes $\Phi$. At an interior optimizer mix the extreme active slopes to get slope zero. At the left endpoint choose a nonnegative active slope, at the right a nonpositive one. For a singleton interval choose any active slope. The line touches at the minimum and certifies equality. The checker verifies feasibility, payoff, simplex membership and the global minorant without searching for the optimizing point.

**Indivisible programs.** If each class can independently accept an integer number of equal atoms $\delta$ up to its cap, and the total increment budget is integral in those units, fixed-total filling is attainable for each $z=L+k\delta\le H$. Convexity in $1/z$ leaves only the two feasible totals bracketing the continuous optimizer. This is an exact discrete certificate. For the reversal radius minimize the fixed-source cutoff radius over the greedy law for each total. The same greedy law works at every radius. Arbitrary unequal indivisible programs or correlated label constraints may leave only a relaxation. For a small general codebook one can enumerate actual completions and use Section 3 on each.

**Why the discrete check matters.** For $l=(1,1,1)/4$, $u=(1,2,1)/4$, $\epsilon=\delta=1/4$, $d=(0,1,3)$ and $\rho=2/7$, the relaxation attains $3/7$ at $z=7/8$. With a single pending program the only totals are $3/4$ and $1$, yielding a sharp lower bound of $13/28$.

## 5. Conditioning a policy on observations

Use one hidden deployment draw throughout a trajectory. For fixed policies, backward expectation within each class gives their terminal difference vector. Apply the bound once at the root. Choosing an independent worst distribution at each branch would enlarge the adversary's powers.

Given history likelihood $\ell_i$ and a positive lower bound on $q\cdot\ell$, the sharp conditional lower advantage is

$$
v_*=\min_q\frac{q\cdot(\ell d)}{q\cdot\ell}
=\sup\{v:\ \min_q q\cdot[\ell(d-v)]\ge0\}.
$$

For every $v$ this is the preceding support problem, with a dual witness on the transformed vector. The identity follows by multiplying by the positive denominator. Start at $\max d$, compute a minimizing witness, and replace $v$ by that witness's posterior ratio until the transformed minimum is zero. Each nonterminal step strictly decreases the upper bound. There are finitely many possible witness laws for these polytopes under the implemented ordering and breakpoint choices. If a history can be null, the implementation declines that conditional certificate. The realized change relative to a varying parent marginal requires the two-vertex test of Section 2.

All claims here are finite and conditional on the stated grammar, equivalence, prior set, likelihoods and response mechanism. There is no inference about the digits of a universal halting probability or about neural generalization.
