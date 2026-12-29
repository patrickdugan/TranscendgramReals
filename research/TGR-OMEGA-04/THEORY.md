# TGR-OMEGA-04 · Robustness to a change of language

## 1. What is allowed to change?

Fix the finite verified programs, their semantic classes, record costs and the held-out task evaluator from [OMEGA-03](../TGR-OMEGA-03/THEORY.md). Every program halts and passes. A language is a binary prefix code on **the same programs**. Programs may be relabeled freely and each length may independently change by an integer in $[-a,b]$, subject to positive lengths and the Kraft capacity of one. We take $a$ below the shortest original length. A recoding preserves the entire execution trace. Different implementations of the same class may receive different edits.

Write $m_i$ for the original raw prefix mass of class $i$, $x_i$ for its recoded mass, $C_A$ for the set of classes directly witnessed by curriculum $A$, and $m(E)=\sum_{i\in E}m_i$. Define

$$
L=2^{-b},\quad U=2^a,\quad \kappa=U/L=2^{a+b}.
$$

Termwise summation gives $Lm_i\le x_i\le Um_i$. The bound also holds if two injective semantics-preserving translations exist, with forward overhead $b$ and reverse overhead $a$. The forward translation alone gives only the lower inequality. Our exact witness claims below use the fixed-program model.

For realization, sort target lengths in increasing order. Assign consecutive dyadic cells from zero at each depth, subdividing the unused cells when the depth increases. The occupied prefix always ends on a grid point of the next depth, so this succeeds exactly when the total mass fits. The checker then executes every recoded program.

## 2. Sharp selection tests

Ω maximizes $x(C_A)$. Primitive selection maximizes the count of distinct primitive classes. Both include every tie. For any two curricula with exclusive sets $E=C_A\setminus C_B$ and $F=C_B\setminus C_A$,

$$
L m(E)-U m(F)\ \le\ x(C_A)-x(C_B)\ \le\ U m(E)-L m(F).
$$

Shared classes cancel **before** applying the bound. Each endpoint is attained if its extremal assignments fit, with all unconstrained classes at their minima. In particular $m(E)>\kappa m(F)$ certifies strict preference under every recoding. With enough Kraft capacity this test is necessary too.

**Which curricula can ever be optimal?** For a fixed $A$, put $x_i=Um_i$ on $C_A$ and $x_i=Lm_i$ elsewhere. This single vector maximizes every difference against $B$ simultaneously. If $A$ loses there, no legal code can select it. Equivalently the least necessary distortion is

$$
\kappa_A=\max\left(1,\max_B
\frac{m(C_B\setminus C_A)}{m(C_A\setminus C_B)}\right),
$$

ignoring $0/0$ and taking positive mass over zero as infinity. This threshold is sharp when that vector fits. If it exceeds capacity, the checker seeks a smaller attainable vector and verifies optimality. It raises an error for any undecided case. All reported optimizer unions close exactly. For a fixed deployment center the worst nominal gap is therefore the minimum success over this union minus the maximum primitive success.

## 3. What normalization can change

Let $p_i=m_i/\sum m_j$ and $p'_i=x_i/\sum x_j$. For an event of original mass $t$, its recoded probability is at most $\kappa t/(1+(\kappa-1)t)$ by favoring this event and discounting its complement. Maximizing the excess over $t$ gives the sharp uniform bound

$$
\operatorname{TV}(p,p')\le
\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}.
$$

For $\kappa>1$ the maximizing mass is $1/(1+\sqrt{\kappa})$. The two lengths 2 and 1 interchanged give equality $1/3$ for $a=b=1$. In general, approximate the maximizing mass by dyadic counts and pad all words equally before applying endpoint edits to ensure capacity. Thus the constant is a supremum even with finite prefix codes.

A common continuation kernel cannot increase TV, by the triangle inequality applied to the mixture. A further shift of TV radius $\rho$ adds at most $\rho$ to this distance, capped at one. For a fixed pair of curricula with success difference in $[-1,1]$, twice that distance bounds the change in expected advantage. This distribution bound alone does not account for switching optimizers. The following joint test keeps that dependence.

## 4. Exact transfer under joint uncertainty

Let $K$ be the [task continuation law](REPORT.md#experiment), $D(x)=xK/\sum_i x_i$, $\mathcal O(x)$ the Ω optima and $\mathcal P$ the primitive optima. Let $d_j$ be $A$'s success indicator minus $B$'s on complete task $j$. The three comparisons use the following selector and nominal law for a **single** recoding $x$.

| Comparison | Allowed $A$ | Center $p$ |
|---|---|---|
| Fixed workload | $\mathcal O(x)$ | $D(m)$ |
| Coupled | $\mathcal O(x)$ | $D(x)$ |
| Frozen curriculum | $\mathcal O(m)$ | $D(x)$ |

For each row the sharp margin at any radius is

$$
H(\rho)=\min_{x\in\mathcal X,\ A\in\mathcal A(x),\ B\in\mathcal P}
\max_{t\in\{d_j\}}
\left[\sum_j p_j\min(d_j,t)-\rho(t-\min_j d_j)\right].
$$

Here $\mathcal X$ contains the legal recodings and $\mathcal A(x)$ is the row's set of allowed Ω optima. To prove the inner formula, clip each payoff above $t$. The clipped range costs at most $\rho(t-\min d)$ in expectation. For equality, drain the highest payoff tasks first into a minimum-payoff task. Stop when the budget runs out or all mass has minimum payoff. The last drained level gives equality, or use the minimum at saturation. This also covers constant payoffs.

Put $G=H(0)$. Always $H(\rho)\ge G-2\rho$. When $G>0$ and a minimizing pair has both signs, moving $G/2$ winning mass to losses reaches equality at zero. There is at least $G$ winning mass. This proves the **exact strict-transfer criterion** $G>2\rho$ for the positive cases in this study. A strict reversal is possible above that radius. If $G\le0$ the nominal center already defeats strict dominance. The witnesses verify the endpoint separately for every comparison.

For the additional sample at $1/64$, the linear bound may saturate. For each pair the three lines $-1$, $-p_{\rm loss}-\rho$ and $\mathbb E_p d-2\rho$ are lower bounds. Minimize each separately over the admissible region, then take their maximum for a lower bound on that pair. Skip pairs whose nominal lower bound minus $2\rho$ already cannot improve the incumbent. The checker accepts only when a common feasible code, pair and transport attain the global lower bound. No interchange of a minimum and maximum is assumed.

## 5. Closed phase boundary for the two layouts

Let $\lambda$ be original macro mass divided by primitive mass, uniform within each family. Set $r=\lambda/\kappa$. This is the smallest possible ratio of any macro to any primitive under the interval bounds. Suppose shortening every primitive by $a$ and lengthening every macro by $b$ fits. The continuation probability is $s=3/4$.

**Theorem.** For the coupled comparison in the following separated phases, when the displayed value is nonnegative and $r\le16$, the exact worst nominal gap over *all* allowed edits is

$$
G(r)=\frac{1}{20(2+r)}
\begin{cases}
9r-\max(12,4+2r) & \text{individual},\ r>1,\\
19r/2-6 & \text{ring},\ 1/2<r\le2,\\
59r/4-6 & \text{ring},\ r>2.
\end{cases}
$$

Within these phases the strict guarantee is $G(r)>2\rho$. When the expression is negative the endpoint code already disproves a positive guarantee. At zero shift the strict thresholds are $4/3$ and $12/19$ respectively. Equality fails. The limit $16$ is sufficient for the proof and all rows tested.

*Proof.* Scale class masses by the upper bound on one primitive. Each primitive then has mass at most one and each macro at least $r$. At the homogeneous endpoint $(1,\ldots,1,r,\ldots,r)$ the displayed result follows by [counting the three task panels](../TGR-OMEGA-03/THEORY.md#4-worst-transfer-over-all-ties). In particular four primitive records can specialize in same-row pairs or assemble two columns. The ring's mixed branch is worse at the tie $r=2$.

For individual records, only four macros can win, and the omitted macro has minimum mass. For the ring, replacing one of three primitive records by an edge gains at least $2r$ and costs at most one. With one edge and two primitive records we can do the same using a disjoint edge. Any adjacent pair of edges covering three columns is dominated by a pair covering those three and one more. Any four columns of a five-cycle can be covered by two disjoint edges. With three edges the best choice covers all five. Thus a winner either uses two disjoint edges plus one left and the shared right primitive, or covers all five macros. A mixed winner omits a lightest macro and uses a heaviest left primitive. It wins iff the omitted mass is at most that left mass plus the hub mass, so it requires $r\le2$.

Fix such a pair $A,B$, write $g=G(r)\ge0$, and let $c_i$ be the conditional expected difference given starting class $i$. It suffices to show $\sum_i x_i(c_i-g)\ge0$. Ω solves no same-row pairs, so increasing every primitive mass to one can only decrease this sum. We manipulate a lower bound for this pair without requiring intermediate weights to select it.

* For four selected macros, each selected start gives Ω at least $3s/4=9/16$. An individual primitive comparator can assemble at most two columns, giving at most $s/4+2(1-s)/8=1/4$ per start. The ring comparator can assemble at most one and gets at most $2(1-s)/8=1/16$. The selected coefficients $c_i-g$ are nonnegative since $g\le3/10$ for individual records and $g\le13/80$ on the mixed branch. Lower these four masses to the omitted mass $t\ge r$. At homogeneous $r$ the pair is optimal on the Ω side and its gap is at least $g$. The primitive terms are nonpositive, hence the sum of all five centered macro coefficients is nonnegative. Lowering their common mass from $t$ to $r$ certifies the desired inequality, even when the omitted coefficient is negative.
* For the all-macro ring each $c_i$ at a macro start is at least $s-1/16=11/16>23/36\ge g$. Reduce all macro masses to $r$. Its homogeneous margin is at least $g$ even where only the mixed branch wins, since $59r/4\ge19r/2$.

This proves the lower bound. The verified homogeneous endpoint attains it. For **fixed workload**, use the same branch conditions on $r$ and replace $r$ in the numerical value on each branch by $\lambda$. This follows from the possible winner types above, the homogeneous task counts and attainment by the endpoint. For a **frozen curriculum** the omitted macro need not be lightest. The same substitution fails.

**Whole-bit frontiers.** For the six power-of-two cases in the report let $\lambda=2^j$. For fixed and coupled comparisons the safe condition at both zero and $1/64$ TV is $a+b<j$ on individual records and $a+b\le j$ on the ring, along the extension-only and symmetric budget paths. Indeed the smallest safe $r$ is at least 2 or 1 respectively. The corresponding margins are at least $3/40$ or $7/120$, both above $2/64$. At the first failing allowance, spend $d=j$ or $j+1$ bits of total dispersion to reach $r=1$ or $1/2$. Use all extensions on macros for the directed path. For the symmetric path shorten primitives by $\lfloor d/2\rfloor$ and extend macros by $\lceil d/2\rceil$. These explicit codes fit and admit a shared primitive optimizer. Larger allowances contain the same witness.

## 6. Finite verification beyond the closed form

The program independently minimizes each conditional score $c\cdot x/\sum x_i$ over regions that contain every admissible language for that curriculum. It uses the following reductions.

1. For individual choices a common cutoff separates the four heaviest classes from the rest. For fixed cutoff the constraints are boxes. At proposed ratio $v$, minimize $(c-v)\cdot x$ term by term. As a function of cutoff the result is piecewise affine, so it suffices to test the clipped interval endpoints and every class endpoint inside it.
2. For a mixed ring choice enumerate the possible maximum left and hub weights. Each has one spelling. Constrain the chosen left to that maximum and the other lefts below or equal to it. The omitted macro ranges from its lower bound up to the smaller of its upper bound and the sum of the two primitives. Constrain the other macros to be at least as heavy. The sign test is affine in omitted mass, so both endpoints suffice. With all five covered, constrain every macro to be at least the left maximum plus the hub. The ring solver requires $2\min_i Lm_{\rm macro,i}>\max_j Um_{\rm primitive,j}$.
3. For frozen selections the full box suffices. Inside any box, choose the upper endpoint where $c_i<v$ and the lower elsewhere. Replace $v$ by the attained ratio, starting at $\max_i c_i$. Until equality the ratio strictly decreases through finitely many vertex values. At equality the sign test proves optimality. Caching permutes only coordinates with identical bounds across the entire family of boxes.

Ignoring Kraft and interior length discreteness in these lower bounds enlarges the adversary's choices. Every reported minimum is matched by a legal canonical code with exact table payoffs. Failure to realize a witness or close a bound stops the computation. These reductions need not close for arbitrary new grammars. The [runner](../../experiments/omega_language.py) also counts feasible length assignments by accumulating the Kraft sum in integer units one program at a time. Counts distinguish programs and ignore permutations of bit labels.
