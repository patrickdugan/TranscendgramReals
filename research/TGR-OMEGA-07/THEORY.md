# TGR-OMEGA-07 · Reference uncertainty and minimax transfer

## 1. Model and order of play

There are 15 verified behaviors, ten primitives and five macros. Equality means agreement on all 11 input tiles. The two record layouts, 100 composition tests, fixed budgets and primitive comparator carry over from [OMEGA-06](../TGR-OMEGA-06/REPORT.md). Write $C_A$ for the distinct behaviors directly witnessed by curriculum $A$, and $z_A$ for its binary success vector on the 100 tests.

An admissible language $D$ gives each class a prefix length $K_D(i)$. Its **normalized** semantic law is

$$
p_D(i)=2^{-K_D(i)}\big/\sum_j 2^{-K_D(j)}.
$$

Each base in the [reference family](REPORT.md#uncertainty-model) permits independent integer edits from $-a$ to $b$ to every length. Each base has one common pad bit to accommodate the shortest permitted vector. All assignments fit the Kraft bound. The pad cancels on normalization. A single budget applies to all bases in a family. Put $\kappa=2^{a+b}$.

Let $\mathcal P=\operatorname{conv}\{p_D\}$. Let $K$ be the common continuation kernel from starting classes to complete tasks. Each task identifies its starting class. The allowed deployment set is

$$
\mathcal U_\rho=\{Q:\ Q\text{ is a task law},\
 \exists p\in\mathcal P,\ \operatorname{TV}(Q,pK)\le\rho\}.
$$

Choose the scoring prior $q$ **before** nature chooses the language mixture and deployment. The designer may compile any positive rational semantic prior. It need not itself be one of the uncertain sources. The score is $q(C_A)$. All maximizing curricula and all primitive comparator ties count against a public guarantee. Nature can choose its task law for the realized curriculum and comparator. The two selectors face the same law. Section 7 separately treats a hidden random draw.

## 2. A prior minimizing the largest coverage error

For any class event $E$, let $U(E)=\max_D p_D(E)$. With a base law giving $E$ mass $x$, the best recoding for this event assigns its members shortest lengths and the rest longest lengths. This gives $\kappa x/(1+(\kappa-1)x)$. Maximize over bases. Mixing cannot improve a linear event probability. A further TV shift raises the maximum to

$$
U_\rho(E)=\min(1,U(E)+\rho)
$$

for nonempty $E$, and zero for the empty set. To attain it, move available probability from tasks starting outside $E$ to tasks starting inside. The continuation kernel preserves all class event probabilities before the shift. If $Q_C$ denotes the start marginal, then

$$
R_\rho(q)=\sup_{Q\in\mathcal U_\rho}\operatorname{TV}(Q_C,q)
=\max_E [U_\rho(E)-q(E)].
$$

Complements include negative errors. This loss protects **every** semantic event, including those a particular record budget cannot witness. It also implies a $2R_\rho(q)$ upper bound on normalized coverage regret against a selector knowing the start marginal. Apply the error bound once to each curriculum and use optimality under $q$.

**Exact minimax solution.** Bases are uniform within the primitive and macro blocks. The family allows every within-block permutation, even though record incidence need not be symmetric. Convexity of $R_\rho$ permits averaging any prior over that group without increasing error. Write $t$ for total macro probability. The averaged prior assigns $(1-t)/10$ per primitive and $t/5$ per macro. For an event with $i$ primitives and $j$ macros, define

$$
c_{ij}=U_\rho(i,j)-i/10,\qquad d_{ij}=i/10-j/5.
$$

The minimax radius is the minimum on $[0,1]$ of the largest of 66 lines $c_{ij}+d_{ij}t$. A horizontal line, or a convex combination of two lines with opposite slopes that cancels their slopes, gives a lower bound independent of $t$. The solver takes the strongest such certificate and intersects all inequalities at that proposed radius. It verifies an attaining value of $t$, taking the midpoint if an interval remains. These paired bounds certify the answer against **all** priors. For a nonsymmetric $q$ the exact error at each $(i,j)$ uses its $i$ smallest primitive and $j$ smallest macro weights.

For the three unedited direct references the total macro probabilities run from $2/3$ to $8/9$. Equalizing their errors gives $t=7/9$ and radius $1/9$. The prior has primitive mass $1/45$ and macro mass $7/45$. For every family tested at $\rho=1/64$ the center remains optimal and $R_\rho^*=R_0^*+\rho$. This follows by checking the shifted upper events and matching dual bounds. At $\rho=1$ the adversary can concentrate on any class, giving the uniform minimizer and radius $14/15$.

## 3. Exact prefix implementation

Let $q_i=n_i/D$ using the common denominator $D$ and choose $k=\lceil\log_2 D\rceil$. For each set bit $j$ of $n_i$, allocate a permanent semantic prefix of length $k-j$ to class $i$. Their total Kraft mass is $D/2^k\le1$. Canonical code assignment in increasing length order realizes these words. The raw measure is

$$
\Omega_q(S)=\frac{D}{2^k}\sum_{i\in C_S} q_i .
$$

Normalize before comparing coverage across codebooks. The common raw scale does not change maximizers. This representation uses one or more fixed roots per behavior. They encode the numerator and are independent of the available implementations. Under each root allocate a complete conditional prefix tree over the live implementations as in [OMEGA-06](../TGR-OMEGA-06/THEORY.md#2-a-prefix-code-on-the-quotient-by-behavior). The mass of the tree equals that root's mass for every positive implementation count. Multiple roots can dispatch to the same verified table. Live multiplicity, unequal lengths and removal of the shortest live program therefore have no effect while every class survives. Repeating a source in the uncertainty family also leaves both games unchanged.

## 4. Exact worst transfer for a fixed pair

For $A$ and primitive comparator $B$ put $d=z_A-z_B$. Given a nominal law $pK$, write $w$ for its probability of $d=1$ and $\ell$ for its probability of $d=-1$. When a losing task exists, the inner worst gap after TV shift is

$$
h_\rho(w,\ell)=\max\{-1,\ w-\ell-2\rho,\ -\ell-\rho\}.
$$

The lower bounds are the payoff floor, the range inequality, and the loss probability bound. Moving probability from wins to a loss first, then from neutral tasks, attains their maximum. If losses are absent, a neutral task exists in this experiment and the value is $\max(0,w-\rho)$.

**A mixture can improve nature's response.** The feasible $(w,\ell)$ pairs form the convex hull of the individual language points. Applying the TV shift after pooling requires minimizing $h_\rho$ on this hull. The necessary supporting linear objectives are $t w-\ell$ with $0\le t\le1$. In particular the worst gap is

$$
H_{AB}(\rho)=
\max\left\{-1,\ \max_{0\le t\le1}
\left[\min_D(t w_D-\ell_D)-(1+t)\rho\right]\right\}
$$

when losses exist. Every displayed term is a lower bound obtained by mixing the two nonconstant bounds. The next argument constructs equality directly.

**Two-language attainment.** Trace the upper boundary from a minimizer of $w-\ell$ to a maximizer of $\ell$ in increasing $w$. At each chord use its slope $t$ to minimize $tw-\ell$. If a point lies strictly above the chord, insert the exposed point and recurse. It lies strictly between the endpoints in $w$ by the supporting inequalities at the existing endpoints. Otherwise the chord is supporting. There are finitely many recodings, and only slopes in $[0,1]$ are needed.

* Before the first win mass, use the first point and slope 1.
* Between neighboring points $x,y$, choose the weight of $y$ to be $(\rho-w_x)/(w_y-w_x)$. The mixed win mass is exactly $\rho$. Moving all wins to a losing task attains $-\ell_{\rm mix}-\rho$. The chord slope supplies the matching lower bound.
* Beyond the last win mass use the last point and slope zero, then the floor at saturation.

Coincident endpoints require just one source. If there are no losses, the minimum win mass alone suffices. This proves sharpness for all radii, with at most two recoded languages per adverse comparison.

**Exact support search.** The continuation probabilities give integer win and loss numerators $u_i,v_i$ in units of $1/32$ conditional on starting class $i$. Let $x_i$ be the unnormalized recoded class masses in common integer units. For slope $t$, minimize

$$
\frac{\sum_i x_i(t u_i-v_i)}{32\sum_i x_i}.
$$

At proposed unscaled value $y$, minimize the linear expression $\sum_i x_i(tu_i-v_i-y)$ by taking the largest allowed mass on negative coefficients and the smallest elsewhere. Every such corner is a feasible prefix code. Starting at the largest coefficient $tu_i-v_i$, replace $y$ by the resulting unscaled ratio until equality. Strict descent through finitely many corner ratios proves termination and the final zero certifies optimality. The tests verify supporting inequalities using independent integer cross products. No search grid or floating point tolerance enters the result.

## 5. Optimizing the public prior for transfer

Let $\mathcal B$ be the primitive optima and $\mathcal A(q)$ the maximizers of $q(C_A)$. Define

$$
V_\rho(q)=\min_{A\in\mathcal A(q)}\min_{B\in\mathcal B}H_{AB}(\rho),
\qquad V_\rho^*=\sup_{q>0,\ \sum q_i=1} V_\rho(q).
$$

**Finite reduction.** Let $\mathcal M$ contain the inclusion-maximal feasible class sets. Then

$$
V_\rho^*=\max_{C_A\in\mathcal M}\min_{B\in\mathcal B} H_{AB}(\rho).
$$

Positive weights rule out strict subsets of a feasible support. Conversely assign weight 16 to every class in a desired maximal support and 1 elsewhere, then normalize. A different support misses at least one favored class and cannot compensate from the remaining 15 classes. Duplicate supports solve identical tasks. This constructs a finite prefix prior attaining the upper bound. The reduction permits **designed** priors. Constraining the designer to a single original reference would give a different game.

There are 1,365 individual supports and 86 distinct maximal ring supports. For a fixed pair the sorted lists of $(u_i,v_i)$ in each class block completely determine its adverse curve, since nature can permute recodings inside either block. For a curriculum, take the set of these signatures across primitive optima. Equal sets give identical minima. This gives 24 individual and 17 ring groups of maximal choices. Actual identities are retained to reconstruct every witness.

All curves are piecewise affine on $[0,1]$. To combine two by a pointwise minimum or maximum, split at their breakpoints and any crossing of the active lines. On each open piece one midpoint determines the ordering, and continuity covers both endpoints. The checker compares the resulting minimax envelope with a single proposed prior at the union of their breakpoints. Equality there implies equality **for the full continuum**. The value is a public deterministic guarantee, including adverse ties.

## 6. A shared prior for both layouts

For each direct-only family let $p$ and $m$ be the center weights of an individual primitive and macro. Give $L_0$ and $C_0$ the common weight $(m+p)/2$ and keep the others fixed. In these cases $m>3p$. The four macros $C_1,\ldots,C_4$ win the individual layout. The ring selects $L_0,R_0$ and the two disjoint edges covering those four macros. These primitives assemble $C_0$ for transfer even though only directly witnessed classes count for acquisition.

The movement in TV from the center is $\delta=(m-p)/2$. It is minimal for giving this ring support a score lead of at least $p$ over the all-macro competitor. The initial difference is $2p-m$ and moving mass $\delta$ can increase it by at most $2\delta$. Moving precisely that amount from $C_0$ to $L_0$ attains the bound. Enumeration checks the other competitors. This distance result concerns the specified score margin. The modified prior has a larger worst coverage error.

For the broad families the constructive weights are 4 on $L_0,L_1,L_2$, 3 on $L_3$ and 1 elsewhere, normalized by their sum. They expose four same-row primitives individually and the first three primitive records on the ring. This is one attaining construction among potentially many. In all seven families the two-layout prior is verified against the full upper envelope from Section 5. Its transfer optimality relies on the declared benchmark, including record incidence and continuation law.

## 7. A private randomized selector

Here the adversary sees the policy but must choose its comparator and deployment **before** seeing a private draw. The individual specialist family has base ratios 8 and 16, with ±1 bit per semantic length. Draw uniformly among the five four-macro choices. This is a randomized tie rule for the coverage center. It keeps the same record budget on every draw.

For each two-macro task the policy succeeds with probability $3/5$, since three possible omitted columns are outside the pair. It scores zero elsewhere. Against any primitive comparator the payoff range is at most $8/5$. Conditional on a macro start the policy scores $9/20$. A comparator's conditional score is at most $1/4$, since four primitives assemble at most two macros and at most two isolated tails per assembled column. On primitive starts the difference is nonpositive. After centering at $3/40$, all macro coefficients are positive and primitive coefficients negative. The adverse corner therefore raises all primitive weights to one and lowers all macros to two in common units. The resulting minimum advantage is $3/40$ against four same-row primitives. The checker verifies all 210 comparisons. Mixing preserves this bound. Thus $3/40-8\rho/5$ is guaranteed.

For the converse let nature use this adverse 8:1 recoding, then choose uniformly among the ten same-row primitive optima. For each comparator move $\rho$ uniformly from the 20 two-macro tasks to its twelve same-row wins. Each response is feasible through $\rho=3/64$. On average the gain of any curriculum with $Y$ same-row and $X$ two-macro successes is $\rho(Y/40-X/20)$. The comparator scores $3/20+\rho$. For all 1,365 curricula the average advantage is at most $3/40-8\rho/5$ at both endpoints of $[0,3/64]$, as checked by exact table scores. Affinity gives the bound throughout. Every randomized policy is bounded by the same average, so some admissible response attains at most that value.

Consequently the exact private minimax value on this interval is $3/40-8\rho/5$, with first nonpositive radius $3/64$. Larger uncertainty sets retain the tie witness. No full private-policy curve beyond the crossing is asserted.
