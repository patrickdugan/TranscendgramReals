# When does one spacing beat another?

[Study](REPORT.md) · [Exact solver](../../experiments/tgr17_game.py) · [Calibration](../../experiments/tgr17_calibration.py) · [Tests](../../experiments/test_tgr17.py)

## 1. Arbitrary payoff intervals

Keep the [OMEGA-16 information convention](../TGR-OMEGA-16/THEORY.md). For one length group let $w_1\ge\cdots\ge w_n\ge0$ have mass $M>0$. Put $\mu=M/n$, $d_j=w_j-\mu$ and
$$
D_k=\sum_{j\le k}d_j,\qquad D_0=D_n=0,\qquad
T=\max_k D_k=\tfrac12\sum_j|d_j|.
$$
The curve is concave. $T$ measures variation from uniform in the group's original mass units. The controller publicly selects a distribution on permutations, nature chooses $u_i\in[l_i,h_i]\subseteq[0,1]$ and the private permutation is realized. The expectation relative to uniform is $x\cdot u$ for $x$ in the convex hull of permutations of $d$. The objective is maximin. A single $u$ grades the proposed and uniform allocations. The interval widths can differ and they need not have a common ordering.

For $s\in[0,1]$ define $a(s)=\#\{i:l_i>s\}$ and $b(s)=\#\{i:h_i>s\}$. Then the **sharp value** is
$$
\boxed{ V_D(l,h)=\int_0^1\min\{D_{a(s)},D_{b(s)}\}\,ds . }
$$
This is a finite sum over the interval endpoints. Independent length blocks add. If all weights are equal the value vanishes. Otherwise $V_D>0$ exactly when $\max_i l_i>\min_i h_i$.

**Upper certificate.** For fixed $u$, sorting both vectors together maximizes the pairing by pairwise exchange. The optimum equals $\int D_{\#\{u_i>s\}}ds$ by expanding each coordinate into its threshold indicators. Concavity puts the smallest candidate at $a$ or $b$. These minima can be realized simultaneously. Where $a<b$, the sign of $D_b-D_a$ is the sign of the average of $d_{a+1},\dots,d_b$. Both indices move left as $s$ increases, so this average cannot decrease. Choose $b$ at low thresholds and $a$ at high thresholds. Clipping one level at the switch into every interval realizes exactly those counts, with arbitrary choices at ties. This feasible payoff vector caps every policy at the displayed value.

**Lower certificate and construction.** For $0<t<T$, let $i(t)$ be the first index with $D_i\ge t$ and $j(t)$ the last with $D_j\ge t$. The set is contiguous. Both $a(s),b(s)$ are in the set precisely when
$$
h_{j(t)+1}^{\downarrow}\le s<l_{i(t)}^{\downarrow}
$$
up to boundary points. Thus the same value is $\int_0^T [l_{i(t)}^{\downarrow}-h_{j(t)+1}^{\downarrow}]_+dt$. The integrand before taking the positive part is nonincreasing. Use the positive segment only. For each increment $dt$ assign positive deviation to the $i(t)$-th largest lower bound and negative deviation to the $(n-j(t))$-th smallest upper bound. The sets of recipient classes are disjoint because the smallest used lower bound exceeds the largest used upper bound. A recipient cannot have its lower bound above its own upper bound.

If $H$ is the total used, the decreasing rearrangement of the resulting vector has cumulative sums $\min(D_k,H)$. It is feasible by the [prefix-sum characterization](../TGR-OMEGA-16/THEORY.md#3-exact-minimax-policy). Averaging positive assignments across tied lower bounds and negative assignments across tied upper bounds preserves feasibility and value. Nature minimizes the result at the lower bound on positive coordinates and the upper bound on negative ones. This attains the displayed integral. The implementation merges the two lists of increments and independently checks majorization, endpoint payoff and the sorted payoff against the upper witness. No LP approximation or random policy sampling is needed.

## 2. A sharp comparison between spacings

For two equal-mass vectors with curves $D,E$,
$$
\boxed{\sup_{[l,h]}(V_D-V_E)=\max_{0\le k\le n}(D_k-E_k).}
$$
Indeed, if $D_k\le E_k+c$ everywhere, the same inequality holds for each threshold minimum. Conversely use a known utility equal to one on $k$ classes and zero elsewhere. The values are exactly $D_k,E_k$. The reverse direction follows by swapping the curves. In particular, a spacing is at least as good on **every** box exactly when it majorizes its competitor. Crossing curves give counterexamples in both directions. Pointwise curve dominance gives strict improvement on a given box precisely when the two threshold minima differ on a set of positive length.

Under common-radius calibration, $l_i=\max(0,g_i-e)$ and $h_i=\min(1,g_i+e)$ for $0\le g_i\le1$, the exact supremum over signals is
$$
(1-2e)_+\max_k(D_k-E_k).
$$
Outside $[e,1-e]$ one endpoint count is zero or $n$ almost everywhere. The binary signal with $k$ ones attains the remaining width. The maxima add across independent length groups. For example the pinned ζ and linear spacings have both directional maxima strictly positive. Even with a positive common radius below one half, neither dominates the other.

## 3. Sharp extrema when concentration is controlled

**Only mass and TV fixed.** The largest possible curve is $U_0=0$ and $U_k=\min(T,(n-k)\mu)$ for $1\le k\le n$. Each bound follows from the TV budget and nonnegative weights on the tail. This concave curve is attainable by adding its successive differences to $\mu$. It maximizes the game on all boxes at once. For a peak at $r$, concavity forces
$$
D_k\ge T\min(k/r,(n-k)/(n-r)).
$$
The triangular curve is feasible exactly when $T\le(n-r)\mu$ for $1\le r<n$. Taking the minimum value of these triangles over feasible $r$ gives the sharp lower bound on a given box. The extremizers can include ties or zero weights. The receipt reports these mathematical limits independently of the six scheduled rules.

**Also fix endpoints and a maximizing index.** Write $A=w_1-\mu$, $B=\mu-w_n$ and require $D_r=T$ at a designated peak index. The sharp upper curve is
$$
U_k=\min(kA,T,(n-k)B).
$$
It obeys all constraints whenever the original sequence is feasible. The sharp lower curve linearly interpolates the original values at indices $0,1,r,n-1,n$, ignoring duplicate indices. Every feasible concave curve lies above these chords. Both boundary curves are concave, have feasible slopes and preserve the two endpoints, mass, TV and the specified peak. Their successive differences plus $\mu$ give the scheduled cap and chord controls.

A strictly decreasing positive ζ sequence that differs from the cap cannot be universally optimal even if competitors must be strictly decreasing and positive. Mix its weights with any positive fraction less than one of the cap. This retains strict decrease, positivity, both endpoints, TV and the specified peak, weakly improves all boxes and strictly improves at least one. For strict inequalities alone, the closed-envelope bounds apply as limits whenever the constraint set contains such a strict interior sequence. No comparison requires changing which classes have a given length.

## 4. Calibration on the finite ledger

The target for class $i$ is the fraction of its distinct **held-out task roots** with a recorded positive join in that class. The target is fixed before the split in the sense that every root's record indicator is already determined. An unjoined item lacks recorded credit. Actual missing utility is treated separately in the paired replay bounds. Replay anchors and classes absent in the held-out fold receive $[0,1]$. Their optimal deviation is zero.

Choose one simple random split of the distinct global task roots. A root occurring in several classes is always on the same side. Conditional on the calibration count $m$ in a class of $n$ roots, the calibration subset is uniform within that class. If there are $K$ recorded positives in the class and $X$ are sampled, then
$$
\Pr_K(X=x)=\binom Kx\binom{n-K}{m-x}/\binom nm .
$$
Retain integers $K$ with both inclusive tail probabilities at $x$ greater than $1/40480$. These form an interval by monotonicity in $K$ (couple by changing one negative to positive). Subtract $x$ and divide by $n-m$ for the held-out bounds. Inversion excludes the true $K$ in either tail with probability at most its tail allowance. A union bound over two tails, 506 task classes and two directions gives simultaneous coverage at least 95% under repeated random splitting, without assuming independence of classes or folds.

This is design-based calibration on the pinned population. It gives neither coverage for new tasks nor a probability model of neural learning. The simultaneous event protects every allocation evaluated on the same boxes. The planner uses a deterministic transformation of the expected deviation, followed by hard token floors, rotation and integer repairs. Its exposure outcome has its own sharp [paired missing-label bounds](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds). A class-mass minimax theorem does not order those nonlinear outcomes.
