# Semantic codes and the shared-header limit

[Experiment](REPORT.md) · [Certified arithmetic](../../experiments/tgr14_languages.py) · [Sequential comparison](../../experiments/tgr14.py)

## 1. The header theorem

Consider a finite nonempty prefix-free set of verified binary descriptions. Each program has a fixed semantic class. Choose fixed positive aggregation coefficients, for example one per distinct code for sums, or the reciprocal of the number of distinct implementations of that class for means. Use the same coefficients for Ω and ζ. Normalize once over classes to obtain $P,Q$. These are conditional finite distributions in the [OMEGA-13 convention](../TGR-OMEGA-13/THEORY.md#1-normalization-and-aliases).

Write each word as a common $h$-bit header $H$ followed by $w$, and define
$$
m=2^h+\operatorname{value}(H),\qquad x_w=2^{-|w|}\operatorname{value}(w).
$$
With empty words assigned value zero,
$$
\omega(Hw)=2^{-h-|w|},\qquad
z(Hw)=\frac{2^{-|w|}}{m+x_w}.
$$
The Ω distribution is unchanged by prepending $H$. The ζ distribution multiplies each Ω class weight by its within-class Ω-weighted mean of $1/(m+x_w)$ before renormalizing. In particular, write $Q_i=P_i r_i/E_P r$ and $D=\max_i r_i/\min_i r_i$. Then
$$
D\le\frac{m+x_{\max}}{m+x_{\min}}\le\frac{m+1-2^{-L}}m<1+\frac1m
$$
when suffixes have length at most $L$. The first inequality becomes equality for pure extreme classes. The finite length ratio is attained by the two extreme length-$L$ words for $L>0$.

For any event $E$ with $s=P(E)$,
$$
\frac{s}{s+D(1-s)}\le Q(E)\le\frac{Ds}{1-s+Ds}.
$$
This follows by conditioning on the two sides and putting the largest and smallest multipliers on opposite sides. Equality away from trivial events requires the corresponding constant endpoint multipliers. Consequently, putting $f_D(s)=(D-1)s(1-s)/(1+(D-1)s)$,
$$
\operatorname{TV}(P,Q)\le\max_E f_D(P(E))
\le\frac{\sqrt D-1}{\sqrt D+1}
<(\sqrt{m+1}-\sqrt m)^2.
$$
The first maximum is **exact** when multipliers are freely selectable in a box of ratio $D$ on fixed atoms. It need not be attainable on a particular code tree. The continuous maximum is at $s_*=1/(1+\sqrt D)$ for $D>1$, by differentiation. For $D=1$ the distance is zero.

The last expression is the **sharp supremum at fixed header**. Use many distinct equal-length suffixes near zero and near one, each its own class. Let the number of words tend to infinity while remaining negligible compared with the number of possible suffixes. Take the proportion in the low cluster to tend to $s_*$ for $D=1+1/m$. The conditional multipliers approach the two endpoints, proving sharpness even for a prefix-free dictionary. At fixed $h$ the worst header is all zeros. Its bound is asymptotic to $2^{-h}/4$. No encoding confined to the suffix can maintain a positive TV separation uniformly in $h$.

**Concentration.** If the largest Ω atom has mass $p$, every event either misses it or contains it. When $1-p\le s_*$, the sharper bound is $f_D(1-p)$. Indeed, the two attainable ranges end at $1-p$ and start at $p$. Monotonicity about the optimum and $f_D(p)\le f_D(1-p)$ prove the bound. The whole tail is an event, so the stated value is sharp in the free box. This explains why moving information forward may do little if lengths already concentrate the prior.

**Leading term.** Let $\mu_i$ be the within-class Ω-weighted mean of $x$ and $\mu=\sum P_i\mu_i$. The identity $m/(m+x)=1-x/m+x^2/[m(m+x)]$ gives
$$
\lim_{m\to\infty}m\,\operatorname{TV}(P,Q)=\tfrac12\sum_iP_i|\mu_i-\mu|.
$$
This follows by dividing by the average multiplier and taking the finite sum. A shared header can suppress even the first-order effect if all class means agree.

## 2. Which description is being measured?

There are two coherent choices. If the object is the entire serialized message, its ζ measure obeys the header theorem. If a fixed protocol and dictionary are known side information, remove the declared common header and evaluate the prefix-free suffix language. Removing a common prefix preserves prefix-freeness in both directions. This conditional semantic measure equals the zero-header experiment exactly, for every header. It is a different reference language. Merely conditioning the original wire probabilities on receipt of the same header does not undo $m$.

The tag control sends a fixed-width semantic identifier either before or after the same framed payload. Both codes are prefix-free and keep Ω identical after normalization. For a frame of length $l$ and fractional value $x$, appending a tag of fractional value $y$ changes $x$ to $x+2^{-l}y$. This decreases $1/(1+x)$ by less than $2^{-l}$. Prepending a $b$-bit tag of integer value $v$ changes the factor $r=1/(1+x)$ to
$$
\frac{2^b r}{1+(2^b+v-1)r}.
$$
This increasing transformation lets the checker propagate the pinned 96-bit intervals without recovering any prompt text. For class means it deduplicates frames, adds integer-weighted lower and upper endpoints and divides by the opposite total endpoint. The TV enclosure sums the minimum and maximum possible absolute deviations from Ω and halves them. Every ζ rank comparison and rounding cell is verified separately. An overlapping rank interval or an ambiguous rounding cell aborts the run.

## 3. Selection can survive probability collapse

For arbitrary classes, a strict preference $P_i>P_j$ reverses precisely when $r_j/r_i>P_i/P_j$. A ratio greater than $D$ is immune even to ties. This margin is sharp for free factors. For **one description per class** an additional discrete restriction applies. A shorter suffix has at least twice the Ω weight, whereas the multiplier ratio is strictly below two. It always wins under ζ. At equal length ζ strictly favors the smaller binary value, independent of the common header. Thus ζ refines Ω length ties in exactly the same order under every common header. Class means over several descriptions can have strict reversals.

Dense ranks number distinct increasing weights from zero and divide by the largest index, with a constant vector assigned zero. Suppose there are $n>1$ canonical words and $g>1$ distinct lengths. Index length groups from longest to shortest by $j=0,\ldots,g-1$. Let $b_j$ be the group size and $a_j$ the number of strictly longer words. Within the group, in order of increasing ζ weight, the scores are
$$
R_\Omega=\frac{j}{g-1},\qquad R_\zeta=\frac{a_j+k}{n-1},\quad 0\le k<b_j .
$$
The OMEGA-13 score $\min(R_\Omega,R_\zeta)$ differs from Ω alone for exactly
$$
\sum_j \min\{b_j,\max(0,\lceil j(n-1)/(g-1)-a_j\rceil)\}
$$
classes. This counts integers below each strict threshold. It vanishes exactly when every $a_j\ge j(n-1)/(g-1)$. For one length the minimum is always zero. Complementing the words permutes recipients within groups while preserving the count.

With fixed feedback, equal scores imply identical schedules by induction over waves, including all deterministic ties and budget repairs. Different scores may still give identical schedules. Under **any** common header, both pure ζ ranks and joint ranks for a canonical language give the same respective schedules as without the header. There can be no universal schedule-change bound tending to zero with TV for these rules. Even two equal-length words with opposite priority under deterministic tie-breaking suffice for a full one-slot replacement at arbitrarily small TV. The family experiment exhibits this effect under the inherited joint rule.

**Probability-sensitive control.** For $n$ classes use $s(p)=np/(1+np)$ rounded to the nearest multiple of $1/1024$, half upward. The exact unrounded score difference is
$$
|s(p)-s(q)|=\frac{n|p-q|}{(1+np)(1+nq)}.
$$
For each class, the two event endpoints in §1 landing in its original rounding cell is necessary and sufficient for that score to be constant over the free box, by monotonicity and attainability. For fixed codes the checker uses their own tighter bounds. Positive distance to every rounding boundary gives eventual equality of the scores as the header grows. A point exactly on a boundary can remain sensitive. This score and grid are diagnostic choices.

## 4. Sharp paired exposure bounds

Compare schedules A and B over four cumulative checkpoints and the same $U$ task roots. Let $a_i,b_i$ count checkpoints at or after first exposure to item $i$. Its root gets credit once any credited item on that root has appeared. The credit label is one for a joined positive decision. Each unjoined item has a single unknown binary label shared across schedules and repeats. Let $A_r,B_r$ be the maximum durations of known positives on root $r$, or zero when none exist.

For each root take the minimum and maximum over
$$
\{B_r-A_r\}\ \cup\
\{\max(B_r,b_i)-\max(A_r,a_i): i\text{ unknown on }r\}.
$$
Sum the corresponding extrema and divide by $4U$. These bounds are sharp for this partial-information model. For the largest difference, among any set of additional positives keep only one attaining the largest B duration, or none if the known positives suffice. This preserves the B contribution and cannot increase A. Interchange A and B for the minimum. Independent label completions across roots attain both endpoints. The interval describes this recorded-credit exposure metric only. It is neither a confidence interval nor a model outcome.
