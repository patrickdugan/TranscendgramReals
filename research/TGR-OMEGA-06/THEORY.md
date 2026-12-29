# TGR-OMEGA-06 · An invariant finite prefix measure

## 1. Why a separate semantic code is needed

Let $P_c$ be the nonempty set of currently verified programs implementing a behavior $c$. We require invariance under adding or deleting **any** equivalent implementation, including a unique shortest one, as long as every class remains represented. All comparisons hold the verification rule and class universe fixed.

**Identification limit.** A weight depending only on the current multiset of lengths and invariant under all such edits is constant on nonempty inventories. For singleton lengths $j,k$ the chain $\{j\}\to\{j,k\}\to\{k\}$ forces equal weights. Delete all but one member to cover any finite multiset. With Kraft constraints the same conclusion holds along any connected component of feasible edits. For instance two positive-length singleton codes can coexist on opposite first bits when no other words are required. More generally if the entire pool fits, every nonempty subinventory of a class is connected. The same argument applies to a normalized prior by holding other classes fixed and considering probability ratios.

Thus a nonuniform invariant prior must obtain its class preferences elsewhere. They can come from the behavior itself or a fixed language for describing behaviors. The live minimum length gives a useful weaker rule. Among class-local rules agreeing with $2^{-j}$ on singletons, invariance to adding programs at least as long as the current shortest forces $2^{-\min |p|}$. It does not cover arbitrary shorter additions or shortest deletions.

## 2. A prefix code on the quotient by behavior

The verifier executes the program on every input tile and identifies $c$ by its output table. Fix an independent, finite, verified reference language $D$. For each class pick its shortest reference description, breaking ties lexicographically. Denote this codeword by $q_D(c)$ and its length by $K_D(c)$. A directly specified prefix code on tables also suffices. The table identifiers and the chosen codebook are frozen before editing the live inventory.

For the set $C(S)$ of directly witnessed behaviors define

$$
m_c=2^{-K_D(c)},\qquad
\Omega_D^{\mathrm{sem}}(S)=\sum_{c\in C(S)}m_c,\qquad
\pi_D(c)=m_c/\sum_jm_j .
$$

Only one reference word per class is used, so the words remain prefix-free and $\sum_c m_c\le1$. A class can lose **every original implementation** and retain its prior provided an equivalent implementation survives. The reference words need not be executable in the live language. Their role is to code verified behaviors. Republishing a new reference is a separate operation.

**Realization on programs.** Order the $n$ live members of $P_c$ by length and bit string. Assign suffix $1^j0$ for ranks $0\le j<n-1$ and $1^{n-1}$ to the last member. A singleton gets the empty suffix. The compiled program code is $q_D(c)$ followed by its suffix. Decoding first identifies the table, then the rank in the declared live inventory. For each class the suffix weights satisfy

$$
\sum_{j=0}^{n-2}2^{-j-1}+2^{-(n-1)}=1.
$$

The codes are prefix-free within classes by construction and across classes by the reference code. The new program language therefore assigns **exactly** $m_c$ to each fiber of the behavior map. This earns the same result as summing the compiled program probabilities. Every program has positive dyadic weight. Any complete finite conditional prefix tree works. Individual probabilities and bit strings can change.

**Consequences.** Raw coverage, normalized probabilities, all Ω optima, and the transfer law induced by $\pi_D$ are unchanged by live edits. Overhead on live syntax alone contributes zero distortion. Coverage remains monotone submodular under dataset union since adding a record gains precisely the mass of its newly witnessed classes. The implementation rejects an empty class or an incorrect execution table. It does not silently redistribute a missing class's weight.

## 3. Bounded semantic recoding

Let $D'$ be a new semantic language. Suppose each old description has an equivalent new one at cost at most $b$ extra bits, and conversely each new one has an old one at cost at most $a$ extra bits. It suffices to translate one shortest description per class each way. Applying both inequalities to the respective minima gives

$$
-a\le K_{D'}(c)-K_D(c)\le b,\qquad
L m_c\le x_c\le U m_c,\qquad
L=2^{-b},\quad U=2^a,\quad \kappa=2^{a+b}.
$$

Here $x_c$ is the new semantic weight. No injectivity or bounded number of equivalent programs is required. A one-way translator supplies only its own inequality. A bound on the lengths of whole compiled programs need not bound the semantic header separately if suffix lengths may also change.

For exclusive class sets $E=C(A)\setminus C(B)$ and $F=C(B)\setminus C(A)$, shared terms cancel and

$$
L m(E)-U m(F)\le\Omega_{D'}^{\mathrm{sem}}(A)-\Omega_{D'}^{\mathrm{sem}}(B)
\le U m(E)-L m(F).
$$

The adverse endpoint is sharp whenever the corresponding length assignment fits the Kraft capacity. Then $m(E)>\kappa m(F)$ is necessary and sufficient for strict preference across all allowed recodings. In the experiments every assignment fits, including simultaneously shortening all semantic words by one bit. Canonical assignment in increasing length order realizes every such vector.

**Sharp TV distortion.** For any event of reference probability $t$, raise its weights to the upper endpoints and lower the complement to the lower endpoints. Its probability is then $\kappa t/(1+(\kappa-1)t)$. Thus

$$
\operatorname{TV}(\pi_D,\pi_{D'})\le
\max_{0\le t\le1}\left(\frac{\kappa t}{1+(\kappa-1)t}-t\right)
=\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}.
$$

For $\kappa>1$ the maximizing $t$ is $1/(1+\sqrt\kappa)$. Equality holds at $\kappa=4$ in the 4:1 code, where an event of mass $1/3$ exists. The 8:1 code has no such event. Enumerating all 66 counts of included primitives and macros gives the exact maximum $1683/5050$. These count pairs exhaust events by symmetry. Every complete task identifies its starting class, so the shared continuation kernel preserves this TV distance exactly. A further shift by $\rho$ gives a distance from the original law at most the sum capped at one. The minimization below also accounts for changes of selected curricula.

## 4. Sharp transfer for every radius

A candidate consists of a semantic code, one allowed Ω optimum and one primitive optimum. Use the [deployment conventions](REPORT.md#deployment-and-recoding) for the candidate's nominal task law $P$. For a task $j$, $d_j$ is the difference of the two binary table-composition successes. Write $w=P(d=1)$, $\ell=P(d=-1)$, $g=w-\ell$.

**One candidate.** If there is a losing task, the exact worst value over $\operatorname{TV}(P,Q)\le\rho$ is

$$
h_{g,\ell}(\rho)=\max\{-1,\ g-2\rho,\ -\ell-\rho\}.
$$

The three lower bounds follow from the payoff floor, its range two, and the fact that loss probability can increase by at most $\rho$. Attain them by moving winning mass to a loss first, then neutral mass. The slope changes at $w$ and $1-\ell$. If the minimum payoff is zero or one, use the general formula

$$
\max_{t\in\{d_j\}}\left[\mathbb E_P \min(d,t)-\rho(t-\min_j d_j)\right].
$$

Clipping above $t$ gives the lower bound and greedy transfer to a minimum-payoff task attains it. In the separated cases every pair has both signs. At the individual tie boundary a globally negative candidate already exists at zero shift in the reselected comparisons, so pairs without losses cannot lower the envelope.

**All candidates.** Minimize over allowed codes and *all* optimal choices before reporting a bound. Discard any point with no smaller gap and no larger loss probability than another point. Sort the remaining distinct pairs by increasing $g_i$. Their $\ell_i$ strictly increase as well. The exact minimizing point switches from $i$ to $i+1$ at

$$
s_i=g_{i+1}+\ell_i .
$$

Indeed $w_i<s_i<w_{i+1}$. The first point is on its slope $-1$ line and the next is on its slope $-2$ line at the crossing. Before the crossing the first gives the smaller value, afterwards the second does. These switches occur in increasing order. Applying the common floor $-1$ commutes with taking a minimum. Hence sequential comparison with neighbors proves the entire lower envelope, including equality at the switches and saturation at $1-\ell_{\rm last}$. A saved row gives its interval, the winning and losing masses, the bit changes and the actual curriculum pair.

Put $G=\min_i g_i$. For positive $G$ the universal strict advantage holds **exactly when $G>2\rho$** for these experiments. The range inequality proves sufficiency. The first candidate has at least $G$ winning mass and a losing task. Moving $G/2$ of the former reaches a tie. When $G\le0$ strict advantage already fails at the center. At larger radii simply continuing the slope $-2$ can yield an unattainable bound.

## 5. Computing the envelope without sampling languages

For each of the 15 starting classes, the conditional probabilities of a winning or losing task have denominator 32 at continuation probability $3/4$. Use their integer numerators $u_i,v_i$ and integer units $x_i$ proportional to prefix mass. A candidate gives

$$
w=\frac{\sum x_i u_i}{32\sum x_i},\qquad
\ell=\frac{\sum x_i v_i}{32\sum x_i}.
$$

The solver uses the actual held-out truth-table masks to compute these coefficients. Each changed length has all integer values in $[-a,b]$ available. The following finite reductions preserve the exact minimum.

1. With fixed workload, the center never changes. For each curriculum, raising its covered masses and lowering the rest maximizes all selection margins simultaneously. This tests whether it can be an optimum and gives an attaining code. Frozen selection instead permits any code for each original optimum.
2. For individual records with every macro heavier than every primitive, the winner covers four macros and omits a lightest one. At equality of the lightest possible macro and heaviest possible primitive, any winner containing a primitive must put every selected primitive and every omitted macro at that common weight. The remaining coordinates are free. Enumerate and combine their attainable triples of total mass, winning mass and losing mass. This covers ties with zero wins as well.
3. In the ring a pair of disjoint edges can cover any four of the five macros. When twice the smallest macro beats the largest primitive, replacing one of two or more primitive records by an additional disjoint edge improves coverage. A winner covers all five macros, or four heaviest macros plus a maximum-weight left primitive and the shared right hub. The latter wins iff that left weight plus the hub is at least the omitted macro weight. The all-macro choice wins under the reverse weak inequality. Enumerate the five macro weights, then the left maximum and hub when needed. This imposes exactly the allowed primitive ranges.
4. In the separated phases Ω wins no primitive-start tasks. At fixed macro weights and total primitive mass, keeping only the largest primitive loss numerator decreases $g$ and increases $\ell$ simultaneously. A dynamic program adds one coordinate at a time, keeping this maximum and its witness for each attainable sum. It applies within each allowed primitive range before combining results. Repeated signatures have identical outcomes because the same start coefficients and constraints are used, or because a coordinate permutation preserves type, selection and both coefficients.
5. Compute the nondominated set and switches of Section 4. Every retained code is materialized, compiled against the unequal-length pool and checked for optimality and exact task payoffs. The independent binary sweep enumerates all $2^{15}$ length vectors per layout for the 4:1 one-bit extension experiment and scores each possible winner against every primitive optimum.

## 6. Closed-form boundary in the tested phases

Write $\lambda$ for the original macro-to-primitive semantic weight ratio, uniform within each family, and $r=\lambda/2^{a+b}$. For the coupled comparison the [OMEGA-04 phase proof](../TGR-OMEGA-04/THEORY.md#5-closed-phase-boundary-for-the-two-layouts) now applies to the semantic headers. Every legal vector can be combined with **every** nonempty inventory by the complete conditional construction. Thus the sharp margin, when the displayed expression is nonnegative, $r\le16$ and the adverse header assignment fits, is

$$
G=\frac{1}{20(2+r)}
\begin{cases}
9r-\max(12,4+2r)&\text{individual},\quad r>1,\\
19r/2-6&\text{ring},\quad 1/2<r\le2,\\
59r/4-6&\text{ring},\quad r>2.
\end{cases}
$$

The lower bound uses only primitive masses at most one and macro masses at least $r$ after common rescaling, together with the optimizer constraints in Section 5. The code shortening every primitive header by $a$ and extending every macro header by $b$ attains equality. Arbitrary equivalent implementations consume no extra semantic capacity. At TV $1/64$ the strict cutoffs are $r>106/67$ and $r>58/71$, respectively, in those phases. The all-tie 4:1 individual case under ±1 bit lies outside the formula and is solved discretely.
