# When do prefix mass and primitive coverage choose different curricula?

[Experiment and evidence](REPORT.md) · [Grammar](../../experiments/omega_grammar.py) · [Exact phase calculation](../../experiments/omega_phase.py)

## 1. A sharp selection boundary

Let $\mathcal F$ be a nonempty finite family of feasible datasets, fixed independently of the prior. For each $S$, let $P_S$ count distinct witnessed primitives and $M_S$ count distinct witnessed composite rules, called macros. The composite count may also be a fixed nonnegative weighted sum. A record witnesses the whole tables it explicitly supplies. Inferring a table by composing other tables is evaluated later.

If each primitive has verified raw mass $a>0$ and a macro has mass $a\lambda$ per weight unit, maximizing covered prefix mass is equivalent to maximizing $P_S+\lambda M_S$. Multiple programs with equal behavior contribute their combined mass once per covered class. Dividing by the total verified mass does not change maximizers.

Write $\mathcal P=\arg\max P_S$, $\mathcal O_\lambda=\arg\max(P_S+\lambda M_S)$, $P_*=\max P_S$ and $M_*=\max_{S\in\mathcal P} M_S$. Then

$$
\lambda_*=\min_{S:\ M_S>M_*}\frac{P_*-P_S}{M_S-M_*},
\qquad
\mathcal O_\lambda\cap\mathcal P=\varnothing
\quad\Longleftrightarrow\quad \lambda>\lambda_* .
$$

The minimum of an empty set is infinity. To prove the result, subtract the best primitive-optimal line $P_*+\lambda M_*$ from each candidate. At nonnegative ratios, candidates with $M_S\le M_*$ cannot strictly beat it. All other lines start strictly below it and first overtake it beyond their displayed crossing. At equality at least one common optimizer remains. At zero all primitive optima tie. Every further optimizer change lies at a crossing on the upper envelope of the lines. The implementation checks every positive crossing and one interior point of every resulting phase.

Disjoint families mean no dataset maximizes both objectives. The stronger property $A\cap B=\varnothing$ for **every** $A\in\mathcal O_\lambda$, $B\in\mathcal P$ means no selected records are shared either. We exhibit both.

## 2. Finite compositional grammars

There are five columns, numbered 0 through 4, and eleven tiles, numbered 0 through 10. The primitive $L_i$ swaps tile 0 with $i+1$, and $R_i$ swaps 0 with $i+6$. The macro $C_i=L_iR_i$ executes left to right. A semantic class is its complete table of outputs on all eleven tiles. Each word with distinct leaves $u_1,\dots,u_k$ acts as the cycle $(0,u_1,\dots,u_k)$, since each successive swap sends the current hub occupant to the next leaf. The cycle starting at 0 recovers the word uniquely. This proves functional separation of all 15 demonstrations and 100 test functions. The interpreter checks it independently.

**Scratch grammar.** Primitive codes are `0` followed by a four-bit index 0–9. A macro code is `1`, a three-bit column and a six-bit implementation index $j<K$, where $1\le K\le64$. Each of the two leaf swaps can be implemented through one of the eight leaves outside that column. The index selects the two scratch leaves in base eight. For target $u$ and scratch $z$, execute $(0,z),(z,u),(0,z)$. This conjugation implements $(0,u)$. All plans have distinct executed instruction streams. They count as descriptions of one macro, never as extra examples. The two branches are prefix-free and have total Kraft mass $10/32+5K/1024\le5/8$. Each ten-bit macro program is longer than any five-bit primitive. The aggregate ratio is nevertheless $\lambda=K/32$.

**Direct grammar.** To remove implementation multiplicity, assign each macro the code `0` plus its three-bit column. Each primitive gets $b\ge1$ ones, then `0`, then its four-bit index. Each class has one program. The ratio is $\lambda=2^{b+1}$. The examples use $b=1,2$. Unused strings in either grammar have zero mass. Every program is finite. These are designed priors, with no claim of invariance to the description language.

### Individual records

Choose four of 15 single-table records. The attainable profiles $(P,M)=(4-j,j)$ give $\lambda_*=1$. For $\lambda>1$ all five Ω optima consist of four macros, while all 210 primitive optima consist of four primitives. Every cross-pair of selections is record-disjoint. At $\lambda=1$ all 1,365 selections tie.

### Ring records

Choose three of ten two-table records. Five records supply $(L_i,R_0)$, sharing the right-hand prerequisite. Five supply $(C_i,C_{i+1\bmod 5})$. For zero through three macro records, the best profiles are $(4,0),(3,2),(2,4),(0,5)$. Two nonadjacent edges cover four vertices, and three edges can cover the cycle. This gives the envelope

$$
\max\{4,\ 3+2\lambda,\ 2+4\lambda,\ 5\lambda\}.
$$

The first transition is at $1/2$, because two new macros can replace one marginal primitive. The second is at 2. In $(1/2,2)$ every Ω optimum uses two disjoint edges and one primitive record. The optimal families are disjoint but can share one record. At 2 both mixed and all-macro optima occur. Above 2 all optimal cross-pairs are record-disjoint.

## 3. What counts as transfer?

The learner can look up an explicitly supplied word and compose retrieved tables in order. It cannot inspect instructions, split a macro or query the reference for missing operations. A correct answer must recover the entire held-out table. This is a declared symbolic access model. A learner able to infer the primitive swaps from a cycle could have different results.

Give each primitive relative source weight 1 and each macro weight $\tau\ge0$. Selection uses $\lambda$, and $\tau$ can differ. The experiments set $\tau=\lambda$ unless stated otherwise. Draw a start by normalized weight, then choose a different column $j$ uniformly. A primitive is followed by the same row in column $j$. A macro is followed by $C_j$ with probability $s$ or a uniformly chosen primitive of column $j$ with probability $1-s$. These choices define a joint distribution on 40 same-row pairs, 20 two-macro words and 40 macro-plus-leaf words. The reported dyadic continuations can be implemented with finite random bits. The formulas also describe arbitrary external mixtures.

For a library let $L,R$ be the sets of left and right primitive indices and $H$ the set of directly supplied macros. The usable macro indices are $B=H\cup(L\cap R)$. Write $l=|L|,r=|R|,h=|B|$. There is no alternative cross-column macro segmentation. The three counts of correct functions are

$$
Y=l(l-1)+r(r-1),\qquad X=h(h-1),\qquad
Z=h(l+r)-|B\cap L|-|B\cap R|.
$$

The subtractions exclude reusing the start column. The success rate is

$$
V=\frac{Y+\tau[sX+(1-s)Z/2]}{20(2+\tau)}.
$$

This follows because each same-row test has probability $1/[20(2+\tau)]$, each two-macro test has $\tau s$ times that probability, and each isolated-tail test has $\tau(1-s)/2$ times that probability. The implementation also executes every test on every feasible library and checks these counts.

## 4. Worst transfer over all ties

Define $G=\min_{A\in\mathcal O_\lambda}V_A-\max_{B\in\mathcal P}V_B$. A positive $G$ is stronger than a comparison between average optima. If the two families intersect, $G\le0$. In the separated phases put $D=20(2+\tau)$.

**Individual records.** For $\lambda>1$,

$$
DG=12\tau s-\max(12,4+2\tau).
$$

An Ω choice solves twelve two-macro rules and nothing else. Four primitives give $l+r=4$ and $t=|L\cap R|$. The numerator is $Y+\tau[st(t-1)+(1-s)t]$. For $t=0$ the largest value is 12, attained by four on one side. For $t=2$ it is $4+2\tau$, attained by two complete columns. For $t=1$ it is at most $6+\tau$, never above the larger endpoint. Thus the strongest primitive competitor itself changes at $\tau=4$.

**Ring records.** For $\lambda>1/2$ write $U=\tau(2+10s)-6$ and $W=\tau(21s-1)-6$. Then

$$
DG=\begin{cases}
U & 1/2<\lambda<2,\\
\min(U,W) & \lambda=2,\\
W & \lambda>2.
\end{cases}
$$

A primitive optimum witnesses three left operations and $R_0$. If it includes $L_0$ it can assemble one macro, so its best numerator is $6+\tau(1-s)$. A mixed optimum has at least four usable macros and one primitive on each side. Its minimum counts $(Y,X,Z)=(0,12,6)$ are jointly attained by covering column 0 and the chosen left column with the edges. Its numerator is at least $\tau(3+9s)$. The all-macro numerator is $20\tau s$. Subtraction gives the expressions above. The tie at 2 requires testing both branches.

## 5. Sharp shift boundary and witnesses

Allow an arbitrary reweighting $q$ of the **100 complete tasks** within total variation $\rho$ of the source $p$. This permits changes in both starting class and continuation. All tied choices are fixed before the shift. Define $d_i$ as the difference of the two exact binary successes on task $i$.

**Universal transfer criterion.** In either separated phase, every Ω optimum strictly outperforms every primitive optimum at every allowed deployment law iff

$$
G>2\rho .
$$

*Proof.* Every cross-pair has both a $+1$ and a $-1$ task. Four primitives solve a same-row pair and can assemble at most two macros, whereas individual Ω selections solve twelve two-macro rules. In the ring, primitive optima solve six same-row pairs and no two-macro word. Mixed and pure Ω choices solve no same-row pairs and at least twelve two-macro rules. These signs refer to the fixed task universe even when some nominal probabilities vanish.

The TV range inequality gives sufficiency. If $G\le0$, the source itself witnesses failure. Otherwise take a pair attaining $G$. Moving $G/2$ probability from winning tasks to one losing task reaches a tie. There is at least $G$ winning mass and room at the losing task for all of it. This proves necessity, including the strict endpoint. Beyond the endpoint, a strict reversal is possible. This result also holds against any random mixture of optimal selections in the guaranteed region, by linearity.

Equivalently replace $DG$ in Section 4 by its appropriate numerator and require it to exceed $40(2+\tau)\rho$. For instance at $\lambda=\tau=2$ with individual records the boundary is $s>1/2+(20/3)\rho$. The ratio selecting macros alone is insufficient.

For any one pair let $p_-$ denote nominal loss mass and $\Delta$ nominal advantage. At arbitrary radius its sharp lower value is
$\max(-1,-p_- -\rho,\Delta-2\rho)$.
This is the [OMEGA-02 clipped-payoff dual](../TGR-OMEGA-02/THEORY.md#3-sharp-tv-comparison-at-a-known-source) at cutoffs $-1,0,1$. Moving winning mass first and neutral mass second attains it. The worst pair can change after the first crossing. The checker minimizes this expression over every pair and supplies a task-level transport witness and a rational dual certificate on the three payoff groups.
