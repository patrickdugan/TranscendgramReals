# Astra TGR-OMEGA-08 · Minimax selection with a partially observed draw

[Results and reproduction](REPORT.md) · [Exact witnesses](receipt.json) · [Replay code](../../experiments/omega_signal_check.py)

## 1. The information available to each side

Fix a record budget, finite set of verified semantic classes, finite test panel and binary success vector $z_a$ for each feasible record set $a$. Write $S_a$ for the distinct **demonstrated** classes. The semantic Ω score for a positive normalized prior $q$ is

$$
\Omega_q(a)=\kappa_q\sum_{i\in S_a}q_i.
$$

The prefix code's Kraft sum $\kappa_q>0$ is fixed throughout a comparison. For rational $q_i=n_i/N$, let $b=\lceil\log_2 N\rceil$. A set bit $j$ of $n_i$ creates a prefix of length $b-j$ carrying class $i$. The total mass is $N/2^b\le 1$. Under each prefix a complete binary subtree splits that mass among live equivalent implementations. Both the class mass and the score survive any such replacement preserving at least one implementation per class. See the [compiler](../../experiments/omega_reference.py) and [semantic construction](../TGR-OMEGA-06/THEORY.md).

The designer controls tie-breaking. Let $\mathcal A$ contain every record set maximizing this score for some strictly positive prior. Equivalently, $S_a$ must be inclusion-maximal among feasible supports. Strict containment rules out optimality. Conversely give each class in $S_a$ weight 16 and any other class weight 1, then normalize. Every different support loses at least 16 and gains at most 15. Distinct records with the same support remain different actions because they may disclose different information.

We allow a distribution $\pi$ on all of $\mathcal A$, even if implementation would require drawing a different prior each time. **In every reported comparison a single public prior suffices.** We check every action in the support of the proposed distribution against every feasible curriculum under that prior. This proves optimality also in the smaller class of fixed-prior selectors with controlled ties. An arbitrary tie rule need not work.

Let $\mathcal B$ be **all** maximizers of the number of distinct primitive classes at the same budget. For a family of recoded languages $D$, let $P_D$ be the normalized task law after the continuation step. Define

$$
\mathcal U_\rho=\left\{Q\in\Delta:\ \exists P\in\operatorname{conv}\{P_D\},
\quad \tfrac12\lVert Q-P\rVert_1\le\rho\right\}.
$$

Normalization occurs within each language before mixing. The TV shift acts once on the full task law. The [report](REPORT.md) specifies the reference codes and the 100-task panel.

1. The designer commits publicly to a selector $\pi$. The channel $K(y\mid a)$ is known.
2. The selector draws $a$ privately and the channel emits $y$.
3. After observing $y$, nature chooses a comparator $B_y\in\mathcal B$ and law $Q_y\in\mathcal U_\rho$. The same law scores both curricula. Choices are independent across signals in the sense that each faces its own feasibility constraint.

A guarantee is an expectation over draws, signals and tests. It need not hold separately on every draw. Revealing the seed, an action-specific prior or other side information would require including it in $y$.

## 2. A sharp bound for any finite channel

For $m_y=\sum_a\pi_aK(y\mid a)>0$, write $v_y=\sum_a\pi_aK(y\mid a)z_a/m_y$. For a real vector $d$ set $L_\rho(d)=\min_{Q\in\mathcal U_\rho}\langle Q,d\rangle$. Then

$$
G_K(\pi)=\sum_{y:m_y>0} m_y\min_{B\in\mathcal B} L_\rho(v_y-z_B),
\qquad V_K=\max_{\pi\in\Delta(\mathcal A)}G_K(\pi).
$$

The conditioning is essential. A law chosen per draw would let nature distinguish curricula that gave the same signal. A single law across all signals would discard nature's opportunity to adapt.

**Matching upper bound.** A plan $r$ specifies one feasible pair $(B_y,Q_y)$ for every signal, including those of zero probability under the candidate policy. Form its column

$$
M_{ar}=\sum_y K(y\mid a)\langle Q_y,z_a-z_{B_y}\rangle.
$$

For any distribution $\eta$ over plans and any $\pi$,

$$
G_K(\pi)\ \le\ V_K\ \le\ \max_a\sum_r\eta_r M_{ar}.
$$

Both inequalities can be tight simultaneously. Indeed, the inner minimization decomposes by signal. It suffices to use vertices of the finite polytope $\mathcal U_\rho$ for each comparator. Maximizing a scalar $u$ subject to $\pi^\top M_{\cdot r}\ge u$ for every plan and $\pi$ in the simplex gives a finite linear program. Its dual minimizes the right side over $\eta$. The two feasible bounded programs have equal optima. For a given receipt one can prove equality by direct inequalities alone.

The [solver](../../experiments/omega_signal_game.py) starts from public-optimal actions and adds best-response columns. On the current columns it solves $\max \mathbf 1^\top h$ subject to $(M+2)h\le\mathbf 1$, $h\ge0$, with 2 added entrywise. All entries are positive. If the optimum is $Z$, the restricted value is $1/Z-2$. Normalizing $h$ and the dual multipliers gives the two strategies. A fresh posterior response to the proposed selector must meet the restricted upper bound exactly. All comparisons use integers or rational numbers.

## 3. Solving nature's posterior problem

The posterior $v_y$ can take many fractional levels. A range penalty alone may cease to be sharp. For $l=\min_j d_j$ and $u=\max_j d_j$ the exact formula is

$$
L_\rho(d)=\max_{l\le t\le u}
\left[\min_D\sum_j P_D(j)\min(d_j,t)-\rho(t-l)\right].
$$

**Lower bound.** Clip $d$ above at $t$. TV can reduce the expectation of this clipped vector by at most $\rho(t-l)$. Its nominal expectation on any mixture is at least the smallest individual expectation. This gives the displayed lower bound for every $t$.

**Attainment.** At a maximizing $t$, consider the languages attaining the inner minimum. Each clipped expectation has left slope $P_D(d\ge t)$ and right slope $P_D(d>t)$. For the lower envelope the left slope is the largest active left slope, and the right slope is the smallest active right slope. Optimality gives an active mixture $P$ with

$$
P(d>t)\le\rho\le P(d\ge t).
$$

At an endpoint use $P(d\ge l)=1$ or $P(d>u)=0$. A single active language suffices if its interval contains $\rho$. Otherwise mix two active languages on opposite sides, choosing weights so that $P(d>t)=\rho$. Move all mass strictly above $t$ and enough mass at $t$ to a minimizing task. At $t=l$ only the mass above $l$ needs to move. This attains the bound, including the constant-vector case. **Two recoded languages suffice per signal and comparator**, with no limit of two across different signals.

**Independent recodings.** For fixed $t$, let $c_i$ be 32 times the expected clipped payoff conditional on starting class $i$. Each continuation contributes an integer coefficient 8, 6 or 1. Write $b_i$ for the base prefix weights and $r_i$ for the multiplier from length edits, scaled so its endpoints are 1 and $F=2^{\text{shorten}+\text{extend}}$. For each base a proposed lower bound $a$ is valid exactly when

$$
\sum_i b_i\min\{c_i-32a,\ F(c_i-32a)\}\ge 0.
$$

This follows by multiplying by the positive normalizer and minimizing independently in each coordinate. The shortest allowed lengths are jointly Kraft-feasible. The endpoints are feasible even when intermediate lengths are allowed.

The [posterior oracle](../../experiments/omega_posterior.py) finds the smallest ratio by using that sign rule to select extreme weights, evaluating their ratio and repeating until equality. Each strict step decreases the ratio within a finite set. To optimize $t$, start with a nominal minimizing language. Maximize the clipped lower envelope of the current languages at payoff levels and within-level line crossings. This restricted maximum bounds the true one from above. Add a minimizing language at the proposed $t$ if it strictly lowers the envelope there. Every such step adds a new language. At equality materialize the mixture and transport as a matching upper witness.

## 4. Reducing the game by symmetry

Suppose a finite group permutes actions, comparators, tests and signals together, preserving payoffs, the uncertainty set and the channel. $G_K$ is invariant under that group and concave in $\pi$ because it is the infimum of linear plan payoffs. Averaging a policy over its relabelings cannot lower its guarantee. It suffices to choose probabilities $x_i$ of action orbits and draw uniformly inside each orbit.

For individual records use all column permutations and the exchange of the two primitive rows. Exchange isolated primitive roles while preserving the ordered definition of each macro. For the ring take the reflection $i\mapsto -i$ modulo five, mapping edge $i$ to $-i-1$ and fixing the hub. The [tests](../../experiments/test_omega_randomized.py) check generators on the entire success table, including primitive comparator actions. The source weights are constant within each class type before independent recoding, and the continuation probabilities are unchanged by these relabelings.

For a uniform $k$-subset of a budget of $b$ records, let $y$ represent one signal orbit. Among $N_i$ actions in orbit $i$, let $n_{iy}$ contain $y$. Let $f_{iy}$ average their success vectors, omitting zero counts. Then

$$
m_{iy}=\frac{|\operatorname{Orb}(y)|n_{iy}}{N_i\binom{b}{k}},
\qquad v_y=\frac{\sum_i x_i m_{iy}f_{iy}}{\sum_i x_i m_{iy}}.
$$

Here $m_{iy}$ counts the entire signal orbit. The orbit size cancels in the posterior. The row payoff of a response plan is $\sum_y m_{iy}\langle Q_y,f_{iy}-z_{B_y}\rangle$ over representatives. For an off-path signal any feasible response can complete the plan.

To turn the row upper bound into a bound for **every** individual action, first extend the plan to all signals by relabeling each representative. Then randomize the entire plan by a uniform group element. Each action's expected payoff equals its orbit average. This explains why restricting the matrix rows does not presume that an unknown competing selector is symmetric.

The individual game reduces 1,365 actions to 25 orbits and has 1, 2, 6, 12, 25 signal orbits for $k=0,\ldots,4$. The ring reduces 90 actions to 48 orbits and has 1, 6, 25, 48 signal orbits for $k=0,\ldots,3$.

## 5. Information order and unknown disclosure channels

**Garbling.** If $K'$ is obtained by passing $K$'s output through another random channel, then $G_K(\pi)\le G_{K'}(\pi)$ for every policy, hence $V_K\le V_{K'}$. Nature observing $K$ can simulate that extra channel before responding. In particular it can discard one uniformly chosen record from a uniform $(k+1)$-subset to simulate a uniform $k$-subset.

**Erasure.** Let $E_\lambda$ show the complete draw with independent probability $\lambda$ and otherwise emit a constant symbol. For a fixed policy write $H(\pi)=G_{E_0}(\pi)$ and $P(\pi)=G_{E_1}(\pi)$. Public observation permits a separate worst response to every draw, so $P$ is linear in $\pi$. Nature can identify which branch occurred. Therefore

$$
V_{E_\lambda}=\max_\pi\big[(1-\lambda)H(\pi)+\lambda P(\pi)\big]
\ \le\ (1-\lambda)V_{E_0}+\lambda V_{E_1}.
$$

This is a nonincreasing convex piecewise affine function. The hypograph of $H$ on the simplex, truncated below at $-1$, is a finite polytope by Section 2. Its vertices suffice for the maximum. An endpoint chord can strictly overestimate the value when policies change. Conversely, a single policy meeting both endpoint upper bounds attains their chord throughout the interval by convexity. The [frontier routine](../../experiments/omega_disclosure.py) solves additional games at crossings of candidate policy lines until each interval has such a witness. The replay checks that these intervals cover $[0,1]$.

**Sharp robustness to an unknown channel.** For a finite channel define the amount of common output mass

$$
c(K)=\sum_y\min_{a\in\mathcal A}K(y\mid a).
$$

Allow any finite output alphabet and any channel satisfying $c(K)\ge 1-\lambda$. Even when the designer knows only this bound,

$$
\max_\pi\inf_{K:\ c(K)\ge 1-\lambda}G_K(\pi)=V_{E_\lambda}.
$$

Choose a subprobability $h_y\le\min_a K(y\mid a)$ summing to $1-\lambda$. On erasure output $y$ with probability $h_y/(1-\lambda)$. On seeing $a$ use probabilities $(K(y\mid a)-h_y)/\lambda$. Ignore a branch of probability zero. This simulates $K$ from $E_\lambda$. The erasure channel itself satisfies the constraint, proving sharpness for each policy before maximizing. This argument uses common mass across **all** eligible actions. A nonempty record sample can have zero common mass even when it leaves substantial uncertainty.

## 6. The exact specialist curve for arbitrary sample sizes

Use individual records and the 8:1 and 16:1 references with independent ±1-bit recoding. Independently of the draw, choose size $k$ with probability $w_k$ and disclose a uniform $k$-subset. The size is observable. For $0\le\rho\le 3/64$, the selector uniformly omitting one of the five macros is minimax for **every** such $w$. Define

$$
g=(1-w_4)\frac{3}{40}+\frac{w_4}{26},\qquad
s=\frac85w_0+\frac74w_1+2(w_2+w_3+w_4).
$$

The exact value and first nonpositive radius are

$$
V_w(\rho)=g-s\rho+\frac{w_2}{3}\max(0,\rho-3/80),
$$

$$
\rho_*=
\begin{cases}
g/s & g/s\le 3/80,\\
(g-w_2/80)/(s-w_2/3) & g/s>3/80.
\end{cases}
$$

**Posterior and adverse law.** Conditional on the observed $k$ macros, the omitted column is uniform among the $5-k$ unobserved columns. A joined pair containing $u$ unobserved columns succeeds with probability $1-u/(5-k)$. All other tests fail. For $k\le3$ take the 8:1 reference, shorten every primitive and extend every macro by one bit. The normalized masses are $1/20$ per primitive and $1/10$ per macro. Each ordered join has probability $3/160$. Each possible four-macro draw solves 12 joins and a four-primitive same-row comparator solves 12 primitive pairs of probability $1/80$ each. The difference is $3/40$.

For $k=4$ the omitted macro is identifiable. Shorten it as well. The resulting weights are 1 per primitive, 2 per visible macro and 8 for the omitted macro, with sum 26. Take as comparator both primitive rows in the omitted column and in one visible column. The draw scores $9/52$ and the comparator scores $7/52$ from four pairs, two joins and four tails. This gives $1/26$.

In both cases a comparator-only pair permits a destination payoff of $-1$. Moving mass from the highest available posterior payoffs gives the following exact losses. Each line is valid up to its indicated endpoint.

| Visible $k$ | TV interval | Clipping level $t$ | Value |
|---|---|---:|---:|
| 0 | $[0,3/64]$ | $3/5$ | $3/40-8\rho/5$ |
| 1 | $[0,3/64]$ | $3/4$ | $3/40-7\rho/4$ |
| 2 | $[0,3/80]$ | $1$ | $3/40-2\rho$ |
| 2 | $[3/80,3/64]$ | $2/3$ | $1/16-5\rho/3$ |
| 3 | $[0,3/64]$ | $1$ | $3/40-2\rho$ |
| 4 | $[0,3/64]$ | $1$ | $1/26-2\rho$ |

For $k=2$ just two ordered joins are certainly solved. They carry exactly $3/80$ in total. The next donor payoff is $2/3$, giving the second slope. For $k=3$ six certainly solved joins provide enough mass throughout. For $k=4$ the comparator's joins involve the omitted macro, leaving all 12 of the draw's joins available.

**Finite verification of optimality on a continuum.** The adverse examples alone would only bound the proposed selector. The six pieces in [the receipt](receipt.json) supply the following two additional inequalities, checked by `check_surface` in the [verifier](../../experiments/omega_signal_check.py).

* For the selector there is a single reached signal orbit at each $k$. For **each of 210 comparators** set $d=v_y-z_B$ and use the table's fixed $t$. Apply the Section 3 sign test to the clipped costs with target $V_k(\rho)+\rho(t-\min d)$ at both endpoints of the row. Each test is equivalent to a collection of affine inequalities in $\rho$, one per recoding, so they hold everywhere between the endpoints. This proves the lower bound.
* At the upper endpoint fix a response plan on **all** signal orbits. At the lower endpoint use the same comparators and nominal sources and truncate each ordered list of probability moves to the smaller budget. At both ends check that every one of the 25 action orbits scores at most the displayed value. Interpolate the two complete laws for each signal. TV convexity makes them feasible at the interpolated radius and each row payoff is affine because its comparator is unchanged. Section 4 extends the resulting upper bound to all policies.

Finally, for any policy the value of the revealed-size experiment is the weighted sum of that policy's fixed-size values. The separate upper bounds can be averaged and the same selector attains all of them. Summing gives the formula. Both slopes are strictly negative and the value at $3/64$ is nonpositive, so solving for the first zero gives $\rho_*$. Nested uncertainty sets exclude any subsequent recovery of strict dominance. The formula makes no claim about the size of the loss beyond $3/64$.
