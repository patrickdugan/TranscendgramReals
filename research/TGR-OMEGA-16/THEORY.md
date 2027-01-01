# Grounded assignments within equal lengths

[Study](REPORT.md) · [Rational game](../../experiments/tgr16_game.py) · [Checks](../../experiments/test_tgr16.py)

## 1. Holding Ω fixed

Use the canonical 543-word family dictionary in [OMEGA-15](../TGR-OMEGA-15/REPORT.md). The object being reassigned is a codeword within its length group. The semantic task, utility and grounding signal stay on the recipient class. Groups can be solved independently.

For one group of $n$ classes let $P_B$ be its normalized Ω mass. For slot $j$ of length $L$, put
$$
z_j=1/(2^L+\mathrm{value}(w_j)),\quad
q_j=P_B z_j/\sum_{k\in B} z_k,\quad d_j=q_j-P_B/n.
$$
This conditional ζ allocation holds every length group's mass fixed. Raw global ζ can also move mass between lengths. We remove that effect to isolate the stated question. Uniform assignment is the Ω reference for the mass game. In the separate scheduler experiment the reference is the normalized Ω **midrank**. A rank is not itself a probability.

Each class has an external score $g_i\in[0,1]$ fixed independently of the target credit labels. In a conditional model the unknown payoff $u_i$ is in
$$
[l_i,h_i]=[\max(0,g_i-e),\min(1,g_i+e)]
$$
for a common radius $e\ge0$. This is a hypothesis about the meaning and calibration of the signal. The construction of a signal alone cannot establish that hypothesis.

The controller commits to a mixture of permutations. Nature sees the mixture, chooses one payoff vector in the box and then the private assignment is realized. The payoff is the expected utility improvement over uniform allocation, measured on the same $u$. Denote by $x$ the expected permuted deviation vector. The exact value is
$$
V(e)=\max_{x\in\mathrm{conv}\{\pi d\}}\min_{l\le u\le h} x\cdot u
=\max_x \left(\sum_{x_i>0}l_i x_i+\sum_{x_i<0}h_i x_i\right).
$$
The choices attaining the inner minimum are the indicated interval endpoints. If nature observes the assignment itself, it can minimize separately for each permutation. Randomization then cannot improve the best pure choice.

## 2. Sharp boundary

**Theorem.** For nonconstant slot weights the private value is strictly positive exactly when
$$
\max_i g_i-\min_i g_i>2e .
$$
With constant slots the value is zero. For several independent groups sum their values. At least one strict group is necessary and sufficient for a positive sum.

If the intervals intersect, a constant payoff is admissible. No assignment beats uniform there. The uniform permutation mixture guarantees zero everywhere. Otherwise choose classes $i,j$ with $l_i>h_j$. Starting at the uniform distribution on permutations, shift some probability from an assignment that gives $i$ a smaller weight than $j$ to the assignment swapping just these two slots. The expected deviation is a positive multiple of $\mathbf e_i-\mathbf e_j$, giving strictly positive guaranteed gain. Clipping to $[0,1]$ preserves the strict separation condition. For two classes the exact answer is $|q_1-q_2|(\max g-\min g-2e)_+/2$.

Under equal-length canonical coding the absolute rank order within a group follows the opposite binary value order. Reassigning in signal order therefore makes **ζ ranks exactly the signal ranks**, with average ranks at signal ties. Only the spacing of weights or a restriction on assignment can supply a distinction from direct ordinal scoring.

## 3. Exact minimax policy

Sort $g$ and $d$ independently in descending order. Define $D_0=D_n=0$ and $D_k=\sum_{i=1}^k d_i$. For $0\le H\le\max D_k$ define
$$
C_k(H)=\min(D_k,H),\qquad x_i(H)=C_i(H)-C_{i-1}(H).
$$
Let $F(x)=\min_{l\le u\le h}x\cdot u$. Then
$$
\boxed{V(e)=\max_{H\in\{D_0,\dots,D_n\}} F(x(H)).}
$$
The best pure guarantee is $F(d)$. A fixed uniform tie-break has expected vector equal to $d$ averaged over signal ties. Its private guarantee is the value of $F$ on that average. Averaging any optimal policy inside signal ties preserves optimality.

**Feasibility.** A decreasing zero-sum vector is a mixture of permutations of $d$ exactly when its first $k$ entries sum to at most $D_k$ for every $k$. Necessity follows by taking the best $k$ coordinates. For sufficiency, pair any linear objective with the proposed vector. Sorting both maximizes the pairing. Summation by parts then bounds it by the same sorted objective paired with $d$, using the nonnegative successive differences of the objective. A point outside the finite convex hull would admit a strictly separating linear objective. This proves sufficiency. Since $D$ is concave on the index grid and clipping from above preserves concavity, $x(H)$ is decreasing and feasible.

**Optimality.** Both endpoint arrays are decreasing in the chosen order. Exchanging an inversion in $x$ cannot lower $F$. For two same-sign coordinates use the corresponding ordered endpoints. For opposite signs the positive coordinate gets a higher lower endpoint and the negative coordinate gets a lower upper endpoint. This proves the pure result and allows a sorted search for mixtures.

Fix the total positive deviation $H=\sum_i(x_i)_+$, equal to total negative magnitude. Every prefix of sorted $x$ is bounded by both $H$ and $D_k$. The clipped curve attains their pointwise minimum and reaches $H$. In particular the positive entries of $x(H)$ put at least as much mass in every leading segment as those of $x$. To see this, the original positive prefix grows until the first attainment of $H$, and the clipped curve attains $H$ at least that early. The same reasoning from the right applies to negative magnitudes. Thus pairing positive mass with decreasing $l$ and negative magnitude with increasing $h$ from the right is optimal at $x(H)$.

Each coefficient on the rising side of the curve is a nonnegative increment between two clipped prefix heights. On the falling side its negative magnitude has the same description from the right. As $H$ rises, marginal positive mass goes to successively smaller lower endpoints and marginal negative magnitude to successively larger upper endpoints. Hence $F(x(H))$ is concave and piecewise linear with breakpoints among the $D_k$. Binary search on adjacent breakpoint values is exact. Ties in the maximum use the smallest maximizing cap.

**Matching upper certificate.** For any admissible $u$, sorting gives the upper bound $d^\downarrow\cdot u^\downarrow$. A minimizing witness can be taken as $u_i=\mathrm{clip}(t,l_i,h_i)$ for a common level $t$. To see this, write the sorted pairing as $\int_0^1 D_{k(s)}\,ds$, where $k(s)$ counts payoffs above $s$. It must lie between $a(s)=\#\{l_i>s\}$ and $b(s)=\#\{h_i>s\}$. Concavity of $D$ makes an endpoint best. The sign of $D_b-D_a$ when $a<b$ is the sign of the average of $d_{a+1},\dots,d_b$. Both indices move left as $s$ increases, so that average cannot decrease. Choose $b(s)$ for low thresholds and $a(s)$ for high ones. Clipping a common level at the switch implements all these choices simultaneously. An endpoint of the input intervals suffices. The checker enumerates those endpoints and verifies exact equality of the upper and lower certificates for every reported block. A pure and mixed separation occurs at $q=(1/2,3/10,1/5)$, $g=(1,1/2,0)$ and $e=1/3$. Pure assignment guarantees $7/180$ while the clipped mixture guarantees $2/45$.

## 4. From a mass game to a scheduler

Let $a$ be the number of longer words and $N=543$. The Ω midrank is $m_B=(2a+n-1)/(2(N-1))$, with half-width $b_B=(n-1)/(2(N-1))$. We insert scores $m_B+b_B v_i$, where each contrast has mean zero and magnitude at most one within the group. This keeps all scores in the exact original length band.

- The ordinary ζ contrast pairs sorted probabilities with sorted signals, averages over signal ties, subtracts the group mean and divides by the largest absolute centered value. The ordinal and linear controls apply the same normalization to signal midranks or raw scores.
- The robust contrast uses the optimal expected deviation $x$ at $e=1/8$, divided by $\max_j|d_j|$ **before** shrinkage. The matched spacing control uses the same optimization with evenly spaced weights proportional to $1,\ldots,n$. These contrasts are independent of the absolute scale of the slot weights. A zero denominator gives zero contrast.
- A sign reversal negates the contrast. The shuffle permutes the ordinary ζ contrast within each length using a fixed digest order. The controls keep the budget, floors and within-length mean fixed.

The planner uses the expected score deterministically. Its nonlinear novelty adjustments, hard token budgets, skill floors and integer closure are outside the linear game. Its measured endpoint is [OMEGA-14 paired exposure](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds), including shared unknown labels and the same four checkpoints. The minimax guarantee does not automatically apply to that endpoint. The paired bounds are sharp under the specified completion model and carry no sampling-confidence interpretation.

**Missing evidence.** The developmental score defaults to one half for classes without a matched family. At the tested radius the optimal development policy gives all such classes zero deviation, verified in the receipt builder. Expanding just their payoff intervals to $[0,1]$ leaves this particular lower guarantee unchanged. The existing upper witness remains feasible in the expanded box, so the same optimal value follows. This observation does not extend to arbitrary radii or the ordinary ζ contrast.
