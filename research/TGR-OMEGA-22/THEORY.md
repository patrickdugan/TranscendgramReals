# Ω-22 · A certificate for a single Distillfall schedule

## Game and lower certificate

Use the [Ω-21 pooled game](../TGR-OMEGA-21/THEORY.md). A schedule has four waves. Define \(d_i=5-t_i\) at item \(i\)'s first wave. For reference \(a\), write \(b^a_i\) for its duration. At every root \(r\), nature chooses a subset \(Z_r\) of the task items there. A class count is the number of roots with at least one selected item of that class. Its allowed range \([l_k,h_k]\) sums the two calibration endpoints in the pinned ledger.

\[
 V=\max_{D\in\mathcal F}\min_{a,Z}
 \sum_r\left(\max_{i\in Z_r} d_i-\max_{i\in Z_r} b^a_i\right).
\]

The empty maximum is zero. Each reference is one entire plan. The same labels apply on both sides. Taking a minimum over four comparisons permits different witnesses for each comparison. The schedule has to work for all four. In the private lottery variant replace the outer choice by a distribution on feasible schedules and take expectation inside the minimum.

The [stored plan](schedule.json.gz) witnesses feasibility. On a root belonging only to an isolated class, the cheapest nonempty label set costs \(\delta_r=\min_i(d_i-b_i)\). Taking the item attaining the reference maximum proves the lower inequality and a singleton realizes equality. Sort these costs and select the negative prefix with its length clipped to the count interval. On classes involved in mixed roots, first minimize separately over all subsets at each root, ignoring the intervals. [The checker](../../experiments/tgr21_bounds.py) verifies that the resulting labeling satisfies all intervals and realizes the computed cost. Failure of this check would invalidate that shortcut. An independent count dynamic program is available. This proves the four fixed-plan values are sharp.

## Upper certificate for every schedule

### First exposures

A common schedule induces binary indicators \(x_{it}=1[d_i\ge5-t]\) for \(t=1,2,3\), with \(d_i=1+\sum_t x_{it}\). Equal root types have identical ordered lists of classes, costs and reference durations. Store sums over the \(n\) copies of a type, preserving monotonicity. First and second wave task tokens are exactly the costs of \(x_1\) and \(x_2-x_1\), since the first half has no repetitions. Each skill floor can be rounded up to the next multiple of the cost gcd. Third-wave skill cost lies between its floor and total skill cost minus the floor, covers at least the newly seen items, and cannot exceed cumulative exposed cost. Exact third-wave packing and prompt constraints may be dropped in the upper bound. This preserves every feasible schedule.

### Isolated classes

With \(N\) roots in a class the optimal attack value is
\[
 \max_q q(l\,1_{q\ge0}+h\,1_{q<0})-\sum_r(q-\delta_r)_+ .
\]
For any \(q\) the expression lower bounds every attack cost by summing the hinge inequality over selected roots. Equality holds at zero if the negative prefix is feasible, or at the marginal selected or excluded cost when a count limit binds. Integer durations permit integer \(q\) from −3 through 3. Negative prices can be omitted for \(h=N\), positive prices for \(l=0\).

Write the hinge as the number of integer levels \(t\le q\) with some \(d_i<b_i+t\). Encode the price by nested bits \(1[q\ge t]\). In an active layer the number of missed roots is at least the largest member miss count, obtained from the grouped indicators. Thresholds outside 2 through 4 are constant. Lower bounding penalties gives an upper bound on the schedule margin. For private lotteries restrict nature to singletons and use \(\min_i(E d_i-b_i)\) with continuous prices. The sum of hinges is bounded below by each aggregated affine term and zero. These continuous constraints do not require integer rounding.

### Classes connected by shared roots

Allow empty roots and singletons, with an additional way to meet required counts. Connect positive-lower classes co-occurring on a root. In each component use at least \(K=\max_k l_k\) complete roots containing all its required classes, marking every item on those roots. The checker verifies availability and absence of binding upper limits on such blocks. Singletons elsewhere may be subject to upper quotas. Ignoring singletons toward the lower quotas is conservative. This restricts nature to legal attacks.

Charge a complete block with reference maximum \(B\) the upper cost \(4-B\). On the verified support \(B\ge3\). For \(B=3\), also upper bound its cost by the number of items exposed by wave one and use the smaller bound. Both inequalities hold in expectation. The restricted assignment is a minimum-cost flow from unit roots to quota nodes or an empty option. Integer capacities give integral optimum by flow integrality. Dualizing upper quotas with prices \(p_k\ge0\) and lower demands with prices \(q_C\ge0\) gives
\[
 \max_{p,q}\ \sum_C K_C q_C-\sum_k h_k p_k-
 \sum_r\max\{0,\max_{i\in r}(b_i-d_i-p_{k(i)}),q_C-\text{block cost}_r\}.
\]
Omit the last term on ineligible roots and take uncapped prices zero. Prices above 3 for singleton quotas are unnecessary. For \(q_C>4\) every eligible root pays the last penalty and there are at least \(K_C\) of them. Integer costs admit integer prices by the integral network dual, or by rounding all node potentials with one common uniform shift, preserving integer difference inequalities and the objective in expectation. For deterministic schedules truncate each item's exposure at its reference duration inside its loss, since prices are nonnegative. Group penalties using the maximum of summed losses. For uncapped members also sum the per-layer maximum missed counts, another lower bound on the sum of root maxima.

## The integer projection

Write \(W\) for first-wave task cost and \(T\) for first-half task cost. In this section \(T\) is a token count. The capacities are 307,200 and 614,400. Grant every item seen after wave two duration two for free in the following upper estimates. This only raises exposure. A price maximizing the original class attack dual may be retained even if it no longer maximizes the relaxed expression.

The [projection](../../experiments/tgr22_project.py) keeps eight task skills in the grouped model. It replaces the other five by an integer score \(G\), \(W,T\) and a binary indicator. For each of the five take an upper score common to all comparisons, using the best comparison independently for each skill. This relaxation is permissible because roots and classes do not cross skills. Four independent skills carry fixed additive offsets totaling 2,548 in every comparison, checked from the support. Thus their combined margin including the fifth skill is bounded above by \(G-2548\).

### Four independent skills

For terminal bash, terminal tool replay, tool error recovery and thematic graphwalks each root is a single item. At fixed prices write \(h_i=b_i+q_{k(i)}\). Start at duration two, with score
\[
 g_0=\sum_k q_k(l_k1_{q_k\ge0}+h_k^{\rm cap}1_{q_k<0})
       -\sum_i(h_i-2)_+ .
\]
Here \(h_k^{\rm cap}\) denotes the class upper count. The terminal skills have zero lower counts, \(b_i\ge3\), and need only \(q=0,-1,-2\), since raising −3 to −2 costs no hinge after the grant. Thematic classes have full upper counts and \(b_i\ge2\), so lowering 3 to 2 loses no value. In these four skills use maximizing prices after granting duration two. Their prices are independent of the two threshold branches below.

Call items with \(h_i\ge4\) high and those with \(h_i=3\) middle. If \(u\) high items appear first and \(e\) additional high or middle items appear in the first half, the score is \(g_0+2u+e\). Put the cheapest \(u\) high items first and take the cheapest \(e\) among the remaining eligible items. This simultaneously minimizes the two raw costs by exchange. A cheaper first item already in the second set may exchange places without changing total cost. If the raw costs are \(w,t\), every feasible pair dominates
\[
 W'=\max(w,f),\qquad T'=\max(t,W'+f)
\]
for skill floor \(f\). Store these lower costs with the score after adding the constant offset. At equal score a componentwise cheaper point suffices. Choose the indicator from the representative for tool error recovery, one if its first cost is at least 10,525. A zero bit may represent a schedule that spent more on unproductive items. The opposite implication holds for one.

### Agonist budget

Use the restricted flow attack above. Let \(j\) be its integral upper score, choosing the complete-block charge \(4-B\). For each positive rate \(r\) compute \(C_{a,r}\) such that \(T\ge rj+C_{a,r}\). For fixed prices and root penalty \(z\), every member with \(b_i-p_i>2+z\) must have appeared in the first half. Minimize
\[
 rz+\sum_{i:b_i-p_i>2+z} c_i
\]
over integer \(0\le z\le4\), imposing \(z\ge q_C+B-4\) on eligible complete roots. Add \(r(\sum h_k p_k-\sum K_C q_C)\) and minimize over the price ranges in each component. This lower bounds \(T-rj\) for any maximizing prices. The regenerated constants are

| Comparison | 608 | 630 | 650 |
|---|---:|---:|---:|
| ζ 0, linear 0, ζ 1 | 68,604 | 69,264 | 69,822 |
| Linear 1 | 68,613 | 69,273 | 69,831 |

Use \(W\ge25000\) and \(T\ge L_a(j)=\max(50000,\max_r(rj+C_{a,r}))\). In particular \(L_0(-30)=50364\) and \(L_3(-30)=50373\), numbering the comparisons from zero. For the common upper score use the cheaper envelope.

### Price inequalities and the branch certificate

For each positive price pair \(\alpha,\beta\) in the code maximize
\[
 \alpha\beta G-\beta W-\alpha T
\]
by summing the five independent maxima, conditioning on the indicator for tool error recovery. The two bounds enter as an affine function of that bit. For the agonist term checking \(-50\le j\le0\) suffices. Below −50 the floor already binds at −50. Above zero the envelope grows by at least 608 per unit, faster than every \(\beta\) used. For thematic items one can omit prefixes leaving a next item costing at most 220, since adding it improves this priced objective for every \(\beta\ge310\). The projection permits slack in both global token counts. A threshold can be chosen identically whenever a class has identical reference durations in two comparisons.

Two further reductions use the checked structure of the evidence citation skill. All first-wave deadlines are identical, costing 1,340. The first-half reference costs are 2,691 for ζ and 2,664 for linear, with union 2,724. The class lower counts are zero and the upper counts permit attacks on two distinct roots. A missed first-wave root therefore costs at least one in every comparison. If only one such root is missed, at most 33 tokens can be saved below 1,340 while maintaining the floor of 1,300. Indeed a single omitted item costs 33 or 56–61 and any replacement costs at least 33. The only two-item omission on one root costs 112 and needs at least 72 in replacements. The smallest available sum at least 72 is at least 89. Two or more missed roots allow at most 40 saved tokens by the floor. These cases supply the two binary indicators in the projection.

If any first-wave root is missed, a first-half miss adds at least one more loss. The misses are on different roots or the same item misses two checkpoints, since the first-wave roots contain no duration-three items for that reference. Each missed first-half root can save at most 120. For more than one such root with a first-wave miss the first-half floor alone suffices for the linear inequality \(T\ge T_a^{\rm ref}-120(L_a-y)\), where here \(L_a\) is the nonnegative loss and \(y\) indicates any first-wave miss. The same argument with \(y=0\) works for first-half misses alone.

The [branch checker](../../experiments/tgr22_cut.py) covers both integer children at every split. For rows \(Ax\le b\), box \([l,u]\), scale \(s\), nonnegative integer multipliers \(y\) and \(r=se_0-A^\top y\), weak duality gives
\[
 s x_0\le y^\top b+\sum_j\max(r_j l_j,r_j u_j).
\]
Residuals are charged in full, including at infeasible leaves. The 21 ordinary leaves have maximum **3663.994438570300421**, strictly below 3,664. The remaining leaf is checked separately. Integrality applies to the guaranteed margin of a deterministic plan. The lottery calculation uses the unprojected continuous model with no branching, integer rounding or deterministic hinge truncation.

## Closing the remaining leaf

The remaining leaf fixes the linear 1 threshold of LMCB class `c5d335bccbfe7fe2` below 2, the linear 1 threshold of uncertainty class `62fb93e8ce4a9127` at least 1, and the tool error recovery indicator at one. The [integer dynamic program](../../experiments/tgr22_dp.py) prices a vector of four margins \(v\) by
\[
 F(W,T,v)=(15v_0+5v_1+26v_2+15v_3)/61-W/61-T/403 .
\]
For a common score use the same entry four times. Adding back both token capacities at these rates and subtracting 2,548 gives an upper bound since the minimum cannot exceed a weighted mean. The sum of the independent maxima yields
\[
 U=90083036/24583=3664.444372127\ldots <3664+0.445.
\]
The price vector was selected using a fractional solution. All certification arithmetic uses integers, with common denominator \(61\cdot403\cdot1000\).

**Pruning lemma.** Any solution reaching 3,664 loses less than 0.445 in total relative to the independent maxima. The losses of partial assignments, unused token capacity, and the difference between weighted mean and minimum are nonnegative and additive. Thus at each stage discard states more than 0.445 below their best unconstrained completion. For a fixed price tuple charge its deficit against the best tuple before combining root choices. At equal score vectors discard any state dominated in both costs. Applying the floor map above afterward preserves dominance. This argument also justifies skipping a thematic prefix ending before an eligible item of cost at most 220, since the loss is at least \(1-220/403>0.445\). An agonist score above zero loses at least \(608/403-1>0.445\) relative to zero, while scores below −50 lose at least one.

For each of the six remaining isolated skills enumerate class price tuples for all four references and per-root item durations 2, 3, 4. Add the price constants once per class and subtract the maximum member hinge at each root. Use the same tuple entry on equal reference signatures. Convolve the retained root states within a class and the class states within a skill. The original maximizing prices remain admissible, and granting duration two can only increase these scores. Two small skills admit direct reductions.

* In HS2, the per-wave floor rounds up to 12,012. The union of first-half reference sets costs 24,045. Below that cost either both ζ references or both linear references suffer at least one singleton loss. Otherwise use the upper margin zero. The minimum possible two-wave cost is 24,024.
* For evidence citation, zero losses require at least \((1340,2724)\). Missing only linear first-half deadlines allows \((1340,2691)\) with both linear scores at most −1. All other cases cost more than 0.445 relative to the zero-loss price. With first-wave deadlines met, losing only ζ costs at least \(41/61-60/403\), losing both costs at least \(1-124/403\). With a first-wave miss and no first-half misses the deficit is at least \(1-33/61\) for one missed root, or \(2-40/61\) for multiple roots. With one missed first-wave root and any first-half miss it is at least \(1+20/61-33/61-124/403\). For multiple missed first-wave roots use \(2-40/61-124/403\). Lower count zero and upper counts at least two suffice for all these attacks.

Convolving the eight skills leaves **1,463** states. Their first-wave cost cannot exceed 208,675 because the other five need at least 98,525. For the five-skill side retain a fourth coordinate with the linear 1 cost increment \(L_3(j)-L_0(j)\) on the agonist term. There are **1,677** states. Ignoring that increment, only two pairs meet both capacities and the required total score of \(3664+2548=6212\).

| Eight-skill costs | Four margins | Five-skill score | Five-skill costs | First-half slack | Linear 1 increment |
|---|---|---:|---|---:|---:|
| 208,672 / 368,436 | 3,720 each | 2,492 | 98,525 / 245,960 | 4 | 9 |
| 208,672 / 368,436 | 3,720 each | 2,492 | 98,525 / 245,964 | 0 | 9 |

The equality of all four eight-skill margins is essential. Linear 1 must itself attain the five-skill upper score of 2,492. Each of its actual component scores is at most the common upper used for that component, so it must also attain the agonist term. In both pairs that term is −30. The extra nine tokens are therefore necessary. They violate the first-half cap by **5 and 9** respectively. The argument excludes every schedule attaining 3,664 in this leaf, even allowing free third-wave completion. Together with the feasible lower certificate this establishes **\(V=3663\)**. The token shortfalls describe these relaxed states and do not establish the smallest budget increase at which the original problem improves.
