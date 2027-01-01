# Ω-23 · Exact value of the private schedule game

## Timing and theorem

Let \(\mathcal F\) be the finite set of matched plans in [Ω-22](../TGR-OMEGA-22/THEORY.md). Nature knows the distribution \(\pi\), chooses one of four complete references \(a\) and one labeling \(Z\) in the pooled class intervals, and commits before the draw \(D\sim\pi\). The same labeling applies to both plans. For a task item \(i\), \(d_i=5-t_i\) for first wave \(t_i\), and \(b_i^a\) is the reference duration. Root \(r\) has labeled items \(Z_r\). Empty maxima are zero.

\[
V_{\rm private}=\max_{\pi\in\Delta(\mathcal F)}\min_{a,Z}
\sum_r\left(\mathbb E_\pi\max_{i\in Z_r} d_i-\max_{i\in Z_r}b_i^a\right)
=\frac{34504174721380723531}{9382850926826778}.
\]

This statement concerns a pinned finite game. The proof gives a feasible distribution and a matching bound on **every** feasible distribution. All sums, weights, inequalities and comparisons in the certificate use integers or rational numbers.

If nature observes the full draw first, take the minimum inside the expectation. Each term is bounded above by the deterministic optimum 3,663. A point mass at Ω-22 attains it. Thus the value of concealing the draw in this game is exactly \(V_{\rm private}-3663\). This comparison does not specify the performance of the Ω-23 distribution after disclosure.

## Construction and lower bound

The [distribution](lottery.json.gz) has 77 positive rational template weights summing to one. Each template specifies which of four waves contain each support item. Independently choose one uniform cyclic shift per disjoint group, rotating **whole** wave memberships. Within each group, skill and supervised cost agree. This preserves charges, all 15 floors, complete coverage and nonrepetition within each half. Replay items never move. Reordering by the common Ω-13 key preserves the replay subsequences. For each template, pairing sorted prompt lengths with sorted exposure counts within each group bounds even the maximum over all permutations by the rearrangement inequality. The largest resulting bound is 10,209,754.

Compute \(\mu_i=\mathbb E d_i\) by weighting the templates, then averaging within each group. For any fixed labels,
\[
\mathbb E\max_{i\in Z_r}d_i\ \ge\ \max_{i\in Z_r}\mu_i.
\]
Minimize the right-hand surrogate minus the reference using [the pooled evaluator](../../experiments/tgr21_bounds.py). On isolated classes, a cheapest nonempty choice costs \(\min_i(\mu_i-b_i^a)\) by considering an item attaining the reference maximum. Sort these root costs and clip the number of negatives to the allowed count interval. On all classes touching mixed roots, minimize independently over every subset at each root, then verify the resulting counts. Ignoring counts can only decrease the minimum. The count check ensures this relaxation is attained here.

There is a further equality check. The maximum of means can be strictly smaller than the mean maximum. For example, two items alternating equally between durations 4 and 2 have maximum mean 3 and mean maximum 4. For each multi-item choice the [verifier](../../experiments/tgr23.py) sums the four threshold probabilities of a hit. Conditional on the template, the no-hit probability at each threshold is the product of the fractions of missing shifts across groups, with fixed items treated exactly. Items in the same cycle use the **same** shift. Where equality fails, retain a single reference maximizer and check it has the maximum mean as well. Recheck all pooled counts and the total after replacement. All four attacks pass, each with 42 remaining multi-item roots. Their actual expected margins equal the surrogate minima, all equal to the displayed fraction.

## Bound over all distributions

Start with the continuous lottery model in [Ω-22](../../experiments/tgr22_lp.py). Group identical ordered lists of class, cost and four reference durations. For each member position among \(n\) copies let \(x,y\) count appearances by waves one and two. Each draw has \(0\le x\le y\le n\) integral. First and second costs per position are \(cx,c(y-x)\). Retain the exact total costs and skill floors rounded up to cost gcd multiples. Grant every remaining task item duration two for free, dropping wave-three packing. The resulting upper duration sum is \(2n+x+y\). In the continuous model variables represent expectations.

Here is why the comparison rows still bound nature's response.

* On isolated classes restrict nature to empty sets and singletons. At root costs \(\delta_r=\min_i(\mu_i-b_i^a)\), the clipped sorted sum is
  \[
  \max_{-3\le q\le3}\left\{\min(lq,hq)-\sum_r(q-\delta_r)_+\right\}.
  \]
  The inequality follows from each selected cost being at least \(q-(q-\delta_r)_+\). Zero or a binding order statistic gives equality.
* On shared classes use Ω-22's restricted integral assignment of singleton hits, empty sets and complete blocks. Each connected set of positive lower demands can be met by reserving complete roots containing the component, in number equal to the largest demand. The model checks availability and nonbinding upper counts there. A complete block with reference maximum \(B\) costs at most \(4-B\). When \(B=3\) its cost is also at most the number of first-wave items on it. Both bounds hold in expectation. The assignment is a flow with unit root supplies and integer quotas, hence has an integral optimum. Its continuous dual uses nonnegative upper prices for capped singletons and lower prices for complete blocks, as derived in [Ω-22](../TGR-OMEGA-22/THEORY.md).
* In both cases a sum of root maxima is at least the maximum of corresponding sums. The model subtracts these grouped lower bounds on penalties. The restrictions on nature, increased durations and reduced penalties all give upper bounds. No exchangeability assumption on the unknown lottery is needed.

The additional inequalities below are proved on pure schedules **before** taking expectations. Rounding the expectation itself would be invalid.

### Eight modular inequalities

Take an integer floor row \(a u\le b\) or the sum of two such rows. Complement specified variables as \(v_i=U_i-u_i\), leaving the others unchanged. Write \(a'v+s=b'\) with nonnegative integer slack \(s=b-au\). Choose integers \(0<k<D\), \(h=kb'\bmod D\). Define
\[
g(z)=\min\{r(D-h),(D-r)h\},\qquad r=z\bmod D.
\]
This is shortest directed distance from zero on a cycle with forward cost \(D-h\) and backward cost \(h\). Concatenation implies subadditivity. Hence
\[
 g(k)s+\sum_i g(ka'_i)v_i\ \ge\ g(kb')=h(D-h).
\]
Substitute back, divide by the gcd of the coefficients and floor the right side of the resulting upper inequality. Its left side is integer in each draw. Seven cuts use individual floors. One uses the combined terminal tool replay floor of 40,000. The certificate stores source rows, modulus, multiplier, complements and dual weight for each cut.

### Three exact skill prices

A proposed row \(p_x x+p_y y\le C\) is valid if its largest payment under local integral constraints is at most \(C\). For terminal bash and tool error recovery only the first wave is priced. Take every nonnegative price, split remaining multiplicities into binary bundles, and maximize payment by a descending knapsack recurrence on unmet floor. Dropping all other constraints relaxes these maximizations.

For terminal tool replay, each group permits \(i\) first-wave and \(j\) second-wave-only copies with \(i+j\le n\). Its payment is \((p_x+p_y)i+p_y j\), with token vector \((ci,cj)\). Both totals \(W,T\) must reach \(f=20000\). Add nonnegative rates \(A,B\) to token payments, set
\[
 H=\max(0,p_x+p_y+Ac,p_y+Bc),\qquad
 L=nH-(p_x+p_y+Ac)i-(p_y+Bc)j.
\]
Each loss is nonnegative. Reaching \(C\) requires
\[
 \sum L + A(W-f)+B(T-f)\le G=\sum nH-(A+B)f-C.
\]
Scale by a common denominator. Keep the smallest accumulated loss per exact token pair. For each of \(W,T,W+T\), build a suffix table of minimum loss by exact projected spend \(z\), dropping losses above \(G\). Given remaining demand \(u\), a lower bound on future loss plus final overspend is
\(\min_{z\ge u}\{\mathrm{loss}(z)+r(z-u)\}\)
with respective rates \(A,B,\min(A,B)\). The last bound uses nonnegative final overspends in both waves. Compare each bound separately with the remaining allowance. A missing suffix or an exceeded allowance excludes every qualifying continuation. The largest forward table has 1,589 pairs. The final minimum equals \(G\), proving the cap exactly.

### Final inequality

For the resulting rows \(Mz\le b\), variable boxes \([l,u]\), margin objective \(e\), and supplied nonnegative multipliers \(\lambda\), put \(r=e-M^\top\lambda\). The [checker](../../experiments/tgr23_bound.py) evaluates
\[
 e^\top z\le \lambda^\top b+\sum_i\max(r_i l_i,r_i u_i).
\]
The three price rows carry unit multipliers. This expression equals the lower certificate exactly. No rounding tolerance, optimal basis assumption or restriction to the exhibited support enters the bound.
