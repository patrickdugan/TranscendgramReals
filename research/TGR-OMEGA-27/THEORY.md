# Ω-27 · A harmonic phase bound and a strictly better response outside Ω-26

## The crossing

Keep the [Ω-23 lottery](../TGR-OMEGA-23/REPORT.md), comparator target 3,663, and mutual-information crossing definition from [Ω-26](../TGR-OMEGA-26/THEORY.md):
\[
 R_*=\min_{W:\ E_W f_A(D)\le 0} I_W(D;A).
\]
Ω-26 certified \(0.342077008833685 \le R_* \le 0.384612648216687\) bits using a template-only exponential moment bound on the lower side and an 11-pattern phase-dependent channel on the upper side. Ω-27 improves both bounds. At \(0.35\) bits their unrestricted comparison remains unresolved.

## Separating Ω-26's 11-pattern family

Retain the [Ω-26 Gibbs verifier](../TGR-OMEGA-26/THEORY.md) over the six shared cycles (indices 37–42) and isolated translations. For any finite family \(F\) with tilt \(z>1\), prior mass \(Q_b\), and partition \(Z(D)=\sum_{b\in F} Q_b z^{-f_b(D)}\), an omitted feasible response \(a\) violates the saddle condition whenever
\[
 g_a = E_D\bigl[z^{-f_a(D)}/Z(D)\bigr] > 1.
\]
The [separation checker](../../experiments/tgr27_price.py) appends any supplied legal probe actions to the grouped joint-phase table of the parent family without altering \(Z(D)\), computes outward rational bounds in grid units \(G=2^{72}\), and certifies \(g_a\) directly against the original denominator.

Adding item `3510` (cycle position `(38, 6)`) to pattern `8` of Ω-26's 11-pattern channel while keeping its complete reference yields a single legal entering response with
\[
 g_a \in [1.000578323263799,\ 1.000578323263800] > 1
\]
across the parent's 173,082 grouped rows (exact rational enclosure in [receipt.json](receipt.json)). This refutes stationarity of the proposed marginal. With \(Q_\epsilon=(1-\epsilon)Q+\epsilon\delta_a\), the derivative at zero of \(-E\log_2 Z_\epsilon\) is \((1-g_a)/\ln 2<0\). The comparison of certified intervals below rules out the entire family, including different tilts and probabilities. Replacing pattern `8` by this augmented response, dropping patterns `9` and `10`, and reweighting the resulting nine response patterns at tilt \(z=1.04091373759827\) reduces the grouped table to 163,139 rows and yields a two-sided restricted enclosure
\[
 0.384556602298439 \le R_{F_{27}} \le 0.384556602303126,
\]
with expected excess in \([-7.6897,\ -7.6896]\times 10^{-11}\) and maximum normalization ratio at most \(1+1.65\times 10^{-13}\). Because Ω-26's restricted lower bound for its 11-pattern family is \(0.384612648215489\), the new nine-pattern channel strictly undercuts the **entire** Ω-26 family by at least
\[
 \frac{56045912363}{10^{15}} = 0.000056045912363\text{ bits}.
\]

## A harmonic phase penalty on cycle 42

On the lower side, Ω-26 bounded the centered exponential moment of the 43-element prime cycle (index 42) using a cubic Hermite envelope, 2,296 nonnegative triple-pattern probabilities, and a quadratic count penalty \(D_{43}(k)=(43-2k)^2-1\). The count alone cannot distinguish a contiguous mask \(y\in\{0,1\}^{43}\) from a dispersed one.

For radius \(R=137/10\), define the harmonic norm loss
\[
 L_{\mathrm{harm}}(y) = 1 - \frac{1}{R^2}\Bigl|\sum_{j=0}^{42} y_j e^{2\pi i j/43}\Bigr|^2.
\]
Using the lower-truncated constant \(\pi_{\mathrm{lo}}=314159265358979323846/10^{20}\) and the degree-36 Taylor polynomial of \(\cos(t)\) on \([0,\pi]\) (ending at \(+t^{36}/36!\), which upper-bounds \(\cos(t)\) since \(t\le\pi<\sqrt{38\cdot 37}\) and decreasing \(\pi\) increases \(\cos\) on \([0,\pi]\)), [`cosine(i)`](../../experiments/tgr27_bound.py) certifies an integer-grid upper bound on \(\cos(i\pi/43)\).

Expanding the squared modulus across the 21 rotation-invariant pair orbits on \(\mathbb{Z}_{43}\) gives
\[
 E\bigl[L_{\mathrm{harm}}(y)\bigr]
 \le 1 - \frac{43}{R^2}E[y_0] + \frac{86}{R^2}\sum_{i=1}^{21}\overline{\cos}\!\Bigl(\frac{(43-2i)\pi}{43}\Bigr) E[y_0 y_i],
\]
using \(-\cos(2\pi i/43)=\cos((43-2i)\pi/43)\). Adding nonnegative multiples \(\lambda D_{43}(k)\) and \(\gamma L_{\mathrm{harm}}(y)\) plus nonnegative triple-pattern prices to the cubic moment form yields
\[
 1 \le E\bigl[e^X\bigr] \le U - \lambda D_{43}(k) - \gamma L_{\mathrm{harm}}(y),
\]
so by concavity of \(\log\) at \(U\),
\[
 \log E\bigl[e^X\bigr] \le \log U - \frac{\lambda}{U}D_{43}(k) - \frac{\gamma}{U}L_{\mathrm{harm}}(y).
\]
Flooring the published harmonic rate \(g = \lfloor \gamma/U \rfloor_{\mathrm{UNIT}}\) is sound whenever \(L_{\mathrm{harm}}(y)\ge 0\), which the checker certifies explicitly below.

### Lower-bounding the harmonic loss across shared conflicts

Because cycle 42 shares competing choices with the five small cycles \(c\in\{37,\dots,41\}\), a positive harmonic penalty \(L_{\mathrm{harm}}(y)\) can be offset by assigning nonnegative prices \(p_c\) to selecting items in those five cycles. Let \(S\) be the eligible conflict blocks for a fixed reference, where at most one member \((c,i)\) of each block can be active.

Sample 86 unit directions \(e^{i\phi\pi/43}\) (\(\phi=0,\dots,85\)). Every complex number lies within angle \(\pi/86\) of a grid direction, and [`intercept`](../../experiments/tgr27_bound.py) verifies \(\sec\cdot(1-(22/7/86)^2/2)>1\) with \(\sec=100067/100000\), so
\[
 |z| \le \sec\cdot\max_{\phi}\operatorname{Re}(z e^{-i\phi\pi/43}).
\]
The checker also verifies
\[
 \sec\cdot\max_{\phi}\sum_{i=0}^{42}\max\!\bigl(0,\overline{\cos}((2i-\phi)\pi/43)\bigr) < R,
\]
proving \(|z|<R\) and hence \(L_{\mathrm{harm}}(y)>0\) for every binary mask \(y\).

Next cover \([0,1]\) with 21 radial bins \(\beta=j/20\) (\(j=0,\dots,20\)). For every \(|z|/R\in[0,1]\), choose a nearest grid point so that \(|\beta-|z|/R|\le 1/40\), so \((\beta-|z|/R)^2\le 1/1600\), giving
\[
 1-\frac{|z|^2}{R^2} \ge 1+\beta^2-\frac{1}{1600}-\frac{2\beta\sec}{R}\max_{\phi}\operatorname{Re}(z e^{-i\phi\pi/43}).
\]
For each \((\beta,\phi)\), maximizing the per-block reward between cycle-42 directional projections (rounded up) and small-cycle prices \(p_c\) upper-bounds \(\sum_{c=37}^{41} p_c k_c + \frac{2\beta\sec}{R}\operatorname{Re}(z e^{-i\phi\pi/43})\). Taking the minimum over all \(21\times 86 = 1{,}806\) pairs certifies a valid lower bound `certified` such that
\[
 L_{\mathrm{harm}}(y) - \sum_{c=37}^{41} p_c k_c \ge \mathrm{certified}.
\]
Equivalently, the loss is **at least the intercept plus the sum of the small-cycle prices of active items**. Indeed the upper bound on each block reward is subtracted from the radial constant, and rearranging moves the small-cycle sum to the right with positive sign.

In [`adjusted`](../../experiments/tgr27_bound.py), subtracting the floored template offset and small-cycle prices leaves at most a nonnegative scalar debt \(\max_t\max\{0,\lceil\mathrm{UNIT}\,g_t(\mathrm{offset}-\mathrm{certified})\rceil\}\), which multiplies the Schur-certified quadratic envelope by the upper enclosure of \(\exp(\mathrm{debt}/\mathrm{UNIT})\) (with exact integer rounding throughout).

The witness in [proof.json.gz](proof.json.gz) uses tilt \(s=0.032\), covers all seven unique cycle-42 duration templates, and stores six reference-endpoint boxes (2 cells for `0-18` and `3-18`, 4 for `0-47` and `3-47`, and 1 for `1-19` and `1-47`). Reference 2 reuses the bounds of reference 0 after checking equality. For each of these cells the inherited [Ω-26 inequality](../TGR-OMEGA-26/THEORY.md) still applies. The original count deduction is between zero and the sum of centered log bonuses, since each centered moment is at least one and the new harmonic deduction is nonnegative. The affine upper bound before the count deduction may use a proposed intercept above the certified one. The maximum debt compensates for that difference uniformly before taking the logarithm. The dual-minus-log-max formula yields
\[
 R_* \ge 0.3453197064223158\text{ bits},
 \qquad
 V(R) \ge 3663 + \frac{\ln 2}{0.032}(R_{\mathrm{lo}} - R).
\]

## Fixed-budget check at 0.35 bits

[`tgr27_budget.py`](../../experiments/tgr27_budget.py) evaluates any fixed channel directly at target rate \(R=7/20=0.35\) bits. Reweighting the nine Ω-27 patterns at tilt \(z=1.0385817741586723\) gives certified rate at most \(0.349999999997073\le 0.35\) bits and family-restricted expected excess in \([0.614648967492975,\ 0.614648967549423]\). The upper endpoint holds globally, proving an adversary can push the margin below \(3663.61465\) at \(0.35\) bits. However, the universal lower line at \(R=0.35\) is only \(-0.101379134298894\) relative to 3,663, so the crossing at \(0.35\) bits remains unresolved.

For clarity, let \(J=-E\log_2 Z\), \(s_z=\log_2 z\), and \(M\) bound \(g_a\) for all responses in a chosen set. The density \(z^{-f_a}/(ZM)\) relative to the prior has mass at most one. Nonnegative posterior divergence gives
\[
 I(D;A)\ge J-\log_2 M-s_z E f_A.
\]
This proves the lower endpoint on excess, \((J-\log_2 M-0.35)/s_z\), for the chosen family. For the Gibbs channel its average divergence against \(Q\) is \(J-s_z E f_A\), an upper bound on mutual information. Only this feasible side applies automatically to the unrestricted game.

## Extension to nearby responses

Use the crossing tilt \(z=1.04091373759827\) for this calculation. Fix one translated base pattern \(a\) from the nine and define the unnormalized measure
\[
 d\nu_a(D)=\frac{z^{-f_a(D)}}{Z(D)}\,dP(D).
\]
Keep the reference and all root decisions outside the roots containing cycles 37–42 fixed. Within those roots use a moving member or the best fixed alternative. Allow at most \(k\) changes to the 74 binary indicators of moving cycle members, measured from the base. The replacement of one member by another costs two changes. Feasibility of the resulting assignment is still required. This defines the neighborhood used in the [radius receipt](radius.json). The adversary can condition its choice of base, translation and changes on its entire signal.

For each affected root let \(c\) be the minimum static duration difference, including zero. The [checker](../../experiments/tgr27_radius.py) verifies that each unselected base root realizes \(c\), each selected moving member has reference duration \(r_i\) with \(r_i+c=3\), and every competing cycle member has \(r_i+c\le3\). A selected member costs at least \(c+d_i-3\), with equality for selected members of the base. Nonrotating alternatives cost at least \(c\). It follows for any permitted set \(S\) of changes that
\[
 f_a-f_b\le\sum_{i\in S}\delta_i,\qquad
 \delta_i=(2y_i-1)(d_i-3)\in\{-1,0,1\},
\]
where \(y_i\) is the original indicator. Relaxing conflicts for the upper bound only enlarges the candidate set.

For each label let \(b_{ai}(k)=\int z^{k\delta_i}d\nu_a\). Pad the factors with ones to reach \(k\) factors. Hölder's inequality for finite measures gives
\[
 g_b\le\left(\prod_{i\in S} b_{ai}(k)\ \nu_a(1)^{k-|S|}\right)^{1/k}.
\]
Taking the largest \(k\) entries of the 74 moments and \(k\) copies of the mass bounds every subset. The maximum over all nine bases gives \(M_k\). Equal factors can attain Hölder's bound. Shared-root constraints and dependence may make the final bound loose. Isolated translations do not affect these moments by shift symmetry.

The verifier groups joint phases by their vector of base costs and records counts of each label taking durations two and four within each row. A packed field has 128 bits. Before weighting, each field is bounded by the number of phase tuples. After weighting it is bounded by the weighted total multiplicity, which the code checks. When the implementation uses
\[
 m+(z^k-1)p_+ +(z^{-k}-1)p_- ,
\]
the three quantities use the **same** rowwise upper weights. This is a sum with positive multipliers \(1,z^k,z^{-k}\) on disjoint events. Independent upward rounding of the negative term would be unsafe. The exact grid sum is rounded up only after the combination.

Since \(J\) is at least the nine-pattern lower rate, replacing \(M\) by \(M_k\) proves the reported neighborhood rates. At radius four this yields strict advantage at 0.35. Radius five falls short of the same certificate. No conclusion about a tie follows from this shortfall.
