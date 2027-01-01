# Ω-27 · A harmonic phase bound and a strictly better response outside Ω-26

## The crossing

Keep the [Ω-23 lottery](../TGR-OMEGA-23/REPORT.md), comparator target 3,663, and mutual-information crossing definition from [Ω-26](../TGR-OMEGA-26/THEORY.md):
\[
 R_*=\min_{W:\ E_W f_A(D)\le 0} I_W(D;A).
\]
Ω-26 certified \(0.342077008833685 \le R_* \le 0.384612648216687\) bits using a template-only exponential moment bound on the lower side and an 11-pattern phase-dependent channel on the upper side. Ω-27 improves **both** sides while leaving \(R_*\) open and unresolved at \(0.35\) bits.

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
across the parent's 173,082 grouped rows (exact rational enclosure in [receipt.json](receipt.json)). Therefore Ω-26's 11-pattern family cannot contain a globally optimal attack at its crossing. Replacing pattern `8` by this augmented response, dropping patterns `9` and `10`, and reweighting the resulting nine response patterns at tilt \(z=1.04091373759827\) reduces the grouped table to 163,139 rows and yields a two-sided restricted enclosure
\[
 0.384556602298439 \le R_{F_{27}} \le 0.384556602303126,
\]
with expected excess in \([-7.6897,\ -7.6896]\times 10^{-11}\) and maximum normalization ratio at most \(1+1.65\times 10^{-13}\). Because Ω-26's restricted lower bound for its 11-pattern family is \(0.384612648215489\), the new nine-pattern channel strictly undercuts the **entire** Ω-26 family by at least
\[
 \frac{56045912363}{10^{15}} = 0.000056045912363\text{ bits}.
\]

## A harmonic phase penalty on cycle 42

On the lower side, Ω-26 bounded the centered exponential moment of the 43-element prime cycle (index 42) using a cubic Taylor envelope, 2,296 nonnegative triple-pattern probabilities, and a quadratic count penalty \(D_{43}(k)=(43-2k)^2-1\). That bound lost slack when the selected mask \(y\in\{0,1\}^{43}\) clustered in phase.

For radius \(R=137/10\), define the harmonic norm loss
\[
 L_{\mathrm{harm}}(y) = 1 - \frac{1}{R^2}\Bigl|\sum_{j=0}^{42} y_j e^{2\pi i j/43}\Bigr|^2.
\]
Using the lower-truncated constant \(\pi_{\mathrm{lo}}=314159265358979323846/10^{20}\) and the 18th-order even Taylor polynomial of \(\cos(t)\) on \([0,\pi]\) (ending at \(+t^{36}/36!\), which upper-bounds \(\cos(t)\) since \(t\le\pi<\sqrt{38\cdot 37}\) and decreasing \(\pi\) increases \(\cos\) on \([0,\pi]\)), [`cosine(i)`](../../experiments/tgr27_bound.py) certifies an integer-grid upper bound on \(\cos(i\pi/43)\).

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

Next cover \([0,1]\) with 21 radial bins \(\beta=j/20\) (\(j=0,\dots,20\)). Any \(|z|/R\in[0,1]\) satisfies \(|\beta-|z|/R|\le 1/40\), so \((\beta-|z|/R)^2\le 1/1600\), giving
\[
 1-\frac{|z|^2}{R^2} \ge 1+\beta^2-\frac{1}{1600}-\frac{2\beta\sec}{R}\max_{\phi}\operatorname{Re}(z e^{-i\phi\pi/43}).
\]
For each \((\beta,\phi)\), maximizing the per-block reward between cycle-42 directional projections (rounded up) and small-cycle prices \(p_c\) upper-bounds \(\sum_{c=37}^{41} p_c k_c + \frac{2\beta\sec}{R}\operatorname{Re}(z e^{-i\phi\pi/43})\). Taking the minimum over all \(21\times 86 = 1{,}806\) pairs certifies a valid lower bound `certified` such that
\[
 L_{\mathrm{harm}}(y) + \sum_{c=37}^{41} p_c k_c \ge \mathrm{certified}.
\]
In [`adjusted`](../../experiments/tgr27_bound.py), subtracting the floored template offset and small-cycle prices leaves at most a nonnegative scalar debt \(\lceil g(\mathrm{offset}-\mathrm{certified})\rceil\), which multiplies the Schur-certified quadratic envelope by the upper enclosure of \(\exp(\mathrm{debt})\) (with exact integer rounding throughout).

The witness in [proof.json.gz](proof.json.gz) uses tilt \(s=0.032\), covers all seven unique cycle-42 duration templates, and stores six reference-endpoint boxes (`0-18`: 2 cells, `0-47`: 4 cells, `1-19`: 1 cell, `1-47`: 1 cell, `3-18`: 2 cells, `3-47`: 4 cells; reference 2 is verified equal to reference 0 and reuses its bounds). The dual-minus-log-max formula yields
\[
 R_* \ge 0.3453197064223158\text{ bits},
 \qquad
 V(R) \ge 3663 + \frac{\ln 2}{0.032}(R_{\mathrm{lo}} - R).
\]

## Fixed-budget check at 0.35 bits

[`tgr27_budget.py`](../../experiments/tgr27_budget.py) evaluates any fixed channel directly at target rate \(R=7/20=0.35\) bits. Reweighting the nine Ω-27 patterns at tilt \(z=1.0385817741586723\) gives certified rate at most \(0.349999999997073\le 0.35\) bits and family-restricted expected excess in \([0.614648967492975,\ 0.614648967549423]\). The upper endpoint holds globally, proving an adversary can push the margin below \(3663.61465\) at \(0.35\) bits. However, the universal lower line at \(R=0.35\) is only \(-0.101379134298894\) relative to 3,663, so the crossing at \(0.35\) bits remains unresolved.

Both the harmonic radial/angular discretization and the finite-pattern upper bound retain slack; neither proves global optimality of the nine-pattern family nor checks omitted responses beyond the single entering witness `3510`.
