# Astra TGR-OMEGA-07 · Choosing a semantic prior before the language is known

**For each language family, one fixed prior achieves the optimal deterministic transfer guarantee on both record layouts for every total variation (TV) radius from zero to one.** The prior that best protects semantic coverage can differ from the one that best protects transfer.

With the direct 4:1, 8:1 and 16:1 languages, the smallest possible worst coverage error is **1/9**. The transfer-optimal construction increases that error to **8/45** and raises the ring's worst transfer lead from **197/480** to **71/160** at TV $1/64$. The individual guarantee stays at **27/160**. Including uniform and literal cycle languages removes any strictly positive public guarantee, even before additional shift.

[Proofs](THEORY.md) · [Exact receipt](receipt.json) · [Semantic priors](../../experiments/omega_reference.py) · [Distribution solver](../../experiments/omega_ambiguity.py) · [Decision game](../../experiments/omega_decision.py) · [CPU runner](../../experiments/omega_minimax.py) · [Tests](../../experiments/test_omega_minimax.py)

## Uncertainty model

[OMEGA-06](../TGR-OMEGA-06/REPORT.md) made semantic weights invariant to equivalent implementations while keeping a fixed reference code. Here the designer knows a **family** of plausible sources. The designer publishes a positive prior on the 15 verified behaviors before the source is revealed. It can be a new prefix code. The acquisition score is the mass of the distinct behaviors directly demonstrated. All selection ties count against the guarantee.

Each reference induces a normalized distribution over starting behaviors. The ratio compares one macro weight with one primitive weight.

| Family | Reference ratios |
|---|---|
| Specialist | 8:1, 16:1 |
| Direct | 4:1, 8:1, 16:1 |
| Broad | All direct ratios, uniform 1:1, literal cycle 1:16 |

The uncertainty set contains every mixture of the declared normalized laws, including their allowed recodings. Each class length can independently stay unchanged, change by ±1 bit where specified, or only increase by at most one bit in the extension experiment. A common pad bit leaves room for shortening even in the uniform code. Normalization cancels this padding. In each ±1 experiment there are $3^{15}=14{,}348{,}907$ feasible length vectors per base.

A common continuation law maps the mixture to 100 complete tasks. Nature may then shift that distribution by total variation (TV) up to $\rho$. The selector cannot adapt to the mixture or the shift. The transfer gap is the success probability of the chosen Ω curriculum minus that of the strongest primitive-coverage optimum under the same law.

The evaluator uses the 11-tile truth tables of [OMEGA-03](../TGR-OMEGA-03/REPORT.md). A primitive continues in the same row of a different uniformly chosen column. A macro continues in another column with a second macro with probability $3/4$, otherwise a uniform choice of primitive side. The individual layout chooses four of 15 singleton records, costing 44 table entries. The ring chooses three of ten records, costing 66. Its records pair $L_i$ with $R_0$ or adjacent macros $C_i,C_{i+1}$ cyclically. A macro means the composition $C_i=L_iR_i$. Transfer is exact table composition. No model is trained.

## Two objectives and two constructions

**Coverage.** Minimize the largest absolute error in the probability of any semantic event. For block-symmetric sources, two opposing event constraints certify the optimum across all priors, including asymmetric ones. The [solver](../../experiments/omega_reference.py) evaluates 66 event types. The direct family without recoding yields weights proportional to 1 per primitive and 7 per macro. At TV $1/64$ the coverage center stays the same in every family and its worst error rises by exactly $1/64$. Under total uncertainty at TV 1 the optimal coverage prior is uniform.

**Transfer.** Maximize the minimum transfer gap over all admissible sources, shifts and ties. The solver checks every attainable curriculum support. For each direct-only family, take the coverage center and equalize the two weights of $L_0$ and $C_0$ while preserving their sum. For the unedited direct family the exact priors are

| Prior | $L_0$ | Each other primitive | $C_0$ | Each other macro |
|---|---:|---:|---:|---:|
| Coverage center | 1/45 | 1/45 | 7/45 | 7/45 |
| Transfer optimum | 4/45 | 1/45 | 4/45 | 7/45 |

Individual selection takes $C_1,C_2,C_3,C_4$. The ring takes two disjoint edges covering those four macros plus $(L_0,R_0)$. It can now assemble $C_0$ and also use the two primitives separately. In the broad family an optimal construction specializes in same-row primitives. The [construction proof](THEORY.md#6-a-shared-prior-for-both-layouts) gives the exact weights.

Both priors have finite binary prefix realizations. The compiled probability for each semantic class stays fixed as equivalent programs change, including programs of unequal lengths. A class must retain at least one verified implementation. Repeating a reference cannot give it more influence.

## Sharp deterministic results

These gaps at TV $1/64$ are fractions of success probability. The center columns use the coverage-minimizing prior. The best columns are upper bounds on any fixed prior and are attained by the shared transfer construction.

| Family | Edits | Individual center | Individual best | Ring center | Ring best |
|---|---|---:|---:|---:|---:|
| Specialist | None | 183/800 | 183/800 | 423/800 | 91/160 |
| Specialist | ±1 | 3/416 | 3/416 | 21/80 | 23/80 |
| Direct | None | 27/160 | 27/160 | 197/480 | 71/160 |
| Direct | Extension | 13/352 | 13/352 | 21/80 | 23/80 |
| Direct | ±1 | −23/224 | −23/224 | 11/96 | 21/160 |
| Broad | None | −1079/3520 | −47/480 | −31/192 | −1/32 |
| Broad | ±1 | −4215/7616 | −1655/3808 | −6457/19776 | −599/2784 |

The next table gives the first TV radius at which even the best deterministic guarantee is nonpositive. Strict dominance holds below a positive cutoff. Zero means strict dominance already fails at the center.

| Family | Edits | Individual cutoff | Ring cutoff |
|---|---|---:|---:|
| Specialist | None | 13/100 | 3/10 |
| Specialist | ±1 | 1/52 | 51/320 |
| Direct | None | 1/10 | 19/80 |
| Direct | Extension | 3/88 | 51/320 |
| Direct | ±1 | 0 | 13/160 |
| Broad | None | 0 | 0 |
| Broad | ±1 | 0 | 0 |

A negative best gap can occur even when the best choice uses primitives. The comparator can choose its most successful tied curriculum after the deployment law is known. A fixed selector must commit beforehand. The negative results therefore concern guarantees over **all** comparator ties.

## Why pooling matters

At TV $1/4$ in the specialist ±1 individual case, starting from a single recoded language yields a worst gap of $-79/188$. A mixture of two recodings of the 8:1 source with weights $344/729$ and $385/729$ gives the strictly lower value $-137/324$ after the shared shift. Both codes and the movement of task probability appear in the receipt. The [two-language theorem](THEORY.md#4-exact-worst-transfer-for-a-fixed-pair) proves that at most two recoded sources suffice per adverse comparison at every radius.

## When a private draw helps

For the specialist ±1 individual experiment, suppose the adversary knows the policy but commits to a comparator and deployment **before** observing the curriculum draw. Uniformly omit one of the five macros. Every draw uses the original four-record budget. The exact private minimax value through its first tie is

$$
V_{\rm private}(\rho)=\frac{3}{40}-\frac{8}{5}\rho,\qquad 0\le\rho\le\frac{3}{64}.
$$

At TV $1/64$ this gives $1/20$ versus $3/416$ publicly. The first tie moves from $1/52$ to $3/64$. The [matching upper bound](THEORY.md#7-a-private-randomized-selector) covers every randomized curriculum policy in this experiment. The public bound applies if nature can see the draw.

## Reproduction and limits

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_minimax.py --check
python -B experiments/omega_minimax.py --check --radius 1/4
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

The optional radius queries exact public curves. Use `--write` to regenerate the receipt. It pins the LF-normalized OMEGA-06 digest and includes prefix words, coverage duals, 42 curves, 274 affine pieces and 287 adverse responses at the design radius. Header IDs −1, 0, 1, 2 and 3 denote literal, uniform and direct 4:1, 8:1 and 16:1. Record and task indices start at zero. Each transport triple gives a donor, a recipient and the probability moved.

All results are conditional on the declared finite families, task law, budgets and information available to each side. The transfer prior uses this benchmark's known composition rules and payoff table. It is a design certificate for that benchmark and offers no empirical estimate of generalization by a trained model. The coverage prior can be constructed without the transfer payoff table.
