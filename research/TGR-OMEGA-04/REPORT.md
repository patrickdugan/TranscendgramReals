# Astra TGR-OMEGA-04 · Does Ω transfer across description languages?

**Sometimes.** The 2:1 individual grammar from [OMEGA-03](../TGR-OMEGA-03/REPORT.md) loses its guarantee with one extra bit. A legal ±1-bit recoding even gives a **unique** Ω optimum that loses by 12.1875 percentage points on the unchanged workload. The 8:1 individual grammar survives every ±1-bit recoding. When the same new language drives both selection and deployment, its worst lead is 7.5 points before any further shift. It stays strictly positive for every total variation (TV) radius **below 3/80**, with an attainable tie at 3/80.

[Proofs and sharp bounds](THEORY.md) · [Exact receipt](receipt.json) · [CPU runner](../../experiments/omega_language.py) · [Tests](../../experiments/test_omega_language.py)

## Experiment

The study reuses the 15 semantic classes of OMEGA-03. Ten primitive swaps $L_i,R_i$ act on 11 tiles. Five macros $C_i=L_iR_i$ combine the two swaps in a column. Prefix mass adds over all verified implementations. Ω scores each directly witnessed class once. The comparator counts distinct witnessed primitives. Every tie on either side is resolved against the transfer claim.

| Layout | Feasible selections | Supervised table entries | Primitive optima |
|---|---:|---:|---:|
| Four individual records out of 15 | 1,365 | 44 | 210 |
| Three ring records out of 10 | 120 | 66 | 10 |

A ring record contains either $L_i,R_0$ or $C_i,C_{i+1}$ with cyclic indexing. The shared $R_0$ lowers the incremental value of additional primitive records. Within a layout the budgets are identical. The evaluator concatenates witnessed tables and checks the whole output permutation on each of 100 unseen compositions. There is no fitting, training or hardware acceleration.

Deployment samples the starting class by normalized program mass and a different column uniformly. A primitive starts a same-row pair. A macro precedes another macro with probability $3/4$, otherwise one uniformly chosen side of the new column. The additional TV shift may reweight **all 100 complete tasks**. Gaps below are success probabilities for Ω minus primitive coverage, minimized over languages, both sets of optima and the allowed shift.

The original ratio $\lambda$ compares one macro's mass with one primitive's. The scratch compiler has $K$ distinct length-10 implementations per macro and one length-5 program per primitive, giving $\lambda=K/32$. The direct compiler uses one program per class with lengths 4 and $5+h$ respectively, giving $\lambda=2^{h+1}$. The main cases use scratch $K=64$ and direct $h=1,2,3$. Each admissible recoding preserves all programs, verifier outputs and traces. It may change each length independently within the stated budget, subject to prefix feasibility.

## Which workload is changing?

These are **exact worst gaps before additional TV shift**. The original column uses the original language throughout. The last three columns allow each program to shorten or lengthen by one bit.

| Layout | Ratio | Original | Fixed workload | Coupled | Frozen curriculum |
|---|---:|---:|---:|---:|---:|
| Individual | 2:1 | 3/40 | −39/320 | −79/296 | −15/64 |
| Individual | 4:1 | 1/5 | −19/240 | −41/180 | −1/14 |
| Individual | 8:1 | 13/50 | 13/50 | 3/40 | 1/26 |
| Ring | 4:1 | 53/120 | 4/15 | 7/120 | 7/48 |
| Ring | 8:1 | 14/25 | 7/20 | 13/80 | 47/160 |
| Ring | 16:1 | 23/36 | 23/36 | 53/120 | 53/120 |

* **Fixed workload** reselects Ω under the new language and evaluates on the original deployment law. Use this comparison when swapping the coding convention for an existing benchmark.
* **Coupled** reselects Ω and derives the deployment law from that very same recoding. Using two independently adversarial codes would change the question.
* **Frozen curriculum** retains the original Ω selections and changes only the deployment law. At 8:1 the omitted macro can become much more likely. The strict TV radius shrinks from 3/80 under reselection to 1/52.

## Joint language and shift stress test

An extra bit only permits length changes in $[0,1]$, giving at most twofold relative distortion. A ±1-bit edit permits $[-1,1]$ and up to fourfold distortion. The next table uses the coupled comparison. The last two columns use ±1 bit. A zero radius means strict dominance already fails at the center.

| Layout | Ratio | Gap with extension only | Gap with ±1 bit | First nonpositive TV | Gap at TV 1/64 |
|---|---:|---:|---:|---:|---:|
| Individual | 2:1 | −41/200 | −79/296 | 0 | −367/1248 |
| Individual | 4:1 | 3/40 | −41/180 | 0 | −373/1440 |
| Individual | 8:1 | 1/5 | 3/40 | 3/80 | 7/160 |
| Ring | 4:1 | 13/80 | 7/120 | 7/240 | 13/480 |
| Ring | 8:1 | 53/120 | 13/80 | 13/160 | 21/160 |
| Ring | 16:1 | 14/25 | 53/120 | 53/240 | 197/480 |

**Why reoptimize after shift?** In the 2:1 individual case, the nominal coupled witness selects records $(0,1,5,10)$. Only $1/296$ of its probability lies on tasks where Ω wins. At TV $1/64$ this pair and code yield $-677/2368$ after the worst shift. A different code selects $(0,5,10,11)$ and attains the lower value $-367/1248$. Subtracting $2\rho$ from the original negative margin would overstate the loss.

**Separation can outlast transfer.** With scratch $K=48$ on the ring, even one-sided extension by one bit leaves 30 reachable Ω choices and zero shared primitive optima. The coupled margin is $9/440$, reaches zero at TV $9/880$ and falls to $-19/1760$ at $1/64$. Under the fixed workload the latter gap is still $97/1120$.

## How many bits break the guarantee?

The entries are the **first failing integer allowances** for fixed and coupled comparisons, both at zero shift and at TV 1/64. For each entry the receipt certifies the last safe allowance and gives a shared optimizer at the first failure. Larger allowances retain the counterexample.

| Layout | Ratio | Extensions only | Symmetric ± bits |
|---|---:|---:|---:|
| Individual | 2:1 | 1 | 1 |
| Individual | 4:1 | 2 | 1 |
| Individual | 8:1 | 3 | 2 |
| Ring | 4:1 | 3 | 2 |
| Ring | 8:1 | 4 | 2 |
| Ring | 16:1 | 5 | 3 |

For $\lambda=2^j$ along these paths, individual records tolerate total shortening plus extension strictly below $j$ bits. Ring records tolerate up to and including $j$. The [continuous margin formula](THEORY.md#5-closed-phase-boundary-for-the-two-layouts) gives the corresponding radius for intermediate ratios under its stated assumptions.

## Counterexamples and controls

1. In the individual 2:1 grammar, extending every macro program by one bit gives all 15 classes equal mass. All 1,365 feasible choices tie. To force a **unique reversal**, shorten every program for $L_0,L_1,R_0,C_0$ by one bit and lengthen the others by one. Total prefix mass is $35/64$. The optimizer spends a slot on $C_0$ even though both constituent primitives are present. It solves $9/320$ of the original workload by probability, against $3/20$ for four left primitives.
2. Complementing every bit preserves every mass. A common two-bit prefix scales every raw mass by $1/4$ and preserves rankings and normalized probabilities.
3. **Outside the recoding model**, increasing scratch plans from 1 to 64 preserves every shortest description length. Macro mass increases 64-fold and all 210 primitive optima give way to five all-macro optima. A bound on shortest lengths alone cannot control summed algorithmic mass.

## Reproduction and limits

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_phase.py --check
python -B experiments/omega_language.py --check
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

Use `--write` on the second command to regenerate the receipt. The runner pins the LF-normalized OMEGA-03 receipt digest. Across 24 rows it verifies 67 comparisons. It counts feasible program length assignments exactly and bounds the entire family analytically. For example each direct ±1 case admits $3^{15}=14,348,907$ length assignments. The verifier reconstructs prefix codes at the attained bounds. Every probability and comparison uses integers or rational arithmetic.

The receipt lists length edits in vocabulary order and record IDs starting at zero. The primary witness certifies the nominal minimum and the first nonpositive shift. The sample at TV 1/64 carries its own code and pair. Each movement triple gives a donor task index, recipient task index and probability moved, using the receipt's task order. The tests independently replay the movements, verify program behavior, check ring optimizer regions on a nonuniform grid and cross-check the 8:1 bound by enumerating 243 macro length assignments after bounding the primitive terms.

The conclusions concern finite, fully verified grammars, the declared composition rule and this deployment family. They do not establish language invariance of universal Ω or predict trained-model behavior. Other continuations, extra programs, changes of semantic equivalence or recodings beyond the budgets require fresh analysis.
