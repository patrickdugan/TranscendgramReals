# TGR-OMEGA-02 — Conditional algorithmic probability under distribution shift

**For the OMEGA-01 grammar, use prefix mass as a tie-breaker among primitive-optimal selections.** One additional primitive outweighs all longer descriptions and the unresolved budget together. Exact enumeration confirmed the resulting inclusion on all 24 packs. Weighting narrowed the set of primitive maximizers on 20 packs and left it unchanged on four.

The choice among ties mattered. With uniform sampling among each objective's optima, the Ω curriculum's mean advantage on unseen compositions was **1.022 percentage points** at the verified prior. Its worst-case advantage was **0.946 points** at total variation (TV) radius 1/64, including uncertainty about unresolved programs. The corresponding interval for the two actual RCO selections was **−0.064 to +0.259 points**. A preference for weighted RCO is unresolved on this panel.

[Proofs and examples](THEORY.md) · [Rational certificates](receipt.json) · [Selections and class outcomes](packs.jsonl) · [Reproduction](#reproduction)

## Sequential finding

For a fixed class distribution and monotone Boolean task success, an earlier batch increases the expected marginal value of a later one exactly when the mass of tasks unlocked by their combination exceeds the mass solved by either alone. For stochastic transitions the interaction is the conditional expectation of the next marginal minus the current one. A realized observation adds an information effect. Even when every class individually exhibits diminishing returns, a particular observation can increase the posterior marginal. The [two-vertex test](THEORY.md#observed-outcomes-and-adaptive-diminishing-returns) detects violations that checking pure beliefs misses.

The smallest policy experiment uses a complementary task, a redundant task and a competing two-skill task. At radius 5/32 all feasible deployment laws still give positive interaction between A and B, with minimum **+1/16**. Yet choosing AB over the primitive-maximizing XY has worst-case advantage **−1/16**. After the same paid observation on both sides, the policy choosing XY on a competing-task hint and AB otherwise has worst-case advantage **+7/32** over always choosing XY. It maximizes that guarantee among all 36 deterministic two-branch policies. This is an exact finite example with specified likelihoods.

In the larger transfer panel we grouped each fixed schedule in pairs of records, replay first and then fresh records in index order. For prefix RCO, the first two batches jointly unlocked **5,167** task-pack pairs and duplicated **2** across 24 × 1,608 tests. At radius 1/64 the conditional mean change in the second batch's marginal was **+13.44 to +14.12 points**. For primitive RCO it was **+13.82 to +14.45**. Both benefit from complementarity. The diagnostic examines the first two batches of an already selected schedule and does not optimize order.

## Comparison design

- The local [OMEGA-01 receipt](../TGR-OMEGA-01/receipt.json) is pinned by its LF-normalized SHA-256 in the [runner](../../experiments/omega_shift.py). The original 12 packs use seeds 7100–7111. The additional 12 use 7200–7211. All 72 original weighted and primitive decisions were reproduced. The additional packs shuffle records in the same grammar and share the test functions.
- Each pack has 16 records, each containing two full eight-tile behavior tables. Select two of four replay and four of twelve fresh records without replacement. Every feasible draw spends **96 supervised slots including 32 replay**. There are 2,970 choices per pack, hence 71,280 pack-selection pairs. Budgets also hold for each realization of every randomized comparator.
- We reused the [unchanged solvers](../../experiments/omega_selectors.py). RCO and feasible-swap QUBO-SA each propose 96 candidates including repeats. The two objectives weight verified class coverage by raw prefix mass or reward only distinct primitives. Enumeration scores every feasible choice. Exact ties are either resolved by first record tuple or uniformly averaged. We also evaluate a seeded uniform draw and the exact expectation of uniform sampling over the whole feasible set. Floating point is confined to heuristic search and display in the TGR comparison.
- The [FATE-ANNEAL comparison](https://github.com/MoralityLabAI/Compactification-Theory/blob/e8229914989c1b22513997d552f4479222c6bf72/experiments/fate-anneal-01/REPORT.md) motivates holding the feasible set fixed. Here cardinalities exactly enforce the two budgets. The solvers use the OMEGA-01 equal-cost specialization. No FATE model, training loop or variable-cost repair is run.

### What shifts

Sample one of 20 semantic contexts, then uniformly complete its canonical instruction prefix to a test rule with four distinct operations. A context is a distinct verified behavior table. Its canonical spelling fixes the continuation law. We retained the 1,608 OMEGA-01 held-out functions after deduplication and exclusion of training and calibration aliases. The 20 conditional panels have 196–205, 28–30 or 3–5 functions for prefixes of length one, two or three, respectively. A function can occur under several contexts. These are explicit conditional draws, never independent replicas.

The symbolic learner only composes selected tables. Success requires the entire held-out mapping. We cross-check direct execution for each recorded schedule against a separate segmentation count. The class advantage is a difference in these success fractions, **not** a difference in selection utility. The test law changes the prevalence of contexts, with fixed within-context continuations. OMEGA-01's headline used a flat average over unique test functions, so its percentages have a different denominator.

At tick 4 the raw verified mass is $545/1024$. Each of 20 typed slow programs may add $1/4096$ to its own class or contribute zero. This gives $2^{20}$ possible acceptance patterns under the conservative information available at cutoff. The actual interpreter accepts all 20 by tick 7. Our uncertainty model allows rejection at cutoff even though later execution settles the result. Normalize by the accepted total of each completion and allow deployment to move up to $\rho$ in TV from that law. The sorted filling theorem reduces the discrete search to at most 21 totals. The primary comparison uses one shift shared across packs. For an adversary that sees the pack before choosing a distribution, the average of per-pack minima is reported separately.

## Outcomes

Mean exact solve percentages over 24 packs. Uniform contexts puts equal mass on each of the 20 starting classes. Triple contexts puts equal mass on the four three-operation starts. These are stress distributions, with no claim that they are within the 1/64 ball.

| Selection | Verified prior | Fully resolved prior | Uniform contexts | Triple contexts |
|---|---:|---:|---:|---:|
| Uniform draw | 10.00 | 10.10 | 21.05 | 42.66 |
| Uniform feasible expectation | 11.91 | 12.01 | 22.54 | 43.86 |
| Primitive RCO | 82.95 | 82.98 | 86.93 | 93.68 |
| Ω RCO | 83.05 | 83.09 | 87.02 | 93.32 |
| Primitive QUBO-SA | 62.66 | 62.71 | 68.46 | 79.11 |
| Ω QUBO-SA | 70.66 | 70.70 | 75.49 | 84.62 |
| Primitive exact, first | 82.80 | 82.83 | 86.54 | 92.52 |
| Ω exact, first | 83.91 | 83.95 | 88.47 | 94.44 |
| Primitive exact, uniform ties | 82.05 | 82.08 | 85.17 | 91.16 |
| Ω exact, uniform ties | 83.07 | 83.11 | 86.99 | 93.04 |

Ω minus primitive, in **percentage points** at radius 1/64. The last column gives the smallest TV radius, as a percentage, at which some source completion and deployment law permit a tie or loss. The crude lower bound charges the full payoff range for TV and unresolved mass. Both endpoints of each sharp interval are attainable.

| Matched pair | Nominal | Crude lower | Sharp interval | Pack-aware lower | First nonpositive TV |
|---|---:|---:|---:|---:|---:|
| RCO | +0.1032 | −0.1465 | [−0.0641, +0.2592] | −0.2811 | 0.9282% |
| QUBO-SA | +7.9990 | +7.5674 | [+7.7202, +8.2132] | +6.7245 | 62.3248% |
| Exact, first | +1.1049 | +0.8796 | [+0.9831, +1.2600] | +0.7840 | 19.1353% |
| Exact, uniform ties | +1.0218 | +0.8895 | [+0.9458, +1.1156] | +0.7579 | 37.3637% |

**Where sharpness matters.** On the 12 additional RCO packs alone, the range bound is −0.110236 points. The exact lower bound is $4697487979459/502453832131964160$ in probability, or **+0.000935 points**. The reversal radius is 1.569369%, barely above 1/64. The original 12 packs give a lower bound of −0.212502 points. The small positive result on the additional packs is a sensitivity example, with no statistical inference about fresh task families.

**Solver effects.** Both RCO arms achieved the maximum possible primitive count in all packs. Primitive QUBO-SA missed it in 11 packs and weighted QUBO-SA in six. Their large difference combines search error and tie choice. Only eight packs individually certify a strict win for exact uniform tie averaging at 1/64. The positive *mean* guarantee cannot be applied to every pack or an arbitrary primitive tie policy. All comparisons concern synthetic rules, with no neural performance inference.

## Floodgates schedule check

The pinned [FG-RCO-01 protocol](https://github.com/MoralityLabAI/HybridTRMLDT/blob/8a16f389b0d6d352cf48c838d715b449ed747d19/research_gym/benchmarks/floodgates_gym/FG-RCO-01.md) uses two period classes. We built a separate finite grammar for that interface. Eleven four-bit codes identify the possible first tokens. Even controls repeat the last token and odd controls repeat the last two. The verifier checks all 11 × 11 × 11 control and suffix pairs over the full 12-token continuation. This exhausts the relevant input coordinates for the pinned rule. Five unused codes carry no program mass. The [grammar receipt](fg_grammar.json) freezes the [class masses](fg_class_masses.json), 3/8 and 5/16, before scheduling. These are subprobabilities for the gym alone.

On the default 96 actual adapter-training roots, each arm consumed a **scheduled** 11,520 supervised tokens, zero replay, 180 steps of 16 examples and identical cuts. Uniform covered 829 distinct root/cut pairs. Primitive, weighted and equal-total-weight RCO all covered 864. Weighted RCO and the equal-total control both allocated 1,669 and 1,211 exposures to the two periods. All four small smoke schedules covered 16 pairs at 64 tokens each. See [schedule hashes and counts](fg_schedules.json). A balanced synthetic control also reproduced the pinned 829/864 counts.

Seven pinned curriculum tests, compilation and the untrained greedy-verification, causality and cache rollback self-test passed locally. The [pinned smoke entry point](https://github.com/MoralityLabAI/HybridTRMLDT/blob/8a16f389b0d6d352cf48c838d715b449ed747d19/research_gym/benchmarks/floodgates_gym/fg_rco.py) calls both target and adapter fitting. It was excluded under the no-training constraint. Schedule coverage alone supplies no measurement of acceptance, accuracy, throughput or speedup.

## Reproduction

From the TGR root, use CPython 3.12 and the standard library for the theory and matched panel.

    python -B experiments/omega.py --check
    python -B experiments/omega_shift.py --check
    python -B -m unittest discover -s experiments -p "test_omega*.py" -v

`--check` recomputes the results from recorded choices. The auditor uses shared fixture code and never needs to import the heuristic solvers. It checks the consequences of the choices. `python -B experiments/omega_shift.py --write` reruns both selectors and replaces the two panel receipts. The [tests](../../experiments/test_omega_shift.py) also use an independent capped-payoff dual for all 12 group-by-method comparisons, both endpoints at four radii and the reversal thresholds. Small grids exhaust feasible atoms and deployments and include a strict continuous-relaxation gap, tampering and null-history checks.

For the optional schedule check, use a local copy of the [pinned gym directory](https://github.com/MoralityLabAI/HybridTRMLDT/tree/8a16f389b0d6d352cf48c838d715b449ed747d19/research_gym/benchmarks/floodgates_gym) with NumPy and CPU PyTorch. From that directory run

    python -B -m unittest -v test_curriculum
    python -m py_compile curriculum.py gym.py fg_rco.py
    python -B gym.py --selftest

From TGR, point the [schedule checker](../../experiments/omega_shift_fg.py) at that directory. The checker validates source blob IDs before import.

    python -B experiments/omega_shift_fg.py --gym PATH_TO_PINNED_GYM --check

Use `--write` in place of `--check` only to regenerate the three gym receipts. The experiment uses local CPU work with no training, accelerators or paid compute.
