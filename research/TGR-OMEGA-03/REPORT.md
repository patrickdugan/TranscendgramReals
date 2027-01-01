# TGR-OMEGA-03 — Disjoint optimal curricula and transfer under shift

**The selection and transfer boundaries differ.** In one finite grammar every Ω optimizer selects four composites and every primitive optimizer selects four primitives. The two sides share no training records. When 75% of macro starts lead to another macro, even the weakest Ω selection beats the strongest primitive selection by **7.5 percentage points**. When only 12.5% do, even the strongest Ω selection loses by **1.25 points**. Only the workload changed.

[Derivations](THEORY.md) · [Exact receipt](receipt.json) · [Grammar and interpreter](../../experiments/omega_grammar.py) · [Experiment](../../experiments/omega_phase.py) · [Tests](../../experiments/test_omega_phase.py)

## What changed from OMEGA-02

[OMEGA-02](../TGR-OMEGA-02/REPORT.md) could only refine ties among primitive maximizers. Here a macro is a composition of two tile swaps. The scratch grammar gives it $K$ verified implementations through distinct temporary tiles. Each macro program costs ten bits, versus five for a single swap. Together they give each macro $\lambda=K/32$ times the mass of a primitive. A second, direct grammar uses one description per behavior and lets us test ratios 4 and 8 without counting aliases.

We exhaustively scored 1,365 choices of four individual records and 120 choices of three paired records arranged on a ring. Each record in a comparison costs the same, for totals of 44 or 66 supervised output slots respectively, with no replay. We compare selectors **within** each budget. The dictionary evaluator uses only lookup and composition. No training or parameter fitting took place.

## Selection phases

Let $\lambda$ denote the ratio of one macro's total prefix mass to one primitive's mass. Both grammars use the same semantic vocabulary. We checked every scratch count $K=1,\ldots,64$ against the phase theorem.

| Records | Ratio | Ω optima | Also primitive-optimal | Largest number of shared records across a pair |
|---|---:|---:|---:|---:|
| Individual | below 1 | 210 | 210 | 4 |
| Individual | 1 | 1,365 | 210 | 4 |
| Individual | above 1 | 5 | 0 | 0 |
| Ring | below 1/2 | 10 | 10 | 3 |
| Ring | 1/2 | 85 | 10 | 3 |
| Ring | between 1/2 and 2 | 25 | 0 | 1 |
| Ring | 2 | 30 | 0 | 1 |
| Ring | above 2 | 5 | 0 | 0 |

With individual records, separation starts at $K=33$. Ring records share a primitive, so two new macros can replace just one marginal primitive. Separation starts at $K=17$ even though each macro then weighs much less than a primitive. At $K=64$ the ring has a second transition. Both mixed and pure macro solutions are optimal, which matters for any claim that covers all ties.

## Transfer certificate

All 100 held-out functions differ from one another and from every demonstrated function. We sample the starting class by normalized program mass. A primitive gets a different primitive in its row. A macro gets a second macro with probability $s$, otherwise one isolated primitive. The next column always differs from the first. We evaluate the entire eleven-tile mapping. No partial credit is awarded for knowing a constituent.

Let $G$ be the weakest Ω accuracy minus the strongest primitive accuracy. The exact certificate for all tied selections and all shifts over complete tasks of TV radius $\rho$ is **$G>2\rho$**. A tie at the boundary invalidates strict preference. The [theory](THEORY.md) derives $G$ as a function of grammar, record structure and continuation law, including a starting-class distribution that differs from the selection prior.

| Records | Ratio | $s$ | Nominal worst gap | First TV allowing a tie or loss | Worst gap at TV 1/64 |
|---|---:|---:|---:|---:|---:|
| Individual | 3/2 | 1/2 | −3/70 | 0 | −83/1120 |
| Individual | 2 | 1/8 | −9/80 | 0 | −23/160 |
| Individual | 2 | 1/2 | 0 | 0 | −1/32 |
| Individual | 2 | 3/4 | **3/40** | **3/80** | **7/160** |
| Individual | 8 | 3/4 | 13/50 | 13/100 | 183/800 |
| Ring | 3/4 | 3/4 | 9/440 | 9/880 | −19/1760 |
| Ring | 3/2 | 1/2 | 9/140 | 9/280 | 37/1120 |
| Ring | 2 | 1/8 | −11/320 | 0 | −21/320 |
| Ring | 4 | 3/4 | 53/120 | 53/240 | 197/480 |

**A concrete reversal witness.** Take the highlighted case. All five Ω optima solve 9/40 of the source distribution. The best of the 210 primitive optima solves 3/20. For records 10–13 versus 0–3, move 3/160 from each of test tasks 40 and 41 to task 0. These indices are zero-based in the receipt. Both policies then score 3/16. A further small move in the same direction reverses the ordering. At radius 1/64 every pair retains at least **4.375 points** of advantage.

**Why checking every tie matters.** On the ring at ratio 2 and $s=1/8$, the mixed Ω profile has a minimum margin of $1/160$, while the pure-macro profile has $-11/320$. Reporting only a favorable optimizer would hide a failure even without shift.

### Unresolved program mass

A separate ring audit freezes selection after verifying 23 plans per macro and withholds the outcome of each 24th plan. This is a verifier information cutoff, with five possible additional contributions of $1/1024$ each. Under the conservative assumption that each may pass or fail, we enumerate all 32 completions and renormalize the accepted mass separately. All eventual Ω optima remain within the 25 frozen Ω optima, disjoint from the ten primitive optima.

At $s=3/4$ the uniform guarantee over frozen optimizers and all completions lasts for $\rho<53/6976$, about **0.760% TV**. One additional acceptance is worst. Zero acceptances give $53/6960$ and the actual five acceptances give $9/880$. Checking only the two endpoints would overstate robustness.

## Scope and replay

These are exact conditional statements for deliberately constructed codebooks and a dictionary that can concatenate known tables. A learner that infers missing primitives from a composite or a workload with other continuations can change the comparison. The natural deployment unit here is a full task. Radius values are not interchangeable with the context-only shifts of OMEGA-02. This is a finite CPU study with no neural model, optimizer approximation or paid compute.

From the TranscendgramReals root, with CPython 3.12 and the standard library, run

    python -B experiments/omega_phase.py --check
    python -B -m unittest discover -s experiments -p "test_omega_phase.py" -v

The checker rebuilds the codebooks, optimum sets, phase transitions, trial outcomes, task-level witnesses and pending-program audit. The tests include a separate integer transport calculation over all 100 tasks for all 6,100 cross-pairs in the nine reported cases. They also compare explicit table execution against the symbolic counts and check source ratios independent of selection. Use `python -B experiments/omega_phase.py --write` to regenerate the [receipt](receipt.json). Its `changes` entries are triples of donor task, recipient task and mass. All saved probabilities and gaps are exact rational strings.
