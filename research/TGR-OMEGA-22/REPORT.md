# Astra TGR-OMEGA-22 · One globally optimal Distillfall schedule

**The deterministic minimax value is exactly +3,663 credited root-checkpoints.** The [four-wave schedule](schedule.json.gz) attains it. No other feasible single schedule can guarantee +3,664 against the four fixed ζ and linear references under the [Ω-21 pooled class counts](../TGR-OMEGA-21/REPORT.md). The gain equals 7.686 percentage points of the 47,660 possible root-checkpoints. It improves Ω-21's lower certificate by 956, or 2.006 points.

[Proof note](THEORY.md) · [Receipt and attaining labels](receipt.json) · [Branch certificate](proof.json.gz) · [Lottery certificate](lottery.json.gz) · [Verifier](../../experiments/tgr22.py) · [Tests](../../experiments/test_tgr22.py)

## What the result covers

The same ordered lists serve all 11,915 task roots. There is no routing by fold or response to hidden item labels. The offline optimization uses pooled calibrated intervals and the durations in all four reference plans. These inputs depend on earlier calibration. Ω-21's public-metadata heuristic used neither. The optimum applies to the fixed pooled instance, with no claim that this construction is calibration blind or that its performance generalizes to a new ledger. No uniqueness claim is made.

| Policy class | Ω-21 bounds | Ω-22 certified bounds |
|---|---:|---:|
| One deterministic plan | [2,707, 4,083] | **[3,663, 3,663]** |
| Private draw, labels fixed before the draw | [2,707, 4,083] | [3,663, 3,678.410368628034] |

The continuous upper bound applies to arbitrary distributions over feasible schedules. The optimum for a private lottery remains open. If the adversary sees the entire draw before choosing its response, every realization is bounded by 3,663 and the deterministic optimum also solves that game.

## Matched comparison

| Complete reference | Sharp pooled margin | Recorded gain | Paired range | Prompt tokens saved |
|---|---:|---:|---:|---:|
| ζ 0 | 3,664 | 4,705 | [4,374, 4,715] | 333,231 |
| Linear 0 | 3,663 | 4,703 | [4,373, 4,713] | 322,227 |
| ζ 1 | 3,663 | 4,701 | [4,372, 4,711] | 336,933 |
| Linear 1 | 3,663 | 4,703 | [4,373, 4,713] | 325,088 |

Each comparison uses one shared labeling of the candidate and reference. The first column of results lets nature relocate positives across the original partitions within the pooled count intervals. The recorded column uses the pinned join flags. The paired ranges fix recorded flags and vary unjoined items jointly. These are different questions. Removing every count restriction gives this plan a worst margin of **−487**. The optimality result depends on the calibrated uncertainty set.

Each wave spends exactly **307,200 task and 204,800 replay supervised tokens**. The total is 2,048,000. The checker enforces all 15 skill floors, complete rotation, no item repeats within either half, and the identical ordered replay subsequence in each wave. The plan spends 10,211,040 prompt tokens under the common ceiling of 10,533,267. Prompt savings are left unused. Every arm reaches the entire support by the last wave. The measured advantage is earlier credited exposure.

The [source audit](../TGR-OMEGA-13/REPORT.md) covers 53,946 logical records and the 12 Worker 1 exports. The scheduling support is their pinned union of 14,606 items with 543 classes including 506 task classes. Of 19,405 original admissions, 4,799 were absent from these exports. The certificate does not extend to a hypothetical reconstruction of those items. No training, GPU, paid compute or changes to Aleph were involved. Neural outcomes are unknown.

## How the last point was excluded

For the lower bound, CPU optimization searched over grouped first-exposure deadlines. Expanding groups and completing the packing with the Ω-20 assignment routine produced the stored integer witness. Its provenance as a search result is immaterial to the proof. The verifier recomputes every token charge and all four worst cases directly from the witness. A second count dynamic program checks the margins independently.

For the upper bound, the [relaxation](../../experiments/tgr22_lp.py) keeps the first two waves and grants extra freedom later. A [five-skill projection](../../experiments/tgr22_project.py) bounds how much exposure can be bought with a given first-wave and first-half spend. The [integer verifier](../../experiments/tgr22_cut.py) checks both children of each split and all multiplier residuals. Twenty-one leaves are strictly below 3,664. The largest of those bounds is 3,663.994438570300421.

The final leaf starts at a priced ceiling of about 3,664.4444. A [dynamic program](../../experiments/tgr22_dp.py) keeps all combinations close enough to reach 3,664. Only two combinations survive the common cost envelope. Both need exactly the same score against every reference. Linear 1 requires nine extra agonist-budget tokens for that score. The remaining slack is four tokens in one case and zero in the other. Both exceed the 614,400 first-half task cap. See the [derivation](THEORY.md) for the pruning proof and the precise scope of those shortfalls.

## Reproduction

Parent commit `8997082f20df96f89f83d9cd8a644a99151f01ca`. From the TGR root, verification uses Python 3.12 and the standard library.

```sh
python -B experiments/tgr22.py --check
python -B -m unittest discover -s experiments -p "test_tgr22.py"
python -B experiments/tgr22.py --check --crosscheck --resolve ../omega13-sources
```

The final command adds the independent Ω-20 dynamic program and the original source frames. Omit the resolve option for the compact checkout. The optional [CPU certificate generator](../../experiments/tgr22_tree.py) uses NumPy and highspy 1.16.1. Run `python -B experiments/tgr22_tree.py ../omega22-rebuilt` to produce the two upper certificates in a separate directory. The verifier needs neither library. Solver choices may change witness bytes across environments.

The schedule stores ordered zero-based indices into the Ω-13 support. Check the support digest in the receipt before using it. Keys `0zzzz`, `0llll`, `1zzzz`, `1llll` follow the table order. Each attack bitmap uses item zero at the low bit of byte zero. The summary's credited field is zero because the packing input is masked. The paired fields are evaluated separately after validation.

Receipt SHA-256 with LF endings is `9d11a45fc4621a83f0872eb7d3de1841d065c569a89130b78720dfd7a7b7fa0b`. The canonical schedule digest is `5eab8b17980e5afc10702e34423978472453d744965619be4afb58e8c31fda82`.
