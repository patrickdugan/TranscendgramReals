# Astra TGR-OMEGA-23 · The value of a private curriculum draw

**Yes. Private randomization buys 14.365759 expected credited root-checkpoints on the pinned Distillfall game.** The optimal lottery guarantees **+3,677.365759** against the four complete ζ and linear schedules. Its expected margin equals 7.715832 percentage points of the 47,660 possible root-checkpoints. The incremental advantage over Ω-22 is **0.030142 percentage points**.

| Information available when nature chooses labels and reference | Optimal guaranteed margin |
|---|---:|
| One deterministic schedule | 3,663 |
| Distribution and realized draw | 3,663 |
| Distribution alone | 3,677.365759… |

The exact private value is **34504174721380723531 / 9382850926826778**. Both certificates give this fraction. The prior continuous ceiling of 3,678.410368628034 was 1.044609 higher. The gap is closed for arbitrary distributions over matched schedules.

[Proof and derivation](THEORY.md) · [Lottery](lottery.json.gz) · [Upper certificate](proof.json.gz) · [Receipt with four attaining attacks](receipt.json) · [Sampler and verifier](../../experiments/tgr23.py) · [Bound checker](../../experiments/tgr23_bound.py) · [Tests](../../experiments/test_tgr23.py)

## What the lottery does

Choose one of 77 templates with the stored rational probabilities. Then independently draw uniform cyclic shifts within 44 disjoint groups covering 576 items. Each shift moves an item's entire four-wave membership. Every draw gives a single schedule for the full support. The controller never routes by fold. It uses the pooled calibration intervals and the four complete reference durations during offline construction. It does not query the hidden label assignment.

Each of ζ 0, linear 0, ζ 1 and linear 1 has the same exact worst expected margin. The four label witnesses can differ. The expectation is over the private draw with the labels held fixed. There is no per-draw promise of beating 3,663. A disclosed seed can erase the information advantage. If the draw must be public before the response, use the [Ω-22 deterministic optimum](../TGR-OMEGA-22/REPORT.md) for that game.

| Constraint | Guarantee for every draw |
|---|---:|
| Task supervised tokens per wave | 307,200 |
| Replay supervised tokens per wave | 204,800 |
| Total supervised tokens across four waves | 2,048,000 |
| Prompt tokens | ≤10,209,754 under a 10,533,267 ceiling |
| Skill floors | All 15 met in every wave |
| Ordered replay | Identical in each corresponding wave |
| Coverage | All 14,606 items, no repeats within either half |

The [receipt](receipt.json) gives minimum spending by skill across all waves and templates. Prompt headroom is unused. The score measures earlier credited exposure on 11,915 roots in 506 task classes. The [source audit](../TGR-OMEGA-13/REPORT.md) covers 53,946 logical records and 12 Worker 1 exports. The 4,799 original admissions absent from those exports are outside the claim. Pooled count restrictions matter. This result does not establish robustness to new ledgers or other uncertainty sets. Neural transfer remains unknown. CPU only, no training or changes to Aleph.

## How the gap closed

The earlier expectation relaxation allowed fractional token allocations that could not all be assembled from whole items. Eight modular inequalities and three skill-specific payment bounds constrain the expected counts to respect additional restrictions valid in every draw. The resulting upper certificate applies even to lotteries using schedules outside the published templates.

For discovery, CPU searches used HiGHS 1.16.1, local schedule columns and exact rational reconstruction of the active linear equations. Feasible first-half allocations were coupled into templates, then completed with the later waves. The two compressed files preserve the solutions to these searches. Reproduction checks the witnesses independently using standard-library Python. It does not rerun the exploratory optimizer. In particular the checker verifies the expected maxima for multi-item attacks, where replacing a maximum by the largest mean alone could give a loose bound.

## Reproduction

Parent commit `621828b45f1ce954b36ae13e742a955a99ee8ca5`. From the TGR root with Python 3.12, run

```sh
python -B experiments/tgr23.py --check
python -B -m unittest discover -s experiments -p "test_tgr23.py"
python -B experiments/tgr23.py --check --resolve ../omega13-sources
python -B experiments/tgr23.py --check --draw example.json --seed 23
```

The third command additionally needs the original source frames. The last command produces a reproducible demonstration in a new file. Omit `--seed` for a private draw from the system random source. Keep that output private until the response is fixed. The sampler uses exact integer tickets and zero-based indices into the pinned Ω-13 support. Verify the support digest before resolving indices. Each template contains a probability string and a hex string with one byte per item, bit zero for the first wave. Each cycle stores support indices in rotation order.

In the upper certificate, row and variable indices follow the [relaxation](../../experiments/tgr23_bound.py). Index zero in a skill price list stores its cap. In the receipt, reference keys `0zzzz`, `0llll`, `1zzzz`, `1llll` denote ζ 0, linear 0, ζ 1 and linear 1. Attack bitmaps use the low bit of byte zero for item zero. The receipt SHA-256 with LF endings is `1d16e4d48c74d5df17e2af216a436bc2f8fc3717de4e3acee1aadd16a4bddb56`.
