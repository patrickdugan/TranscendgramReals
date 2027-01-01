# Astra TGR-OMEGA-21 · One curriculum for the full available Distillfall support

**Yes. One deterministic schedule guarantees +2,707 credited root-checkpoints against the best of four ζ and linear references using ledger-wide calibrated class totals.** The same four lists are scored on all 11,915 task roots. The guarantee remains **+1,005** if either half of the ledger loses all count restrictions while the other keeps its calibration. With no count information anywhere the margin falls to **−647**.

[Schedule](schedule.json.gz) · [Selector](../../experiments/tgr21_plan.py) · [Proofs](THEORY.md) · [Bounds](../../experiments/tgr21_bounds.py) · [Study](../../experiments/tgr21.py) · [Receipt](receipt.json) · [Tests](../../experiments/test_tgr21.py)

## What changed from Ω-20

[Ω-20](../TGR-OMEGA-20/REPORT.md) achieved its ceilings with two different schedules, each prioritizing its own evaluation roots. Here the selector receives masked public metadata only. It builds an Ω midrank schedule from the family dictionary. For each skill it counts the roots represented by one task item whose first appearance comes after wave two. LMCB rule switching has 1,723 such roots, compared with 380 for the next skill. The selector adds two priority units to every LMCB item, one unit per checkpoint, then repacks the whole support. The bonus affects priority, without guaranteeing an item moves by two waves.

The packing rule prioritizes unseen items, then their adjusted neutral exposure duration and lower supervised cost. Repeats favor lower prompt cost per supervised token. Exact budget closure, floors, replay and rotation follow [Ω-20](../../experiments/tgr20_schedule.py). The selector constructs replay from the neutral plan and verifies afterward that every replay list matches all four references. It receives no fold assignments, credit flags, calibrated scores or reference task schedules. This rule was developed on a familiar ledger. The comparison is exploratory and uses no new evaluation population.

| Priority bonus | Worst pooled margin | Prompt tokens |
|---|---:|---:|
| 0 | +517 | 9,834,698 |
| 1 | +1,238 | 9,876,214 |
| 2 or more | **+2,707** | 9,996,623 |

The schedule saturates at two for integer bonuses. This establishes optimality in this one-parameter deterministic family. A first-wave capacity argument bounds the global optimum over all feasible schedules and private lotteries between **2,707 and 4,083** in the pooled model. The unrestricted optimum remains open.

## Sharp full-support results

A root-checkpoint credits a task root once at a cumulative checkpoint if any credited item for that root has appeared. Every figure is a difference from a complete reference schedule over the same 47,660 possible root-checkpoints. Reference IDs 0 and 1 identify the original calibration directions. They do not restrict which roots are scored. Each completion is shared between candidate and references.

| Uncertainty model | ζ 0 | Linear 0 | ζ 1 | Linear 1 | Worst |
|---|---:|---:|---:|---:|---:|
| Both original count boxes | 2,708 | 2,710 | 2,709 | 2,708 | **2,708** |
| Ledger-wide class totals only | 2,707 | 2,709 | 2,708 | 2,707 | **2,707** |
| Side 0 unrestricted | 1,009 | 1,005 | 1,012 | 1,005 | **1,005** |
| Side 1 unrestricted | 1,054 | 1,058 | 1,055 | 1,056 | **1,054** |
| All item labels unrestricted | −645 | −647 | −642 | −647 | **−647** |

For the pooled model we add the two interval endpoints within each task class and discard the allocation of counts between folds. Nature can relocate positives across sides. The summed intervals still derive from the pinned [Ω-17 calibration](../TGR-OMEGA-17/THEORY.md#4-calibration-on-the-finite-ledger). The original simultaneous 95% design concerns the recorded count vector under its sampling mechanism. It provides no statistical statement about post-training utility. The one-side tests vary labels while holding the remaining box and both fitted policies fixed.

### How much calibration error matters

Let the error budget count the sum of shortfalls below class lower limits and excesses above upper limits. An extra count can reduce this plan's worst margin by one or two root-checkpoints. The [exact formula](THEORY.md#2-exact-loss-as-count-bounds-weaken) sorts those reductions separately for each reference, then takes the worst comparison. A feasible shared-root witness verifies the reduction. The receipt contains realizing label assignments on both sides of every boundary.

| Model | Last strictly positive budget | Margin | First nonpositive budget | Margin |
|---|---:|---:|---:|---:|
| Separate boxes | 1,558 | +1 | 1,559 | 0 |
| Pooled totals | 1,557 | +1 | 1,558 | 0 |
| Either side unrestricted | 502 | +1 | 503 | −1 |

One unit measures a class-root count outside the interval. It need not correspond to one changed item label. The pooled guarantee is about **5.68 percentage points** of checkpoint-averaged root exposure before adding count error.

## Observed replay and matched budgets

The recorded gains below use the original join flags. Each paired range fixes those flags and lets unjoined items carry unknown credit, shared across both schedules. These sharp post-selection ranges answer a different question from the calibrated bounds above.

| Reference | Recorded gain | Paired range | Prompt tokens saved |
|---|---:|---:|---:|
| ζ 0 | 3,522 | [3,202, 3,616] | 547,648 |
| Linear 0 | 3,520 | [3,200, 3,615] | 536,644 |
| ζ 1 | 3,518 | [3,200, 3,612] | 551,350 |
| Linear 1 | 3,520 | [3,200, 3,615] | 539,505 |

All schedules charge **2,048,000 supervised tokens**, with exactly 307,200 task and 204,800 replay tokens per wave, identical replay assignments, 15 skill floors, full item rotation and no within-half repeats. The new plan uses 9,996,623 prompt tokens, below the cheapest reference's 10,533,267. We enforce a shared upper limit for prompt cost and leave unused capacity unspent. Runtime was not measured.

The [source audit](../TGR-OMEGA-13/REPORT.md) verifies the full 53,946-record logical audit digest and all 12 Worker 1 exports. The schedulable union includes 14,606 distinct items, all 543 dictionary classes and 506 task classes. The original 19,405 admissions included 4,799 items absent from those exports. Claims cover the entire pinned scheduling support shared by the references. They do not extend to a reconstruction with those missing items. Every arm ultimately reaches every supported item. The advantage concerns timing of exposure only. No training, GPU use, paid compute or production change occurred.

## Reproduce

Parent commit `141f5c3bf5bc109bb6753efff2ced8c7372a2136`. From the TGR root with Python 3.12 and the standard library, run

```sh
python -B experiments/tgr21.py --check
python -B -m unittest discover -s experiments -p "test_tgr21.py"
python -B experiments/tgr21.py --check --crosscheck --resolve ../omega13-sources
```

The last command adds an independent Ω-20 count dynamic program for both the pooled and separate models and verifies the original sources. Drop the resolve option when only the compact support is available. The tests also enumerate small label sets at every count-error budget and verify the stored attack bitmaps.

The compressed JSON plan stores four ordered lists of zero-based Ω-13 support indices with the support digest. Receipt keys combine the reference direction with `zzzz` for ζ or `llll` for linear. Item flags are hex bitmaps with item zero at the low bit of byte zero.

Receipt SHA-256 with LF endings is `68c2ce7114d39b91b258a37571b8c707a49f20bb537f4f7fe5770c4d4b2fa0f1`. Uncompressed plan SHA-256 is `ff15910b2018fd2e0f86cc095f7ce593ff5ad22b5665739096125d943f6ddc7a`.
