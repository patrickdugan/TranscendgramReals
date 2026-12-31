# Astra TGR-OMEGA-26 · Which responses determine the leakage threshold?

**The unrestricted crossing remains open.** The certified interval for the fixed Ω-23 lottery on Distillfall is now **[0.342077008833685, 0.384612648216687] bits** per complete draw. This removes **35.80%** of the width left by Ω-25. The lower endpoint guarantees strict advantage at smaller budgets. The upper endpoint admits a strategy that forces a tie or worse.

| Information budget | Certified conclusion for the credited root-checkpoint margin |
|---|---|
| 0 bits | Ω-23 guarantees 3,677.365759 against Ω-22's deterministic 3,663 |
| 0.34 bits | Ω-23 still guarantees more than 3,663.04498 |
| 0.35 bits | The unrestricted comparison is unresolved |
| 0.384612648216687 bits | An 11-pattern channel reaches at most 3,663. The original nine patterns still leave the margin above 3,663.02567 |

[Proof](THEORY.md) · [Receipt](receipt.json) · [Universal certificate](proof.json.gz) · [Channel](channel.json.gz) · [CPU verifier](../../experiments/tgr26.py) · [Tests](../../experiments/test_tgr26.py)

## What the two restricted games establish

A response pattern specifies a complete comparator and a shared label bitmap. Each family includes all translations of those bitmaps on isolated cycles. An adversary may choose **any** conditional distribution on the resulting responses. The restricted thresholds have rigorous two-sided enclosures.

| Response family | Lower bound in bits | Upper bound in bits | Joint rows after grouping |
|---|---:|---:|---:|
| Original nine from [Ω-25](../TGR-OMEGA-25/REPORT.md) | 0.386102982201718 | 0.386102982202154 | 1,246,446 |
| Eleven selected in Ω-26 | 0.384612648215489 | 0.384612648216687 | 173,082 |

The intervals are disjoint by more than 0.00149033 bits. **Every globally optimal attack must go outside the original nine patterns.** Reoptimizing how often they are used cannot close the gap. The eleven patterns were selected afresh, so their family need not contain the original family. Its lower endpoint has no force against omitted responses.

The new evaluator integrates all six shared phases jointly and tilts the isolated translations exactly. Grouping preserves the vector of payoffs across all represented patterns. These groups depend on the bitmaps. Their counts can decrease when the number of patterns increases. Both calculations cover the same 20,201,400 underlying template and phase rows. With tilt 1.0409252435718, the eleven-pattern channel has expected excess in \([-1.9651,-1.9650]\times10^{-11}\). Average divergence to the proposed output law bounds the information cost from above. Its slight excess over actual mutual information is harmless for feasibility.

## What protects against arbitrary leakage

The [universal verifier](../../experiments/tgr26_bound.py) improves the lower endpoint from 0.3200227477 bits. It bounds the large shared cycle by a cubic exponential envelope and 2,296 nonnegative pattern probabilities. It keeps a quadratic penalty for the selected count in every shared cycle. Signed triples constrain the remaining binary choices. For reference 0 at endpoint 47, and the equivalent reference 2, the checker splits the two nine-member cycles at counts four and five. The limiting case selects at most four from cycle 38 and at least five from cycle 39. Nine integer matrix certificates cover all four references and both endpoint allocations.

For arbitrary information budget \(R\) in bits, the resulting lower line is
\[
 V(R)\ge 3663+\frac{\ln 2}{0.032}(0.342077008833685-R).
\]
The original nine-pattern line uses 0.386102982201718 in place of the lower rate and \(\ln(1.04104934976436)\) in place of 0.032. The two lines give the strict advantages in the table.

The remaining width is less than **0.042535639384 bits**. The template-only moment bound allows slack from separate subset maxima and polynomial relaxations. The channel certificate checks the normalization inequality only for its represented responses. A global equality certificate would have to cover omitted responses as well, with a matching cost condition. The family-specific precision alone cannot resolve this.

## Evidence and reproduction

Parent commit `e8b3dea7c41cb0a8344740ec12a57b3ebee00745` pins the Ω-25 receipt. The verifier rebuilds the original Distillfall law over 77 templates, 44 rotation groups, 14,606 items, 11,915 task roots and 506 task classes. Each of the four waves charges 307,200 task and 204,800 replay supervised tokens. The total remains **2,048,000 supervised tokens**. The same 15 skill floors, replay, support and nonrepetition checks apply. The prompt bound is 10,209,754 against the 10,533,267 cap. Neither the lottery nor the deterministic comparator was retuned.

CPU numerical search proposed matrices and response patterns. Search alternated changes to mixed-root labels and isolated allocations with reoptimization of the output weights and tilt. The two compressed witnesses and the parent data suffice for independent verification with standard-library Python 3.12. The verifier uses integer and rational enclosures, including for logarithms. Optimizer convergence is never assumed. Run from the TGR root.

```sh
python -B experiments/tgr26.py --check
python -B -m unittest discover -s experiments -p "test_tgr26.py"
python -B experiments/tgr26.py --check --resolve ../omega13-sources
```

The third command additionally resolves the original source frames. The receipt SHA-256 with LF endings is `f9ef3821a6d7ddc641470a7974ce4d97bf41c364fe92b428cb04d6e4b4103ce7`.

These are offline exposure guarantees under the pooled count model. Neural outcomes remain unknown. CPU only, no training or changes to Aleph.
