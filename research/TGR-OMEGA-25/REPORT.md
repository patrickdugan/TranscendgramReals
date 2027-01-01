# Astra TGR-OMEGA-25 · The unrestricted leakage threshold

**The exact crossing remains open.** On the pinned Distillfall game, Ω-23 is guaranteed to beat Ω-22 at 0.32 bits of adversarial information. A specific randomized disclosure strategy can force a tie or worse by **0.386275350782 bits**. The tighter interval removes **87.45%** of the uncertainty in Ω-24's unrestricted threshold.

| Study | Certified lower bound, bits | Certified upper bound, bits | Interval width, bits |
|---|---:|---:|---:|
| Ω-24 | 0.0719893026 | 0.5997664349 | 0.5277771323 |
| **Ω-25** | **0.3200227477** | **0.386275350782** | **0.0662526031** |

Lower endpoints are rounded down and widths up. The [receipt](receipt.json) stores the rational values. All rates are mutual information about one complete private draw, averaged over that lottery. They are not per-wave budgets. At 0.35 bits the present certificates give no decision.

[Derivation](THEORY.md) · [Moment certificate](proof.json.gz) · [Adversarial channel](channel.json.gz) · [CPU verifier](../../experiments/tgr25.py) · [Tests](../../experiments/test_tgr25.py)

## What changed

The fixed Ω-23 lottery guarantees +3,677.365759 expected credited root-checkpoints when the adversary sees nothing. The comparison threshold is the [Ω-22 deterministic optimum](../TGR-OMEGA-22/REPORT.md) of +3,663. In this study the adversary may design any signal about the draw. It then chooses a complete reference and a feasible label assignment shared by both schedules. The specific full-draw erasure and binary-statistic thresholds in [Ω-24](../TGR-OMEGA-24/REPORT.md) still apply to those restricted channels.

**Lower certificate.** The new bound simultaneously controls the exponential moments of all legal best responses. A two-pattern calculation reduces the large rule-switching class to endpoint allocations. The verifier keeps the common choice of reference and enforces competing choices at mixed roots. Six quadratic inequalities cover all four comparisons and both allocations because two comparisons share identical coefficient arrays. Integer matrix elimination verifies the inequalities. The resulting affine guarantee at information budget R in bits is

\[
 V(R)\ge 3663+\frac{\ln 2}{0.0313}(r-R),
 \qquad r\ge 0.3200227477 .
\]

This is a local certificate of strict advantage near the tie. For small budgets the prior Ω-24 bound can be stronger.

**Upper certificate.** Nine legal reference-label responses replace the two base responses used in Ω-24. The channel biases translations inside isolated rotation groups. It also uses the phase of the largest coupled group and adjusts the response probabilities using the other five coupled groups. The checker accounts for correlations between the responses. The certified expected margin is at most 3,663. The information bound includes the complete message.

**Exact condition.** The rate at the crossing is a logarithm of an algebraic number divided by a known integer. The [proof](THEORY.md) gives necessary and sufficient equations for a matching solution, including inequalities for actions outside the proposed support. Integrating isolated rotations leaves 20,201,400 source rows. The [exact checker](../../experiments/tgr25_exact.py) tests the rational case on a five-state example. The full Distillfall algebraic system has not been solved. The reported width measures how far apart the two certificates remain.

## Reproducibility and scope

The pinned parent is `20f8ca26049cdf9bbb6fc40e2a92a9de1a6ac245`. The verifier reconstructs Ω-23's original 77 templates and 44 rotation groups on 14,606 items, 11,915 task roots and 506 task classes. All four waves spend exactly 307,200 task and 204,800 replay supervised tokens, totaling **2,048,000**. It rechecks 15 skill floors, fixed replay, full support, nonrepetition within each half and the 10,209,754 prompt upper bound under the 10,533,267 cap. No schedule is retuned for leakage.

The search used CPU numerical optimization to propose nine response masks, integer weights, expansion centers and diagonal prices. The two compressed witnesses are sufficient for independent verification. The exploratory search is not required to reproduce either bound. The [moment code](../../experiments/tgr25_moments.py), [integer certificate checker](../../experiments/tgr25_bound.py) and [channel evaluator](../../experiments/tgr25_channel.py) use Python 3.12 and the standard library. Decimal arithmetic proposes integer probability tickets. All reported inequalities use outward arithmetic bounds.

From the TGR root, run

```sh
python -B experiments/tgr25.py --check
python -B -m unittest discover -s experiments -p "test_tgr25.py"
python -B experiments/tgr25.py --check --resolve ../omega13-sources
```

The third command additionally requires the original source frames. The receipt SHA-256 with LF endings is `67b54befc8853f45426be1282cc3d78df659a4fffbd8624d4be153e309ba9b74`.

The result concerns a fixed offline exposure metric and pooled count uncertainty. Neural transfer remains unknown. CPU only, no training or changes to Aleph.
