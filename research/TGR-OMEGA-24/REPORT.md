# Astra TGR-OMEGA-24 · How much can the adversary learn?

**Ω-23 loses its advantage over Ω-22 when a complete schedule is disclosed on 21.8576034% of independent draws.** At 20% disclosure the expected guarantee is +3,664.221 credited root-checkpoints. At 22% it falls to +3,662.906. Ω-22 guarantees +3,663 regardless of leakage.

A targeted signal can do considerable damage without exposing the schedule. One yes/no question about the first wave brings the guarantee to **+3,661.644**. An adversarial channel combining template and rotation information costs at most **0.599766435 bits** and already takes the margin below +3,663.

[Proofs](THEORY.md) · [Exact receipt](receipt.json) · [CPU runner](../../experiments/tgr24.py) · [Response oracle](../../experiments/tgr24_response.py) · [Information bounds](../../experiments/tgr24_info.py) · [Tests](../../experiments/test_tgr24.py)

## Sharp disclosure thresholds

Nature learns the signal before choosing a complete ζ or linear reference and one pooled feasible labeling shared with the candidate. Ω-23 draws the same lottery throughout. The score measures earlier credited exposure against the chosen reference on 11,915 task roots and four checkpoints.

| What can be revealed | Always revealed | First tie with 3,663 | Advantage survives when |
|---|---:|---:|---|
| Entire realized schedule | 3,611.641449 | 21.857603% | Reveal probability is lower |
| Identity of the template, rotations hidden | 3,644.949544 | 44.316584% | Reveal probability is lower |
| One rule-switching statistic | 3,661.644048 | 91.375290% | Reveal probability is lower |

Each threshold is sharp both for independent visible erasures and for the worst channel whose rows share at least one minus that fraction of common probability mass. On this ledger the same thresholds hold if nature gets a reported value that is truthful with that probability and otherwise an independent draw from the prior, with the coin concealed. This last mechanism is worst under the pointwise posterior floor in the [proof](THEORY.md).

For any row in the table, subtract its always-revealed value from the private value **3,677.365759**. Multiply that loss by the disclosure fraction. Subtract the result from the private value to obtain the exact curve, using the rational values in the receipt. Observing a complete schedule on every draw costs Ω-23 about 65.724311 points, more than four times its 14.365759-point edge over Ω-22. This is the value of the fixed Ω-23 lottery after disclosure. The best policy under complete disclosure remains Ω-22.

## One bit of schedule metadata

Count the wave-one items in the 47-member `lmcb_rule_switching` group at index 14 of the [Ω-23 cycles](../TGR-OMEGA-23/lottery.json.gz). The count is always 2 or 43. Its value is invariant under each private cyclic shift.

| Wave-one count | Probability | Conditional minimum |
|---|---:|---:|
| 2 | 43.03333% | 3,663.787479 |
| 43 | 56.96667% | 3,660.024874 |

The clean bit carries about 0.985950 bits of information. If independently flipped with probability up to one half, the first tie occurs at **4.312355% noise**. More noise restores a strict Ω-23 advantage for this particular signal. Among all channels seeing only this statistic, the minimum mutual information needed for a tie is **0.730731879 bits**, to the displayed precision. The optimal binary channel reports the high count with probability about 0.034404 after a low count and 0.948157 after a high count.

## Arbitrary channels measured in bits

The [Ω-09 information budget](../TGR-OMEGA-09/REPORT.md) limits average mutual information about the private draw. Percent disclosure alone does not determine that information. An adversary may concentrate its bits on which labels to select.

| Certified statement for any output alphabet | Result |
|---|---:|
| Strict advantage guaranteed below | 0.07198930 bits |
| Explicit attack succeeds by | 0.599766435 bits |
| Upper bound on that attack's expected margin | 3,662.999276243 |

The **exact unrestricted bit threshold remains open** between these certificates. The proof derives its sharp finite rate-distortion formula. The numerical lower bound uses the variation of each action over templates and rotations. The upper witness sends a randomized choice of response and biased translations of selected labels in isolated cycles. The receipt supplies its per-template probability tickets. It beats the best channel restricted to the single count statistic.

For this exposure objective, keep template identity, early group counts and rotation details private until the response is fixed. If disclosure is unavoidable and its channel is unknown, Ω-22 retains the 3,663 guarantee. The result concerns one particular Ω-23 lottery. It does not rule out other randomized schedules with higher leakage tolerance.

## Matched instance and verification

The [Ω-23 receipt](../TGR-OMEGA-23/receipt.json) and lottery are pinned at commit `58cee0abb26fe8215dd34e6f31ac1f54c45b6c78`. All 77 templates and 44 cycles use the original 14,606-item support, 506 task classes and four references. Each wave spends 307,200 task and 204,800 replay supervised tokens, totaling **2,048,000**. All 15 skill floors, unchanged replay subsequences, complete rotation, no repeats within each half and the 10,533,267 prompt cap are rechecked. Every draw uses at most 10,209,754 prompt tokens. No simulated or observed training outcomes enter these scores. CPU only, no training or changes to Aleph.

From the TGR root, use Python 3.12 with the standard library.

```sh
python -B experiments/tgr24.py --check
python -B -m unittest discover -s experiments -p "test_tgr24.py"
python -B experiments/tgr24.py --check --resolve ../omega13-sources
```

The final command additionally verifies the original source frames, logical ledger, development exclusions and credit joins. The compact checkout suffices for the first two commands. The receipt SHA-256 with LF endings is `36e28b0ccbcc46d69781f16dc54a9a3e9b727496bb90ba28dd04b21fabb71809`.
