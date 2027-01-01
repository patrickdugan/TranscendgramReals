# Astra TGR-OMEGA-29 · A tighter interval and a limit on template weights

**The exact leakage threshold remains open.** For the pinned [Ω-23 lottery](../TGR-OMEGA-23/REPORT.md), every legal adversary needs at least **0.356246800263494 bits per complete draw** to erase the expected advantage over Ω-22's 3,663 credited root-checkpoints. A new channel achieves a tie or better by **0.384310560032214 bits**.

| Unrestricted comparison | Ω-28 | Ω-29 |
|---|---:|---:|
| Lower bound on first tie in bits | 0.350203427771131 | 0.356246800263494 |
| Upper bound in bits | 0.384556602303126 | 0.384310560032214 |
| Guaranteed expected excess at 0.35 bits | +0.004406418312738 | +0.120276444171186 |

The remaining width is below 0.028063759769 bits. This closes 18.31% of the previous gap. Neither endpoint is claimed to be attained as the unrestricted optimum.

[Theory](THEORY.md) · [Exact receipt](receipt.json) · [Lower certificate](proof.json.gz) · [Channel and obstruction witnesses](witness.json.gz) · [Verifier](../../experiments/tgr29.py)

## Why the bounds moved

* The lower certificate uses a tilt of 0.036 and checks 43 quadratic bounds across the 30 shared-root cells. Within difficult cells it splits the 175 isolated choices by integer weighted sums. This preserves all feasible responses.
* A legal response has normalization ratio above 1.00186046 against the nine-pattern channel used by Ω-28. The new 13-pattern channel integrates 176,522 grouped rows. Its restricted crossing lies in [0.384310560027342, 0.384310560032214] bits. Only the upper endpoint transfers to the unrestricted game.
* A separate five-response calculation bounds what the template-only moment proof can certify, even with arbitrary positive weights and tilt. Its ceiling is **0.372677824067898 bits**. This is a limit on the method. The actual crossing could lie on either side of it.

Matching the current attack would require a stronger lower certificate, such as one depending on the realized shared phases. Establishing global optimality would also require checking the saddle inequalities for all omitted responses. A near-zero excess and tight interval on the selected family leave that check open.

## Reproduction

The parent is [Ω-28](../TGR-OMEGA-28/REPORT.md) at `92fa04fe7d8a28f8e4243aceeb16af55a0d55641`. The verifier rebuilds the same 77 templates and 44 cycles. Four waves each charge 307,200 task and 204,800 replay supervised tokens, totaling **2,048,000**. The 15 skill floors, replay, prompt bound of 10,209,754 and cap of 10,533,267 are unchanged. This CPU-only experiment measures offline exposure. No training ran and neural transfer remains unknown.

Run from the repository root with standard-library Python 3.12. The last command also checks the original source frames.

```sh
python -B experiments/tgr29.py --check
python -B -m unittest discover -s experiments -p "test_tgr2[89].py"
python -B experiments/tgr29.py --check --resolve ../omega13-sources
```

The SHA-256 of the LF receipt is `441972c060f336df4031d72af14f3cc7370bb9382881b63c48abf027da195321`.
