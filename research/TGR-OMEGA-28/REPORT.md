# Astra TGR-OMEGA-28 · The private lottery survives 0.35 bits

**Yes.** On the pinned Distillfall ledger, the [Ω-23 lottery](../TGR-OMEGA-23/REPORT.md) retains a strictly positive expected advantage over the [Ω-22 deterministic optimum](../TGR-OMEGA-22/REPORT.md) of 3,663 at **0.35 bits per complete draw**. The guarantee covers every legal response, with no limit on the number of changed labels. It is an expectation over the draw and the adversary's channel. Individual draws can lose.

| Unrestricted quantity | Certified lower | Certified upper |
|---|---:|---:|
| First tie, bits per draw | 0.350203427771131 | 0.384556602303126 |
| Excess at 0.35 bits, credited root-checkpoints | +0.004406418312738 | +0.614648967549423 |

The exact crossing remains open. The lower endpoint advances by more than 0.00488372 bits and closes 12.44% of the previous interval. [Ω-27](../TGR-OMEGA-27/REPORT.md) proved a larger positive floor for responses within four label changes of its nine patterns. Its unrestricted floor was −0.101379134298894. This result settles the sign for the larger game.

[Proof and witness format](THEORY.md) · [Exact receipt](receipt.json) · [Certificate](proof.json.gz) · [Verifier](../../experiments/tgr28.py) · [Tests](../../experiments/test_tgr28.py)

## What changed

The six shared cycles compete for the same roots. A response taking more labels from one cycle can leave fewer options in another. The verifier computes the attainable counts jointly, checks that the reported ranges cover them exactly, and retains a position-dependent bound on the 43-member cycle. Responses with equal counts can have different phase costs.

The proof uses the same template weights and exponential tilt as Ω-27. The decisive change is to price all six counts and certify smaller ranges separately. The largest certified moment is at most **0.997253041302**. To settle the sign it suffices to beat approximately **0.997393669266**. The exact rational comparison appears in the [receipt](receipt.json).

| Reference | Class-17 endpoint | Feasible count vectors | Cells | Moment upper, rounded up |
|---|---:|---:|---:|---:|
| 0 and 2 | 18 | 320,510 | 8 | 0.997253042 |
| 0 and 2 | 47 | 320,510 | 6 | 0.997250644 |
| 1 | 19 | 320,510 | 4 | 0.994922251 |
| 1 | 47 | 320,510 | 4 | 0.995786239 |
| 3 | 18 | 330,795 | 4 | 0.997162149 |
| 3 | 47 | 330,795 | 4 | 0.996662520 |

The vector counts describe the reduced root choices. Each vector can cover many responses. Reference 2 reuses reference 0 after equality checks. The largest bound occurs in the second cell of `0-18`. Its cycle-42 count is between 18 and 24 inclusive. A cell attaining the largest bound need not contain the optimal attack.

For leakage budget \(R\) in bits, the resulting guarantee is

\[
 V(R)\ge3663+\frac{\ln 2}{0.032}(0.350203427771131-R).
\]

At 0.35 the table uses the full rational certificate before rounding. The upper bounds come from independently replaying the two Ω-27 nine-pattern channels. The fixed-budget channel costs at most 0.349999999997073 bits. The channel reaching a tie may use up to 0.384556602303126 bits. Neither is assumed globally optimal.

## Matched budget and reproduction

The comparison fixes all 77 templates, 44 cycles, four waves of 307,200 task and 204,800 replay supervised tokens, and 15 skill floors. Each schedule uses **2,048,000 supervised tokens**. The prompt upper bound of 10,209,754 stays below the cap of 10,533,267. All calculations ran on CPU without training. The result concerns the offline exposure proxy. Neural transfer remains unmeasured.

The parent is Ω-27 commit `7b3334f23290144fd1e351cba9d9c934aa83273a`. Run from the repository root with standard-library Python 3.12.

```sh
python -B experiments/tgr28.py --check
python -B -m unittest discover -s experiments -p "test_tgr2[78]*.py"
python -B experiments/tgr28.py --check --resolve ../omega13-sources
```

The last command additionally verifies the original source frames when available. The LF receipt SHA-256 is `0ab27f4f6fbf873c8242ee861d1e26626eda5fcbcf78fbaf8f5710c7caf88b13`.
