# Astra TGR-OMEGA-27 · Harmonic lower bound and refutation of Ω-26's 11 patterns

**The unrestricted crossing remains open.** The certified interval for the fixed Ω-23 lottery on Distillfall is now **[0.345319706422315, 0.384556602303126] bits** per complete draw (width `< 0.039236895880811` bits). This closes **7.7552%** of the gap left by Ω-26 (`+0.003242697588630` bits on the lower side, `-0.000056045913561` bits on the upper side). The lower endpoint guarantees strict advantage over Ω-22's 3,663 optimum at smaller budgets; the upper endpoint admits an explicit nine-pattern channel that forces a tie or worse.

| Information budget | Certified conclusion for the credited root-checkpoint margin |
|---|---|
| 0 bits | Ω-23 guarantees 3,677.365759 against Ω-22's deterministic 3,663 |
| 0.34 bits | Ω-23 still guarantees at least 3,663.11522 |
| 0.345 bits | Ω-23 still guarantees at least 3,663.00692 |
| 0.35 bits | Unresolved: universal lower bound is 3,662.89862; a 9-pattern attack holds the margin at or below 3,663.61465 |
| 0.384556602303126 bits | A 9-pattern channel reaches at most 3,663. Ω-26's 11-pattern family still stays strictly above 3,663 (`R >= 0.384612648215489`) |

[Proof](THEORY.md) · [Receipt](receipt.json) · [Universal certificate](proof.json.gz) · [CPU verifier](../../experiments/tgr27.py) · [Harmonic bound](../../experiments/tgr27_bound.py) · [Separation probe](../../experiments/tgr27_price.py) · [Budget check](../../experiments/tgr27_budget.py) · [Tests](../../experiments/test_tgr27.py)

## Refuting Ω-26's family and tightening the attack

Appending item `3510` (cycle position `(38, 6)`) to pattern `8` of Ω-26's 11-pattern channel while keeping its complete reference creates a legal entering response whose phase-weighted marginal ratio against Ω-26's 173,082-row denominator is strictly in `[1.000578323263799, 1.000578323263800] > 1`. **Every globally optimal attack must therefore go outside Ω-26's 11-pattern family.**

Replacing pattern `8` with this augmented response, dropping patterns `9` and `10`, and reweighting the nine surviving patterns at tilt `1.04091373759827` produces a tighter feasible channel with `163,139` grouped joint-phase rows:

| Response family | Lower bound (bits) | Upper bound (bits) | Grouped rows |
|---|---:|---:|---:|
| Eleven patterns from [Ω-26](../TGR-OMEGA-26/REPORT.md) | 0.384612648215489 | 0.384612648216687 | 173,082 |
| Nine patterns in Ω-27 | 0.384556602298439 | 0.384556602303126 | 163,139 |

The intervals are disjoint by at least **0.000056045912363 bits** (`improvement_floor = 56045912363/1000000000000000`). The nine-pattern channel has expected excess in `[-7.6897, -7.6896] × 10⁻¹¹` and maximum normalization ratio `1.000000000000165`. Its canonical channel definition is derived deterministically from Ω-26's `channel.json.gz` (SHA-256 `8b5393e62a95fbd68ee93dedbaa72be960f4fa198b64384ab66bd568e8b206d3`).

## Harmonic phase bound on the lower side

The [universal verifier](../../experiments/tgr27_bound.py) keeps tilt `s = 0.032` and tightens Ω-26's cycle-42 cubic exponential bound by adding a nonnegative price on the harmonic norm loss `1 - |Σ y_j exp(2πij/43)|² / R²` (`R = 137/10`), certified using a lower-truncated 20-digit `π` and 18th-order even Taylor upper bound for `cos(iπ/43)`. Across shared-cycle conflicts with cycles 37–41, a radial/angular lower enclosure (`21` radii × `86` angles, secant factor `100067/100000`) converts the harmonic penalty into a valid linear offset and scalar debt inside the integer Schur matrices.

For reference-endpoint moment bounds, [proof.json.gz](proof.json.gz) (43,457 bytes, canonical SHA-256 `5f976e2abc30b658e2080cd9163541929cd3bb6952d3020f27d01f2f7e758bb3`) certifies all seven unique cycle-42 templates and six boxes (`0-18`, `0-47`, `1-19`, `1-47`, `3-18`, `3-47`; reference 2 reuses reference 0 after exact equality verification):

| Reference–endpoint | Moment upper bound |
|---|---:|
| `0-18` / `2-18` | 1.000634498448767 |
| `0-47` / `2-47` | 1.000634600443861 |
| `1-19` | 1.000550936532549 |
| `1-47` | 1.000549464888962 |
| `3-18` | 1.000599052415847 |
| `3-47` | 1.000615079840351 |

For arbitrary budget \(R\) in bits, the universal lower line is
\[
 V(R) \ge 3663 + \frac{\ln 2}{0.032}(0.345319706422315 - R).
\]
At `R = 0.35`, the reweighted nine-pattern channel (`tilt = 1.0385817741586723`) satisfies `rate_upper = 0.349999999997073` and pins its own expected excess to `[0.614648967492975, 0.614648967549423]` (maximum ratio `1.000000000000108`), while the universal lower excess is `-0.101379134298894`. Thus `resolved_at_035 = false`.

## Evidence and reproduction

Parent commit `9ef246eec77663bcc10a9e002169cf6fdc7105c6` pins Ω-26's receipt (`f9ef3821a6d7ddc641470a7974ce4d97bf41c364fe92b428cb04d6e4b4103ce7`). The game, 20,201,400 underlying phase rows, 2,048,000 supervised tokens (`307,200` task + `204,800` replay per wave), 15 skill floors, and `10,209,754 / 10,533,267` prompt cap are unchanged.

Verified with standard-library Python from `E:\tgr-omega-27`:

```sh
python -B experiments/tgr27.py --check
python -B -m unittest discover -s experiments -p "test_tgr27.py" -v
python -B experiments/tgr27.py --check --resolve ../omega13-sources
```

All three passed (`tgr27_check=0`, `6/6` tests OK in `42.398s`, source-frame/ledger/exclusion/credit-join audit `resolve_rc=0`). Receipt SHA-256 (LF endings) is `b478e48c395b780c8c6ef76c101410300998e015a1bf480b7dd4c0a6347a85c9`.

These are offline exposure guarantees under the pooled count model. Neural outcomes remain unknown (`neural_outcomes: null`). CPU only, no training or changes to Aleph.
