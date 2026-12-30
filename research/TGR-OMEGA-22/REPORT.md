# Astra TGR-OMEGA-22 · Closing the pooled Distillfall minimax gap at +3,663

**Yes. The globally optimal deterministic fold-independent curriculum schedule on the full available Distillfall support guarantees exactly +3,663 credited root-checkpoints against the best of all four ζ and linear references under ledger-wide pooled class counts.** This closes Ω-21's `[2,707, 4,083]` gap completely for deterministic schedules (`lower = upper = 3,663`), backed by a zero-trust pure-integer certificate verified in 4.7 seconds using Python's standard library alone.

[Schedule](schedule.json.gz) · [Exact optimality proof](proof_3663.json.gz) · [Tree upper proof](proof.json.gz) · [Lottery bound proof](lottery.json.gz) · [Proofs](THEORY.md) · [Exact certificate checker](../../experiments/tgr22_opt.py) · [Study](../../experiments/tgr22.py) · [Receipt](receipt.json) · [Tests](../../experiments/test_tgr22.py)

## Headline comparison with Ω-21

| Quantity | Ω-21 | Ω-22 |
|---|---:|---:|
| Feasible deterministic worst margin (pooled) | +2,707 | **+3,663** |
| Certified deterministic upper bound (tree) | 4,083 | 3,664 (`3664999836405673/10^12`) |
| Certified deterministic exact optimum | open | **+3,663** (`lower = upper`) |
| Separate randomized lottery upper bound | 4,083 | `1839205184314017/500000000000` (≈ 3,678.4104) |
| Prompt tokens (limit: 10,533,267) | 9,996,623 | 10,211,040 |
| Selector inputs | public metadata only | **pooled count intervals + all 4 references** |

> **Information-access distinction.** Like Ω-21, the Ω-22 schedule is fold-independent: the same four wave lists are scored across all 11,915 task roots with no per-fold item routing. Unlike Ω-21's public-metadata selector, however, Ω-22 **uses the pooled calibrated class intervals and all four fixed reference schedules as optimization inputs**. It answers what the feasible set can achieve in the pooled game, not what a metadata-only selector discovers blind.

> **Lottery bound kept separate.** Deterministic integer rounding (`< 3,664 ⇒ ≤ 3,663`) does not apply to a randomized schedule's expected score. The continuous relaxation upper bound `1839205184314017/500000000000` (≈ 3,678.4104) remains open as a separate randomized question.

## Certified feasible schedule (+3,663)

All four references are evaluated on all 11,915 roots (47,660 possible root-checkpoints) with identical replay lists, 307,200 task tokens and 204,800 replay tokens per wave (2,048,000 supervised tokens total), all 15 skill floors, and full rotation.

| Reference | Calibrated pooled bound | Paired known | Paired range | Unrestricted bound | Prompt tokens saved |
|---|---:|---:|---:|---:|---:|
| Linear 0 | **3,663** | 4,703 | [4,373, 4,713] | −487 | 322,227 |
| ζ 0 | 3,664 | 4,705 | [4,374, 4,715] | −487 | 333,231 |
| Linear 1 | **3,663** | 4,703 | [4,373, 4,713] | −487 | 325,088 |
| ζ 1 | **3,663** | 4,701 | [4,372, 4,711] | −486 | 336,933 |

The worst pooled margin is **+3,663** (+7.69 percentage points of checkpoint-averaged exposure, up +956 root-checkpoints from Ω-21's +2,707). The Ω-20 count dynamic program independently reproduces all four bounds. With all labels unrestricted, the worst margin drops to −487 (versus −647 in Ω-21). Observed paired ranges fix recorded join flags and vary unjoined flags jointly across both schedules; they answer a different question from the calibrated minimax guarantee.

## Zero-trust exact optimality certificate (`proof_3663.json.gz`)

HiGHS 1.16.1 is used only as an untrusted proof generator. Verification loads no solver and uses no floating point — only Python standard-library integers.

The strengthened deterministic model (20,846 variables, 22,453 constraints) decomposes across the 10 global coupling rows into **13 skill-independent integer programs**, partitioned into 12 exhaustive boxes over 7 binary threshold variables. Five pure-Lagrangian boxes and both knapsack boxes share the exact rational shadow prices $\mu=(60,21,104,59)/244$ and $\lambda=(464,61,0)/24{,}583$ (common denominator $D=5{,}998{,}252$, giving $\lambda_1=\tfrac{1}{61}+\tfrac{1}{403}$ and $\lambda_2=\tfrac{1}{403}$).

| Box | Method | Certified rational upper bound | Decimal | Intervals |
|---|---|---:|---:|---:|
| `00` | Lagrangian | `45797408445 / 12500000` | 3,663.792676 | — |
| `010` | Lagrangian ($M^*,L^*$) | `21973283137 / 5998252` | 3,663.281092 | — |
| `01110` | Lagrangian ($M^*,L^*$) | `21977225375 / 5998252` | 3,663.938323 | — |
| `10` | Lagrangian ($M^*,L^*$) | `21954309954 / 5998252` | 3,660.117973 | — |
| `1100` | Lagrangian ($M^*,L^*$) | `21969160083 / 5998252` | 3,662.593716 | — |
| `1101` | Lagrangian ($M^*,L^*$) | `21977192179 / 5998252` | 3,663.932789 | — |
| `11100` | Lagrangian | `45782436766 / 12500000` | 3,662.594941 | — |
| `111010` | Lagrangian | `45799979887 / 12500000` | 3,663.998391 | — |
| `111011` | Lagrangian | `45799993166 / 12500000` | 3,663.999453 | — |
| `1111` | Lagrangian | `45799754554 / 12500000` | 3,663.980364 | — |
| `0110` | $w_{12}$ knapsack DP ($S=566{,}812$) | `21978162140 / 5998252` → infeasible at $614{,}400$ | **< 3,664** | 56 |
| `01111` | $w_{12}$ knapsack DP ($S=2{,}531{,}500$) | `21980126828 / 5998252` → infeasible at $614{,}400$ | **< 3,664** | 91 |

Total certificate footprint is **996,886 bytes** gzipped (99 shared skill proofs, 10 pure-Lagrangian boxes, 2 exact $w_{12}$ knapsack boxes covering 147 intervals). Notably, `agonist_budget` at $(M^*,L^*)$ closes with **zero cuts and zero variable branching** via its exact LP $w_{12}$-staircase (`50,364`/`50,373` at `sc=-30`, `50,994`/`51,003` at `sc=-29`), verified purely with integer weak-duality and Farkas rays.

The earlier monolithic branch-and-cut certificate (`proof.json.gz`, 35 leaves, 780 cuts, `612,163 B` gz, bounding `<= 3664.999836405673`) and the continuous lottery certificate (`lottery.json.gz`, `40,784 B` gz, bounding `<= 1839205184314017/500000000000`) are retained unchanged for auditability.

## Scope and limitations

- Claims cover the 14,606 distinct items (11,915 task roots, 506 task classes) in the pinned Worker 1 exports. The original 19,405 admissions included 4,799 unavailable items absent from those exports.
- Every arm exposes every supported item across the four waves; the margin measures exposure timing only.
- **No neural training, GPU execution, paid compute, or production change occurred. Neural transfer remains untested.**

## Reproduce

Parent commit `8997082f20df96f89f83d9cd8a644a99151f01ca` (Ω-21 receipt pin `68c2ce7114d39b91b258a37571b8c707a49f20bb537f4f7fe5770c4d4b2fa0f1`). With Python 3.12 and the standard library only (no HiGHS, empty `PYTHONPATH`):

```sh
python -B experiments/tgr22_opt.py --check
python -B experiments/tgr22.py --check
python -B -m unittest discover -s experiments -p "test_tgr22.py"
python -B experiments/tgr22.py --check --crosscheck --resolve ../omega13-sources
```

Receipt SHA-256 (LF endings, schema `TGR22.v2`): `e872e1948dea25959719078a91aab9161789a59af0a5e33fd12b671755b379a1`.

Canonical uncompressed certificate digests (matching `receipt.json`):
- `schedule`: `5eab8b17980e5afc10702e34423978472453d744965619be4afb58e8c31fda82` (`47,406 B` gz)
- `proof`: `a9e679b059e01f8c10adf3af1ebe67987352baad48be018da5e67fe066b363a4` (`612,163 B` gz)
- `proof_3663`: `9f0c4090379b5c4165ddfe0462d5c609ba5138ad472b41d8be473fdf3f931943` (`996,886 B` gz)
- `lottery`: `6ce9e9ad45a1cce26c17fb1628f65f7066d0886232893a9d62d333466e1a338a` (`40,784 B` gz)
