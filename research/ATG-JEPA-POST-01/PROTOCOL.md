# ATG-JEPA-POST-01: Can Latent Prediction Improve Recurrent Post-Training? (Preregistered Protocol)

## 1. Objective and Constraints

Test whether adding a training-only JEPA auxiliary loss (predicting the next-visit donor-minus-sham edit effect) improves what a recurrent model actually does after a causal state edit on the BPD unary continuation gym, with **Prime v0.12 Muon fixed** (this tests the post-training objective, not a new optimizer; ATG-35's `CUDA_CERTIFIED_CANDIDATE` result does not authorize swapping in its optimizer).

### Pinned Dependencies and Starting Inputs
- **TranscendgramReals base (`main`):** `6cb1be8aea40753de4fce61f719badb4e25fd581` (`TGR-SPECTRAL-JEPA-01/REPORT.md`; confirmed no `AGENTS.md` exists in `TranscendgramReals`).
- **TranscendgramReals PR #4 / ATG-35:** `77de4aa02e5312161dd02d629c6694dc98d068c9` (`research/dg-atg-rl/ATG-35.md`, preserving Prime v0.12 as production incumbent).
- **BPD `AGENTS.md`:** `MoralityLabAI/BPD@1c6ee94a5a8f8faade7f488fb8cbe68046910681` (read and enforced: EvalMath strict preflight, no sealed cohorts, commit-pinned remote verification).
- **BPD FDN-07 unary gym:** `MoralityLabAI/BPD@efea371c785c74a1ed231111b039bdfb1cf3910e` (`research/bpd_foundations/fdn07`).
- **BPD SUB-06 wrong-clock control:** `MoralityLabAI/BPD@2a8e0f59d96a3455617b9cc58ef1411248b4b205` (`mechinterp/bpd/experiments/sub06/RESULTS_20261118.md`, showing independently fitted wrong-clock recovered 92.9% of the apparent advantage).
- **Existing frozen ROT-JEPA receipts (reused for Step 1):** `MoralityLabAI/BPD@69e82f8b1de4ae4ab8c06fb5fe85e724c51cc5be` (`research/bpd_foundations/rot_jepa01`, Draft PR #425; 24 frozen FDN-07 unary `PureSudokuTRM` roots, 8 train + 4 tune + 12 fresh development roots, `1,351,680` independently audited primary endpoints, `24/24` weights and `12/12` dev raw NPZs verified bit-exact on same-host replay).
- **Pinned EvalMath preflight:** `MoralityLabAI/EvalMath@641088594873f15eb01d3880449c56867b6d788a` (`vendor/evalmath_preflight.py`, exact Git blob `bc45006d675378ab963aae42dd3270939e25e150`, SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`).

## 2. Step 1: Mandatory Causal Qualification Gate (Before Any Post-Training)

Reuse the verified `BPD-ROT-JEPA-01@69e82f8b` receipts to audit the frozen-checkpoint causal proxy across all `n = 12` fresh development roots (`1261321..1261332`, `1,536` prefixes/gap, equal physical L-chord `8.000`, `H` bitwise untouched `h_diff = 0.0`, `0` infeasible proposals):

- **Comparators:** Real-valued low-rank operator (`real`), damped-rotation operator (`rot`, $e^{-\gamma k} R(2\pi f k)$), independently fitted wrong-clock control (`wrong_clock`, same architecture/budget, swapped gap labels `k=1 <-> k=2`), raw same-coordinate copy (`raw`), shuffled-map sham (`shuffled`), 4 matched random tangent shams (`sham0..3`), same-bit clean-state corruption control (`samebit_clean_ctrl`), and unmatched upstream diagnostics (`oracle_delta_L`, `l_only_swap`, `h_only_swap`, `full_upstream_swap`, `clean_opp_donor_HL`).
- **Lanes audited:**
  1. Training-roots-only cross-root operators (`cross_raw_*` and $O(32)$-equivariant `cross_equiv_*`, fitted strictly on `8` training roots, tuned on `4` tune roots, applied verbatim to `12` fresh dev roots).
  2. Within-root frozen operators (hyperparameters frozen on `4` tune roots, fitted on each dev root's disjoint `42` length `0..2` training prefixes, scored on `128` length-3 prefixes) at primary gap `k = 1` (`visit 3 -> 4`) and unseen longer gap `k = 3` (`visit 3 -> 6`), plus all three secondary diagnostic lanes (`idle_I/nearest_opp`, `clock_X/bpd_l90`, `idle_I/bpd_l90`).
- **Frozen Step-1 Stop Gate (must ALL pass to authorize Step 2 post-training):**
  1. **Positive resolved gain over wrong-clock:** At least one aligned predictor (`real` or `rot`) beats its independently fitted `wrong_clock` control on fresh development roots on simultaneous all-6 reversible continuations (`rev_all`) with a positive 95% root-bootstrap CI lower bound (`ci95_lo > 0`) and exact root sign-test support, exceeding the random sham ceiling (`max sham0..3`), without collapsing below `wrong_clock` at unseen longer gap `k = 3`.
  2. **Clean-state and reset corruption veto:** Reset drop relative to `clean <= 5 pp`, gross clean-to-wrong reset corruption `<= 5%`, and same-bit clean-case reversible corruption (`clean_gold_rev_all` drop on `samebit_clean_ctrl` relative to `clean`) `<= 10 pp` (no excess clean corruption).
  3. **Behavioral delivery above noise floor:** Aligned predictor `rev_all` exceeds `5%` (non-trivial behavioral transfer; lower latent MSE without behavioral delivery does not pass).
  4. **Rotation arm sub-gate (for Step 2):** Run the `Rotation JEPA` post-training arm ONLY if `rot` strictly beat `real` on `rev_all` in Step 1.
- **Stop Policy:** If Step 1 fails, **STOP immediately** and preserve the complete negative qualification result, EvalMath strict preflight receipts, and hardware preflight. Do NOT launch Step 2 post-training on a proxy that failed its causal check.

## 3. Step 2 & Step 3: Post-Training Arms and Advancement Gate (Gated Behind Step 1 + RTX 3050 Availability)

Only if Step 1 clears AND a local **RTX 3050 4 GB** GPU with an approved `3 GiB` VRAMorama lease is present (never touching RTX 5080, paid compute, new downloads, or QPU):
- Match starting checkpoints, root splits, data order, parameter-update scope, behavior loss, Prime v0.12 Muon optimizer settings, and gradient clipping across arms:
  - `Behavior-only` (existing continuation objective)
  - `Real JEPA` (behavior loss + real-valued predictor of next-visit donor-minus-sham effect, frozen stop-grad targets from training trajectories; auxiliary head removed at evaluation)
  - `Rotation JEPA` (only if `rot > real` in Step 1, matched parameter budget)
  - `Wrong-clock JEPA` (independently refitted wrong-visit-assignment auxiliary head at matched budget)
- Report both matched-update and matched-wall-clock comparisons.
- **Step-3 advancement rule:** Advance only at `+10 pp` over `Behavior-only` on all-6 reversible continuations (`rev_all`) on fresh dev roots AND a positive paired gain over `Wrong-clock JEPA`, with registered clean/reset vetoes intact. No confirmation cohort, Storyworld tuning, or Basil/Dory-scale run.
