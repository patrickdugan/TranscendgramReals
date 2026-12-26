# ATG-JEPA-POST-01: Step-1 Causal Proxy Qualification — Negative Stop Decision

**Overall Decision: `STOP_STEP1_CAUSAL_PROXY_FAILED` (zero Step-2 post-training executed; Prime v0.12 Muon preserved untouched).**

Following Step 1 of the preregistered protocol (`PROTOCOL.md`, frozen at commit `5d47d5cd9d897a8e84a3bcf65dfb371b74de5b40`), we reused and independently re-audited the pinned frozen-checkpoint `BPD-ROT-JEPA-01` receipts (`MoralityLabAI/BPD@69e82f8b1de4ae4ab8c06fb5fe85e724c51cc5be`, Draft PR #425; `47/47` manifest files verified, `1,351,680` raw logit endpoints re-scored across `n = 12` fresh development roots `1261321..1261332`).

**Neither aligned predictor (`real` nor damped `rot`) beat the independently fitted `wrong_clock` control on fresh development roots without excess clean corruption.** Every single Step-1 contrast failed pinned EvalMath `--report --strict` (`4/4` exit `2`, `BLOCKED`). Independently, the host hardware preflight also recorded `NO_LOCAL_RTX3050_PRESENT` (only an RTX 5080 Laptop GPU with active workloads and CPU-only PyTorch `2.15.0+cpu` is present; zero GPU allocations were made and existing jobs remained completely undisturbed). Per the Step-1 stop rule, we stopped before Step 2 and preserved this negative result rather than spending overnight compute post-training on a proxy that failed its causal check.

---

## 1. Governance, Pinned Inputs, and Verification Status

| Check / Input | Scope / Details | Status / Exit |
|---|---|---|
| Repo `AGENTS.md` check | `MoralityLabAI/BPD@1c6ee94a` read & enforced; `patrickdugan/TranscendgramReals@6cb1be8` and `@77de4aa` verified to have no `AGENTS.md` | Verified |
| Pinned upstream dependencies | `TranscendgramReals@6cb1be8` (`TGR-SPECTRAL-JEPA-01`), `77de4aa` (`ATG-35` / PR #4), `BPD@efea371c` (`FDN-07`), `BPD@2a8e0f59` (`SUB-06`), `BPD@69e82f8b` (`ROT-JEPA-01`, Draft PR #425) | Pinned |
| Protocol-first freeze | Commit `5d47d5cd9d897a8e84a3bcf65dfb371b74de5b40` (`PROTOCOL.md`, `REGISTRATION.json`, `.gitattributes`, vendored EvalMath) | Frozen prior to audit |
| Upstream BPD receipt re-audit | `47/47` files in `BPD@69e82f8b` `SHA256SUMS.json` (`6a9dad9b...`) verified; `12/12` dev `raw-*.npz` (`1,351,680` endpoints) re-scored directly in NumPy | **PASS (exit `0`)** |
| Unit tests (`test_qualify_step1.py`) | `4/4` tests (`0.096s`: exact sign test, bootstrap CI, paired hit contrast, Step-1 stop-gate logic, EvalMath blob) | **PASS (exit `0`)** |
| Bit-exact Step-1 replay | `qualify_step1.py` run twice to separate dirs: `step1_qualification.json` SHA-256 `E8B84093...` identical | **EXACT_REPLAY_PASS** |
| Pinned EvalMath `--report --strict` | `vendor/evalmath_preflight.py` (Git blob `bc45006d675378ab963aae42dd3270939e25e150`, SHA-256 `9b6ce098...`) run on all 4 Step-1 contrasts | **4/4 BLOCKED (exit `2`)** |
| Host hardware preflight | `Windows 11`, Python `3.12.10`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`; `nvidia-smi` reports only `RTX 5080 Laptop GPU` (`11,732 / 16,303 MiB` in use, untouched); **no RTX 3050 4 GB present** | `NO_LOCAL_RTX3050_PRESENT` |
| Step 2 post-training / GPU / Hosted CI | **Not run** (halted by Step-1 causal failure; also no local RTX 3050; zero 5080/QPU/paid/downloads/sealed access; no GitHub Actions workflows in repo) | Halted / Not run |

---

## 2. Step-1 Causal Qualification Results (`n = 12` Fresh Dev Roots, `1,536` Prefixes/Gap)

All L-only arms matched realized per-token physical chord **`8.000`** ($\sqrt{2}\sqrt{32}$), preserved `H` bitwise (`max h_diff = 0.0`), satisfied all geometry certificates (`max err = 1.4305e-6 <= 1e-4`), and had `0` infeasible proposals.

### 2.1 Paired Contrasts vs. Independently Fitted `wrong_clock` and `real` (`rev_all` = All 6 Reversible Words)

| Lane & Contrast | Gap | Arm A `/1536` (%) | Arm B `/1536` (%) | Paired Mean Diff | 95% Root-Bootstrap CI | Root Sign (`+ / - / =`, 2-sided `p`) | Prefix Gain / Loss | EvalMath `--report --strict` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cross_raw`: `real - wrong_clock` | `k=1` | 0 (0.00%) | 0 (0.00%) | **`0.000 pp`** | `[0.000, 0.000] pp` | `0 / 0 / 12` (`p = 1.000`) | `0 / 0` | **Exit `2` (`NO_POSITIVE_PILOT_SIGNAL`)** |
| `cross_raw`: `rot - wrong_clock` | `k=1` | 1 (0.07%) | 0 (0.00%) | **`+0.065 pp`** | `[0.000, +0.195] pp` | `1 / 0 / 11` (`p = 1.000`) | `1 / 0` | **Exit `2` (`PILOT_EFFECT_BELOW_FLOOR`)** |
| `cross_raw`: `real - wrong_clock` | `k=3` | 7 (0.46%) | **12 (0.78%)** | **`-0.326 pp`** | `[-0.846, 0.000] pp` | `0 / 2 / 10` (`p = 0.500`) | `1 / 6` | Unseen gap (`wrong_clock` wins) |
| `cross_raw`: `rot - wrong_clock` | `k=3` | 10 (0.65%) | **12 (0.78%)** | **`-0.130 pp`** | `[-0.326, 0.000] pp` | `0 / 2 / 10` (`p = 0.500`) | `4 / 6` | Unseen gap (`wrong_clock` wins) |
| `cross_equiv`: `real - wrong_clock` | `k=1` | 1 (0.07%) | 0 (0.00%) | `+0.065 pp` | `[0.000, +0.195] pp` | `1 / 0 / 11` (`p = 1.000`) | `1 / 0` | Null (below max sham `0.13%`) |
| `cross_equiv`: `rot - wrong_clock` | `k=1` | 0 (0.00%) | 0 (0.00%) | `0.000 pp` | `[0.000, 0.000] pp` | `0 / 0 / 12` (`p = 1.000`) | `0 / 0` | Null |
| `within_root`: **`real - wrong_clock`** | `k=1` | 12 (0.78%) | 2 (0.13%) | **`+0.651 pp`** | **`[-0.130, +2.018] pp`** | `2 / 1 / 9` (`p = 1.000`) | `12 / 2` | **Exit `2` (`PILOT_EFFECT_BELOW_FLOOR`)** |
| `within_root`: **`rot - wrong_clock`** | `k=1` | 11 (0.72%) | 2 (0.13%) | **`+0.586 pp`** | **`[-0.130, +1.497] pp`** | `2 / 1 / 9` (`p = 1.000`) | `11 / 2` | **Exit `2` (`PILOT_EFFECT_BELOW_FLOOR`)** |
| `within_root`: `rot - real` | `k=1` | 11 (0.72%) | 12 (0.78%) | **`-0.065 pp`** | `[-0.977, +0.781] pp` | `1 / 1 / 10` (`p = 1.000`) | `4 / 5` | Rotation fails `rot > real` sub-gate |
| `within_root`: **`real - wrong_clock`** | `k=3` | 7 (0.46%) | **34 (2.21%)** | **`-1.758 pp`** | `[-4.364, +0.130] pp` | `1 / 2 / 9` (`p = 1.000`) | `1 / 28` | Unseen gap (`wrong_clock` wins 5×) |
| `within_root`: **`rot - wrong_clock`** | `k=3` | 6 (0.39%) | **34 (2.21%)** | **`-1.823 pp`** | `[-4.557, +0.130] pp` | `1 / 3 / 8` (`p = 0.625`) | `2 / 30` | Unseen gap (`wrong_clock` wins 5.7×) |

### 2.2 Frozen Step-1 Sub-Gate Audit

| Step-1 Sub-Gate | `within_root` `real` | `within_root` `rot` | `cross_raw` `real` | `cross_raw` `rot` |
|---|---|---|---|---|
| `ci95_lo > 0` over independently fitted `wrong_clock` (`k = 1`) | **FAIL** (`-0.130 pp`) | **FAIL** (`-0.130 pp`) | **FAIL** (`0.000 pp`) | **FAIL** (`0.000 pp`) |
| Exceeds max random sham `sham0..3` (`k = 1`: `0.13%`) | Pass (`0.78%`) | Pass (`0.72%`) | **FAIL** (`0.00%`) | **FAIL** (`0.07%`) |
| Aligned `rev_all >= 5%` behavioral delivery floor | **FAIL** (`0.78%`) | **FAIL** (`0.72%`) | **FAIL** (`0.00%`) | **FAIL** (`0.07%`) |
| Non-regression vs. `wrong_clock` at unseen gap `k = 3` | **FAIL** (`-1.76 pp`) | **FAIL** (`-1.82 pp`) | **FAIL** (`-0.33 pp`) | **FAIL** (`-0.13 pp`) |
| Clean/reset corruption veto (`samebit` clean drop `<= 10 pp`) | **FAIL** (`27.08 pp`) | **FAIL** (`27.08 pp`) | **FAIL** (`27.08 pp`) | **FAIL** (`27.08 pp`) |
| **Step-2 Post-Training Authorized?** | **NO** | **NO** | **NO** | **NO** |

### 2.3 Clean-State Corruption and Reset Accounting

- **Reset accuracy (`k = 1`):** `clean = 21,504/21,504 (100.00%)`; `real` and `rot` each `21,504/21,504` (`0` corrupted); `samebit_clean_ctrl` corrupted `15` reset endpoints (`99.93%`).
- **Clean-case reversible corruption (`clean_gold_rev_all`, out of `1,536` prefixes where clean baseline is `1,480` at `k = 1` and `1,425` at `k = 3`):**
  - Transporting a *same-bit* no-flip donor edit (`samebit_clean_ctrl`) at the equal 90-degree L-chord degrades clean reversible correctness by **`-27.08 pp`** at `k = 1` (`1,480 -> 1,064/1,536`, `5` false counterfactual flips) and **`-33.59 pp`** at `k = 3` (`1,425 -> 909/1,536`, `29` false flips), exceeding the `10 pp` clean-corruption veto by nearly `3×`.
  - Under `real` and `rot`, clean-bit reversible behavior drops from `1,480` to `781` / `761` (`-45.5 pp` / `-46.8 pp`) while delivering only `12` / `11` (`0.78%` / `0.72%`) complete counterfactual flips.

---

## 3. Why Latent-Delta Prediction Fails as a Post-Training Proxy

The reused `BPD-ROT-JEPA-01` diagnostics explain *why* training an auxiliary JEPA head on the next-visit donor-minus-sham L-state difference $\delta^{(r+k)}$ is the wrong causal objective:

1. **Lower latent MSE actively hurts behavior when the edit is potent:**
   - On `primary` (`X / nearest_opp_l90`, `k = 1`): `real` (`MSE = 0.0338`, `cos = +0.928`) and `rot` (`MSE = 0.0384`, `cos = +0.922`) cut latent MSE by **32×–36×** vs. `raw` (`1.2327`), yet `rev_all` stays at `0.78% / 0.72%` — matching **`oracle_delta_L` (`0.85%` at `MSE = 0.0000`, `cos = +1.000`)**.
   - On high-potency `idle_I / bpd_l90` (`k = 1` and `k = 3`): `real` and `rot` achieve **75× lower latent MSE** (`0.0149 / 0.0141`, `cos = +0.986`) than `raw` (`1.0603`), yet **collapse `rev_all` from `51.69%` (`raw`) down to `6.64%` (`real`) / `6.45%` (`rot`) / `6.71%` (`oracle_delta_L`)** (`53.71% -> 0.33% / 0.39%` at `k = 3`, where `wrong_clock = 4.49%` beats both by `>11×`).
   - On high-potency `clock_X / bpd_l90` (`k = 3`): `wrong_clock` (`9.24%`) beats both `real` (`0.00%`) and `rot` (`0.00%`), while `full_upstream_swap` reaches **`59.24%`** (`54.23%` at `k = 1`).
2. **Missing upstream state (`H`) and pre-projector loss:**
   - By target visit $r+k$, the propagated edit has migrated into **joint $(H, L)$ state** (`mean ||ΔH||_2 = 2.94`, `mean ||ΔL||_2 = 3.79` at `k = 1`; `2.55 > 2.46` at `k = 3`). Consequently `l_only_swap = 0.07%–0.33%` and `oracle_delta_L = 0.85%–2.86%`, whereas `full_upstream_swap` reaches `10.68%–19.73%` (`54.2%–69.0%` under `bpd_l90`) and `clean_opp_donor_HL` reaches `87.76%–77.08%`.
   - Observational pre-projector probes confirm `H_null` and `L_state` keep `98.2%–100.0%` CF-bit and `88.2%–95.5%` donor-vs-sham linear separability while `lm_head` loses `13.5–19.8 pp` donor-vs-sham separability (`82.1%` at `k = 1`, `70.2%` at `k = 3`).
3. **Cross-root coordinate gauge non-identifiability:** Independent `PureSudokuTRM` initializations obey exact $S_{32} \ltimes \{\pm 1\}^{32}$ hidden-channel symmetry, driving `cross_raw` dev cosines to `-0.004 / -0.011`.

---

## 4. Next Decision (Do Not Run Step 2 As Specified)

1. **Do not run Step-2 post-training (`Real JEPA`, `Rotation JEPA`, or `Wrong-clock JEPA`) using the L-only latent-delta JEPA proxy.** Even an oracle predictor (`MSE = 0.0000`) achieves only `0.85%` `rev_all` on the primary contrast and degrades potent edits from `51.7%` to `6.7%`.
2. **Hardware boundary preserved:** No local RTX 3050 4 GB GPU exists on this host (`NVIDIA GeForce RTX 5080 Laptop GPU` only, untouched; CPU-only PyTorch `2.15.0+cpu`). Zero GPU leases or training jobs were launched; Prime v0.12 Muon remains unchanged.
3. **Prerequisite before any future RTX 3050 post-training test:** Re-qualify a *new* Step-1 causal proxy that actually clears `wrong_clock` and clean-corruption vetoes on frozen checkpoints — specifically targeting **joint $(H_{\text{null}}, L)$ forcing transport** or a **pre-projector supply-side distinction bridge** (benchmarked against an equal-strength generic variance penalty) — before authorizing any matched post-training run on an actual RTX 3050 host.

---

## 5. Artifacts and Reproducibility Bundle

- Protocol & registration: [PROTOCOL.md](PROTOCOL.md) · [REGISTRATION.json](REGISTRATION.json)
- Code & tests: [qualify_step1.py](qualify_step1.py) · [test_qualify_step1.py](test_qualify_step1.py) · [vendor/evalmath_preflight.py](vendor/evalmath_preflight.py)
- Qualification receipts & logs: [results/step1/step1_qualification.json](results/step1/step1_qualification.json) · [results/step1/env_preflight.json](results/step1/env_preflight.json) · [results/unit.log](results/unit.log) · [results/step1.log](results/step1.log)
- Pinned EvalMath strict preflight outputs (`4/4` exit `2`): `results/step1/evalmath/pilot_*.json`, `preflight_*.json`, `preflight_*.exit`
- Immutable SHA-256 manifest: [SHA256SUMS.json](SHA256SUMS.json)
