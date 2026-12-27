# TGR-TOK-TOURNAMENT-04: `100.66M`-Token 5-Arm Confirmation with EN/Code BPE & Distinct Domain/Fairness Floors

**Verdict: `GO` — promote `ordinary_bpe_49k` (primary multilingual) and `pafast_parity_75_49k` (technical/code/parity co-leader) for fresh step-0 `49,152`-vocab Bet/Gimme pretrains (`0` extra params); `DROP en_code_bpe_49k` on multilingual mixes (loses to DG on `code`, `math`, `tool`, `json`, and `mix`); retain existing Aleph checkpoints on their original vocabulary (no 4B vocabulary migration).**

Scaling [`TGR-TOK-TOURNAMENT-03`](https://github.com/patrickdugan/TranscendgramReals/blob/82eb1b439a2d2e9985f72ad90b0899ab7f5226f5/research/TGR-TOK-TOURNAMENT-03/REPORT.md) by **`12.0×`** (**`100,663,296` exact training tokens/arm**, `503.32M` total tokens trained across `5` matched `29.50M`-param arms on the full `497.10 MB` corpus, **`0` dropped bytes across `6,308,501` raw eval bytes**) reveals a decisive **crossover between `8.4M` and `33.6M` tokens**:

1. **Both `ordinary_bpe_49k` and `pafast_parity_75_49k` *sweep* every technical & aggregate floor vs `dg_incumbent_49k` at `100.66M` tokens:**
   - At `8.4M` tokens (`@256`, matching `TOK-03`), DG led on `EN`, `code`, `math`, and `tool_traces`. **By `33.6M` tokens (`@1024`), the `+29–34%` extra raw bytes/FLOP completely inverted every single one of those domains.**
   - **`ordinary_bpe_49k`** (`396.77M` raw B, **`+34.43%` bytes/FLOP**, `0` rev fails): **`real_byte_wtd = 0.89592`** (**`-4.61%`** — #1), **`target_mix = 0.92307`** (**`-4.51%`**), **`flores11 = 1.13496`** (**`-2.51%`** — #1), **`wiki_mean = 0.96766`** (**`-4.49%`** — #1), **`flores:en = 1.14808`** (**`-1.92%`, `z = -12.1`** — #1), **`code -5.39%` (`z = -9.3`)**, **`math -3.73%` (`z = -10.8`)**, **`tool -6.91%` (`z = -16.5`)**, **`json -7.18%` (`z = -22.0`)**, **`tl -2.74%` (`z = -16.5`)**, **`zh -6.29%` (`z = -42.2`)**.
   - **`pafast_parity_75_49k`** (`391.01M` raw B, **`+32.48%` bytes/FLOP**, `0` rev fails): **`target_mix = 0.92129`** (**`-4.69%`** — #1), **`real_byte_wtd = 0.89680`** (**`-4.51%`**), **`code = 0.75904`** (**`-6.90%`, `z = -11.9`** — #1), **`math = 1.05293`** (**`-4.34%`, `z = -10.2`** — #1), **`tool = 0.62929`** (**`-7.49%`, `z = -17.3`** — #1), **`json = 0.62357`** (**`-7.21%`, `z = -20.5`** — #1), **`en_code_math_tool_avg = 0.89831`** (**`-4.61%`** — #1), **`tl -2.82%`**, **`zh -6.44%`**.
   - **`pafast_parity_50_49k`** (`382.10M` raw B, **`+29.46%` bytes/FLOP**, `0` rev fails): clears every technical floor (`code -6.62%`, `math -3.99%`, `tool -7.17%`, `json -6.65%`) and `target_mix` (`-4.08%`), while trailing `ordBPE`/`par75` slightly on `real_byte_wtd` (`0.90273`) and `flores11` (`1.15147`).
2. **`en_code_bpe_49k` *fails* on a multilingual mix (despite `digit_f1 = 1.0000` and `code = 3.50 B/tok`):**
   - Because it has no non-Latin merges (`Bengali = 1` token, `bn = 8.09×`), it only sees **`315.60M` raw B (`+6.93%` vs DG, `-20.5%` vs `ordBPE`)** on the `34.2%`-non-EN mix — **losing to DG on `code` (`+3.93%`, `z = +6.9`, FAIL)**, `math` (`+0.67%`), `tool` (`+0.35%`), `json` (`+1.38%`), `en` (`+0.54%`), `target_mix` (`+0.47%`), and `real_byte_wtd` (`+0.29%`).
3. **Important pre-registered `flores:bn` floor result (`false` for all 4 candidates — compute-per-byte inversion):**
   - On short isolated `flores:bn` sentences, `dg_incumbent_49k` (`0.74466`) edged out `ordBPE` (`0.76072`, `+2.16%`, `z = +12.9`), `par75` (`0.76948`, `+3.33%`), and `par50` (`0.77292`, `+3.80%`) **because DG spends `4.78×–5.51×` more transformer FLOPs per Bengali byte (`0.69` vs `0.12–0.14 tok/B`)!**
   - **On long-context `wiki:bn` (`200 KB`), all 3 multilingual candidates *beat* DG outright while using `5.2×–6.2×` less compute/byte:** `ordBPE = 0.5631` (**`-5.98%`**, `0.13 tok/B`), `par75 = 0.5690` (**`-4.99%`**, `0.12 tok/B`), `par50 = 0.5785` (**`-3.41%`**, `0.11 tok/B`) vs DG `0.5989` (`0.68 tok/B`).
   - So the strict boolean `pass_flores11_lt_0_and_bn_tl_lt_0` fired **`false`** verbatim and is reported unchanged alongside the exact `FLOPs/byte` diagnostic.

---

## 1. Setup & New `en_code_bpe_49k` Arm

| Field | Value |
|---|---|
| Pins | `origin/main` `6cb1be8`; `tok01` `23b1ecf`; `tok02` `aa07b14`; `tok03` `82eb1b4`; `pafast` `9f3fb538` |
| Architecture (matched across all 5 arms) | `MiniLM`: `V=49,152` tied, `d=384, L=6, H=6, d_ff=1024, seq_len=512` (**`29,496,192` total / `10,621,824` non-emb params**), RMSNorm, RoPE, SwiGLU |
| Training budget (equal-token, single-pass) | `seed=20261226`, **`3,072` steps × `64 × 512` = `100,663,296` exact tokens/arm**, AdamW (`lr=6e-4 → 6e-5` cosine, `5%` warmup, `wd=0.1` 2D) |
| Corpus & eval audit | Full `497.10 MB` (`79,472` docs); `27` held-out splits = **`6,308,501` raw UTF-8 B (`common_clean_B == raw_B`, `0` rev fails / `0` dropped B on all 5 arms)** |
| New `en_code_bpe_49k` tokenizer | Trained on `326.92 MB` EN+code+math+JSON+tool slice (`30.41 s`, `3.44 MB`, `12,760/12,760` byte-exact, `18/18` stress, `0` nl-mixed, **`digit_f1 = 1.0000`**, `Latin=45,093`, `Bengali=1`; `en_wiki=4.4070`, `code=3.4996`, `json=4.1438`, `tool=3.9975`, `math=3.7560`, `spread11=8.09×`, `bn=8.09×`, `tl=2.25×`, `zero_use=16.29%`) |
| Compute | RTX 5080 Laptop GPU (`BF16`, `SDPA`), `vramorama run --vram 7G --guard-power 60 --restart 5` (`peak = 6,166.6–6,276.2 MiB`, atomic ckpts every `512` steps; `en_code_bpe_49k` resumed cleanly from `step 1536/3072` across a restart; wall times include shared-GPU & sleep/resume episodes) |

---

## 2. Final `100.66M`-Token Results (`nats / UTF-8 byte`, lower = better)

| Metric | `dg_incumbent_49k` | `en_code_bpe_49k` | `ordinary_bpe_49k` | `pafast_parity_75_49k` | `pafast_parity_50_49k` |
|---|---:|---:|---:|---:|---:|
| Raw UTF-8 bytes seen (`B/tok`) | `295.16M` (`2.932`) | `315.60M` (`3.135`) | **`396.77M`** (`3.942`, `+34.4%`) | `391.01M` (`3.884`, `+32.5%`) | `382.10M` (`3.796`, `+29.5%`) |
| Train `rev_fails` / `dropped_B` | `34` / `566` | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** |
| Final `loss_nats_per_tok` *(not comparable)* | `2.8761` | `2.9675` | `3.8167` | `3.6001` | `3.3496` |
| **`target_mix_npb`** | `0.96662` | `0.97113` (`+0.47%`) | `0.92307` (`-4.51%`) | **`0.92129`** (`-4.69%`) | `0.92716` (`-4.08%`) |
| **`real_byte_wtd_npb`** | `0.93919` | `0.94191` (`+0.29%`) | **`0.89592`** (`-4.61%`) | `0.89680` (`-4.51%`) | `0.90273` (`-3.88%`) |
| **`flores11` mean** | `1.16417` | `1.15777` (`-0.55%`) | **`1.13496`** (`-2.51%`) | `1.14368` (`-1.76%`) | `1.15147` (`-1.09%`) |
| `wiki_mean` | `1.01314` | `1.00955` | **`0.96766`** | `0.97173` | `0.97894` |
| `tech_mean` (`4` real) | `0.81708` | `0.82984` | `0.77200` | **`0.76621`** | `0.76924` |
| `en_code_math_tool_avg` | `0.94171` | `0.95373` | `0.90307` | **`0.89831`** | `0.90263` |
| `flores:en` | `1.17056` | `1.17683` (`+0.54%`) | **`1.14808`** (`-1.92%`) | `1.15197` (`-1.59%`) | `1.16087` (`-0.83%`) |
| **`tech:code`** | `0.81534` | `0.84742` (`+3.93%`) | `0.77135` (`-5.39%`) | **`0.75904`** (`-6.90%`) | `0.76137` (`-6.62%`) |
| **`tech:math_latex`** | `1.10070` | `1.10804` (`+0.67%`) | `1.05960` (`-3.73%`) | **`1.05293`** (`-4.34%`) | `1.05679` (`-3.99%`) |
| **`tech:tool_traces`** | `0.68025` | `0.68263` (`+0.35%`) | `0.63325` (`-6.91%`) | **`0.62929`** (`-7.49%`) | `0.63148` (`-7.17%`) |
| **`tech:json`** | `0.67203` | `0.68129` (`+1.38%`) | `0.62379` (`-7.18%`) | **`0.62357`** (`-7.21%`) | `0.62731` (`-6.65%`) |
| `tech:annotation_traces` *(markers absent)* | `1.75767` | `1.70956` | `1.63183` | `1.70473` | **`1.55241`** |
| `flores:bn` *(DG = `4.78–5.51×` FLOPs/B)* | **`0.74466`** | `0.74803` (`+0.45%`) | `0.76072` (`+2.16%`) | `0.76948` (`+3.33%`) | `0.77292` (`+3.80%`) |
| **`wiki:bn`** *(DG = `5.2–6.2×` FLOPs/B)* | `0.5989` | `0.5969` | **`0.5631`** (`-5.98%`) | `0.5690` (`-4.99%`) | `0.5785` (`-3.41%`) |
| `flores:tl` | `1.29110` | `1.27571` (`-1.19%`) | `1.25568` (`-2.74%`) | **`1.25475`** (`-2.82%`) | `1.26467` (`-2.05%`) |
| `flores:zh` | `1.90860` | `1.88533` (`-1.22%`) | `1.78845` (`-6.29%`) | **`1.78562`** (`-6.44%`) | `1.82175` (`-4.55%`) |
| `flores:el` | `0.84016` | `0.84228` | **`0.83380`** | `0.87447` | `0.88677` |
| `flores:hi` | **`0.68802`** | `0.69155` | `0.69768` | `0.69474` | `0.70200` |

### Pre-Registered 5-Floor Scorecard vs `dg_incumbent_49k`

| Arm | `code` (`≤ +1.5%`) | `math_latex` (`≤ +1.5%`) | `tool_traces` (`≤ +2.0%`) | `json` (`≤ +2.0%`) | `multilingual` (`fl11, bn, tl < 0`) |
|---|---|---|---|---|---|
| `en_code_bpe_49k` | `FAIL` (`+3.93%`) | `PASS` (`+0.67%`) | `PASS` (`+0.35%`) | `PASS` (`+1.38%`) | `FAIL` (`fl11 -0.55%`, `bn +0.45%`, `tl -1.19%`) |
| **`ordinary_bpe_49k`** | **`PASS` (`-5.39%`)** | **`PASS` (`-3.73%`)** | **`PASS` (`-6.91%`)** | **`PASS` (`-7.18%`)** | `FAIL`* (`fl11 -2.51%`, **`bn +2.16%`**, `tl -2.74%`, `zh -6.29%`) |
| **`pafast_parity_75_49k`** | **`PASS` (`-6.90%`)** | **`PASS` (`-4.34%`)** | **`PASS` (`-7.49%`)** | **`PASS` (`-7.21%`)** | `FAIL`* (`fl11 -1.76%`, **`bn +3.33%`**, `tl -2.82%`, `zh -6.44%`) |
| `pafast_parity_50_49k` | `PASS` (`-6.62%`) | `PASS` (`-3.99%`) | `PASS` (`-7.17%`) | `PASS` (`-6.65%`) | `FAIL`* (`fl11 -1.09%`, **`bn +3.80%`**, `tl -2.05%`, `zh -4.55%`) |

*\*Sole failing sub-term is isolated short-sentence `flores:bn`, where DG spends `4.78×–5.51×` more FLOPs/byte (`0.69` vs `0.12–0.14 tok/B`). On long-context `wiki:bn`, all 3 multilingual arms beat DG by `-3.41%` to `-5.98%`.*

---

## 3. Scaling Trajectory Crossover (`8.4M → 33.6M → 67.1M → 100.7M` Tokens)

| Arm | `step 256` (`8.4M`) `mix / code / en` | `step 1024` (`33.6M`) `mix / code / en` | `step 2048` (`67.1M`) `mix / code / en` | `step 3072` (`100.7M`) `mix / code / en` |
|---|---|---|---|---|
| `dg_incumbent_49k` | `1.5063 / 1.5758 / 1.3969` | `1.1578 / 1.0952 / 1.2594` | `1.0088 / 0.8646 / 1.1948` | `0.9666 / 0.8153 / 1.1706` |
| `en_code_bpe_49k` | `1.5076 / 1.5839 / 1.4404` | `1.1777 / 1.1733 / 1.2823` | `1.0158 / 0.9008 / 1.1964` | `0.9711 / 0.8474 / 1.1768` |
| `ordinary_bpe_49k` | **`1.4764`** `/ 1.5781 / 1.4570` | `1.1309 / 1.0722 /` **`1.2501`** | `0.9610 / 0.8154 /` **`1.1777`** | `0.9231 / 0.7714 /` **`1.1481`** |
| `pafast_parity_75_49k` | `1.4860 / 1.5814 / 1.4687` | `1.1064 / 1.0008 / 1.2691` | **`0.9584 / 0.7994`** `/ 1.1806` | **`0.9213 / 0.7590`** `/ 1.1520` |
| `pafast_parity_50_49k` | `1.4984 / 1.6098 / 1.5213` | **`1.0962 / 0.9676`** `/ 1.2811` | `0.9637 / 0.8017 / 1.1900` | `0.9272 / 0.7614 / 1.1609` |

---

## 4. Recommendation

- **Fresh step-0 multilingual Bet/Gimme (`V = 49,152`, `0` extra params):** Promote **`ordinary_bpe_49k`** (best `real_byte_wtd`, `flores11`, `wiki_mean`, `wiki:bn`, `flores:en`, `+34.4%` bytes/FLOP) and **`pafast_parity_75_49k`** (best `target_mix`, `code`, `math_latex`, `tool_traces`, `json`, `tl`, `zh`, `+32.5%` bytes/FLOP, lowest `zero_use`/`junk`). Both supersede `dg_incumbent_49k` across every technical and aggregate floor at `33.6M–100.7M` tokens with exact `256/256` byte reversibility.
- **Note on `en_code_bpe_49k`:** Even if Bet/Gimme were deployed solely on EN/code, note that `ordinary_bpe_49k` and `pafast_parity_75_49k` beat it whenever any non-Latin text is present in training (`+34%` vs `+6.9%` exposure); test `en_code_bpe_49k` only inside a strictly `0%`-non-Latin training pipeline (never on a multilingual mix).
- **Aleph & 4B migration:** Retain all existing Aleph checkpoints on their original vocabulary; no 4B vocabulary migration is warranted from this study.
- **Full evidence:** [`fixtures/receipt.json`](fixtures/receipt.json) (`140.8 KB`) contains all paired doc-level `z`-scores, full 27-split tables, `train_curve` logs, `trajectory` snapshots, `en_code_bpe_49k` eval, and roundtrip audits.

---

## 5. Second-Seed Finalist Qualification (`seed = 20261227`, `100.66M` Tok/Arm)

Qualifying the two finalists (`pafast_parity_75_49k` provisional research tokenizer and `ordinary_bpe_49k` control) on an independent second seed (`seed = 20261227`, `RTX 5080`, `peak = 6,166.6–6,169.1 MiB`, zero restarts/sleeps, `0` rev fails / `0` dropped B across all `6,308,501` eval bytes; [`fixtures/seed2_receipt.json`](fixtures/seed2_receipt.json)):

| Metric (2-seed mean ± std) | `dg_incumbent_49k` *(s1)* | `ordinary_bpe_49k` *(s1/s2)* | `pafast_parity_75_49k` *(s1/s2)* | `par75 − ord` (`par75` wins) | `ord / DG` | `par75 / DG` |
|---|---:|---:|---:|---:|---:|---:|
| Raw bytes seen (`M`) | `295.16` | **`397.24 ± 0.66`** | `391.39 ± 0.53` | `-5.85` (`0/2`) | `+34.59%` | `+32.60%` |
| **`target_mix_npb`** | `0.96662` | **`0.91995 ± 0.00441`** | `0.92122 ± 0.00010` | `+0.00127` (`1/2`) | `-4.83%` | `-4.70%` |
| **`real_byte_wtd_npb`** | `0.93919` | **`0.89312 ± 0.00395`** | `0.89643 ± 0.00052` | `+0.00331` (`0/2`) | `-4.90%` | `-4.55%` |
| **`flores11` mean** | `1.16417` | **`1.13737 ± 0.00340`** | `1.14600 ± 0.00329` | `+0.00863` (`0/2`) | `-2.30%` | `-1.56%` |
| `wiki_mean` | `1.01314` | **`0.96494 ± 0.00385`** | `0.97182 ± 0.00013` | `+0.00689` (`0/2`) | `-4.76%` | `-4.08%` |
| **`tech_mean` (`4` real)** | `0.81708` | `0.76881 ± 0.00450` | **`0.76527 ± 0.00133`** | **`-0.00355` (`2/2`)** | `-5.91%` | `-6.34%` |
| **`tech:code`** | `0.81534` | `0.76728 ± 0.00576` | **`0.75849 ± 0.00078`** | **`-0.00879` (`2/2`)** | `-5.89%` | `-6.97%` |
| `tech:math_latex` | `1.10070` | `1.05579 ± 0.00538` | **`1.05243 ± 0.00070`** | `-0.00336` (`2/2`) | `-4.08%` | `-4.38%` |
| `tech:tool_traces` | `0.68025` | `0.63119 ± 0.00291` | **`0.62886 ± 0.00060`** | `-0.00233` (`2/2`) | `-7.21%` | `-7.55%` |
| `tech:json` | `0.67203` | **`0.62098 ± 0.00397`** | `0.62129 ± 0.00323` | `+0.00031` (`1/2`) | `-7.60%` | `-7.55%` |
| `flores:en` | `1.17056` | **`1.15046 ± 0.00337`** | `1.15829 ± 0.00893` | `+0.00783` (`0/2`) | `-1.72%` | `-1.05%` |
| **`flores:bn`** *(explicit regression)* | **`0.74466`** | `0.76426 ± 0.00501` | `0.76950 ± 0.00002` | `+0.00524` (`0/2`) | **`+2.63%`** | **`+3.34%`** |
| **`wiki:bn`** *(long context)* | `0.59891` | **`0.55832 ± 0.00679`** | `0.56657 ± 0.00343` | `+0.00825` (`0/2`) | **`-6.78%`** | **`-5.40%`** |
| `flores:tl` | `1.29110` | **`1.25839 ± 0.00384`** | `1.25879 ± 0.00571` | `+0.00039` (`1/2`) | `-2.53%` | `-2.50%` |
| `flores:zh` | `1.90860` | `1.78891 ± 0.00064` | **`1.78745 ± 0.00259`** | `-0.00145` (`2/2`) | `-6.27%` | `-6.35%` |
| **`flores:el`** | `0.84016` | **`0.83473 ± 0.00131`** | `0.87673 ± 0.00320` | `+0.04200` (`0/2`) | `-0.65%` | `+4.35%` |

### Same-Seed Paired Doc-Level `z`-Scores (`pafast_parity_75_49k − ordinary_bpe_49k`)

- **Reproducible `pafast_parity_75_49k` edge:** `tech:code` `s1 z = -4.05` / `s2 z = -3.26` (`2/2`); `tech:math_latex` `z = -2.31` / `+0.65` (`2/2`); `tech:tool_traces` `z = -2.83` / `-0.56` (`2/2`); plus `44×` tighter `target_mix` seed std (`±0.00010` vs `±0.00441`).
- **Reproducible `ordinary_bpe_49k` edge:** `flores:el` `z = +31.16` / `+31.33` (Greek over-allocated `4,934` parity merges in `par75`); `flores:en` `z = +2.22` / `+7.53`; `wiki:bn` `z = +4.17` / `+5.81`; `flores:bn` `z = +10.61` / `+1.49`; `real_byte_wtd` (`2/2`, `-0.37%`); `flores11` (`2/2`, `-0.75%`).
- **Status after 2 seeds:** `target_mix_npb` flipped on seed 2 (`ordBPE 0.91683` vs `par75 0.92115`), making the two finalists **statistically tied on `target_mix` (`0.14%` apart)** and sharply complementary: **`pafast_parity_75_49k`** leads technical domains (`code`/`math`/`tool`, `2/2`) with `1.52×` token-count parity and `3.9%` zero-use; **`ordinary_bpe_49k`** leads broad byte-weighted loss, `flores11`, `wiki:bn`, `flores:en`, and `flores:el`. Both beat `dg_incumbent_49k` (`s1`) by `4.5–7.6%` on aggregate/tech/long-context Bengali while keeping the isolated short-sentence `flores:bn` regression (`+2.63%` / `+3.34%`) explicit. Aleph remains on its original vocabulary.
