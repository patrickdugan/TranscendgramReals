# TGR-TOK-TOURNAMENT-03: DG Roundtrip Denominator Audit & 2-Seed `29.5M` Equal-Token vs Equal-Raw-Byte Tournament

**Verdict: `GO` to advance `ordinary_bpe_49k` (primary) and `pafast_parity_75_49k` (parity runner-up) on multilingual fresh step-0 `49,152`-vocab Bet/Gimme pretrains (`pafast_parity_50_49k` retained as fairness comparator only — not default); `DO NOT` blindly swap a `34%`-non-EN-trained vocab onto an EN+code-only model (retrain `pafast --bpe` on the deployment mix instead), and keep all existing Aleph checkpoints on their original vocabulary.**

Running [`TGR-TOK-TOURNAMENT-02`](https://github.com/patrickdugan/TranscendgramReals/blob/aa07b147aae5d43ea74292dd7140a0b97a654da7/research/TGR-TOK-TOURNAMENT-02/REPORT.md) at **`2.6×` larger total / `6.0×` larger core model (`29.50M` params)** and **`8.0×` more tokens (`8.39M` tok/arm)** across **2 independent seeds (`20261226`, `20261227`)**, in **both** `equal_token` (identical FLOPs) and `equal_raw_byte` (matched raw UTF-8 bytes, independent full cosine LR decay) regimes, plus an explicit byte-roundtrip denominator audit:

1. **DG incumbent byte-roundtrip denominator audit (`0` bias in eval):**
   - `dg_incumbent_49k` is missing `21` single-byte tokens (`0x04, 0x06, 0x13, 0x14, 0x16, 0x1d, 0xc0, 0xc1, 0xf1, 0xf2, 0xf5..0xff`; `unk_token=None`, `byte_fallback=False`). All 3 candidates have **`0` missing single bytes**.
   - **Held-out eval:** **`0` missing bytes, `0` rev fails, and `0` dropped bytes** across `tok02`'s `2,931,930` B, all `12,760` full test docs, and `tok03`'s **`6,308,501` B (`common_clean_B == raw_B`)**. `nats/byte` denominators are 100% clean.
   - **Full `497.10 MB` train (`79,472` docs):** `67` docs (`0.084%`), `646` missing-byte occurrences (`643` ASCII control bytes: `0x14:186, 0x04:183, 0x1d:84, 0x06:79, 0x16:60, 0x13:51`, plus `3` of `0xf1`), **`628` bytes silently dropped (`0.000126%`)** (`math_latex`: `4` docs / `525` dropped; `tool_traces`: `62` / `101`; `code`: `1` / `2`). During `tok03` training prefixes (`~25 MB`), DG hit `rev_fails=4` (seed 1) and `2` (seed 2); all 3 candidates hit `0`.
2. **Equal-Token (`8.39M` tok, identical FLOPs) — `ordinary_bpe_49k` wins reproducibly:**
   - Sees **`+31.39%` more raw UTF-8 bytes per FLOP** (`32.80M ± 0.24M` vs DG `24.96M ± 0.07M`).
   - Beats DG on **`target_mix_npb`** (**`1.53689 ± 0.00014`** vs `1.56571 ± 0.00033`, **`-1.84%`**), **`real_test_byte_weighted_npb`** (**`1.50582 ± 0.00172`** vs `1.59329 ± 0.00132`, **`-5.49%`**), **`flores11`** (**`1.61987`** vs `1.74510`, **`-7.18%`**), **`zh` (`-11.74%`)**, **`tl` (`-9.26%`)**, and **`bn` (`-5.52%`)**.
   - `pafast_parity_75_49k`: `mix = 1.54529 ± 0.00639` (**`-1.30%`**), `real = 1.50753` (**`-5.38%`**), `fl11 = 1.61844` (**`-7.26%`**), `bn = -6.78%`, `tl = -9.65%`, `bytes = +29.29%`.
   - `pafast_parity_50_49k`: only ties DG on `mix` (`1.56555`, **`-0.01%`**) while leading `fl11` (`1.60985`, **`-7.75%`**), `bn` (`-6.80%`), and `tl` (`-10.74%`) — confirming comparator-only status.
3. **Equal-Raw-Byte (`24.96–25.00M` B, `-20.3%` to `-23.4%` fewer tokens & FLOPs) — isolates the exact mechanism:**
   - **Removing the `+26–31%` bytes/FLOP lift exposes the Latin-capacity tax:** on `target_mix_npb` (`65.8%` EN+tech), DG (`96.1%` Latin vocab) beats all 3 candidates (`1.56571` vs `1.61329–1.62334`, **`+3.04%` to `+3.68%`**).
   - **Yet on `real_test_byte_weighted_npb` and `flores11`, all 3 new arms *still* beat DG even with `20–23%` fewer FLOPs:** `par50` **`-1.41%` / `-5.00%`**, `par75` **`-1.08%` / `-3.61%`**, `ordBPE` **`-0.19%` / `-2.75%`**.
   - **Causal decomposition:** On `ordinary_bpe_49k`, the `+31.4%` compression/FLOP gain yields **`-0.080 nats/B`** on `target_mix` (`1.6168 → 1.5369`) and **`-0.084 nats/B`** on `real_test` (`1.5902 → 1.5058`), more than offsetting the EN/tech Latin-slot tax (`47.2K` vs `33.4K` Latin entries) on the full mix.

---

## 1. Setup & Pins

| Field | Value |
|---|---|
| Base commit / prior refs | `origin/main` @ `6cb1be8`; `tok01` @ `23b1ecf`; `tok02` @ `aa07b14` (trained tokenizers in `fixtures/tokenizers/`) |
| Architecture (matched across all arms) | `MiniLM`: `V=49,152` tied, `d=384, L=6, H=6, d_ff=1024, seq_len=512` (**`29,496,192` total / `10,621,824` non-emb params**), RMSNorm, RoPE, SwiGLU |
| Optimizer & schedule | AdamW (`betas=(0.9, 0.95)`, `wd=0.1` 2D, `lr=6e-4 → 6e-5` cosine, `10%` warmup), independent full cosine decay per `(seed, mode, arm)` |
| Seeds & data | `seeds = [20261226, 20261227]` (independent doc sample, shuffle, init, and block permutation); `497.10 MB` corpus (`tok02`) |
| Equal-token / equal-raw-byte | `256` steps × `64 × 512` = **`8,388,608` tok/arm** (`equal_token`); matched to seed's exact DG raw bytes (`24.92M` / `25.01M` B, **`195–206` steps** for candidates) in `equal_raw_byte` |
| Held-out eval | `27` splits (`1,012` full FLORES `devtest` × `11` + `200 KB`/lang `test_wiki` + `300 KB`/dom `test_tech`), **`6,308,501` raw UTF-8 bytes**, non-overlapping length-sorted windows (`stride=512`), `0` rev fails on all 4 arms |
| Compute | RTX 5080 Laptop GPU (`BF16`, `SDPA`), scheduled via `vramorama run --vram 5G --owner tgr-tok03-lm --guard-power 60 --restart 5` (actual peak **`6,164–6,169 MiB`** on idle card; reserve **`--vram 7G`** for future runs) |

---

## 2. Results: 2-Seed Mean ± Std (`nats / UTF-8 byte`, lower = better)

### Equal-Token (`8.39M` Train Tokens — Identical FLOPs)

| Metric | `dg_incumbent_49k` | `ordinary_bpe_49k` | `pafast_parity_75_49k` | `pafast_parity_50_49k` |
|---|---:|---:|---:|---:|
| Raw UTF-8 bytes seen | `24.96M ± 0.07M` | **`32.80M ± 0.24M`** (`+31.39%`) | `32.27M ± 0.33M` (`+29.29%`) | `31.54M ± 0.38M` (`+26.34%`) |
| **`target_mix_npb`** | `1.56571 ± 0.00033` | **`1.53689 ± 0.00014`** (`-1.84%`) | `1.54529 ± 0.00639` (`-1.30%`) | `1.56555 ± 0.00020` (`-0.01%`) |
| **`real_test_byte_weighted_npb`** | `1.59329 ± 0.00132` | **`1.50582 ± 0.00172`** (`-5.49%`) | `1.50753 ± 0.00620` (`-5.38%`) | `1.51308 ± 0.00077` (`-5.03%`) |
| `flores11` mean | `1.74510 ± 0.00159` | `1.61987 ± 0.00038` (`-7.18%`) | `1.61844 ± 0.00577` (`-7.26%`) | **`1.60985 ± 0.00591`** (`-7.75%`) |
| `wiki` mean | `1.68667 ± 0.00431` | `1.53655 ± 0.00008` | `1.53168 ± 0.00674` | **`1.52460 ± 0.00023`** |
| `tech` mean (`4` real) | **`1.45401 ± 0.00404`** | `1.49378 ± 0.00376` (`+2.74%`) | `1.51005 ± 0.00748` (`+3.85%`) | `1.54289 ± 0.00104` (`+6.11%`) |
| `flores:en` | **`1.40073 ± 0.00048`** | `1.48415 ± 0.00820` (`+5.96%`) | `1.49347 ± 0.00639` (`+6.62%`) | `1.53687 ± 0.00888` (`+9.72%`) |
| `flores:bn` | `1.17532 ± 0.01341` | `1.11042 ± 0.01526` (`-5.52%`) | `1.09560 ± 0.01746` (`-6.78%`) | **`1.09541 ± 0.02236`** (`-6.80%`) |
| `flores:tl` | `1.92284 ± 0.03471` | `1.74483 ± 0.01425` (`-9.26%`) | `1.73726 ± 0.00899` (`-9.65%`) | **`1.71634 ± 0.01365`** (`-10.74%`) |
| `flores:el` | `1.43275 ± 0.08120` | `1.38113 ± 0.02430` | `1.27813 ± 0.00657` | **`1.25010 ± 0.01434`** |
| `flores:hi` | `1.04882 ± 0.02496` | `0.99645 ± 0.01926` | `0.97418 ± 0.02894` | **`0.95119 ± 0.02916`** |
| `flores:zh` | `2.71058 ± 0.11881` | **`2.39234 ± 0.08845`** (`-11.74%`) | `2.46271 ± 0.08609` (`-9.14%`) | `2.52792 ± 0.05954` (`-6.74%`) |
| `tech:code` | **`1.62747 ± 0.00823`** | `1.65187 ± 0.00769` (`+1.50%`) | `1.66482 ± 0.01092` (`+2.29%`) | `1.70313 ± 0.00161` (`+4.65%`) |
| `tech:json` | **`1.23124 ± 0.00838`** | `1.27227 ± 0.01281` (`+3.33%`) | `1.28699 ± 0.00632` (`+4.53%`) | `1.31752 ± 0.00325` (`+7.01%`) |
| `tech:tool_traces` | **`1.28652 ± 0.00127`** | `1.33806 ± 0.01298` (`+4.01%`) | `1.35781 ± 0.00567` (`+5.54%`) | `1.38760 ± 0.00551` (`+7.86%`) |
| `tech:math_latex` | **`1.67078 ± 0.00171`** | `1.71293 ± 0.00308` (`+2.52%`) | `1.73057 ± 0.00700` (`+3.58%`) | `1.76330 ± 0.00297` (`+5.54%`) |

### Equal-Raw-Byte (`24.96–25.00M` Raw UTF-8 Bytes — `20–23%` Fewer Tokens & FLOPs for Candidates)

| Metric | `dg_incumbent_49k` *(alias)* | `ordinary_bpe_49k` | `pafast_parity_75_49k` | `pafast_parity_50_49k` |
|---|---:|---:|---:|---:|
| Train tokens seen | `8.39M ± 0.00M` | **`6.42M ± 0.05M`** (`-23.44%`) | `6.54M ± 0.07M` (`-22.07%`) | `6.68M ± 0.09M` (`-20.31%`) |
| Raw UTF-8 bytes seen | `24.96M ± 0.07M` | `24.97M ± 0.17M` (`+0.04%`) | `25.00M ± 0.15M` (`+0.16%`) | `24.96M ± 0.12M` (`-0.00%`) |
| **`target_mix_npb`** | **`1.56571 ± 0.00033`** | `1.61681 ± 0.00477` (`+3.26%`) | `1.61329 ± 0.00123` (`+3.04%`) | `1.62334 ± 0.00153` (`+3.68%`) |
| **`real_test_byte_weighted_npb`** | `1.59329 ± 0.00132` | `1.59022 ± 0.00207` (`-0.19%`) | `1.57614 ± 0.00330` (`-1.08%`) | **`1.57079 ± 0.00401`** (`-1.41%`) |
| `flores11` mean | `1.74510 ± 0.00159` | `1.69713 ± 0.00194` (`-2.75%`) | `1.68212 ± 0.00955` (`-3.61%`) | **`1.65777 ± 0.01588`** (`-5.00%`) |
| `flores:en` | **`1.40073 ± 0.00048`** | `1.52572 ± 0.00184` (`+8.92%`) | `1.53472 ± 0.00812` (`+9.57%`) | `1.56815 ± 0.00705` (`+11.95%`) |
| `flores:bn` | `1.17532 ± 0.01341` | `1.17814 ± 0.00417` (`+0.24%`) | `1.17123 ± 0.00996` (`-0.35%`) | **`1.15643 ± 0.02739`** (`-1.61%`) |
| `flores:tl` | `1.92284 ± 0.03471` | `1.84186 ± 0.02450` (`-4.21%`) | `1.80993 ± 0.00940` (`-5.87%`) | **`1.76576 ± 0.00238`** (`-8.17%`) |
| `flores:zh` | `2.71058 ± 0.11881` | **`2.46720 ± 0.10590`** (`-8.98%`) | `2.52746 ± 0.10529` (`-6.76%`) | `2.58088 ± 0.07491` (`-4.78%`) |
| `tech:code` | **`1.62747 ± 0.00823`** | `1.75575 ± 0.01245` (`+7.88%`) | `1.75818 ± 0.00111` (`+8.03%`) | `1.78096 ± 0.00732` (`+9.43%`) |
| `tech:json` | **`1.23124 ± 0.00838`** | `1.36411 ± 0.01011` (`+10.79%`) | `1.36904 ± 0.00101` (`+11.19%`) | `1.38591 ± 0.00255` (`+12.56%`) |
| `tech:tool_traces` | **`1.28652 ± 0.00127`** | `1.44396 ± 0.00303` (`+12.24%`) | `1.45080 ± 0.00703` (`+12.77%`) | `1.46600 ± 0.00185` (`+13.95%`) |
| `tech:math_latex` | **`1.67078 ± 0.00171`** | `1.79678 ± 0.01032` (`+7.54%`) | `1.80586 ± 0.00399` (`+8.08%`) | `1.82881 ± 0.00319` (`+9.46%`) |

*(Full per-seed paired `z`-scores and `train_curve` logs live in [`fixtures/receipt.json`](fixtures/receipt.json). Note: seed `20261227` `equal_token` `pafast_parity_50_49k` experienced a transient throughput dip to `26,259 tok/s` vs `~81,000 tok/s` steady state [`pafast_parity_75_49k` dipped to `41,228 tok/s`]; final `target_mix_npb` matched seed `20261226` within `0.0003` for `par50` and `0.0090` for `par75`.)*

---

## 3. Operational Takeaways & Next Gate

- **Multilingual Bet/Gimme (`V = 49,152`, fresh step 0):** Use **`ordinary_bpe_49k`** as primary default (`-1.84% mix`, `-5.49% real`, `-7.18% fl11`, tighter seed variance `±0.00014`, `0` missing bytes, `0` newline-mixed tokens) or **`pafast_parity_75_49k`** when Bengali/Tagalog/Greek/Hindi parity and vocab utilization (`zero_use = 3.92%`, `junk = 3.19%`) outweigh `+0.008–0.020 nats/B` on EN/tech. Keep `pafast_parity_50_49k` as fairness comparator only.
- **EN+code-only Bet/Gimme:** Do **not** deploy a `34%`-non-EN-trained vocab; train `pafast --bpe --normalizer none --pre-tokenizer script --digits 3` (full 256 bytes, `0` newline-mixed tokens) directly on the EN+code target mix — capturing clean hygiene and right-3 digit grouping without paying the `15.7K`-slot non-Latin tax (`+2.7%` tech / `+6.0%` EN).
- **Aleph checkpoints:** Keep all existing trained Aleph checkpoints on their original vocabulary.
- **Scale caveat:** `29.50M` / `8.39M` tok is still below Chinchilla scale (`1B` / `20B+` tok); the next confirming test before locking a production `49K` Bet tokenizer is a `100M+` token run adding an **EN+code-only `pafast --bpe`** control arm and including `├─`/`└─`/`<think>`/`</think>` in train.
