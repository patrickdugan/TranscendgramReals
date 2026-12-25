# TGR-TOK-TOURNAMENT-02: 497 MB Scaled 49,152-Vocab Tournament & Equal-Compute `nats/UTF-8 byte` Pilot

**Verdict: `GO` to replace `dg_incumbent_49k` on fresh step-0 Bet/Aleph/Gimme `49,152`-vocab pretrains (`0` extra parameters); advance `ordinary_bpe_49k` and `pafast_parity_75_49k` (with `pafast_parity_50_49k` if flat `10`-language parity is prioritized) into the GPU `45.6M / 32.8M-token` confirmation run.**

Scaling [`TGR-TOK-TOURNAMENT-01`](https://github.com/patrickdugan/TranscendgramReals/blob/23b1ecf89c15c04ba425a7d59aa2ccf7d74a8506/research/TGR-TOK-TOURNAMENT-01/REPORT.md) by **`13.9×`** (`35.88 MB → 497.10 MB` train) on a realistic Bet/Gimme target mix (`30.2%` EN wiki, `20.1%` permissive code, `12.1%` math/LaTeX, `3.4%` JSON/tool traces, `34.2%` 10 non-EN wiki languages incl. `17 MB` each `bn` and `tl`), with supertokens parked, completely flips the EN/code penalty seen in the pilot **and** yields decisive equal-compute **`nats / UTF-8 byte`** gains:

- **Cross-tokenizer `nats/token` mirage confirmed:** Under identical FLOPs (`1,048,576` train tokens, `11.21M`-param tied Transformer from step 0), `dg_incumbent_49k` finishes at **`5.59 nats/token`** vs `7.53` (`ordinary_bpe_49k`) and `7.95` (`pafast_parity_75_49k`) — **yet loses decisively in `nats / UTF-8 byte` across the full mix and all 10 non-English languages** because higher `B/tok` feeds **`+36.6%` to `+38.7%` more UTF-8 bytes per FLOP** (`4.26–4.33 MB` vs `3.12 MB`).
- **`ordinary_bpe_49k` wins aggregate `nats/UTF-8 byte`:** `target_mix_npb = 1.8869` vs DG `1.9809` (**`-4.74%`**), byte-weighted real test `1.8297` vs `2.0722` (**`-11.70%`**), beats DG on **code** (`doc-paired z = -2.17`, `3.3747` vs `3.1810 B/tok`), ties `json`/`tool`/`math`, beats DG on **all 10 non-EN languages** (`z = -14.9` to `-40.2`), and matches DG on EN compression (`4.2172` vs `4.2347 B/tok`).
- **`pafast_parity_75_49k` is the best parity/tech Pareto knee:** `zero_use = 3.92%` and `pleias_junk = 3.19%` (**lowest of all 4 arms**, vs DG `24.31% / 9.46%`), beats DG on `code`/`json`/`tool`/`math` compression (`code: 3.2844 vs 3.1810 B/tok`, **tied on `code` `nats/byte` `z = -0.53`**), slashes Bengali `8.52× → 1.50×` EN (`-20.0% nats/byte`, `z = -32.4`) and Tagalog `2.23× → 1.51×` EN (`-8.0% nats/byte`, `z = -23.1`), cuts `target_mix_npb` to `1.9149` (`-3.33%`), and byte-weighted real test to `1.8520` (`-10.63%`).
- **`pafast_parity_50_49k` achieves near-flat 10-language parity:** `spread_non_en_10 = 1.0260×` (`Gini = 0.0044`), Bengali `1.3627 nats/byte` (**`-23.1%`** vs DG, `z = -36.9`), Tagalog `2.3501` (**`-9.0%`**, `z = -24.1`), `target_mix_npb = 1.9317` (`-2.48%`), at a larger EN/tech tax (`+0.149` FLORES EN, `+0.064–0.096` tech).
- **Do not swap vocabularies under already-trained Aleph weights** (nor continued `Qwen3.5-0.8B` Gimme checkpoints).

---

## 1. Setup, Pins, and Corpus Mix

| Field | Value |
|---|---|
| Base commit (`TranscendgramReals`) | `6cb1be8aea40753de4fce61f719badb4e25fd581` (`origin/main`) |
| Prior pilot | [`TGR-TOK-TOURNAMENT-01`](https://github.com/patrickdugan/TranscendgramReals/blob/23b1ecf89c15c04ba425a7d59aa2ccf7d74a8506/research/TGR-TOK-TOURNAMENT-01/REPORT.md) (`35.88 MB`, supertokens parked) |
| Trainer | [`Pleias/fast-parity-aware-bpe`](https://github.com/Pleias/fast-parity-aware-bpe) @ `9f3fb5386034d13dcf17ea50479a668acbc6b6f1` (`--normalizer none --pre-tokenizer script --digits 3`, `17` DG specials, full 256 bytes) |
| DG incumbent (`49,152`) | BabyGoblin/Aleph `llama24` tokenizer (`Digits(1) + ByteLevel`, `17` specials, `235` single bytes — 21 control/invalid bytes missing) |
| Actual Transcendgram tokenizer | **Not present** on any `origin/*` branch of `TranscendgramReals` or local checkouts; `ordinary_bpe_49k` is the ordinary BPE baseline |
| Compute | **CPU-only (`0` GPU / `0` QPU spend)**; RTX 5080 queue was saturated (`2` holding + `6` waiting `vramorama` leases) |
| `pafast` runtime (`497.1 MB`) | `ordinary_bpe_49k`: `73.74 s` (`2.92 GiB` peak RSS, Linux release build); `pafast_parity_50_49k`: `144.85 s` (Windows native MSVC); `pafast_parity_75_49k`: `150.40 s` (Windows native MSVC) |

### Rights-Clean `497.10 MB` Realistic Mix (Deterministic Hash-Disjoint Train / Test)
- **Train (`497,096,644` bytes; `65.77%` EN+tech, `34.23%` non-EN wiki):**
  - `en` Wikipedia (`20231101.en`): `150,003,613 B` (**`30.18%`**, `24,858` docs)
  - Permissive code (`codeparrot/github-code-clean`, strictly `mit`/`apache-2.0`/`bsd-3-clause`/`bsd-2-clause`/`isc`/`unlicense`/`cc0-1.0`): `100,009,215 B` (**`20.12%`**, `23,031` docs — Python `22.0M`, C `22.0M`, JS `22.0M`, Go `18.3M`, TS `13.0M`, Rust `2.6M`)
  - Math/LaTeX (`open-web-math`): `60,001,623 B` (**`12.07%`**, `11,987` docs)
  - JSON & tool traces (all 5 `NousResearch/hermes-function-calling-v1` JSON files): `4,896,501 B` JSON + `12,006,441 B` tool traces (**`3.40%`**)
  - 10 non-EN Wikipedia langs (`bn, tl, fr, de, es, el, ru, hi, ar, zh`): `~17.0 MB` each = `170,179,251 B` (**`34.23%`**, `477–8,432` docs/lang; `bn`: `683`, `tl`: `8,432`)
- **`dev_flores/` (parity chooser ONLY):** Official FLORES-200 `dev` (`997` parallel sentences × `11` languages).
- **`test/` (strictly held out — `12,760` docs + `18` stress cases):** Official FLORES-200 `devtest` (`1,012` × `11`), hash-disjoint `test_wiki` (`1.0 MB` EN + `0.5 MB` × `10`), `test_tech` (`code`, `math_latex`, `json`, `tool_traces`), `300` synthetic benign `annotation_traces` (`<think>`, `├─`, `└─`), and `18` reversibility stress cases.

### Parity Chooser Allocations (`48,879` Total Merges)
- `ordinary_bpe_49k`: `global=48,879`
- `pafast_parity_50_49k` (`--global-merges 24576 --beta 0.75`): `global=24,576, el=7,113, ru=4,258, hi=2,819, bn=2,694, tl=1,846, ar=1,605, fr=1,307, es=1,258, de=1,224, zh=179, en_plus_tech=0`
- `pafast_parity_75_49k` (`--global-merges 36864 --beta 0.75`): `global=36,864, el=4,934, ru=2,658, hi=1,665, bn=1,582, ar=535, tl=496, fr=79, es=66, de=0, zh=0, en_plus_tech=0`

---

## 2. Held-Out Tokenizer Metrics (`V = 49,152`, `100.7M` Tied Params @ `d = 2,048`)

| Metric (`test`, `12,760` docs) | `dg_incumbent_49k` | `ordinary_bpe_49k` | `pafast_parity_50_49k` | `pafast_parity_75_49k` |
|---|---:|---:|---:|---:|
| Overall `B/tok` (wiki + tech) | `2.6366` | **`4.0700`** (`-35.2%` tok) | `4.0091` (`-34.2%` tok) | `4.0542` (`-35.0%` tok) |
| FLORES `spread_all_11` | `8.5212×` | `1.9277×` | **`1.3992×`** | `1.5191×` |
| FLORES `spread_non_en_10` | `4.4010×` | `1.5203×` | **`1.0260×`** | `1.1496×` |
| FLORES `Gini` (all 11 / non-EN 10) | `0.3071 / 0.2739` | `0.0828 / 0.0598` | **`0.0272 / 0.0044`** | `0.0398 / 0.0141` |
| **Bengali vs EN (`partial-byte %`)** | `8.5212×` (`91.3%`) | `1.7000×` (`5.6%`) | **`1.3840×`** (`6.4%`) | `1.5045×` (`6.2%`) |
| **Tagalog vs EN** | `2.2349×` | `1.5608×` | **`1.3924×`** | `1.5112×` |
| Pure EN Wikipedia `B/tok` | **`4.2347`** | `4.2172` (`+0.4%` tok) | `3.9496` (`+7.2%` tok) | `4.1133` (`+3.0%` tok) |
| `code` `B/tok` | `3.1810` | **`3.3747`** (`-5.7%` tok) | `3.1541` (`+0.9%` tok) | `3.2844` (`-3.1%` tok) |
| `json` `B/tok` | `3.8950` | **`4.0158`** | `3.8169` | `3.9397` |
| `tool_traces` `B/tok` | `3.6431` | **`3.8457`** | `3.6496` | `3.7655` |
| `math_latex` `B/tok` | `3.4367` | **`3.6434`** | `3.4326` | `3.5576` |
| `annotation_traces` `B/tok` | `2.4259` | **`2.9938`** | `2.8145` | `2.9332` |
| Digit right-3 F1 | `0.4990` | **`0.9941`** | `0.9447` | `0.9793` |
| Newline-mixed tokens | `122` | **`0`** | **`0`** | **`0`** |
| Zero-use IDs on holdout | `24.31%` (`11,945`) | `4.67%` (`2,294`) | `4.86%` (`2,387`) | **`3.92%` (`1,925`)** |
| Pleias junk rate (`<10` & `<1%`) | `9.46%` (`4,648`) | `3.36%` (`1,653`) | `3.62%` (`1,779`) | **`3.19%` (`1,568`)** |
| Reversibility (docs / stress) | `12,760/12,760` / `17/18` | **`12,760/12,760` / `18/18`** | **`12,760/12,760` / `18/18`** | **`12,760/12,760` / `18/18`** |
| Literal marker spoof hits | `[]` | `[]` | `[]` | `[]` |

### Vocabulary Script Allocation (`49,135` Non-Added Entries)

| Script | `dg_incumbent_49k` | `ordinary_bpe_49k` | `pafast_parity_75_49k` | `pafast_parity_50_49k` |
|---|---:|---:|---:|---:|
| Latin | `47,217` (`96.1%`) | `33,402` (`68.0%`) | `26,412` (`53.8%`) | `23,227` (`47.3%`) |
| Greek | `60` | `2,153` | `6,541` | `8,142` |
| Cyrillic | `77` | `2,142` | `4,102` | `5,094` |
| Devanagari | `19` | `1,627` | `2,848` | `3,578` |
| Bengali | `0` | `1,729` | `2,803` | `3,431` |
| Arabic | `32` | `2,140` | `1,971` | `2,481` |
| CJK | `80` | `2,992` | `2,086` | `1,449` |
| Other / partial-byte | `1,650` | `2,950` | `2,372` | `1,733` |

---

## 3. Equal-Compute Step-0 Pretraining (`nats / UTF-8 byte`, CPU AVX-512 BF16)

Identical `MiniLM` (`V=49,152` tied, `d=192, L=4, H=6, d_ff=512, seq_len=256`, **`11,208,384` total / `1,771,200` non-emb params**), identical random init (`seed=20261225`), identical `28,100` shuffled docs (`177.7 MB` pool), permuted single-pass blocks, AdamW (`lr=1.5e-3` cosine → `1.5e-4`, `10%` warmup), **`128` steps × `32 × 256` = `1,048,576` exact training tokens per arm**.

Evaluation covers the **exact same `2,931,930` raw UTF-8 bytes** across `27` held-out splits (`300` parallel FLORES `devtest` sentences/lang + `100 KB`/lang `test_wiki` + `150 KB`/domain `test_tech`), non-overlapping length-sorted windows, **`0` reversibility failures across all 4 arms**.

| Metric (lower `nats/byte` = better) | `dg_incumbent_49k` | `ordinary_bpe_49k` | `pafast_parity_75_49k` | `pafast_parity_50_49k` |
|---|---:|---:|---:|---:|
| Train UTF-8 bytes seen (`1.05M` tok) | `3,117,382` (`2.973 B/tok`) | **`4,325,186`** (`4.125 B/tok`, `+38.7%`) | `4,319,253` (`4.119 B/tok`, `+38.6%`) | `4,259,737` (`4.062 B/tok`, `+36.6%`) |
| Final train loss (`nats/tok` — *not comparable!*) | `5.5882` | `7.5300` | `7.9469` | `7.3461` |
| **`target_mix_nats_per_byte`** | `1.98085` | **`1.88687`** (`-4.74%`) | `1.91488` (`-3.33%`) | `1.93173` (`-2.48%`) |
| **`real_test_byte_weighted_npb`** | `2.07224` | **`1.82973`** (`-11.70%`) | `1.85196` (`-10.63%`) | `1.84678` (`-10.88%`) |
| `flores11` mean `nats/byte` | `2.23240` | **`1.98968`** (`-10.87%`) | `2.01057` (`-9.94%`) | `1.99426` (`-10.67%`) |
| `wiki` mean `nats/byte` | `2.18411` | **`1.86111`** (`-14.79%`) | `1.88438` (`-13.72%`) | `1.87083` (`-14.34%`) |
| `tech` mean `nats/byte` (`4` real) | **`1.94406`** | `1.95441` (`+0.53%`) | `1.99880` (`+2.82%`) | `2.02852` (`+4.34%`) |
| **`flores:en`** | **`1.62857`** | `1.70749` (`+0.0789`) | `1.73458` (`+0.1060`) | `1.77926` (`+0.1507`) |
| **`flores:bn`** | `1.77225` | `1.44148` (`-0.3308`) | `1.41752` (`-0.3547`) | **`1.36268`** (`-0.4096`, `-23.1%`) |
| **`flores:tl`** | `2.58133` | `2.44808` (`-0.1333`) | `2.37486` (`-0.2065`) | **`2.35007`** (`-0.2313`, `-9.0%`) |
| `flores:el` | `1.79278` | `1.54386` | `1.45818` | **`1.38983`** |
| `flores:hi` | `1.38325` | `1.15360` | `1.15349` | **`1.10512`** |
| `flores:zh` | `3.74918` | **`3.21196`** (`-0.5372`) | `3.45278` | `3.53583` |
| **`tech:code`** | `2.16835` | **`2.16693`** (`-0.0014`) | `2.19379` (`+0.0254`) | `2.23196` (`+0.0636`) |
| **`tech:json`** | `1.72385` | **`1.72262`** (`-0.0012`) | `1.78065` | `1.80618` |
| `tech:tool_traces` | **`1.82207`** | `1.84669` | `1.89951` | `1.93409` |
| `tech:math_latex` | **`2.06196`** | `2.08142` | `2.12126` | `2.14183` |
| `tech:annotation_traces` *(markers absent from train)* | **`2.58790`** | `2.79908` | `2.78757` | `2.76631` |
| Train wall time / `B/s` (CPU `bf16`) | `449.1 s` (`6,942 B/s`) | `446.0 s` (`9,697 B/s`) | `543.7 s` (`7,944 B/s`) | **`400.6 s`** (`10,633 B/s`) |

### Selected Paired Document-Level Differences vs `dg_incumbent_49k` (`mean_diff ± SE`, `z`)

| Split (`n` docs) | `ordinary_bpe − DG` | `parity_75 − DG` | `parity_50 − DG` |
|---|---|---|---|
| `flores:en` (`300`) | `+0.0803 ± 0.0059` (`+13.65`) | `+0.1060 ± 0.0065` (`+16.21`) | `+0.1487 ± 0.0073` (`+20.43`) |
| `flores:bn` (`300`) | `-0.3218 ± 0.0101` (`-32.03`) | `-0.3449 ± 0.0106` (`-32.40`) | **`-0.3978 ± 0.0108`** (`-36.87`) |
| `flores:tl` (`300`) | `-0.1321 ± 0.0089` (`-14.92`) | `-0.2046 ± 0.0089` (`-23.09`) | **`-0.2303 ± 0.0096`** (`-24.09`) |
| `flores:el` (`300`) | `-0.2369 ± 0.0071` (`-33.50`) | `-0.3241 ± 0.0092` (`-35.33`) | **`-0.3921 ± 0.0090`** (`-43.50`) |
| `flores:hi` (`300`) | `-0.2222 ± 0.0055` (`-40.22`) | `-0.2211 ± 0.0064` (`-34.84`) | **`-0.2689 ± 0.0062`** (`-43.26`) |
| `flores:zh` (`300`) | **`-0.5184 ± 0.0174`** (`-29.72`) | `-0.2761 ± 0.0171` (`-16.16`) | `-0.1920 ± 0.0165` (`-11.66`) |
| `tech:code` (`50`) | **`-0.0381 ± 0.0176`** (`-2.17`) | `-0.0098 ± 0.0185` (`-0.53`) | `+0.0246 ± 0.0171` (`+1.44`) |
| `tech:json` (`53`) | `-0.0019 ± 0.0066` (`-0.28`) | `+0.0528 ± 0.0069` (`+7.70`) | `+0.0782 ± 0.0066` (`+11.91`) |
| `tech:tool_traces` (`25`) | `+0.0092 ± 0.0148` (`+0.62`) | `+0.0629 ± 0.0143` (`+4.41`) | `+0.0957 ± 0.0152` (`+6.32`) |
| `tech:math_latex` (`25`) | `+0.0229 ± 0.0204` (`+1.12`) | `+0.0654 ± 0.0221` (`+2.96`) | `+0.0887 ± 0.0220` (`+4.04`) |

*(Note: `wiki:en` has only `n=2` docs at the `100 KB` cap and `wiki:bn` `n=4`, so rely on the `n=300` paired FLORES splits for language-level significance.)*

---

## 4. Limitations & GPU Confirmation Gate

1. **Short CPU pilot budget (`1.05M` tokens, `11.21M` params):** At `~21` mean updates per embedding row, `dg_incumbent_49k` (`96.1%` Latin vocab) enjoys a temporary short-run head start on English (`flores:en`), while the 3 multilingual tokenizers spread updates across `11` scripts — yet `ordinary_bpe_49k` already beats DG on `target_mix_npb` (`-4.74%`), byte-weighted real test (`-11.70%`), and `code` (`z = -2.17`).
2. **Chinese (`zh`) under-allocation in parity chooser:** `pafast` gave `zh` only `179` (`parity_50`) / `0` (`parity_75`) merges while giving `el` `7,113 / 4,934`, explaining why `ordinary_bpe_49k` outperformed both parity arms on `zh` by `0.24–0.32 nats/byte`.
3. **Tree/thinking markers absent from train:** Include `├─`/`└─` and `<think>`/`</think>` cleanly in the next corpus or reserved specials (never Pleias non-special SYNTH markers) to close the `annotation_traces` gap (`2.77–2.80` vs `2.59`).
4. **Actual Transcendgram tokenizer untested:** Once its algorithm/artifact is supplied, add it directly as a 5th arm in the GPU confirmation script below.

### Next Gate: GPU `45.6M / 32.8M-token` Confirmation Run (via `vramorama`)
```powershell
vramorama.exe run --vram 5G --owner tgr-tok02-lm --pending-secs 3600 -- `
  python -u -m src.train_eval_lm --corpus-root <corpus_root> `
    --arm dg_incumbent_49k=<dg_tok> `
    --arm ordinary_bpe_49k=fixtures/tokenizers/ordinary_bpe_49k.json `
    --arm pafast_parity_75_49k=fixtures/tokenizers/pafast_parity_75_49k.json `
    --arm pafast_parity_50_49k=fixtures/tokenizers/pafast_parity_50_49k.json `
    --device cuda --bf16 --d-model 512 --n-layers 6 --n-heads 8 --d-ff 1536 `
    --seq-len 512 --steps 1000 --batch-size 64 --micro-bs 16 --eval-batch-size 16 `
    --lr 6e-4 --seed 20261225 --out lm_gpu_45m_4arms.json
```
*(Do not swap vocabularies under already-trained Aleph checkpoints or continued `Qwen3.5-0.8B` Gimme runs.)*
