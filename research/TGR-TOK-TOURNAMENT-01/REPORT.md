# TGR-TOK-TOURNAMENT-01: 49,152-Vocab Parity-Aware BPE Tournament

**Verdict: `GO` to adopt Pleias' `pafast` trainer (`fast-parity-aware-bpe` @ `9f3fb538`) for the next full-scale Bet/Aleph `49,152`-vocab tokenizer; `HOLD / DO NOT IMPORT` Pleias' `131,072` `baguettotron-2.0-tokenizer` vocabulary.**

At matched `V = 49,152` (`100,663,296` tied parameters at Aleph width `2,048` — saving **`167,772,160` parameters** vs `131,072`), importing `pafast` with `--normalizer none`, `--pre-tokenizer script --digits 3`, `--source-field source --beta 0.75`, and our 11-language + tech corpus (including **English, Bengali, and Tagalog**):
- Slashes FLORES-200 `devtest` max/min spread from **`8.52×`** (`dg_incumbent_49k`) and **`1.62×`** (matched plain BPE) to **`1.28×`** (`1.09×` excluding English — matching Pleias' `1.09×` headline at **37.5% of the vocab size**).
- Drops **Bengali** cost from **`8.52×`** EN (`dg_incumbent_49k`) and **`9.20×`** EN (`pleias_131k`) to **`1.28×`** EN (`pafast_parity_49k`) / **`1.36×`** EN (`pafast_parity_super_49k`).
- Drops **Tagalog** cost from **`2.23×`** EN (`dg_incumbent_49k`) to **`1.28×`** EN (`pafast_parity_49k`) / **`1.30×`** EN (`pafast_parity_super_49k`).
- Achieves **`100.0%` (`11,859/11,859`) byte-exact reversibility and `18/18` stress pass** (fixing both DG's dropped control bytes and Pleias'/Qwen's lossy `NFC` normalizer).
- Reproduces Pleias' exact supertoken cannibalization warning: replacing `2,000` dev-zero-use leaves with `2,000` multiword supertokens recovers **`+1.91%`** overall `B/tok` (`4.1291 → 4.2080`), **`+6.5%`** JSON (`3.6695 → 3.9066`), and **`-5.6%`** EN tokens, **while removing `521` Greek, `486` Cyrillic, `221` Devanagari, and `117` Bengali leaves and giving `1,740/2,000` (`87.0%`) new slots to Latin** — nudging `spread_all_11` from `1.2843 → 1.3559` and junk rate from `6.4% → 7.7%`.

---

## 1. Setup, Pins, and Experimental Controls

| Field | Value |
|---|---|
| Base commit (`TranscendgramReals`) | `6cb1be8aea40753de4fce61f719badb4e25fd581` (`origin/main`) |
| Trainer imported | [`Pleias/fast-parity-aware-bpe`](https://github.com/Pleias/fast-parity-aware-bpe) @ `9f3fb5386034d13dcf17ea50479a668acbc6b6f1` (Apache-2.0) |
| Pleias vocab ref (unbudgeted) | [`PleIAs/baguettotron-2.0-tokenizer`](https://huggingface.co/PleIAs/baguettotron-2.0-tokenizer) @ `0e67bdd88dd9e58faf78bba865afe40b14034fe7` (`131,072`) |
| Qwen ref (unbudgeted) | `Qwen/Qwen3.5-0.8B` @ `2fc06364715b967f1860aea9cf38778875588b17` (`248,044 + 26 = 248,070`) |
| DG incumbent (`49,152`) | BabyGoblin/Aleph `llama24` tokenizer (`Digits(1) + ByteLevel`, `17` specials, **`235` single bytes** — 21 control/invalid bytes missing) |
| Parity paper | [Foroutan et al., ACL 2026](https://aclanthology.org/2026.acl-long.342/) |
| Compute | **CPU-only** (WSL2 `Yukon-Ubuntu24`, 20 cores, 19 GiB RAM for `pafast`; Windows Python `3.12.10` / `tokenizers 0.23.3` for eval); **`0` GPU / `0` QPU spend** |
| Trainer cross-check | **`343/343` exact merge-order match** vs HF `tokenizers 0.23.3` `ParityBpeTrainer` on `en`/`bn`/`tl` (`--no-whole-chars --normalizer none --pre-tokenizer gpt2`) |

### Strict 3-Way Corpus Split (`35.88 MB` Train Pilot — Zero Sealed Data)
- **`train/` (`35,877,630` bytes):** `11` Wikipedia `20231101.*` languages (`en`: `4.06 MB`; `bn, tl, fr, de, es, el, ru, hi, ar, zh`: `~2.50–2.56 MB` each, article-level `source` ID) + `code` (`1.50 MB`, Python/Rust/JS/TS from `bigcode/the-stack-smol-xs`) + `json` (`1.50 MB`) & `tool_traces` (`1.50 MB`, formatted with DG's `<|im_start|>`/`<|im_end|>` from `NousResearch/hermes-function-calling-v1`) + `math_latex` (`2.00 MB`, `open-web-math` shard 0).
- **`dev/` (parity chooser & Arm 4 leaf pruning ONLY):** Official FLORES-200 `dev` (`997` parallel sentences × `11` languages) + hash-disjoint `dev_tech` slices.
- **`test/` (strictly held out — never seen by BPE, parity chooser, OR leaf pruning):** Official FLORES-200 `devtest` (`1,012` parallel sentences × `11` languages) + hash-disjoint `wiki_test` (`~3.0 MB`) + `code`/`json`/`tool_traces`/`math_latex` + `300` synthetic benign annotation traces (`<think>`, `├─`, `└─`, JSON) + `18` reversibility/edge-case stress strings (`11,859` docs + `18` stress cases total).

### 1-Factor-at-a-Time 4-Arm Design (`V = 49,152`, `17` Identical DG Special Tokens, `normalizer = None`)
1. **`dg_incumbent_49k`:** Unmodified DG/Aleph `49,152` tokenizer.
2. **`tgr_candidate_bpe_49k`:** Proxy candidate (*no standalone Transcendgram `49k` tokenizer artifact exists locally*): `pafast --bpe --normalizer none --pre-tokenizer script --digits 3` (no parity, no source discounting, no supertokens).
3. **`pafast_parity_49k`:** `pafast --global-merges 24576 --source-field source --beta 0.75 --normalizer none --pre-tokenizer script --digits 3`. Tech lanes are concatenated into `en_plus_tech.jsonl` so all `11` FLORES-200 dev files stay parallel; chooser counts: `global=24,576`, `el=7,076`, `ru=5,620`, `hi=2,680`, `bn=2,425`, `tl=1,734`, `fr=1,457`, `de=1,259`, `es=1,166`, `ar=886`, `en_plus_tech=0`, `zh=0`.
4. **`pafast_parity_super_49k`:** Arm 3 + exact leaf pruning (`2,000` zero-usage `dev` leaves removed from `29,856` candidate leaves) replaced by `2,000` space-crossing multiword supertokens (up to `4` words, learned from `train`, never crossing `\n`/`\r`), plus Pleias' space-allowing same-script `pre_tokenizer` regex installed in `tokenizer.json`.

**Trainer runtime & memory (`pafast` on `35.9 MB`, 20 cores):** Arm 2 (`--bpe`): **`33.21 s`, `908 MiB` peak RSS**. Arm 3 (parity + source^0.75): **`35.99 s`, `980 MiB` peak RSS** (`6.44 s` count, `28.14 s` train).

---

## 2. Primary Results: Matched `V = 49,152` Arms (`100.7M` Tied Params @ `d = 2,048`)

| Metric (Held-Out `test`) | `dg_incumbent_49k` | `tgr_candidate_bpe_49k` | `pafast_parity_49k` | `pafast_parity_super_49k` |
|---|---:|---:|---:|---:|
| Overall `B/tok` (wiki + tech) | `2.4929` | **`4.2429`** | `4.1291` | `4.2080` |
| FLORES `devtest` mean `tok/sent` | `94.92` | `41.87` | `41.05` | **`40.62`** |
| **Spread (all 11, incl. EN/BN/TL)** | `8.5212×` | `1.6226×` | **`1.2843×`** | `1.3559×` |
| Spread (non-EN 10) | `4.4010×` | `1.4438×` | `1.0904×` | **`1.0872×`** |
| Gini (all 11 / non-EN 10) | `0.3071 / 0.2739` | `0.0676 / 0.0512` | **`0.0261 / 0.0101`** | `0.0310 / 0.0118` |
| **Bengali `tok/sent` (vs EN)** | `233.41` (`8.52×`) | `45.39` (`1.48×`) | **`42.29` (`1.28×`)** | `42.39` (`1.36×`) |
| **Tagalog `tok/sent` (vs EN)** | `61.22` (`2.23×`) | `42.91` (`1.40×`) | `42.51` (`1.28×`) | **`40.65` (`1.30×`)** |
| Greek `tok/sent` (vs EN) | `130.02` (`4.75×`) | `49.87` (`1.62×`) | **`42.11` (`1.27×`)** | `42.32` (`1.35×`) |
| Hindi `tok/sent` (vs EN) | `141.27` (`5.16×`) | `45.39` (`1.48×`) | `41.93` (`1.27×`) | **`41.76` (`1.34×`)** |
| English `tok/sent` | **`27.39`** (`1.00×`) | `30.73` (`1.00×`) | `33.10` (`1.00×`) | `31.26` (`1.00×`) |
| Chinese `tok/sent` (vs EN) | `72.34` (`2.64×`) | **`34.54` (`1.12×`)** | `38.99` (`1.18×`) | `38.99` (`1.25×`) |
| Bengali partial-byte token frac | `91.28%` | **`6.01%`** | `6.45%` | `6.43%` |
| `code` `B/tok` | **`3.3036`** | `3.0617` | `2.8508` | `2.8710` |
| `json` `B/tok` | `3.8622` | `3.8863` | `3.6695` | **`3.9066`** |
| `tool_traces` `B/tok` (`tok/doc`) | `3.7150` (`1,602`) | **`3.8473` (`1,547`)** | `3.6183` (`1,645`) | `3.8055` (`1,564`) |
| `math_latex` `B/tok` | `3.3760` | **`3.4013`** | `3.1979` | `3.3088` |
| `annotation_traces` `tok/doc` | `124.40` | **`117.07`** | `125.67` | `125.68` |
| Digit right-3 F1 | `0.4991` | **`0.9811`** | `0.9344` | `0.9314` |
| Newline-mixed tokens (`>1` char) | `122` | **`0`** | **`0`** | **`0`** |
| Zero-use IDs on holdout | `21,099` (`42.9%`) | **`5,091` (`10.4%`)** | `5,495` (`11.2%`) | `6,185` (`12.6%`) |
| Pleias junk tokens (`<10` & `<1%`) | `6,817` (`13.9%`) | **`2,606` (`5.3%`)** | `3,156` (`6.4%`) | `3,762` (`7.7%`) |
| Literal marker spoof hits | `[]` | `[]` | `[]` | `[]` |
| Exact reversibility (docs) | `11,859/11,859` | **`11,859/11,859`** | **`11,859/11,859`** | **`11,859/11,859`** |
| Stress suite (incl. `\x04..\x1d`, NFD) | `17/18` *(drops ctrl bytes)* | **`18/18`** | **`18/18`** | **`18/18`** |

### Supertoken Leaf-Pruning Audit (`pafast_parity_super_49k`)

| Script | Leaves pruned (zero-use on `dev`) | Supertokens added (from `train`) | Net slot shift |
|---|---:|---:|---:|
| Latin | `609` | **`1,740` (`87.0%`)** | **`+1,131`** |
| Other (punct/ws/JSON) | `7` | `217` | `+210` |
| Devanagari | `221` | `21` | `-200` |
| Greek | `521` | `12` | `-509` |
| Cyrillic | `486` | `6` | `-480` |
| Arabic | `39` | `3` | `-36` |
| Bengali | `117` | `1` | `-116` |

Because `hermes-function-calling-v1` repeats JSON schema boilerplate (`": {"type": "string"`, `"description": "`, `"object", "properties"`), those JSON multiword spans dominated the top supertokens — recovering `json` (`+6.5%`) and `tool_traces` (`+5.2%`) while stripping non-Latin parity leaves. This reproduces Pleias' own Greek-leaf finding (`1,889/2,000` pruned leaves were Greek).

---

## 3. Unbudgeted Reference Tokenizers (NOT Matched to `49,152` or Train Mix)

| Metric | `pleias_baguettotron2_131k` (`268.4M` @ `d=2048`) | `qwen35_08b_248k` (`508.0M` @ `d=2048`) |
|---|---:|---:|
| Overall `B/tok` (wiki + tech) | `3.7296` *(12.8% below Arm 4!)* | `4.2033` |
| Spread (all 11 / non-EN 10) | `9.2011× / 7.2644×` | `2.3938× / 2.3938×` |
| **Bengali `tok/sent` (vs EN)** | **`254.94` (`9.20×`, `92.0%` partial-byte)** | `59.32` (`2.18×`) |
| **Tagalog `tok/sent` (vs EN)** | `54.95` (`1.98×`) | `52.23` (`1.92×`) |
| `code` / `json` / `tool_traces` `B/tok` | `3.1259 / 3.8631 / 3.7638` | **`3.6457 / 4.0535 / 4.0581`** |
| `math_latex` `B/tok` / `annotation` `tok/doc` | `3.3709` / **`91.14`** | `3.6025` / `118.13` |
| Digit right-3 F1 / newline-mixed | **`0.9982`** / `0` | `0.4991` / `177` |
| Zero-use IDs / Pleias junk rate | `53.6%` / `9.7%` | `67.9%` / `12.4%` |
| Marker costs (`<think>` / `├─` / `source_1`) | `1 / 1 / 1` *(hard-coded non-specials!)* | `1 / 3 / 3` |
| **Literal marker spoof hits** | **`['source_1', '→', '<ref', '</ref>']`** | `[]` |
| **Exact reversibility (docs / stress)** | **`11,137/11,859` (`93.9%`) / `17/18`** *(NFC lossy)* | **`11,137/11,859` (`93.9%`) / `17/18`** *(NFC lossy)* |

*(All `722` doc reversibility failures in both Pleias and Qwen 3.5 come from `normalizer: {"type": "NFC"}` altering decomposed UTF-8 such as Bengali `য়` and NFD accents.)*

---

## 4. Limitations & Explicit Recommendation for Bet / Gimme / TGR

### Pilot Limitations
1. **Small corpus:** `35.88 MB` total train (`16–508` Wikipedia articles/lang, `1.5 MB` code) vs Pleias' `5.3 GB` — parity choices (`el=7,076`, `ru=5,620`, `zh=0`) reflect this pilot sample size and single shard-0 ordering.
2. **No downstream LM training yet:** Per Pleias' own caveat (Ali et al. 2024), compression & Gini parity do **not** prove lower downstream loss; evaluate matched training runs in **`nats / UTF-8 byte`** (`DG-BET-SCALE-01` §1.3) before freezing a production tokenizer.
3. **Code/annotation share:** `code` was only `4.2%` of train (`1.5 / 35.9 MB`), explaining why DG (`3.30`) and Qwen (`3.65`) beat Arms 2–4 (`2.85–3.06`) on code, and `├─`/`└─` cost `6` tokens vs `1` in Pleias (absent from our train mix).

### Concrete Next Actions
- **Bet / Aleph (`49,152 × 2,048`):** **Adopt `pafast`** with `--normalizer none --pre-tokenizer script --digits 3 --source-field source --beta 0.75` and full 256-byte alphabet. Raise `code` to `15–25%`, include `├─`/`└─` and `<think>`/`</think>` cleanly (as data or reserved specials — **never** Pleias' SYNTH non-special markers). If enabling supertokens, use **per-script stratified leaf pruning** (e.g., cap pruned leaves per script) so Bengali/Greek/Cyrillic don't donate slots to JSON boilerplate.
- **Gimme (`QWEN-GIMME-02`):** Keep `Qwen3.5-0.8B`'s `248,044` vocab when continuing from the pretrained checkpoint. Use `pafast` `49,152` only when pretraining a fresh Bet/Aleph/Gimme model from step 0.
- **Scale gate:** Before locking the `49,152` tokenizer, re-run `train_arms.sh` on a `≥ 500 MB–5 GB` rights-cleared corpus (same 3-way split, adding more `en`/`code`/`bn`/`tl` articles) and compare **Arm 2 vs Arm 3 vs stratified-Arm 4** on a short matched pretraining run measured strictly in `nats/UTF-8 byte`.
