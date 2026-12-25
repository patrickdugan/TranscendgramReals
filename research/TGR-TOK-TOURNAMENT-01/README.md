# TGR-TOK-TOURNAMENT-01

CPU-only matched `V = 49,152` tokenizer tournament comparing DataGoblin's incumbent tokenizer, a script/3-digit plain BPE candidate, Pleias' [`fast-parity-aware-bpe`](https://github.com/Pleias/fast-parity-aware-bpe) (`pafast` @ `9f3fb538`), and `pafast` with dev-leaf pruning + `2,000` multiword supertokens — with Bengali and Tagalog explicitly included.

**Verdict:** `GO` to adopt the `pafast` trainer (`--normalizer none`) for Bet/Aleph `49,152` pretraining; `HOLD` / do not import Pleias' `131,072` `baguettotron-2.0-tokenizer` vocab.

## Deliverables
- [`REPORT.md`](REPORT.md) — Full results tables, 1-factor ablation analysis, supertoken cannibalization audit, unbudgeted references (`pleias_131k`, `qwen35_08b_248k`), limitations, and next-step recommendation.
- [`fixtures/receipt.json`](fixtures/receipt.json) — Machine-readable evaluation receipts, trainer timings/RSS, `merges_by_chooser`, `supertoken_report`, `pafast`-vs-HF `343/343` merge-parity smoke check, and corpus manifest (zero local paths, zero copyrighted raw text).
- [`src/prepare_corpus.py`](src/prepare_corpus.py) — Streams rights-clean public slices (11 Wikipedia languages, `bigcode/the-stack-smol-xs`, `NousResearch/hermes-function-calling-v1`, `open-web-math`, FLORES-200 `dev`/`devtest`) with deterministic hash-disjoint train/dev/test splits.
- [`src/train_arms.sh`](src/train_arms.sh) — Builds/runs Arms 2 & 3 with `pafast` (`9f3fb538`) on CPU.
- [`src/supertokens.py`](src/supertokens.py) — Exact BPE leaf pruning on `dev` + `2,000` cross-space supertokens on `train` (Arm 4).
- [`src/evaluate.py`](src/evaluate.py) — Held-out evaluation (B/tok, FLORES spread/Gini incl. EN/BN/TL, marker/spoofing checks, exact 2/3/4-char Pleias junk-token index, right-3 digit F1, byte-exact reversibility + stress suite).
- [`tests/test_tok01.py`](tests/test_tok01.py) — Pytest invariant checks on metrics and `fixtures/receipt.json`.
- [`SHA256SUMS`](SHA256SUMS) — Verified SHA-256 manifest.

## Reproduction (CPU-only, no GPU)

```bash
# 1. Build Pleias pafast @ 9f3fb538 in Linux/WSL2:
cargo build --release --locked   # in fast-parity-aware-bpe

# 2. Download FLORES-200 tarball and build 3-way split corpus:
python -m src.prepare_corpus --flores-dir <flores200_dataset> --out <corpus>

# 3. Train Arm 2 (plain BPE) and Arm 3 (hybrid parity + source^0.75):
bash src/train_arms.sh <corpus> <arms_out>

# 4. Build Arm 4 (dev leaf pruning + 2,000 supertokens):
python -m src.supertokens --base-tok <arms_out>/arm3_parity/tokenizer.json \
  --corpus-root <corpus> --out-tok <arms_out>/arm4_parity_super/tokenizer.json \
  --report <arms_out>/arm4_parity_super/supertoken_report.json \
  --super-regex-file <pleias_split_regex.txt>

# 5. Evaluate & test:
python -m src.evaluate --corpus-root <corpus> --arm name=path ... --out receipt_eval.json
python -m pytest -v tests/test_tok01.py
sha256sum -c SHA256SUMS
```
