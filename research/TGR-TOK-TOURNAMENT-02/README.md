# TGR-TOK-TOURNAMENT-02

Scaled `497.10 MB` realistic-mix `V = 49,152` tokenizer tournament (`13.9×` larger than `TGR-TOK-TOURNAMENT-01`, supertokens parked) plus matched-architecture, equal-compute step-0 causal LM pretraining evaluated strictly in **`nats / UTF-8 byte`**.

**Verdict:** `GO` to replace `dg_incumbent_49k` on fresh step-0 Bet/Aleph/Gimme `49,152`-vocab pretrains (`0` extra parameters); advance `ordinary_bpe_49k` and `pafast_parity_75_49k` (and optional `pafast_parity_50_49k`) into the GPU `45.6M / 32.8M-token` confirmation run. Never swap vocabularies under already-trained Aleph weights.

## Deliverables
- [`REPORT.md`](REPORT.md) — Full tokenizer & equal-compute `nats/UTF-8 byte` tables, script allocation, paired document-level SEs, limitations, and GPU confirmation command.
- [`fixtures/receipt.json`](fixtures/receipt.json) — Scrubbed machine-readable receipts (corpus manifest, `pafast` timings/choosers, full 4-arm tokenizer eval, full 27-split LM results & paired SEs).
- [`fixtures/tokenizers/`](fixtures/tokenizers/) — Trained `V = 49,152` tokenizers (`ordinary_bpe_49k.json`, `pafast_parity_50_49k.json`, `pafast_parity_75_49k.json`; `11.12 MB` total).
- [`src/prepare_corpus.py`](src/prepare_corpus.py) — Streams `497.10 MB` rights-clean corpus (`30.2%` EN wiki, `20.1%` permissive `codeparrot/github-code-clean`, `12.1%` `open-web-math`, `3.4%` Hermes JSON/tool, `34.2%` 10 non-EN wiki langs incl. `bn`/`tl`) with hash-disjoint splits.
- [`src/train_arms.sh`](src/train_arms.sh) — `pafast` (`9f3fb538`) training recipe (`--normalizer none --pre-tokenizer script --digits 3`, `17` DG specials).
- [`src/evaluate.py`](src/evaluate.py) — Held-out tokenizer evaluator (B/tok, FLORES spread/Gini, utilization/junk index, digit F1, byte-exact reversibility + stress suite).
- [`src/train_eval_lm.py`](src/train_eval_lm.py) — Matched-architecture step-0 causal Transformer pretrainer + exact non-overlapping length-sorted `nats / UTF-8 byte` evaluator (CPU AVX-512 BF16 & CUDA BF16).
- [`tests/test_tok02.py`](tests/test_tok02.py) — Pytest invariants on `receipt.json` and byte-exactness on committed tokenizers.
- [`SHA256SUMS`](SHA256SUMS) — Verified SHA-256 manifest.

## Verification
```bash
python -m pytest -v tests/test_tok02.py
sha256sum -c SHA256SUMS
```
