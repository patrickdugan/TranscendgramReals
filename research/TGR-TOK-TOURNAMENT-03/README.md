# TGR-TOK-TOURNAMENT-03

Explicit byte-roundtrip denominator audit of `dg_incumbent_49k` plus a **2-seed, dual-regime (`equal_token` AND `equal_raw_byte`) `29.50M`-param (`8.39M` tok) `V = 49,152` GPU tournament** across `dg_incumbent_49k`, `ordinary_bpe_49k`, `pafast_parity_75_49k`, and `pafast_parity_50_49k`.

- **Verdict:** `GO` to advance `ordinary_bpe_49k` (primary) and `pafast_parity_75_49k` (parity runner-up) for fresh step-0 multilingual `49,152` Bet/Gimme pretrains (`pafast_parity_50_49k` comparator only); retrain `pafast --bpe` on the actual mix if deploying EN+code-only; keep existing Aleph checkpoints on their original vocabulary.
- **Deliverables:** [`REPORT.md`](REPORT.md), [`fixtures/receipt.json`](fixtures/receipt.json) (`369 KB`), [`src/run_tok03.py`](src/run_tok03.py), [`tests/test_tok03.py`](tests/test_tok03.py), [`SHA256SUMS`](SHA256SUMS).
- **Verify:** `python -m pytest -v tests/test_tok03.py` and `sha256sum -c SHA256SUMS`.
