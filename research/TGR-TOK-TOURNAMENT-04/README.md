# TGR-TOK-TOURNAMENT-04

`100.66M`-token (`503.32M` total) 5-arm `V = 49,152` confirmation tournament adding an EN/code/math/JSON/tool-specific BPE arm (`en_code_bpe_49k`), scaling trajectories (`8.4M → 33.6M → 67.1M → 100.7M` tok), and 5 distinct domain/fairness floors.

- **Verdict:** `GO` — promote `ordinary_bpe_49k` and `pafast_parity_75_49k` for fresh step-0 multilingual `49,152` Bet/Gimme pretrains (`0` extra params). Drop `en_code_bpe_49k` on multilingual mixes (`code +3.93%` vs DG). Retain Aleph checkpoints on their original vocabulary.
- **Deliverables:** [`REPORT.md`](REPORT.md), [`fixtures/receipt.json`](fixtures/receipt.json) (seed 1, 5 arms), [`fixtures/seed2_receipt.json`](fixtures/seed2_receipt.json) (seed 2 finalists + 2-seed stats), [`fixtures/tokenizers/en_code_bpe_49k.json`](fixtures/tokenizers/en_code_bpe_49k.json) (`3.44 MB`), [`src/run_tok04.py`](src/run_tok04.py), [`tests/test_tok04.py`](tests/test_tok04.py), [`SHA256SUMS`](SHA256SUMS).
- **Verify:** `python -m pytest -v tests/test_tok04.py` and `sha256sum -c SHA256SUMS`.
