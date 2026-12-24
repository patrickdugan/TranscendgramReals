# TGR-FINITE-FIELD-01

Certified algebraic operator decomposition and Ye & Zhang (Dec 2026) audit for `TranscendgramReals`.

**Verdict:** `HOLD` for ML optimizer / real-valued integration and full-paper formalization; `CONDITIONAL GO` for noncryptographic educational/symbolic zero-trust verification only.

## Documents & Artifacts
- [`REPORT.md`](REPORT.md) — Commit-pinned mathematical note, benchmark tables, real-vs-$\mathbb{F}_q$ separation, and GO/HOLD verdict.
- [`THEORY_MAP.md`](THEORY_MAP.md) — Assumptions (`as::RH`, `as::multiplication`), 28-chapter / 134-module dependency map, and complexity bounds of `Polynomial-Field-Factor` at `2d5661e4e0a50715e085b4b4a6873550b87c4952`.
- [`lean/TgrFiniteField01.lean`](lean/TgrFiniteField01.lean) — 6 kernel-checked Lean `4.36.0` / Mathlib `v4.36.0` theorems (0 `sorry`, 0 warnings, standard axioms only). `thm::factorization` is intentionally kept unproved.
- [`src/`](src/) — Pure-Python $\mathbb{F}_{p^e}$ arithmetic (`ff.py`), polynomial factorizers including Ye–Zhang `lem::queries` + `lem::enumeration` (`poly.py`), structured operators & powering comparison (`operators.py`), zero-trust verifier (`verify.py`), synthetic benchmark (`benchmark.py`), and study runner (`run_study.py`).
- [`fixtures/`](fixtures/) — Reproducible JSON/JSONL fixtures and `receipt.json` (`312.1 KiB` total):
  - `operators_fixture.json` (12 structured/control operator certificates)
  - `benchmark_train.jsonl` (36 items), `benchmark_holdout.jsonl` (36 items), `benchmark_controls.jsonl` (24 tampered controls)
  - `receipt.json` (timings, certificate sizes, powering benchmarks, real-vs-$\mathbb{F}_q$ control, exact vs partial-credit scoring)
- [`tests/test_ff01.py`](tests/test_ff01.py) — Pytest suite (6 tests).
- [`SHA256SUMS`](SHA256SUMS) — SHA-256 manifest of all package files.

## Reproduction (CPU-only, no GPU)

From `research/TGR-FINITE-FIELD-01/`:

```bash
python -m src.run_study
python -m pytest -v tests/test_ff01.py
sha256sum -c SHA256SUMS
```

Lean verification (from `lean/`, requires Lean `4.36.0` and Mathlib `v4.36.0` matching `lean/lake-manifest.json`):

```bash
cd lean
lake env lean TgrFiniteField01.lean
```

*(Or run `lake env lean <path>/TgrFiniteField01.lean` inside any prebuilt Mathlib `v4.36.0` project.)*

## Scope & Pins
- Ye & Zhang draft: https://xuda-ye-math.github.io/Polynomial-Field-Factor/
- Ye & Zhang repo: https://github.com/xuda-ye-math/Polynomial-Field-Factor (`2d5661e4e0a50715e085b4b4a6873550b87c4952`)
- ATG-34 contrast pin: https://github.com/patrickdugan/TranscendgramReals/blob/6b2c88af77fcff872c323feb3ee07326026220f2/research/dg-atg-rl/ATG-34.md
- Noncryptographic educational and symbolic workloads only. Zero GPU / QPU spend.
