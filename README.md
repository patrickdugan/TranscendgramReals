# TranscendgramReals

Research into computable-real optimizer synthesis, tensor geometry, and hybrid classical/quantum learning dynamics. Initial campaign: **TGR-HYBRID-MUON-01**.

The first candidate is a metric-aware spectral update with separate classical Fisher and quantum state geometry. It is an experimental reference, not an optimizer replacement. The initial seven-arm synthetic trial favors ordinary polar updates.

- [Source ledger and research roadmap](research/SOURCES.md)
- [First experiment and mathematical derivation](research/TGR-HYBRID-MUON-01/REPORT.md)
- [Executable CPU reference](experiments/hybrid_metric.js)
- [Deterministic public fixture receipt](research/TGR-HYBRID-MUON-01/receipt.json)

Replay with Node.js: `node experiments/hybrid_metric.js`. The script has no dependencies, credentials, model weights, downloads, or hardware allocations. The receipt is deliberately small and generated from public seeds.

## Fourier sieve

[TGR-FOURIER-SIEVE-01](research/TGR-FOURIER-SIEVE-01/REPORT.md) tests exact cyclotomic loop-mode interventions and lazy commuting phase fusion with a rational error budget. Run `node experiments/fourier_sieve.js`. The favorable circuit depth reduction is synthetic; QPU and real model gates remain open.

## Observable-directed lazy contraction

[TGR-QSIEVE-02](research/TGR-QSIEVE-02/REPORT.md) derives a backward Pauli support sieve and product-state lazy contraction. The generic single-readout panel reduces mean ideal depth 94.25 -> 71.5 after phase fusion. Dense mixing and joint readouts constrain savings. The receipt includes 32 QASM programs with independent primitive-gate replay. Native transpilation and QPU execution are open.

## Trained Fourier loops

[TGR-FOURIER-LOOP-01–03](research/TGR-FOURIER-LOOP-01/REPORT.md) trains small tied-core oscillator models, tests frozen causal Fourier masks and compares off-grid/linear forecasts. Deterministic terminal guards have zero coverage. Independently calibrated selective endpoint forecasts project 48.95% fewer recurrence steps at 0.256% conditional mismatch in a synthetic held-out panel. Real models, physical QPU runs and measured runtime are open.

## Context-conditioned spectral prediction

[TGR-SPECTRAL-JEPA-01](research/TGR-SPECTRAL-JEPA-01/REPORT.md) tests a tied attention core on random pointer graphs. Fixed spectral shortcuts fail the risk gate; a 5.14M parameter run fails task qualification. A task-specific verified transition-table sieve matches 16,384 endpoint queries and measures 1.93x–7.37x CPU speed ratios versus recurrence. Direct symbolic composition is the much faster task oracle. Real model/QPU gates remain open.

## Context-specific semigroups and quantum powers

[TGR-CONTEXT-OPERATOR-02](research/TGR-CONTEXT-OPERATOR-02/REPORT.md) learns compact context-conditioned transitions on graph-identity-disjoint pools; all 98,304 endpoint records match task/core, with an exact rational-chain guard and measured CPU microbenchmarks. [TGR-QPOWER-01](research/TGR-QPOWER-01/REPORT.md) exhaustively certifies a weighted three-qubit reversible gate-family compiler and directly synthesizes learned permutation powers. Native transpilation and QPU validation remain open.

## Reversible latent factors

[TGR-LATENT-FACTOR-01](research/TGR-LATENT-FACTOR-01/REPORT.md) learns an opaque-state instruction interpreter, extracts its finite word dynamics and proves the maximal reversible retraction and minimal eventual observable quotient. 76,800 compiled task answers match, with 35 longer-horizon discrepancies against uninterrupted neural recurrence. The selected observable fits a mean 1.25125-bit factor instead of the four-bit full state. Exact two-bit circuit synthesis is prepared; real transformer and QPU qualification remain open.

## Uncertain-transition reversible sieve

[TGR-RELATION-SIEVE-01](research/TGR-RELATION-SIEVE-01/REPORT.md) proves the universal reversible congruence and minimal eventual observable factor for total finite relations, checks every two-/three-state relation, and tests long-period rational interval fixtures and learned tied-attention transition supports. Safe finite task factors pass every true-edge check; continuous neural recurrence diverges at longer horizons. Native/QPU and sound continuous neural abstraction remain open.

## Computable-real continuous invariant interpreter

[TGR-CREAL-INTERPRETER-01](research/TGR-CREAL-INTERPRETER-01/REPORT.md) implements outward-rounded dyadic interval arithmetic and a bounded exponential/attention reference. Eight small quantized learned clipped cores have 72/72 phase regions verified by two independent proof paths; coupled attention reasoning reduces box work to one per phase. Exact routing is limited to the declared ideal real network and certified regions. [Agent continuation](research/TGR-CREAL-INTERPRETER-01/AGENT_HANDOFF.md) targets actual tied-attention model abstraction and offline native compilation.

## Ramanujan–Selberg temperedness and covering-tower quotient lifting

[TGR-RAMANUJAN-COVER-01](research/TGR-RAMANUJAN-COVER-01/REPORT.md) formalizes Ramanujan–Selberg spectral thresholds, vanishing-quadratic norm conservation vs non-normal Jordan transients, and covering-tower quotient lifting with deck-automorphism uniqueness in standalone Lean 4.35.0 ([RamanujanCover.lean](research/TGR-RAMANUJAN-COVER-01/RamanujanCover.lean): 52 public theorems, zero `sorry`, standard axioms only). Replay the synthetic CPU benchmark with `node experiments/ramanujan_cover_sieve.js` (179,223 assertions across Paley/LPS/Petersen/Heawood expanders, isospectral Jordan overshoot controls, and three opaque-relabelled 3-level non-abelian covering towers).

[TGR-RAMANUJAN-REAL-02](research/TGR-RAMANUJAN-REAL-02/REPORT.md) ([verdict](research/TGR-RAMANUJAN-REAL-02/VERDICT.md)) extends the track with standalone Lean 4.35.0 Schur/Kreiss early-exit soundness and approximate covering-tower defect bounds ([SchurKreissEarlyExit.lean](research/TGR-RAMANUJAN-REAL-02/SchurKreissEarlyExit.lean): 59 public theorems, zero `sorry`, standard axioms only), a 4-arm CPU tied-core training & certified early-exit benchmark ([tgr_schur_tempered_train.py](experiments/tgr_schur_tempered_train.py): Henrici regularization cuts non-normality `3.9×` and unlocks `59.0%` zero-error `tanh` early-exit savings at `-1.43 pp` accuracy), and a covering-tower quotient sieve on archived `Nanbeige4.3-3B` and `Basil-1B` dev trajectories ([tgr_real_cover_sieve.py](experiments/tgr_real_cover_sieve.py): rejects exact real Galois towers while localizing `InterLoopRMSNorm` `v2→v3` equivariance collapse in `Nanbeige4.3-3B` and prelude/coda walls in `Basil-1B`). Sealed cohorts, GPU/NPU training, and QPU gates remain open.

## Research archive

[ATG-01–26](research/dg-atg-rl) imports all 62 research files from [DataGoblin PR #334](https://github.com/MoralityLabAI/DataGoblin/pull/334), pinned at b9920527c7a4ec60559d5aa9088520792f326c0b. [Provenance manifest](research/dg-atg-rl/IMPORT.json) records matching Git blobs. Historical evidence, including negative results, is preserved unchanged. Imported files retain their original provenance; third-party dependencies retain their own licenses.

| Track | Studies |
|---|---|
| Spectral and recurrent optimizers | ATG-01–12 |
| Certified policy steps and exploration | ATG-13–18 |
| Exponential and algebraic synthesis | ATG-19–20 |
| Integer compilation and exact policy checks | ATG-21–26 |
| Moving-reference control | [ATG-27 results](research/dg-atg-rl/ATG-27-results.md) |
| Spectral damping and quantum-access cost | [ATG-28](research/dg-atg-rl/ATG-28.md), [ATG-29](research/dg-atg-rl/ATG-29.md), [ATG-30](research/dg-atg-rl/ATG-30.md) |
| Checked complete damped-polar directions | [ATG-31](research/dg-atg-rl/ATG-31.md), [ATG-32](research/dg-atg-rl/ATG-32.md), [ATG-33](research/dg-atg-rl/ATG-33.md) |
| Deterministic CPU cascade | [ATG-34](research/dg-atg-rl/ATG-34.md) |
| RTX 3050 qualification preflight (CUDA blocked) | [ATG-35](research/dg-atg-rl/ATG-35.md) |

Schanuel-dependent prime-log equality is conditional. The other certificates use elementary algebra and concentration. No production optimizer or quantum acceleration is qualified. See [ATG-27 protocol](research/dg-atg-rl/ATG-27.md) and [executed results](research/dg-atg-rl/ATG-27-results.md). The moving-reference CPU reference has passed its targeted tests; archive-wide replay and accelerator qualification remain open.
