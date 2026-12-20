# Certified token readout

This is a source-only copy of the final affine greedy-readout pilot, not a move of the decoder study. Hybrid Notebook remains the system of record for suffix decoding, routing, and the benchmark corpus.

Upstream: [QTP-10 at `e429a24efa74d34c11ca965b7aeab34b8f137ee7`](https://github.com/patrickdugan/hybrid-notebook/tree/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10). See [report §4](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/REPORT.md#4--computable-real-follow-up-for-greedy-decisions), [precision receipt](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/precision.json), and [greedy timings 1](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/greedy1.json) and [2](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/greedy2.json).

## Exact copies

| File under `upstream_qtp10/` | Git blob |
| --- | --- |
| `PRECISION.md` | `425cf0b57f7ef275c3083d79274e171b6a124705` |
| `precision.py` | `3b293c080b147e2344574960c1e3078c0336b66e` |
| `precise.cpp` | `29416002dade4c634d62165e0ed2039e9f27f9d8` |
| `greedy.py` | `2f8bf131431f71603e3c3c4f04c6421b56357ae9` |
| `LICENSE` | `598b64ec6251215b75374a11bde954838db6d3b6` |

The Python files are preserved as provenance and are **not standalone**. For the original replay use the complete pinned upstream directory with its own README, build recipe, original test harness, and inputs. The copy adds no weights, suffix indexes, datasets, binaries, or new benchmark claims.

## Scope and next test

The guarantee is the final token ID for bounded finite binary32 inputs interpreted as exact dyadics. It does not cover upstream attention or calibration, sampling, log-loss, or the full probability distribution. The reference implementation screens all 512 rows and narrows refinement with certified bounds. Keep unresolved/fallback counts, logical bytes, resident RAM, and real end-to-end latency separate.

Next: isolate a standalone CPU test harness for the kernel, audit the bounds and fallback against an exact oracle, and compare with optimized native float32 using adversarial near ties and fresh model-derived states. Count summary construction and catch-up work. No retraining or QPU required.
