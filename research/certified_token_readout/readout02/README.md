# Reproduce TGR-READOUT-02

[Report](REPORT.md) · [Frozen protocol](PROTOCOL.md) · [Bound and error analysis](AUDIT.md) · [Source and input hashes](receipts/)

Run all commands from `research/certified_token_readout`, one directory above this file. Use the [01 environment](../README.md) with GCC, GMP and Linux x86-64. To test the native kernel and check the committed receipts offline, only NumPy is needed on the Python side. Leave Python assertions on.

```bash
bash readout02/run.sh test
python readout02/verify.py
sha256sum -c readout02/receipts/SHA256SUMS
```

For full reproduction run these after the tests in the same environment. A local Hybrid Notebook repository with both commits can be supplied via HYBRID. Otherwise the scripts fetch the pinned commits into an ignored bare cache. No writes to a source checkout or external jobs are needed.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r requirements.txt -r readout02/requirements.txt
bash readout02/run.sh phase
bash run.sh fetch
bash run.sh freeze
bash readout02/run.sh fit
bash readout02/run.sh dev
bash readout02/run.sh fresh
bash readout02/run.sh bench
bash readout02/run.sh stream
python readout02/verify.py .work/02
```

The phase gate imports the [QTP-04 CPU simulation and frozen fits](https://github.com/patrickdugan/hybrid-notebook/tree/a9899e6d4308117a1ac16a7e4a68a4d123870e67/research/quantum_token_prediction/phase_mixer). It checks the fit digest, generates unused compass continuations before inference, and uses QTP-03's paired bootstrap over starts and six-step roots within each panel. Two siblings stay together. No IBM SDK or account is required. This experiment is separate from the language-model readout.

The remaining commands reuse [the 01 pins for StoryLM, QTP-10 and the text sources](../README.md#sources-and-splits). The index setup step named `fit` only extracts hidden states from frozen weights. The dev step chooses a geometry and records checksums of the rounded arrays. The head runner checks the original frozen arrays against the committed 01 manifest and the new arrays against the local generation manifests. Platform differences that change model arithmetic can change those hashes. Compare `story-fit.json`, `story-fresh.json`, `tiny-fresh.json` and `phase.json` under `.work/02/` with [the published run](receipts/). Timing and process memory will vary.

The seven head arms are native float32 (`dense`), exhaustive binary64 (`bounded`), per-row int8 (`adaptive`), the lowest-traffic 01 configuration (`previous`), reordered rows with an early fine score (`anchor`), ellipsoid pruning alone (`bound`), and the combined method (`both`). Each compressed CSV contains the randomized sequence, state ID, book, nanoseconds, oracle and method IDs, and counters. The `fresh` files are primary. The `test` files replay the 01 middle passages. The online run uses six methods to preserve 01's exact window sampling. The offline verifier checks window IDs and catch-up counts against 01.
