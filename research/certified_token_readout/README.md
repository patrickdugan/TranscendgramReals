# Certified token readout

[TGR-READOUT-05 row transfer](readout05/REPORT.md) · [05 worker and reproduction](readout05/README.md) · [05 prior work](readout05/PRIOR_WORK.md)

[TGR-READOUT-04 on Qwen3-1.7B](readout04/REPORT.md) · [04 reproduction](readout04/README.md) · [04 audit](readout04/AUDIT.md) · [Related work](readout04/PRIOR_WORK.md)

[TGR-READOUT-03 verified generation](readout03/REPORT.md) · [03 reproduction](readout03/README.md) · [03 audit](readout03/AUDIT.md)

[TGR-READOUT-02 results](readout02/REPORT.md) · [02 reproduction](readout02/README.md) · [02 audit](readout02/AUDIT.md)

[TGR-READOUT-01 results](REPORT.md) · [Audit and cost definitions](AUDIT.md) · [Measured receipts](receipts/)

This directory contains an isolated C++17 greedy readout and Python CPU harness. Hybrid Notebook remains the system of record for the selective decoder. The five files under `upstream_qtp10/` remain byte-identical to the original. Nothing here trains a model or accesses a QPU.

## Run

Use Linux x86-64, GCC, GMP development headers, Bash, Git, curl and Python 3.12. The offline kernel tests and receipt checks require only NumPy on the Python side. Run from this directory.

```bash
python3.12 -m venv .work/venv
source .work/venv/bin/activate
python -m pip install numpy==2.5.4
bash run.sh test
python verify.py
sha256sum -c receipts/SHA256SUMS
```

For the complete model-derived experiment, install the CPU wheel, acquire the pinned inputs once, then run locally. Set HYBRID to an existing local Hybrid Notebook checkout containing the pinned commit to use a read-only Git archive. Without it, the fetch step creates a bare cache. Keep normal Python assertions enabled.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r requirements.txt
bash run.sh fetch
bash run.sh freeze
bash run.sh replay
bash run.sh dev
bash run.sh bench
bash run.sh stream
python verify.py .work/results
cmp receipts/frozen.json .work/results/frozen.json
```

By default all builds, inputs and new receipts stay in the ignored `.work/` tree. PY overrides python3, T selects a scratch directory and RESULTS selects a separate output directory. No binary weights are committed. Each freeze hashes every typed array, including the weights, positions, hidden states, coefficients, prior if present and StoryLM context IDs. The head runner checks these hashes before use. The last comparison above detects generation drift across machines or library builds. A different manifest identifies a different numerical fixture. Timings and RSS will vary.

## Sources and splits

- [QTP-10](https://github.com/patrickdugan/hybrid-notebook/tree/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10) supplies the suffix table, route, BPE, books, late-fusion checkpoints and original precision receipt. The fetch and verify steps pin the upstream checksum manifest and check its contents. The replay compiles the local copied kernel, reruns the pinned upstream loop on seeds 8101–8103, verifies against [independent integers](oracle.cpp) and checks every non-timing result. The original Python files alone require the upstream project. [Pilot](kernel.py) provides an offline wrapper without upstream imports.
- [StoryLM](https://github.com/pavlosvanis/story-lm/tree/ff1f21b842a65bb43b43e4826e0babcc027bb8f4) supplies the published 40.96M-token TinyStories checkpoint, included tokenizer and model source under the repository's [MIT license](STORYLM-LICENSE.md). The [file hashes](story.sha256) cover weights, configuration, tokenizer, model code, license and model description. Only those files are fetched. No training corpus is needed. [freeze.py](freeze.py) loads the local weights strictly and replaces just the last bias-free projection with identity to capture its real input.
- Dev uses QTP-10 books 55, 35 and 236. The seven new evaluation books come from the pinned [NLTK Gutenberg archive](https://github.com/nltk/nltk_data/blob/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip). Local IDs 601–607 map to Blake, Bryant, Burgess, Carroll, Chesterton, Melville and Whitman. See [source hashes](receipts/encoding.json) and [frozen arrays manifest](receipts/frozen.json). They are disjoint from dev and the original QTP replay books. Text is public-domain literature in the US.
- Tiny uses seed 8101 and every fourth dev or second test routed state in a middle 2,560-token window, giving 192 dev and 896 test states. StoryLM takes eight 256-token contexts beginning at the midpoint of each book, with evenly spaced positions ending at each context's final token, giving 96 dev and 448 test states. Synthetic fixtures are confined to [test_readout.py](test_readout.py).

## Protocol

[bench.py](bench.py) sweeps 8, 32 and 128 rows per group on dev. Token-order spheres were loose on the larger head, which motivated one alternative ordering by ascending squared norm. The same bound applies to both. Dev chooses the lowest mean number of touched rows and separately the smallest logical read volume. Both choices and the original-order control are reported. There is no fitted score cutoff. Strict separation alone permits a skip.

The native C++ timer encloses a single decision, with identical shuffled query order within each round, shuffled method order and no oracle in the timed interval. The compressed arm uses the pilot's per-row bound generalized to dimension d. The dense arm is a native four-accumulator float32 kernel with explicit AVX-512 FMAs on the recorded host. Binary64 is exhaustive with a guarded lead test. The CPU supports AVX-512 VNNI. The source also has portable loop fallbacks for x86 without these extensions.

[stream.py](stream.py) uses teacher forcing on three randomly selected full quota windows in each original test book, seed 8101. It shares one decoder, suffix mapping and route across methods, advances the tie RNG to the recorded position and checks every routing mask. A 64-token warmup precedes each window. The mean includes median time per token from three fresh-tokenizer encodings of the book. An untimed duplicate pass checks routed inputs with the independent oracle. The interval resamples seven paired books with replacement 10,000 times, keeping their three windows together.

Upstream sources include [QTP-10 at `e429a24efa74d34c11ca965b7aeab34b8f137ee7`](https://github.com/patrickdugan/hybrid-notebook/tree/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10). See [report §4](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/REPORT.md#4--computable-real-follow-up-for-greedy-decisions), [precision receipt](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/precision.json), and [greedy timings 1](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/greedy1.json) and [2](https://github.com/patrickdugan/hybrid-notebook/blob/e429a24efa74d34c11ca965b7aeab34b8f137ee7/research/quantum_token_prediction/qtp10/results/greedy2.json).

## Preserved pilot files

| File under `upstream_qtp10/` | Git blob |
| --- | --- |
| `PRECISION.md` | `425cf0b57f7ef275c3083d79274e171b6a124705` |
| `precision.py` | `3b293c080b147e2344574960c1e3078c0336b66e` |
| `precise.cpp` | `29416002dade4c634d62165e0ed2039e9f27f9d8` |
| `greedy.py` | `2f8bf131431f71603e3c3c4f04c6421b56357ae9` |
| `LICENSE` | `598b64ec6251215b75374a11bde954838db6d3b6` |
