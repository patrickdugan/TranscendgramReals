# Reproduce TGR-READOUT-03

[Results](REPORT.md) · [Protocol](PROTOCOL.md) · [Arithmetic](AUDIT.md) · [Receipts](receipts/)

Run from `research/certified_token_readout` with the [01 Linux environment](../README.md#run). Use Bash, GCC with C++17, GMP development headers, Python 3.12 and NumPy 2.5.4. Keep assertions enabled. The original timings used one pinned AMD EPYC 9V74 thread with AVX-512 VNNI.

## Offline checks

```bash
bash readout02/run.sh test
bash readout03/run.sh test
python readout03/verify.py
sha256sum -c readout03/receipts/SHA256SUMS
```

The first command runs the 15 existing tests. The second checks the native and portable tiling kernels in six tests. The verifier recomputes paired intervals, request order, token accounting, head timing statistics and the 16 ideal search distributions. It needs neither a checkpoint nor Qiskit.

## Full replay

Install the [01 dependencies](../README.md#run) and the [02 requirements](../readout02/requirements.txt) in the same environment. The optional second Python environment isolates the simulator. No IBM credentials are used.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r requirements.txt -r readout02/requirements.txt
python -m venv .work/qiskit
.work/qiskit/bin/python -m pip install numpy==2.5.4 qiskit==2.6.2
bash run.sh fetch
bash run.sh freeze
bash readout02/run.sh fit
bash readout03/run.sh test
mkdir -p .work/03
cp readout03/receipts/dev.json .work/03/dev.json
bash readout03/run.sh freeze
cmp readout03/receipts/prompts.json .work/03/prompts.json
bash readout03/run.sh generate
bash readout03/run.sh repeat
bash readout03/run.sh heads
bash readout03/run.sh heads-repeat
bash readout03/run.sh challenges
QPY="$PWD/.work/qiskit/bin/python" bash readout03/run.sh quantum
python readout03/verify.py .work/03
cmp readout03/receipts/checks.json .work/03/checks.json
cmp readout03/receipts/challenges.json .work/03/challenges.json
```

Use the [pinned model, books and QTP inputs](../README.md#sources-and-splits). The fit command extracts hidden states from frozen weights. The 03 loader checks 01 and 02 input hashes against their committed receipts. The copied dev decision fixes the 96-tile prefix. To rerun the timing sweep independently, use `OUT03="$PWD/.work/recalibrate" bash readout03/run.sh dev`. A timing-dependent choice can vary by CPU and system load.

The default scratch paths are `.work` for T and `.work/03` for OUT03. PY sets the main interpreter. QPY selects the simulator interpreter. HYBRID can point to a local source checkout containing the pinned QTP commit. Model files, per-step hidden states and builds stay in scratch. Timings and process memory will vary. The last two comparisons detect a change to the numerical fixture or to the selected challengers.

## Provenance

- [Frozen source and prompts](https://github.com/patrickdugan/TranscendgramReals/tree/a2d9402b0bbb2003a982ad604dd102730c8c1aba/research/certified_token_readout/readout03) precede scoring. Time ordering uses seeds 33119 and 33120 for requests, 39013 and 39014 for isolated heads, and 33409 for the paired bootstrap.
- The first run used separate shared libraries for the previous and tiled heads. The repeat and current runner bundle both head types and the oracle in one library to keep native objects within one build. The two head summaries record the library hashes. The legacy readout hash identifies the separate 01 build. In the repeat the loaded library is identified by `tiles_sha256`. Both runs used the same kernel and decoder sources, prompts and native state hashes.
- The initial summary's self-comparison was corrected to ratio 1, interval [1, 1] and zero strict wins, and its shuffle seed was added. No request timing was changed. The verifier reconstructs all ratios from the recorded times.
- The repeat wrapper was edited while running. Bash reported an error after the full repeat file was written. All 420 timings reconcile. A [clean replay](receipts/replay.json) in another directory exited successfully with the same seed and identical non-timing records. To reproduce the extra check, copy the first repeat file to `replay.json` in the output directory and invoke `bash readout03/run.sh repeat` again before verification.
- The request log records five rounds × 14 prompts × six arms per run. Each compressed head table records seven rounds × 646 states × six arms. Generated token IDs and hashes appear in [checks.json](receipts/checks.json). For Qiskit-only reproduction, copy [challenges.json](receipts/challenges.json) into the output directory and run the quantum command alone.
