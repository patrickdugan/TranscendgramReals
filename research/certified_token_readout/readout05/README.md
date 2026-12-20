# TGR-READOUT-05 · Request-local row transfer

[Report](REPORT.md) · [Algorithm](ALGORITHM.md) · [Protocol](PROTOCOL.md) · [Controls](SUPPLEMENT.md) · [Full responses](COMPLETE.md) · [Prior work](PRIOR_WORK.md) · [Receipts](receipts/)

This directory contains a batch-one greedy decoder and a local JSON-lines worker. It targets short repeated row transformations in a pinned Qwen3-1.7B chat environment. It never enforces a schema. If the desired transformation is already known in code, perform it directly and validate the result.

## Check the published evidence

From this directory, with Python 3.12, NumPy 2.5.4 and assertions enabled, run the following. No checkpoint or network is required. The first command checks file integrity. The next two check randomized orders, timing aggregates and paired intervals, outputs, hashes, counter consistency, the prefix rubric, stress results and the full-response panel. A digest lets us compare runs. Recomputing the underlying vectors requires rerunning inference.

```bash
sha256sum -c receipts/SHA256SUMS
python summarize.py
python audit.py
```

## Install

Use a dedicated Linux x86-64 environment, GCC 14 and OpenMP. The supported accelerated runtime is AMD EPYC 9V74 with AVX-512 BF16, four CPU threads, PyTorch 2.9.1+cpu with oneDNN and Transformers 4.57.3. Native compilation targets the local CPU. Build on the host that runs the library. Never move a native build to a different CPU. The measurements used 32 GiB of RAM. Allow space for the 4.07 GB model archive, Python environment, extra weight buffers and scratch files. The production worker uses only local files. The fetch command downloads the pinned Qwen3-1.7B OCI files (Apache 2.0) and the Gutenberg fixture used by the separate stress script. The [04 fetcher](../readout04/fetch.py) verifies hashes and runs no container.

```bash
python3.12 -m venv ../.work/venv05
source ../.work/venv05/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r ../readout04/requirements.txt
export W="$(realpath -m ../.work/04)" T="$(realpath -m ../.work/05)"
mkdir -p "$W" "$T"
export PY="$(command -v python)" PYTHONPATH="$PWD:$PWD/../readout04"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CORES=0-3
bash ../readout04/run.sh fetch
bash build.sh
taskset -c "$CORES" "$PY" -m unittest -v test_decoder test_kernel
```

For unsupported machines, skip the build and use `--stock`. Set CORES to four permitted CPU IDs on the deployment host.

## Operate one worker

```bash
printf '%s\n' '{"text":"Reformat as city/state, one pair per line.\nstate|city\nArizona|Phoenix\nMaine|Augusta\nOhio|Columbus","max_tokens":32}' \
  | taskset -c "$CORES" "$PY" -u worker.py --checkpoint "$W/qwen" --shadow-every 1
```

- Serve trusted local clients over standard input/output. Send one UTF-8 JSON object per line with `text` and optionally `max_tokens` (default 32). A startup record on stderr reports the active mode. Each response includes text, token IDs including EOS when reached, route, reason, shadow flag, elapsed nanoseconds and generation counters. The daemon never logs user prompts. A malformed record produces an error and leaves the next request intact.
- Hard limits are 32,768 bytes per line including the newline, 8,192 user characters, 2,048 chat tokens including framing and 1–256 new tokens. Only one unpadded user turn is supported. The worker rejects tokenizer control strings. Thinking, sampling, beam search, logit processors, online learning, streaming and cross-request KV caching are outside the contract.
- The worker checks the pinned manifest and every checkpoint file, excludes unlisted entries and loads local code from the installed packages only. Treat the installation, shared library and checkpoint directory as immutable. A failed manifest is fatal. Insufficient estimated packing headroom, missing native library, unsupported runtime or unsuccessful preflight routes to stock. The memory check allows at least 5 GiB free for packing after the base model loads. Use an external process memory limit and allow for cold start.
- Start qualification with `--shadow-every 1`. It reruns stock on each request and compares every committed token and BF16 logit digest before replying. A disagreement returns the reference and switches this process to stock. Recoverable accelerated runtime exceptions also trigger stock. An unrecoverable failure or unresponsive native code requires supervision and restart. Use `--stock` to roll back without loading the packed library.
- With `--shadow-every K` checks run on requests 1, 1+K, … . The default 0 disables per-request checks. Unchecked requests have no unconditional guarantee of stock equivalence. Full shadowing incurs a second generation and eliminates the measured latency advantage. Monitor fallback reason, errors, CPU, resident memory, end-to-end percentiles and acceptance. Keep a bounded upstream queue and a hard timeout. A client using the Python API can also supply a cancellation event, checked between packed calls.
- Route only a measured workload here. Validate completed responses against application rules separately. Do not use this process as an internet-facing service. Authenticate clients, rate-limit and manage backpressure outside the process. Test stock and shadow mode again after any platform change.

## Reproduce the runs

Use an empty T for new measurements. Keep other inference processes off these cores. The optional upstream suffix tree needs a C++20 compiler, CMake, Ninja and nanobind. [build_arctic.sh](build_arctic.sh) fetches only the six pinned upstream files, verifies them against [arctic.sha](arctic.sha) and builds outside this repository. Its source files and compiled code are excluded from this package.

```bash
"$PY" -m pip install nanobind==2.9.2 cmake==3.31.6 ninja==1.11.1.4
bash build_arctic.sh
export PYTHONPATH="$T/arctic:$PYTHONPATH"
taskset -c "$CORES" "$PY" -u bench.py stock
taskset -c "$CORES" "$PY" -u bench.py paired
taskset -c "$CORES" "$PY" -u arctic_test.py
taskset -c "$CORES" "$PY" -u complete_run.py
taskset -c "$CORES" "$PY" -u stress.py
taskset -c "$CORES" "$PY" -u smoke.py
timeout 240 taskset -c "$CORES" "$PY" -u service_test.py
"$PY" replay.py "$T" --write
"$PY" copy_bound.py "$T" --write
"$PY" summarize.py "$T" --write
"$PY" audit.py "$T"
"$PY" plot.py "$T"
```

For a matched-only run use `python summarize.py "$T" --write --main-only` after the two bench commands. For a tokenizer-based replay of the published arms, run `python replay.py` and `python copy_bound.py` with W configured. This reconstructs the proposals and checks recorded counters against committed stock prefixes. `python sources.py` optionally verifies all 14 table prompts from the [Vega data collection](https://github.com/vega/vega-datasets/tree/360675726da45d8f416ba57ffff2c0cec05c5e4b), including license tags, row indices and selected fields. The [dataset manifest](https://github.com/vega/vega-datasets/blob/360675726da45d8f416ba57ffff2c0cec05c5e4b/datapackage.json) lists sources and licenses. The selected data are tagged other-pd or CC0-1.0. Six secondary prompts and the full-response fixtures are hand-authored.
