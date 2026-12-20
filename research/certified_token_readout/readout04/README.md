# Reproduce TGR-READOUT-04

[Results](REPORT.md) · [Frozen protocol](PROTOCOL.md) · [Arithmetic and cache audit](AUDIT.md) · [Related work](PRIOR_WORK.md) · [Measurements](receipts/)

Run in `research/certified_token_readout/readout04`. Keep assertions enabled. The offline analysis only needs Python 3.12 and NumPy 2.5.4. It recomputes the paired intervals, reconstructs the randomized execution order, checks the two rounds and output hashes, and reconciles the isolated timings and stock runs.

```bash
python verify.py
sha256sum -c receipts/SHA256SUMS
```

## Model replay

Use a Linux x86-64 host with **AVX-512 BF16 and VNNI**, GCC 14, OpenMP and GMP development headers. The kernel is specialized to this CPU instruction set. Four threads ran on CPU IDs 0–3. CORES can select four other available CPUs. The test host had 32 GiB RAM and sufficient disk for the 4.07 GB checkpoint, Python environment and scratch arrays. The weight archive contains a duplicate tied output tensor. The loaded model shares a single matrix.

The [Docker model](https://hub.docker.com/r/ai/qwen3) is the [Qwen3-1.7B release](https://huggingface.co/Qwen/Qwen3-1.7B), Apache 2.0. The [fetcher](fetch.py) verifies the immutable OCI manifest, individual file digests and sizes and the [NLTK Gutenberg archive](https://github.com/nltk/nltk_data/blob/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip). It uses the public Docker registry through HTTPS. It does not run a Docker image. All subsequent steps are offline. No model weights are committed.

```bash
python3.12 -m venv ../.work/qwen-venv
source ../.work/qwen-venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r requirements.txt
export W="$PWD/../.work/04"
bash run.sh fetch
bash run.sh build
bash run.sh test
bash run.sh model
cmp receipts/prompts.json "$W/results/prompts.json"
bash run.sh geometry
bash run.sh drift
bash run.sh dev
bash run.sh bench
bash run.sh heads
bash run.sh audit
bash run.sh stock
python verify.py "$W/results" --write
python plot.py "$W/results"
```

W sets the scratch path, RESULTS04 overrides its results directory and PY selects the Python interpreter. The default book archive lives at `$W/../gutenberg.zip`. BOOKS04 overrides it. Use separate directories for different experiments. The script deliberately refuses to overwrite a corrupt existing model file. Run timing commands one at a time with the machine otherwise idle.

## Files and interpretation

- [Calibration](model.py) uses Bryant, Melville and Carroll, a total of 3,072 hidden states in sequences of 256. [Geometry](geometry.py) uses the existing 02 recipe. No weights change. Platform, linear algebra or tokenizer differences can change hashes. Check the input and geometry hashes against [geometry.json](receipts/geometry.json). The dev timing check uses 32 evenly spaced calibration vectors. Raw dev rows are state index, milliseconds, screened rows, full scores and exact fallback flag.
- [Prompts](receipts/prompts.json) include the literal texts and token IDs. Books use the 64-token slice beginning 128 tokens after the source midpoint. Instruction prompts use the local chat template with thinking disabled. The books are disjoint from geometry calibration. This makes no claim that they were absent from model pretraining.
- [Timed runs](receipts/timing.json) include token IDs, hidden hashes, candidate counts, timings and discarded-work counters. The first prediction comes from prefill. The decode timer starts immediately after prefill and includes the first readout. `positions` and `batches` each count that initial prediction once. Subtract batches from output count to get extra accepted positions. Subtract outputs from positions to get discarded positions.
- [Head timings](receipts/heads.csv.gz) include Python dispatch, input conversion, scoring and selection. [The independent audit](receipts/audit.json) records the two leading IDs, their exact-score margin converted to binary64, possible tie count and three alternative predictions per step. The separate [stock generation](receipts/stock.json) runs the standard Transformers generation API on its own histories. That compatibility check was added after freezing the primary comparison.
- [Source before confirmation](https://github.com/patrickdugan/TranscendgramReals/tree/139fb45a3640f6c8b6ae7bcec675ff19dc40c1a1/research/certified_token_readout/readout04) contains the workload, both heads and benchmark. The original acquisition used the same registry and digest. The standalone fetch command, offline checks, compatibility comparison and documentation were packaged afterward.

## Execution notes

Three details matter when interpreting the original run.

1. We froze 1,453 initial tiles. The ceiling of the ratio described parenthetically in the protocol would be 1,452. The code, dev run, confirmation and head replay all used the same explicit count of 1,453.
2. The shell command list was extended with `stock` and `plot` while the long benchmark was running. Bash exited with a parse error after Python wrote the final results. The 192 final timing records matched the last progress checkpoint row for row, and the saved states matched the hashes used in the subsequent independent audit. The benchmark and native sources are unchanged from the frozen commit. The final wrapper passed Bash syntax validation and the later commands ran with it.
3. In an initial compatibility-only invocation, Transformers filled in checkpoint defaults that enabled sampling. That invocation was stopped and discarded. The recorded stock run sets both `use_model_defaults=False` and `do_sample=False` on `generate`, then verifies every chosen token against the argmax of its returned logits. Use that run for output compatibility only. It retains raw logits during generation and part of its warmup overlapped the discarded invocation. The six primary arms each perform their own greedy selection and finished before this check began.
