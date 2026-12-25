#!/usr/bin/env bash
set -euo pipefail

# Runs pafast (Pleias/fast-parity-aware-bpe @ 9f3fb538) in WSL2 Yukon-Ubuntu24
# for Arm 2 (tgr_candidate_bpe_49k) and Arm 3 (pafast_parity_49k), recording
# wall time and peak RSS via /usr/bin/time -v (or Python resource fallback).

PAFAST="${PAFAST:-$HOME/tok01_work/fast-parity-aware-bpe/target/release/pafast}"
CORPUS="$1"
OUTDIR="$2"
VOCAB=49152
GLOBAL_MERGES=24576
mkdir -p "$OUTDIR/arm2_bpe" "$OUTDIR/arm3_parity" "$OUTDIR/logs"

SPECIALS=(
  "<|endoftext|>" "<|im_start|>" "<|im_end|>" "<repo_name>" "<reponame>"
  "<file_sep>" "<filename>" "<gh_stars>" "<issue_start>" "<issue_comment>"
  "<issue_closed>" "<jupyter_start>" "<jupyter_text>" "<jupyter_code>"
  "<jupyter_output>" "<jupyter_script>" "<empty_output>"
)

LANGS=(en bn tl fr de es el ru hi ar zh)

run_timed() {
  local label="$1"
  local logfile="$2"
  shift 2
  echo "=== Running $label ==="
  /usr/bin/python3 -c '
import resource, subprocess, sys, time
log = sys.argv[1]
cmd = sys.argv[2:]
t0 = time.perf_counter()
p = subprocess.run(cmd, check=True)
dt = time.perf_counter() - t0
rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(log, "w") as fh:
    fh.write(f"wall_s={dt:.4f}\nmax_rss_kb={rss_kb}\n")
print(f"  done in {dt:.3f}s, child max_rss_kb={rss_kb}")
' "$logfile" "$@"
}

# Arm 2: Plain global BPE on all 11 Wikipedia langs + 4 tech domains, --normalizer none, script+3digit.
ARM2_TRAIN=(
  "$CORPUS/train/en.jsonl" "$CORPUS/train/bn.jsonl" "$CORPUS/train/tl.jsonl"
  "$CORPUS/train/fr.jsonl" "$CORPUS/train/de.jsonl" "$CORPUS/train/es.jsonl"
  "$CORPUS/train/el.jsonl" "$CORPUS/train/ru.jsonl" "$CORPUS/train/hi.jsonl"
  "$CORPUS/train/ar.jsonl" "$CORPUS/train/zh.jsonl"
  "$CORPUS/train/code.jsonl" "$CORPUS/train/json.jsonl"
  "$CORPUS/train/tool_traces.jsonl" "$CORPUS/train/math_latex.jsonl"
)

run_timed "arm2_tgr_candidate_bpe_49k" "$OUTDIR/logs/arm2_time.txt" \
  "$PAFAST" train \
  --train "${ARM2_TRAIN[@]}" \
  --bpe \
  --vocab-size "$VOCAB" \
  --normalizer none \
  --pre-tokenizer script \
  --digits 3 \
  --special-tokens "${SPECIALS[@]}" \
  --out "$OUTDIR/arm2_bpe" \
  --quiet

# Arm 3: Hybrid parity-aware BPE (24,576 global + parity merges, source^0.75 discounting),
# --normalizer none, script+3digit. Tech domains merged into EN lane so all 11 FLORES-200
# dev files remain strictly parallel across languages!
ARM3_TRAIN=(
  "$CORPUS/train/en_plus_tech.jsonl" "$CORPUS/train/bn.jsonl" "$CORPUS/train/tl.jsonl"
  "$CORPUS/train/fr.jsonl" "$CORPUS/train/de.jsonl" "$CORPUS/train/es.jsonl"
  "$CORPUS/train/el.jsonl" "$CORPUS/train/ru.jsonl" "$CORPUS/train/hi.jsonl"
  "$CORPUS/train/ar.jsonl" "$CORPUS/train/zh.jsonl"
)
ARM3_DEV=()
for lg in "${LANGS[@]}"; do
  ARM3_DEV+=("$CORPUS/dev_flores/${lg}.jsonl")
done

run_timed "arm3_pafast_parity_49k" "$OUTDIR/logs/arm3_time.txt" \
  "$PAFAST" train \
  --train "${ARM3_TRAIN[@]}" \
  --dev "${ARM3_DEV[@]}" \
  --global-merges "$GLOBAL_MERGES" \
  --source-field source \
  --beta 0.75 \
  --vocab-size "$VOCAB" \
  --normalizer none \
  --pre-tokenizer script \
  --digits 3 \
  --special-tokens "${SPECIALS[@]}" \
  --out "$OUTDIR/arm3_parity" \
  --quiet

# Summarize trace.tsv per language (index 0..10 maps to LANGS; -1 or global = global merges).
/usr/bin/python3 -c '
import collections, json, pathlib, sys
trace = pathlib.Path(sys.argv[1])
info2 = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
info3 = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))
counts = collections.Counter()
for line in trace.read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("step") or line.startswith("merge"):
        continue
    parts = line.split("\t")
    if len(parts) >= 2:
        counts[parts[1]] += 1
print("trace.tsv chooser counts:", dict(counts))
print("arm2 info:", info2.get("merges"), info2.get("vocab_size"))
print("arm3 info:", info3.get("merges"), info3.get("vocab_size"))
' "$OUTDIR/arm3_parity/trace.tsv" "$OUTDIR/arm2_bpe/train_info.json" "$OUTDIR/arm3_parity/train_info.json"
