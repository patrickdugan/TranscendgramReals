#!/usr/bin/env bash
set -euo pipefail

# Train matched V=49,152 tokenizers with Pleias pafast @ 9f3fb538:
#   - ordinary_bpe_49k       : --bpe (0 parity merges, global BPE baseline)
#   - pafast_parity_50_49k   : --global-merges 24576 + parity (source^0.75)
#   - pafast_parity_75_49k   : --global-merges 36864 + parity (source^0.75)
# Temporarily concatenates en_plus_tech.jsonl for parity arms and removes it after to save disk.

PAFAST="${PAFAST:-$HOME/tok01_work/fast-parity-aware-bpe/target/release/pafast}"
CORPUS="$1"
OUTDIR="$2"
VOCAB=49152
mkdir -p "$OUTDIR/ordinary_bpe" "$OUTDIR/parity_50" "$OUTDIR/parity_75" "$OUTDIR/logs"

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
subprocess.run(cmd, check=True)
dt = time.perf_counter() - t0
rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(log, "w") as fh:
    fh.write(f"wall_s={dt:.4f}\nmax_rss_kb={rss_kb}\n")
print(f"  done in {dt:.2f}s, child max_rss_kb={rss_kb}")
' "$logfile" "$@"
}

# 1. Ordinary global BPE (no parity, no source discounting, no supertokens).
BPE_TRAIN=(
  "$CORPUS/train/en.jsonl" "$CORPUS/train/bn.jsonl" "$CORPUS/train/tl.jsonl"
  "$CORPUS/train/fr.jsonl" "$CORPUS/train/de.jsonl" "$CORPUS/train/es.jsonl"
  "$CORPUS/train/el.jsonl" "$CORPUS/train/ru.jsonl" "$CORPUS/train/hi.jsonl"
  "$CORPUS/train/ar.jsonl" "$CORPUS/train/zh.jsonl"
  "$CORPUS/train/code.jsonl" "$CORPUS/train/json.jsonl"
  "$CORPUS/train/tool_traces.jsonl" "$CORPUS/train/math_latex.jsonl"
)

run_timed "ordinary_bpe_49k" "$OUTDIR/logs/ordinary_bpe_time.txt" \
  "$PAFAST" train \
  --train "${BPE_TRAIN[@]}" \
  --bpe \
  --vocab-size "$VOCAB" \
  --normalizer none \
  --pre-tokenizer script \
  --digits 3 \
  --special-tokens "${SPECIALS[@]}" \
  --out "$OUTDIR/ordinary_bpe" \
  --quiet

# 2. Build temporary en_plus_tech.jsonl for parity arms (all 11 FLORES dev files stay strictly parallel).
EN_PLUS="$CORPUS/train/en_plus_tech.jsonl"
cat "$CORPUS/train/en.jsonl" "$CORPUS/train/code.jsonl" "$CORPUS/train/math_latex.jsonl" \
    "$CORPUS/train/json.jsonl" "$CORPUS/train/tool_traces.jsonl" > "$EN_PLUS"
trap 'rm -f "$EN_PLUS"' EXIT

PAR_TRAIN=(
  "$EN_PLUS" "$CORPUS/train/bn.jsonl" "$CORPUS/train/tl.jsonl"
  "$CORPUS/train/fr.jsonl" "$CORPUS/train/de.jsonl" "$CORPUS/train/es.jsonl"
  "$CORPUS/train/el.jsonl" "$CORPUS/train/ru.jsonl" "$CORPUS/train/hi.jsonl"
  "$CORPUS/train/ar.jsonl" "$CORPUS/train/zh.jsonl"
)
PAR_DEV=()
for lg in "${LANGS[@]}"; do
  PAR_DEV+=("$CORPUS/dev_flores/${lg}.jsonl")
done

# 3. Hybrid parity 50/50 (24,576 global + parity, source^0.75).
run_timed "pafast_parity_50_49k" "$OUTDIR/logs/parity_50_time.txt" \
  "$PAFAST" train \
  --train "${PAR_TRAIN[@]}" \
  --dev "${PAR_DEV[@]}" \
  --global-merges 24576 \
  --source-field source \
  --beta 0.75 \
  --vocab-size "$VOCAB" \
  --normalizer none \
  --pre-tokenizer script \
  --digits 3 \
  --special-tokens "${SPECIALS[@]}" \
  --out "$OUTDIR/parity_50" \
  --quiet

# 4. Hybrid parity 75/25 (36,864 global + parity, source^0.75).
run_timed "pafast_parity_75_49k" "$OUTDIR/logs/parity_75_time.txt" \
  "$PAFAST" train \
  --train "${PAR_TRAIN[@]}" \
  --dev "${PAR_DEV[@]}" \
  --global-merges 36864 \
  --source-field source \
  --beta 0.75 \
  --vocab-size "$VOCAB" \
  --normalizer none \
  --pre-tokenizer script \
  --digits 3 \
  --special-tokens "${SPECIALS[@]}" \
  --out "$OUTDIR/parity_75" \
  --quiet

rm -f "$EN_PLUS"
trap - EXIT

echo "=== Summary ==="
for d in ordinary_bpe parity_50 parity_75; do
  /usr/bin/python3 -c '
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
info = json.loads((d / "train_info.json").read_text(encoding="utf-8"))
print(d.name, "merges=", info.get("merges"), "vocab=", info.get("vocab_size"),
      "sec=", info.get("seconds"), "choosers=", info.get("merges_by_chooser"))
' "$OUTDIR/$d"
done
