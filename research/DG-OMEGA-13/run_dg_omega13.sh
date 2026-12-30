#!/usr/bin/env bash
# DG-OMEGA-13 tranche runner (prepared; do not execute while the active 30M-token run or any GPU lease is busy).
set -euo pipefail
WORK="${WORK:-$PWD/dgomega13_job}"
OUT="${OUT:-$WORK/run_dg_omega13}"
PACK_DIR="${PACK_DIR:-$WORK/pack_dg_omega13}"
# Pins for this tranche (pack_8k_manifest.json artifacts)
IDS_SHA="2c032e4f23af03a0872ad957192276e9d685e5599e695194217e9f9bd834b9e0"
MSK_SHA="c8830f82bb8d1891f4d051760e559eac0b392c667b0ebc381da0e66174dc44ff"
# Next qualified Aleph checkpoint from the ACTIVE 30M-token run (ALEPH-SFT-SCALE-03).
# Resolve at launch from that run's milestone receipts; fail closed unless qualified.
NEXT_QUALIFIED="${NEXT_QUALIFIED:?set to <repo>/<path> of the next qualified Aleph checkpoint adapter, sha-pinned in its receipt}"
NEXT_QUALIFIED_SHA="${NEXT_QUALIFIED_SHA:?sha256 from the qualifying receipt}"
PARENT_BASE="${PARENT_BASE:-AlephFunk/aleph-10b-stage-100m-checkpoints}"
PARENT_FILE="${PARENT_FILE:-exports/phase10_silico_overnight_20261223/s1_500m_rem_2k/final_step11344/s1_500m_rem_2k_final_step11344_weights.safetensors}"
PARENT_SHA="${PARENT_SHA:-cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271}"

mkdir -p "$WORK/pack_dg_omega13" "$OUT"
for f in input_ids.npy loss_mask.npy pack_bin_meta.json manifest.json; do cp "$PACK_DIR/$f" "$WORK/pack_dg_omega13/$f"; done

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
GC_FLAG=""
if [ "$VRAM_MB" -lt 60000 ]; then GC_FLAG="--grad-checkpoint"; fi

vramorama run --vram 3000M --headroom 400 --owner dg-omega-13 --settle 10 -- \
python3 -u train_dg_omega13.py \
  --arm-id dg_omega_13_frozen_deficit_acct \
  --parent-weights "$PARENT_BASE/$PARENT_FILE" \
  --init-adapter "$NEXT_QUALIFIED" \
  --pack-dir "$WORK/pack_dg_omega13" \
  --out-dir "$OUT" \
  --micro-bs 2 --grad-accum 4 --ce-chunk 2048 $GC_FLAG \
  --lr 5e-5 --min-lr-ratio 0.1 --warmup-steps 50 \
  --update-rms 0.18 --muon-beta 0.95 --ns-steps 5 --weight-decay 0.0 \
  --milestones 512000,1024000,1536000,2048000 \
  --save-every 25 --log-every 10 --seed 20261229 \
  --expect-parent-sha "$PARENT_SHA" \
  --expect-init-sha "$NEXT_QUALIFIED_SHA" \
  --expect-ids-sha "$IDS_SHA" \
  --expect-msk-sha "$MSK_SHA"
