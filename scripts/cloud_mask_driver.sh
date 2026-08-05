#!/usr/bin/env bash
# C1 masked all-reduce experiment driver (runs ON the GPU VM, detached + self-deleting).
# 6 arms: {resnet18, vgg11} x {baseline, c1, random}, 30k steps each, sequential.
# Per-arm completion markers in the bucket -> safe to relaunch after spot preemption
# (completed arms are downloaded instead of re-run). random depends on c1's rate file.
# Launch detached:  nohup bash ~/dp/scripts/cloud_mask_driver.sh > /dev/null 2>&1 &
set -uo pipefail
cd ~/dp || exit 1
BUCKET=gs://dp-grads-nir-personal
BASE=$BUCKET/runs/mask_experiment
LOG=~/dp/mask.log
PROG=$BUCKET/runs/_progress/mask.log
STEPS=30000
rm -f ~/dp/MASKDONE
echo "START $(date -u)" >> "$LOG"

( while [ ! -f ~/dp/MASKDONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
LP=$!

run_arm () {
  local model=$1 mode=$2 extra=${3:-}
  local dir=data/mask_runs/${model}_${mode}
  if gcloud storage ls "$BASE/${model}_${mode}/meta.json" >/dev/null 2>&1; then
    echo "=== SKIP ${model}/${mode} (marker exists) -> download  $(date -u) ===" >> "$LOG"
    mkdir -p "$dir"
    gcloud storage rsync -r "$BASE/${model}_${mode}" "$dir" >> "$LOG" 2>&1
    return 0
  fi
  echo "=== RUN ${model}/${mode}  $(date -u) ===" >> "$LOG"
  # shellcheck disable=SC2086
  python3 -m src.masked_train --model "$model" --mode "$mode" --steps $STEPS --out "$dir" $extra >> "$LOG" 2>&1
  gcloud storage rsync -r "$dir" "$BASE/${model}_${mode}" >> "$LOG" 2>&1
}

for model in resnet18 vgg11; do
  run_arm "$model" baseline
  run_arm "$model" c1
  run_arm "$model" random "--rate-file data/mask_runs/${model}_c1/losses.parquet"
done
# consensus arm (user follow-up): drop only where ALL 4 workers agree it's C1 -> full silencing
run_arm resnet18 c1_consensus

echo "=== report  $(date -u) ===" >> "$LOG"
python3 scripts/mask_experiment_report.py --data-dir data/mask_runs --prior models/cluster_prior.json --out reports >> "$LOG" 2>&1
gcloud storage cp reports/mask_experiment_report.pdf "$BUCKET/reports/mask_experiment_report.pdf" >> "$LOG" 2>&1
gcloud storage cp -r reports/mask "$BUCKET/reports/mask" >> "$LOG" 2>&1

touch ~/dp/MASKDONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LP" >/dev/null 2>&1 || true

NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
