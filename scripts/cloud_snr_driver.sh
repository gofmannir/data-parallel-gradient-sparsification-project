#!/usr/bin/env bash
# Adam-SNR Top-K vs magnitude Top-K driver (runs ON the GPU VM, detached + self-deleting).
# 12 new arms, ResNet-18/CIFAR-10, 10k steps, per-arm bucket markers (preemption-safe);
# dense + mag-noEF + random arms are REUSED from Phase 2 markers (identical recipe).
# Order: headline comparisons first so partial results are still meaningful.
# Launch detached:  nohup bash ~/dp/scripts/cloud_snr_driver.sh > /dev/null 2>&1 &
set -uo pipefail
cd ~/dp || exit 1
BUCKET=gs://dp-grads-nir-personal
BASE=$BUCKET/runs/mask_experiment
LOG=~/dp/snr.log
PROG=$BUCKET/runs/_progress/snr.log
STEPS=10000
rm -f ~/dp/SNRDONE
echo "START $(date -u)" >> "$LOG"

( while [ ! -f ~/dp/SNRDONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
LP=$!

run_arm () {
  local name=$1 margs=$2
  local dir=data/mask_runs/$name
  if gcloud storage ls "$BASE/$name/meta.json" >/dev/null 2>&1; then
    echo "=== SKIP $name (marker exists) -> download  $(date -u) ===" >> "$LOG"
    mkdir -p "$dir"
    gcloud storage rsync -r "$BASE/$name" "$dir" >> "$LOG" 2>&1
    return 0
  fi
  echo "=== RUN $name  $(date -u) ===" >> "$LOG"
  # shellcheck disable=SC2086
  python3 -m src.masked_train --model resnet18 --steps $STEPS --eval-every 500 --out "$dir" $margs >> "$LOG" 2>&1
  gcloud storage rsync -r "$dir" "$BASE/$name" >> "$LOG" 2>&1
}

# headline: SNR vs existing mag at 90 / 99 (no-EF)
run_arm snr90     "--mode snr_topk --drop-frac 0.90 --diag-every 250"
run_arm snr99     "--mode snr_topk --drop-frac 0.99 --diag-every 250"
# EF pairs per rung
run_arm mag_ef90  "--mode mag_topk --drop-frac 0.90 --ef"
run_arm snr_ef90  "--mode snr_topk --drop-frac 0.90 --ef --diag-every 250"
run_arm mag_ef99  "--mode mag_topk --drop-frac 0.99 --ef"
run_arm snr_ef99  "--mode snr_topk --drop-frac 0.99 --ef --diag-every 250"
# extreme rung 99.9 (keep 0.1%)
run_arm mag999    "--mode mag_topk --drop-frac 0.999"
run_arm snr999    "--mode snr_topk --drop-frac 0.999 --diag-every 250"
run_arm mag_ef999 "--mode mag_topk --drop-frac 0.999 --ef"
run_arm snr_ef999 "--mode snr_topk --drop-frac 0.999 --ef --diag-every 250"
# refs / completion
run_arm rand_ef99 "--mode random_frac --drop-frac 0.99 --ef"
run_arm snr95     "--mode snr_topk --drop-frac 0.95 --diag-every 250"

# reused Phase-2 arms needed by the report
for p1 in p2_base p2_mag90 p2_mag95 p2_mag99 p2_rand90 p2_rand99; do
  mkdir -p "data/mask_runs/$p1"
  gcloud storage rsync -r "$BASE/$p1" "data/mask_runs/$p1" >> "$LOG" 2>&1
done

echo "=== report  $(date -u) ===" >> "$LOG"
python3 scripts/snr_experiment_report.py --data-dir data/mask_runs --out reports >> "$LOG" 2>&1
gcloud storage cp reports/snr_experiment_report.pdf "$BUCKET/reports/snr_experiment_report.pdf" >> "$LOG" 2>&1
gcloud storage cp -r reports/snr "$BUCKET/reports/snr" >> "$LOG" 2>&1

touch ~/dp/SNRDONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LP" >/dev/null 2>&1 || true

NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
