#!/usr/bin/env bash
# Phase-2 driver (runs ON the GPU VM, detached + self-deleting).
# 13 arms, ResNet-18/CIFAR-10, 10k steps each, sequential, per-arm bucket markers:
#   ladder:    {mag_topk, random_frac, c1score} x drop {90, 95, 99}%   (9 arms)
#   controls:  baseline, drop-C0 (cluster 0), consensus IID (K=4), consensus K=2
# Then phase2_report.py (needs phase-1 arms downloaded for comparison windows).
# Launch detached:  nohup bash ~/dp/scripts/cloud_phase2_driver.sh > /dev/null 2>&1 &
set -uo pipefail
cd ~/dp || exit 1
BUCKET=gs://dp-grads-nir-personal
BASE=$BUCKET/runs/mask_experiment
LOG=~/dp/phase2.log
PROG=$BUCKET/runs/_progress/phase2.log
STEPS=10000
rm -f ~/dp/P2DONE
echo "START $(date -u)" >> "$LOG"

( while [ ! -f ~/dp/P2DONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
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

run_arm p2_base      "--mode baseline"
for q in 90 95 99; do
  run_arm "p2_mag$q"  "--mode mag_topk --drop-frac 0.$q"
  run_arm "p2_rand$q" "--mode random_frac --drop-frac 0.$q"
  run_arm "p2_c1s$q"  "--mode c1score --drop-frac 0.$q"
done
run_arm p2_c0drop   "--mode cluster --drop-cluster 0"
run_arm p2_cons_iid "--mode c1_consensus --iid"
run_arm p2_cons_k2  "--mode c1_consensus --consensus-k 2"

# phase-1 arms needed by the report's comparison panels
for p1 in resnet18_c1 resnet18_c1_consensus; do
  mkdir -p "data/mask_runs/$p1"
  gcloud storage rsync -r "$BASE/$p1" "data/mask_runs/$p1" >> "$LOG" 2>&1
done

echo "=== report  $(date -u) ===" >> "$LOG"
python3 scripts/phase2_report.py --data-dir data/mask_runs --out reports >> "$LOG" 2>&1
gcloud storage cp reports/phase2_report.pdf "$BUCKET/reports/phase2_report.pdf" >> "$LOG" 2>&1
gcloud storage cp -r reports/phase2 "$BUCKET/reports/phase2" >> "$LOG" 2>&1

touch ~/dp/P2DONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LP" >/dev/null 2>&1 || true

NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
