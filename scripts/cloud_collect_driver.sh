#!/usr/bin/env bash
# Detached cloud-collection driver. Runs all donor collections, syncs each to the
# bucket as it finishes, pushes a live progress log every 60s, then SELF-DELETES the
# VM. Designed to survive the laptop disconnecting: launch with nohup and walk away.
#   nohup bash ~/dp/scripts/cloud_collect_driver.sh > ~/dp/driver.log 2>&1 &
set -uo pipefail
cd ~/dp || exit 1

BUCKET=gs://dp-grads-nir-personal
CONFIGS="gen_resnet18_cifar10 gen_resnet18_cifar100 gen_smallcnn_cifar10"
LOG=~/dp/driver.log
PROG=$BUCKET/runs/_progress/driver.log
rm -f ~/dp/ALLDONE

echo "DRIVER START $(date -u)" >> "$LOG"

# background: push the live log to the bucket every 60s so progress is visible even if the laptop is off
( while [ ! -f ~/dp/ALLDONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
LOGPID=$!

for c in $CONFIGS; do
  echo "=== RUN $c  $(date -u) ===" >> "$LOG"
  python3 -u -m src.donor_collect --config "configs/$c.yaml" >> "$LOG" 2>&1
  echo "--- syncing $c to bucket ---" >> "$LOG"
  gcloud storage rsync -r "data/runs/$c" "$BUCKET/runs/$c" >> "$LOG" 2>&1
  echo "=== DONE $c  $(date -u) ===" >> "$LOG"
done

touch ~/dp/ALLDONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LOGPID" >/dev/null 2>&1 || true

# self-delete the VM (all data is already in the bucket). poweroff as a fallback.
NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
