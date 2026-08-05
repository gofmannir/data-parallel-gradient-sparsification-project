#!/usr/bin/env bash
# Full-data analysis driver. Rsyncs all 3 runs from the bucket to local disk,
# runs the streaming full_analysis.py over ALL rows, uploads the report to the
# bucket, then self-deletes the VM. Launch detached:
#   nohup bash ~/dp/scripts/full_analysis_driver.sh > /dev/null 2>&1 &
set -uo pipefail
cd ~/dp || exit 1
BUCKET=gs://dp-grads-nir-personal
LOG=~/dp/full.log
PROG=$BUCKET/runs/_progress/full_analysis.log
rm -f ~/dp/FDONE
echo "START $(date -u)" >> "$LOG"

( while [ ! -f ~/dp/FDONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
LP=$!

mkdir -p data
for r in gen_resnet18_cifar10 gen_resnet18_cifar100 gen_smallcnn_cifar10; do
  echo "=== rsync $r  $(date -u) ===" >> "$LOG"
  gcloud storage rsync -r "$BUCKET/runs/$r" "data/$r" >> "$LOG" 2>&1
  echo "   du $(du -sh data/$r 2>/dev/null | cut -f1)" >> "$LOG"
done

echo "=== running full_analysis.py  $(date -u) ===" >> "$LOG"
python3 scripts/full_analysis.py --data-dir data --out reports >> "$LOG" 2>&1

echo "=== uploading report  $(date -u) ===" >> "$LOG"
gcloud storage cp reports/full_analysis_report.pdf "$BUCKET/reports/full_analysis_report.pdf" >> "$LOG" 2>&1
gcloud storage cp -r reports/full "$BUCKET/reports/full" >> "$LOG" 2>&1

touch ~/dp/FDONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LP" >/dev/null 2>&1 || true

NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
