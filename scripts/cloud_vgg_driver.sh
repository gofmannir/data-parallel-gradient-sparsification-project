#!/usr/bin/env bash
# VGG-11 / CIFAR-10 end-to-end driver (runs ON the GPU VM, detached + self-deleting):
#   1) collect gradient data (30k steps)   -> data/runs/gen_vgg11_cifar10 + losses.parquet
#   2) rsync the raw run to the bucket
#   3) loss landscape (train-with-checkpoints, vgg11)
#   4) full_analysis over the VGG run (same visualizations as the other runs)
#   5) upload reports, then self-delete the VM
# Launch detached:  nohup bash ~/dp/scripts/cloud_vgg_driver.sh > /dev/null 2>&1 &
set -uo pipefail
cd ~/dp || exit 1
BUCKET=gs://dp-grads-nir-personal
LOG=~/dp/vgg.log
PROG=$BUCKET/runs/_progress/vgg.log
rm -f ~/dp/VGGDONE
echo "START $(date -u)" >> "$LOG"

# live progress mirror to the bucket every 60s
( while [ ! -f ~/dp/VGGDONE ]; do gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1; sleep 60; done ) &
LP=$!

echo "=== 1) collect  $(date -u) ===" >> "$LOG"
python3 -m src.donor_collect --config configs/gen_vgg11_cifar10.yaml >> "$LOG" 2>&1
echo "   du $(du -sh data/runs/gen_vgg11_cifar10 2>/dev/null | cut -f1)" >> "$LOG"

echo "=== 2) rsync raw run  $(date -u) ===" >> "$LOG"
gcloud storage rsync -r data/runs/gen_vgg11_cifar10 "$BUCKET/runs/gen_vgg11_cifar10" >> "$LOG" 2>&1

echo "=== 3) loss landscape  $(date -u) ===" >> "$LOG"
python3 -m src.loss_landscape --model vgg11 --dataset cifar10 \
  --steps 5000 --ckpt-every 250 --grid 25 --eval-images 2048 --eval-bs 512 \
  --out reports/vgg >> "$LOG" 2>&1

echo "=== 4) full_analysis (vgg run)  $(date -u) ===" >> "$LOG"
python3 scripts/full_analysis.py --data-dir data/runs --runs gen_vgg11_cifar10 --out reports/vgg >> "$LOG" 2>&1

echo "=== 5) upload reports  $(date -u) ===" >> "$LOG"
gcloud storage cp reports/vgg/full_analysis_report.pdf "$BUCKET/reports/vgg/full_analysis_report.pdf" >> "$LOG" 2>&1
gcloud storage cp reports/vgg/loss_landscape_report.pdf "$BUCKET/reports/vgg/loss_landscape_report.pdf" >> "$LOG" 2>&1
gcloud storage cp -r reports/vgg/full "$BUCKET/reports/vgg/full" >> "$LOG" 2>&1
gcloud storage cp -r reports/vgg/landscape "$BUCKET/reports/vgg/landscape" >> "$LOG" 2>&1

touch ~/dp/VGGDONE
echo "ALL DONE $(date -u)" >> "$LOG"
gcloud storage cp "$LOG" "$PROG" >/dev/null 2>&1
kill "$LP" >/dev/null 2>&1 || true

NAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || sudo poweroff
