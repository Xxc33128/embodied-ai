#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Pairing test (2026-12-09), on GPU-A: windows 01 03 05 07 09 — the tracker on the prediction, the reference
# itself, the tracker on the truth — one Isaac process on the card. Everything goes to /data/halo/diag/pair3 (R27 is
# only the directory root for the shared wrappers; the paused training line is not touched).
#   setsid nohup bash /data/halo/ops/pair3_batch_gpu_a.sh > /data/halo/diag/pair3/logs/batch.log 2>&1 < /dev/null &
export R27=/data/halo/diag/pair3
D=/data/halo/diag/pair3; N=$D/npz; TAG=${GPU_A}
K=/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/2026-12-09_09-24-55_r27_main_s42/model_13400.pt
SHA=ed747dbac4cffb5ccfb50299cbb22072cf9deef30d7425e69cb1d3170707f91c
[ "$(sha256sum "$K" | cut -c1-64)" = "$SHA" ] || { echo "BATCH $TAG: checkpoint sha mismatch, not started"; exit 1; }
mkdir -p "$D/logs" "$D/tmp" "$D/video"
( while :; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ') apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr -d ' ' | tr '\n' ';')"; sleep 5; done ) > "$D/logs/gpu_$TAG.log" 2>&1 &
SAMPLER=$!
echo "BATCH-T0 $TAG $(date -Iseconds) ckpt sha $SHA video script sha $(sha256sum /data/halo/halo-repo/tracker/training/scripts/rsl_rl/r27_video.py | cut -c1-16)"
run() {                                           # NAME NPZ MODE [CKPT]: wait while somebody else holds the card
  local i out rc
  for i in $(seq 1 30); do
    out=$(bash /data/halo/ops/r27_video.sh "$1" "$2" "$3" "$4" 2>&1); rc=$?
    echo "$out" | grep -a "^VIDEO\|^Traceback\|Error\|video\] done" | cut -c1-300
    [ "$rc" -ne 3 ] && return "$rc"
    echo "WAIT $1: the card is taken by somebody else ($(date +%H:%M:%S))"; sleep 60
  done
  return 3
}
for k in 01 03 05 07 09; do
  for f in $N/labsofa_w${k}_*_pred.npz; do
    run "trk_w${k}_pred" "$f" tracker "$K"
    run "ref_w${k}_pred" "$f" reference ""
  done
  for f in $N/labsofa_w${k}_*_gt.npz; do run "trk_w${k}_gt" "$f" tracker "$K"; done
done
kill "$SAMPLER" 2>/dev/null
echo "BATCH-DONE $TAG $(date -Iseconds) recordings=$(ls "$D"/video/*.json 2>/dev/null | wc -l)"
