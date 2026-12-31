#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Pairing test (2026-12-09), on GPU-A: the tracker's replays of windows 01 03 05 07 09 again with the robot's state written
# every step (the rollouts of the videos), one Isaac process on the card.
#   setsid nohup bash /data/halo/ops/pair3_states_batch_gpu_a.sh > /data/halo/diag/pair3/logs/states_batch.log 2>&1 < /dev/null &
export R27=/data/halo/diag/pair3
D=/data/halo/diag/pair3; N=$D/npz; K=/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/2026-12-09_09-24-55_r27_main_s42/model_13400.pt
[ "$(sha256sum "$K" | cut -c1-64)" = ed747dbac4cffb5ccfb50299cbb22072cf9deef30d7425e69cb1d3170707f91c ] || { echo "BATCH ${GPU_A}: checkpoint sha mismatch"; exit 1; }
( while :; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ') apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr -d ' ' | tr '\n' ';')"; sleep 5; done ) > "$D/logs/gpu_states_${GPU_A}.log" 2>&1 &
SAMPLER=$!
echo "BATCH-T0 ${GPU_A} $(date -Iseconds)"
for k in 01 03 05 07 09; do
  for arm in pred gt; do
    [ -e $D/states/st_w${k}_${arm}.npz ] && { echo "SKIP st_w${k}_${arm} (exists)"; continue; }
    for f in $N/labsofa_w${k}_*_${arm}.npz; do
      for i in $(seq 1 20); do
        out=$(bash /data/halo/ops/pair3_states.sh "st_w${k}_${arm}" "$f" "$K" 2>&1); rc=$?
        echo "$out" | grep -a "^STATES\|^TRACE\|Traceback\|Error" | cut -c1-300
        [ "$rc" -ne 3 ] && break
        echo "WAIT st_w${k}_${arm}: the card is taken by somebody else ($(date +%H:%M:%S))"; sleep 60
      done
    done
  done
done
kill "$SAMPLER" 2>/dev/null
echo "BATCH-DONE ${GPU_A} $(date -Iseconds) records=$(ls $D/states/*.npz 2>/dev/null | wc -l)"
