#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): pull the training curves from GPU-A with ONE ssh connection and plot them. RSL-RL's multi-process
# mode writes TensorBoard only on rank 0, so GPU-B (rank 1) keeps nothing to pull (2026-12-02: its run directories
# hold the segment-end checkpoints only). Writes ops/r27_t4/curve/curves_GPU-A.json and reward_curve.png.
#   r27_curve_pull.sh [TRIES]   retries every 150 s while the connection is dropped; exit 0 when the plot is in.
W=$HALO_WORKSPACE
REPO="$W/halo-repo"
OUT="$REPO/ops/r27_t4/curve"
GLOB='/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/*_r27_main_s42'
mkdir -p "$OUT"
for i in $(seq 1 "${1:-4}"); do
  if ssh -o ConnectTimeout=30 -o BatchMode=yes "$GPU_A_SSH" \
       "/data/envs/halo-tracker/bin/python - '$GLOB' /data/halo/diag/r27/eval" \
       < "$REPO/ops/r27_reward_dump.py" > "$OUT/curves_${GPU_A}.json" 2> "$OUT/dump.err"; then
    if /usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["runs"]' "$OUT/curves_${GPU_A}.json" 2>/dev/null; then
      echo "$(date +%H:%M) ${GPU_A} curves pulled (try $i)"
      exec python3 "$REPO/ops/r27_plot_reward.py" "$OUT/curves_${GPU_A}.json"
    fi
    echo "$(date +%H:%M) ${GPU_A} answered but the dump has no runs (try $i)"; tail -3 "$OUT/dump.err"
  else
    echo "$(date +%H:%M) ${GPU_A} connection dropped (try $i)"
  fi
  [ "$i" -lt "${1:-4}" ] && sleep 150
done
exit 1
