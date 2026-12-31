#!/bin/bash
# R27, on GPU-A: replay the WHOLE development list (100 clips, half on each T4) for checkpoints that were never
# development-set candidates — the periodic saves between the replay boundaries (100-iteration spacing).
#   r27_extra_eval.sh ITER [ITER ...]            (run detached; JOB_BASE=5100 is the first job number for GPU-B)
# Checkpoint model_<ITER>.pt of the run is looked up in every run directory; records go to
# /data/halo/diag/r27/eval/dev_it<ITER+1>.json, one summary line per checkpoint on stdout.
. /data/halo/ops/r27_t4_env.sh
LOGS=$TRK/logs/rsl_rl/motion_tracking_scene_prerl; RUN=${RUN:-r27_main_s42}; DATA=${DATA:-/data/halo/data/r27}
N=${JOB_BASE:-5100}
echo "EXTRA-T0 $(date -Iseconds) iters=$* job_base=$N"
for IT in "$@"; do
  CK=$(ls "$LOGS"/*_"$RUN"/model_$IT.pt 2>/dev/null | head -1)
  [ -n "$CK" ] || { echo "EXTRA it=$IT: no checkpoint"; continue; }
  TAG=dev_it$((IT + 1))
  bash /data/halo/ops/r27_eval_run.sh "$CK" "$DATA/dev_list.txt" 100 "$TAG" "$N" > "$R27/logs/extra_$TAG.log" 2>&1
  RC=$?; N=$((N + 1))
  if [ -s "$R27/eval/$TAG.json" ]; then
    "$PY" - "$R27/eval/$TAG.json" "$IT" "$RC" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); s = r["summary"]
print(f"EXTRA it={sys.argv[2]} clips={s['clips']} sit_stable={s['sit_stable']} reached_sit_end={s['reached_sit_end']} "
      f"play_full={s['play_reached_clip_end']} strict={s['mean_strict_steps']} reward={s['mean_reward']} rc={sys.argv[3]}")
EOF
  else
    echo "EXTRA it=$IT: no merged record (rc=$RC)"; tail -n 3 "$R27/logs/extra_$TAG.log"
  fi
done
echo "EXTRA-DONE $(date -Iseconds)"
