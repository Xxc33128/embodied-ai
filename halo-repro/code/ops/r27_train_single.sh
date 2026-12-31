#!/bin/bash
# R27: GPU-A alone, ONE training segment (the driver uses it for a segment while GPU-B does not answer). Same
# interface as r27_ddp_node.sh without the node and master arguments.
#   R27_RESUME="LOAD_RUN CHECKPOINT" r27_train_single.sh ITERS NUM_ENVS SEED RUN_NAME [TRAIN_ARGS...]
. /data/halo/ops/r27_t4_env.sh
ITERS=$1; NENV=$2; SEED=$3; RUN=$4; shift 4
for i in $(seq 1 24); do        # after a killed process the card takes a few seconds to let go; wait for it
  [ "$(r27_busy)" -eq 0 ] && [ "$(r27_free_mb)" -gt 14000 ] && break; sleep 5
done
[ "$(r27_busy)" -eq 0 ] || { echo "SINGLE: GPU busy ($(r27_busy) compute apps), not started"; exit 3; }
cd "$TRK" || exit 1
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_PIN_ENV_CLIP MOTION_START_SAMPLING
export MOTION_STORE=cpu OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp
mkdir -p "$R27/tmp" "$R27/logs"
LOG=$R27/logs/single_$(date +%m%d_%H%M%S)_$RUN.log
RESUME=()
if [ -n "${R27_RESUME:-}" ]; then read -r LR CKPT <<< "$R27_RESUME"; RESUME=(--resume --load_run "$LR" --checkpoint "$CKPT"); fi
TMO=$(( ITERS * 60 + 1800 ))
H=$(hostname); T0=$(date +%s)
echo "SINGLE-T0 $(date -Iseconds) host=$H iters=$ITERS envs=$NENV seed=$SEED run=$RUN resume=${R27_RESUME:-none} timeout=$TMO args=$*"
timeout -s INT --kill-after=120 "$TMO" "$PY" training/scripts/rsl_rl/train.py --headless \
  --task Halo-MotionTracking-Robot_Terrain-PreRL --num_envs "$NENV" --max_iterations "$ITERS" --seed "$SEED" \
  --run_name "$RUN" "${RESUME[@]}" "$@" > "$LOG" 2>&1 &
PID=$!
PEAK=$(r27_monitor "$PID" "$LOG.mon" | tail -n 1)
wait "$PID"; RC=$?
T1=$(date +%s)
RUNDIR=$(ls -dt logs/rsl_rl/motion_tracking_scene_prerl/*_"$RUN" 2>/dev/null | head -1)
echo "SINGLE-DONE $(date -Iseconds) host=$H rc=$RC seconds=$((T1 - T0)) peak_mb=$PEAK run=$RUNDIR ckpts=$(ls "$RUNDIR"/model_*.pt 2>/dev/null | xargs -n1 basename 2>/dev/null | sort -V | tail -n 3 | tr '\n' ' ')"
echo "{\"host\": \"$H\", \"kind\": \"train_single\", \"run\": \"$RUN\", \"iters\": $ITERS, \"num_envs\": $NENV, \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"peak_mb\": \"$PEAK\", \"rc\": $RC}" >> "$R27/logs/seconds.jsonl"
grep -a "Traceback\|Error\]\|Learning iteration" "$LOG" | cut -c1-260 | tail -n 5
exit $RC
