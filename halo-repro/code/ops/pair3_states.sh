#!/bin/bash
# Pairing test (2026-12-09), on a T4 host: ONE tracker replay with the robot's whole state written every step (the
# rollout of the videos, without a video of its own). Everything goes to $R27/states (R27 = /data/halo/diag/pair3).
#   bash /data/halo/ops/pair3_states.sh NAME CLIP_NPZ CHECKPOINT
# Not started while another process holds the card; an existing record is not overwritten.
. /data/halo/ops/r27_t4_env.sh
NAME=$1; CLIP=$2; CKPT=$3
S=$R27/states; LOG=$R27/logs/states_$NAME.log
{ [ -s "$CLIP" ] && [ -s "$CKPT" ]; } || { echo "STATES $NAME: no clip $CLIP or checkpoint $CKPT"; exit 1; }
[ -e "$S/$NAME.npz" ] && { echo "STATES $NAME: $S/$NAME.npz exists already, not overwritten"; exit 1; }
[ "$(r27_busy)" -eq 0 ] || { echo "STATES $NAME: $(r27_busy) other process(es) on the GPU of $(hostname), not started"; exit 3; }
mkdir -p "$S" "$R27/tmp" "$R27/logs"
cd "$TRK" || exit 1
H=$(hostname); T0=$(date +%s)
echo "STATES-T0 $NAME $(date -Iseconds) host=$H clip=$(basename "$CLIP") ckpt=$(basename "$CKPT") ckpt_sha=$(sha256sum "$CKPT" | cut -c1-16) script_sha=$(sha256sum training/scripts/rsl_rl/pair3_states.py | cut -c1-16)"
timeout 8m env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp MOTION_STORE=cpu "$PY" training/scripts/rsl_rl/pair3_states.py \
  --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless --enable_cameras --motion_data "$CLIP" --checkpoint "$CKPT" \
  --out "$S/$NAME" --seed 7 > "$LOG" 2>&1
RC=$?
# The simulator app can swallow a Python exit code: a run counts as made when both files are there and complete.
if [ -s "$S/$NAME.npz" ] && [ -s "$S/$NAME.json" ] && "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("states", 0) > 0 else 1)' "$S/$NAME.json" 2>/dev/null; then
  [ "$RC" = 0 ] || echo "STATES $NAME: complete, but the process ended with rc=$RC"
  RC=0
else
  echo "STATES $NAME: incomplete"; RC=${RC/#0/1}
fi
T1=$(date +%s)
echo "{\"host\": \"$H\", \"kind\": \"states\", \"name\": \"$NAME\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC}" >> "$R27/logs/seconds.jsonl"
echo "STATES-DONE $NAME host=$H rc=$RC seconds=$((T1 - T0))"
grep -a "^\[states\]\|Traceback\|Error" "$LOG" | cut -c1-300 | tail -n 5
exit $RC
