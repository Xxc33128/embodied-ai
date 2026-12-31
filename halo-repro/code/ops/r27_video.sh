#!/bin/bash
# R27, on a T4 host (GPU-A or GPU-B): ONE recording with tracker/training/scripts/rsl_rl/r27_video.py.
#   r27_video.sh OUT_NAME CLIP_NPZ MODE [CHECKPOINT]        MODE = reference | tracker
# Writes /data/halo/diag/r27/video/OUT_NAME.mp4 and OUT_NAME.json; the T4 seconds go to logs/seconds.jsonl.
# Not started while another process holds the card; an existing recording is not overwritten.
. /data/halo/ops/r27_t4_env.sh
NAME=$1; CLIP=$2; MODE=$3; CKPT=${4:-}; CLOSE=${5:-}
V=$R27/video; LOG=$R27/logs/video_$NAME.log
[ -s "$CLIP" ] || { echo "VIDEO $NAME: no clip $CLIP"; exit 1; }
for s in .mp4 _close.mp4 .json; do
  [ -e "$V/$NAME$s" ] && { echo "VIDEO $NAME: $V/$NAME$s exists already, not overwritten"; exit 1; }
done
[ "$(r27_busy)" -eq 0 ] || { echo "VIDEO $NAME: $(r27_busy) other process(es) on the GPU of $(hostname), not started"; exit 3; }
mkdir -p "$V" "$R27/tmp"
ARGS=(--task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless --enable_cameras
      --motion_data "$CLIP" --out "$V/$NAME" --seed 7 --phases /data/halo/data/r27/phases.json)
if [ "$MODE" = reference ]; then
  ARGS+=(--reference)
else
  [ -s "$CKPT" ] || { echo "VIDEO $NAME: no checkpoint $CKPT"; exit 1; }
  ARGS+=(--checkpoint "$CKPT")
fi
[ -n "$CLOSE" ] && ARGS+=(--close_frame "$CLOSE")
cd "$TRK" || exit 1
H=$(hostname); T0=$(date +%s)
echo "VIDEO-T0 $NAME $(date -Iseconds) host=$H mode=$MODE clip=$(basename "$CLIP") ckpt=${CKPT:+$(basename "$CKPT")} video_sha=$(sha256sum training/scripts/rsl_rl/r27_video.py | cut -c1-16)"
timeout 8m env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp MOTION_STORE=cpu "$PY" training/scripts/rsl_rl/r27_video.py "${ARGS[@]}" > "$LOG" 2>&1
RC=$?
# The simulator app can swallow a Python exit code, and it can also hold the process after the work is done: a
# recording counts as made when both files exist and the record says ffmpeg finished, whatever the exit code says.
if [ -s "$V/$NAME.json" ] && [ -s "$V/$NAME.mp4" ] && [ -s "$V/${NAME}_close.mp4" ] && "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("ffmpeg_rc") == 0 else 1)' "$V/$NAME.json" 2>/dev/null; then
  [ "$RC" = 0 ] || echo "VIDEO $NAME: recording complete, but the process ended with rc=$RC"
  RC=0
else
  echo "VIDEO $NAME: recording incomplete (json $( [ -s "$V/$NAME.json" ] && echo ok || echo missing ), mp4 $( [ -s "$V/$NAME.mp4" ] && echo ok || echo missing ), close $( [ -s "$V/${NAME}_close.mp4" ] && echo ok || echo missing ))"; RC=${RC/#0/1}
fi
T1=$(date +%s)
echo "{\"host\": \"$H\", \"kind\": \"video\", \"name\": \"$NAME\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC}" >> "$R27/logs/seconds.jsonl"
echo "VIDEO-DONE $NAME host=$H rc=$RC seconds=$((T1 - T0))"
grep -a "^\[video\]\|Traceback\|Error" "$LOG" | cut -c1-300 | tail -n 6
exit $RC
