#!/bin/bash
# R23 step B (GPU-A): ONE replay arm of one window.
#   r23_play.sh NAME NPZ STEPS
# The c1000 Terrain teacher, one environment, Isaac seed 5, the start pinned to the clip's frame 0,
# the outer step cap set to the NPZ's own frame count. The output JSON must not exist yet.
NAME=$1; NPZ=$2; STEPS=$3
R=/data/halo/diag/r23
CK=/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
OUT=$R/play_v1/$NAME.json
LOG=$R/logs/play_$NAME.log
[ -s "$OUT" ] && { echo "PLAY $NAME: $OUT exists already, not overwritten"; exit 1; }
[ -s "$NPZ" ] || { echo "PLAY $NAME: no NPZ $NPZ"; exit 1; }
# the T4 is shared: if somebody else's process is on it, stop here (nothing started)
OTHERS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l)
[ "$OTHERS" -eq 0 ] || { echo "PLAY $NAME: $OTHERS other process(es) on the GPU, not started"; exit 3; }
[ "$(sha256sum "$CK" | cut -c1-64)" = "9a42778a0563a316c86a8d40fe25ce79596197652e25d9d5223c0f2239beff90" ] || { echo "PLAY $NAME: teacher SHA mismatch"; exit 1; }
mkdir -p "$R/play_v1" "$R/logs"
cd /data/halo/halo-repo/tracker || exit 1
unset MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_RESAMPLE_STATS
export MOTION_PIN_START_FRAME=1
T0=$(date +%s); echo "PLAY-T0 $NAME $(date -Iseconds) steps=$STEPS npz_sha=$(sha256sum "$NPZ" | cut -c1-16) play_sha=$(sha256sum training/scripts/rsl_rl/play.py | cut -c1-16)"
timeout 12m env OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py \
  --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed 5 --headless \
  --checkpoint "$CK" --motion_data "$NPZ" --video_length "$STEPS" --eval_json "$OUT" > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
echo "PLAY-DONE $NAME rc=$RC seconds=$((T1 - T0))"
grep -a "\[eval\] settled\|SceneMotionLoader\]\|MotionCommandObjectTerrain\]\|Motion data\|Traceback\|Error\|ERROR" "$LOG" | cut -c1-420 | tail -8
exit $RC
