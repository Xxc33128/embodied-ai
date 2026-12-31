#!/bin/bash
# R27: parity test of the replay tool (r27_eval.py) against the single-environment replay (play.py, the R25 judge
# setting): c1000 teacher, clip ep10000 from frame 0, one environment, no start perturbation. R25 measured on
# GPU-A with seed 5: Play exits at step 68 on ee_body_pos, 25 steps before the first training rule fires.
#   r27_parity.sh [SEED] [HOST TAG]        results in /data/halo/diag/r27/parity/
. /data/halo/ops/r27_t4_env.sh
SEED=${1:-5}
CK=$TRK/logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
NPZ=$TRK/data/g1_processed/robot-terrain/labsofa/labsofa_ep10000.npz
O=$R27/parity; mkdir -p "$O" "$R27/tmp"
cd "$TRK" || exit 1
unset MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_PIN_ENV_CLIP MOTION_PIN_START_FRAME
export OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp
[ -s "$CK" ] && [ -s "$NPZ" ] || { echo "parity: missing checkpoint or clip"; exit 1; }
echo "PARITY-T0 $(date -Iseconds) host=$(hostname) seed=$SEED ckpt_sha=$(sha256sum "$CK" | cut -c1-16) npz_sha=$(sha256sum "$NPZ" | cut -c1-16)"
T0=$(date +%s)
env MOTION_PIN_START_FRAME=1 timeout 12m "$PY" training/scripts/rsl_rl/play.py \
  --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed "$SEED" --headless \
  --checkpoint "$CK" --motion_data "$NPZ" --video_length 220 --eval_json "$O/play_s$SEED.json" > "$O/play_s$SEED.log" 2>&1
echo "PARITY-PLAY rc=$? seconds=$(( $(date +%s) - T0 ))"
T1=$(date +%s)
env MOTION_STORE=cpu timeout 12m "$PY" training/scripts/rsl_rl/r27_eval.py \
  --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed "$SEED" --headless \
  --checkpoint "$CK" --motion_data "$NPZ" --out "$O/eval_s$SEED.json" > "$O/eval_s$SEED.log" 2>&1
echo "PARITY-EVAL rc=$? seconds=$(( $(date +%s) - T1 ))"
echo "{\"host\": \"$(hostname)\", \"kind\": \"parity\", \"t0\": $T0, \"t1\": $(date +%s), \"seconds\": $(( $(date +%s) - T0 ))}" >> "$R27/logs/seconds.jsonl"
grep -a "\[eval\] settled\|Traceback\|Error" "$O/play_s$SEED.log" | cut -c1-400 | tail -n 2
grep -a "\[r27-eval\]\|Traceback\|Error" "$O/eval_s$SEED.log" | cut -c1-900 | tail -n 3
