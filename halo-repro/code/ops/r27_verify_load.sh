#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27 (GPU-A): before the long run, read the training set exactly as the training will (same loader switches, same
# folders) and write the loader's report: number of clips, per-environment compatible clips, first-reset coverage,
# frame counts. One iteration of a throw-away run (run name r27_verify, not part of the real run).
#   r27_verify_load.sh [NUM_ENVS]        report: /data/halo/diag/r27/logs/motion_report_verify.json
. /data/halo/ops/r27_t4_env.sh
NENV=${1:-1024}; DATA=${DATA:-/data/halo/data/r27}
[ "$(r27_busy)" -eq 0 ] || { echo "VERIFY: GPU busy, not started"; exit 3; }
mkdir -p "$R27/logs" "$R27/tmp"; cd "$TRK" || exit 1
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_PIN_ENV_CLIP MOTION_START_SAMPLING
DIRS=$(for d in "$DATA"/train_p*; do [ -d "$d" ] && printf '%s ' "$d"; done)
T0=$(date +%s)
env MOTION_STORE=cpu OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp timeout 20m "$PY" training/scripts/rsl_rl/train.py --headless \
  --task Halo-MotionTracking-Robot_Terrain-PreRL --num_envs "$NENV" --max_iterations 1 --seed 42 --run_name r27_verify \
  --motion_data_folder $DIRS --motion-report "$R27/logs/motion_report_verify.json" > "$R27/logs/verify_load.log" 2>&1
RC=$?
echo "{\"host\": \"${GPU_A}\", \"kind\": \"verify\", \"t0\": $T0, \"t1\": $(date +%s), \"seconds\": $(( $(date +%s) - T0 )), \"rc\": $RC}" >> "$R27/logs/seconds.jsonl"
N_DISK=$(ls "$DATA"/train_p*/*.npz 2>/dev/null | wc -l)
"$PY" /data/halo/ops/r27_report_check.py "$R27/logs/motion_report_verify.json" "$N_DISK"
echo "VERIFY-DONE rc=$RC seconds=$(( $(date +%s) - T0 )) envs=$NENV"
exit $RC
