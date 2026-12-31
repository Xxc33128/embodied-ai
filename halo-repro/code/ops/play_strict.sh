#!/bin/bash
# strict: stop on first failure; validate each JSON before continuing
set -u
cd /data/halo/halo-repo/tracker
D=/data/halo/diag/play_ab
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64
run_one(){ # $1 model  $2 seed  $3 out.json  [$4=pin]
  M=$1; S=$2; OUT=$3
  PIN=${4:-}
  if [ "$PIN" = "pin" ]; then export MOTION_PIN_START_FRAME=1; else unset MOTION_PIN_START_FRAME; fi
  OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed $S --checkpoint $CK/$M.pt --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json $OUT > ${OUT%.json}.log 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then echo "FAIL $M seed=$S rc=$RC"; exit $RC; fi
  /data/envs/halo-tracker/bin/python - "$OUT" "$M" "$S" <<PYEOF
import json,sys
j=json.load(open(sys.argv[1]))
s=j["settled"]
assert sys.argv[2] in s["checkpoint"], s["checkpoint"]
assert j["scene"]["seed"]==int(sys.argv[3]), j["scene"]
assert len(j["records"])>0
print("OK", sys.argv[1], "seed", j["scene"]["seed"], "env_seed", j["scene"]["env_cfg_seed"], "frames_tracked", s["frames_tracked"], "terms", s["fired_terminations"])
PYEOF
  [ $? -eq 0 ] || { echo "VALIDATE-FAIL $OUT"; exit 9; }
}
"$@"
