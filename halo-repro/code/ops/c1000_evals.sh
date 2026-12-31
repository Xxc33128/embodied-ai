#!/bin/bash
cd /data/halo/halo-repo/tracker
CK1000=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
D=/data/halo/diag/play_ab
run(){ # $1 out  $2 seed  $3 pin(1|0)
  if [ "$3" = "1" ]; then export MOTION_PIN_START_FRAME=1; else unset MOTION_PIN_START_FRAME; fi
  OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed $2 --checkpoint $CK1000 --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json $D/$1 > $D/$1.log 2>&1 || { echo FAIL-$1; exit 1; }
}
run c1000_f0.json 5 1
run c1000_p1_m99.json 1 0
run c1000_p2_m99.json 2 0
run c1000_p3_m99.json 3 0
echo C1000-EVALS-DONE
