#!/bin/bash
cd /data/halo/halo-repo/tracker
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
export MOTION_PIN_START_FRAME=1
run(){ OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Only-PreRL-Play --num_envs 1 --seed 5 --checkpoint $CK --motion_data_folder $1 --video_length 400 --eval_json /data/halo/diag/play_ab/$2 > /data/halo/diag/play_ab/$2.log 2>&1 || { echo FAIL-$2; exit 1; } }
run data/g1_processed/robot_only/lafan_walk1 r11_c1000_lafan.json
run data/g1_processed/robot_only/ep10000_free r11_c1000_ep10000free.json
echo R11-CONTRAST-DONE
