#!/bin/bash
cd /data/halo/halo-repo/tracker
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
unset MOTION_PIN_START_FRAME
run(){ export MOTION_PIN_START_FRAME_IDX=$3; OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Only-PreRL-Play --num_envs 1 --seed 5 --checkpoint $CK --motion_data_folder $1 --video_length 150 --eval_json /data/halo/diag/play_ab/$2 > /data/halo/diag/play_ab/$2.log 2>&1 || { echo FAIL-$2; exit 1; } }
run data/g1_processed/robot_only/lafan_walk1 r12_c1000_lafan172.json 172
run data/g1_processed/robot_only/ep10000_free r12_c1000_ep10000f2.json 2
echo R12-PAIR-DONE
