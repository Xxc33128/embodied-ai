#!/bin/bash
cd /data/halo/halo-repo/tracker
export MOTION_PIN_START_FRAME=1
CK1=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
CK2=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_11-05-39_labsofa_c2000/model_999.pt
run(){ OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed 5 --checkpoint $1 --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json /data/halo/diag/play_ab/$2 > /data/halo/diag/play_ab/$2.log 2>&1 || { echo FAIL-$2; exit 1; } }
run $CK1 r13_c1000_terrain.json
run $CK2 r13_c2000_terrain.json
echo R13-TERRAIN-DONE
