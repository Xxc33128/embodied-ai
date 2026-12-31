#!/bin/bash
cd /data/halo/halo-repo/tracker
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64
M=$1; N=$2; OUT=$3
OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs $N --checkpoint $CK/$M.pt --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length ${VL:-400} --eval_json $OUT > ${OUT%.json}.log 2>&1
echo EXIT=$? >> ${OUT%.json}.log
