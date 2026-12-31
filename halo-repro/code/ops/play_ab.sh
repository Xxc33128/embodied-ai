#!/bin/bash
cd /data/halo/halo-repo/tracker
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64
for M in model_0 model_99; do
  echo "=== PLAY $M ==="
  OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 16 --checkpoint $CK/$M.pt --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 2>&1 | grep -aE "reward|episode|tracking|success|sit|fall|length|Play|Error" | tail -20
done
echo PLAY-AB-DONE
