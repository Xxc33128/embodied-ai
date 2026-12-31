#!/bin/bash
cd /data/halo/halo-repo/tracker
CK=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
# arm A: control — original mixed-start distribution
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB
OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Terrain-PreRL --headless --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs 64 --max_iterations 400 --load_checkpoint_path $CK --resume_optim True --run_name r14_ctrl_mix > /data/halo/logs/r14_ctrl.log 2>&1 || { echo CTRL-FAIL; exit 1; }
echo CTRL-OK
# arm B: experiment — 25% of episode resets pinned to clip frame 0
export MOTION_PIN_START_PROB=0.25
OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Terrain-PreRL --headless --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs 64 --max_iterations 400 --load_checkpoint_path $CK --resume_optim True --run_name r14_exp_f0mix > /data/halo/logs/r14_exp.log 2>&1 || { echo EXP-FAIL; exit 1; }
echo R14-ARMS-DONE
