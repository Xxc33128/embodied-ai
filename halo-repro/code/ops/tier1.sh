#!/bin/bash
cd /data/halo/halo-repo/tracker
exec /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Terrain-PreRL --headless --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs 64 --max_iterations 400 --load_checkpoint_path logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64/model_99.pt --resume_optim True --run_name labsofa_c500
