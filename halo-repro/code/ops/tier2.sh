#!/bin/bash
cd /data/halo/halo-repo/tracker
exec /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Terrain-PreRL --headless --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs 64 --max_iterations 500 --load_checkpoint_path logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_09-39-17_labsofa_c500/model_399.pt --resume_optim True --run_name labsofa_c1000
