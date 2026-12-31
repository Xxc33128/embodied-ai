#!/bin/bash
cd /data/halo/halo-repo/tracker
exec /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Terrain-PreRL --headless --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs 64 --max_iterations 1000 --load_checkpoint_path logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt --resume_optim True --run_name labsofa_c2000
