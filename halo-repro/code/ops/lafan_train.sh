#!/bin/bash
cd /data/halo/halo-repo/tracker
exec /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Only-PreRL --headless --motion_data_folder data/g1_processed/robot_only/lafan_walk --num_envs 64 --max_iterations 400 --run_name lafan_walk_calib64
