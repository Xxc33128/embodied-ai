#!/bin/bash
cd /data/halo/halo-repo/tracker
CTRL=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-23_10-05-23_r14_ctrl_mix/model_399.pt
EXP=logs/rsl_rl/motion_tracking_scene_prerl/2026-11-23_10-32-06_r14_exp_f0mix/model_399.pt
run(){ if [ "$3" = "1" ]; then export MOTION_PIN_START_FRAME=1; unset MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB; else unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB; fi
  OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed $2 --checkpoint $1 --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json /data/halo/diag/play_ab/$4 > /data/halo/diag/play_ab/$4.log 2>&1 || { echo FAIL-$4; exit 1; } }
run $CTRL 5 1 r14_ctrl_f0.json
run $CTRL 1 0 r14_ctrl_p1.json
run $CTRL 3 0 r14_ctrl_p3.json
run $CTRL 2 0 r14_ctrl_p2.json
run $EXP 5 1 r14_exp_f0.json
run $EXP 1 0 r14_exp_p1.json
run $EXP 3 0 r14_exp_p3.json
run $EXP 2 0 r14_exp_p2.json
echo R14-EVALS-DONE
