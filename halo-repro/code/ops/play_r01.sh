#!/bin/bash
cd /data/halo/halo-repo/tracker
D=/data/halo/diag/play_ab
run(){ VL=400 bash /data/halo/ops/play_eval.sh $1 $2 $3 ${4:+} ; }
# instrumented redo of the original A/B (default seed)
VL=400 bash /data/halo/ops/play_eval.sh model_0 1 $D/m0i.json
VL=400 bash /data/halo/ops/play_eval.sh model_99 1 $D/m99i.json
# three paired initial states: same seed -> same clip start frame + perturbations
for S in 1 2 3; do
  VL=400 /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed $S --checkpoint logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64/model_0.pt --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json $D/pair${S}_m0.json > $D/pair${S}_m0.log 2>&1
  VL=400 /data/envs/halo-tracker/bin/python training/scripts/rsl_rl/play.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --num_envs 1 --seed $S --checkpoint logs/rsl_rl/motion_tracking_scene_prerl/2026-11-19_14-49-07_labsofa_calib64/model_99.pt --motion_data_folder data/g1_processed/robot-terrain/labsofa --video_length 400 --eval_json $D/pair${S}_m99.json > $D/pair${S}_m99.log 2>&1
done
echo R01-PLAY-ALL-DONE
