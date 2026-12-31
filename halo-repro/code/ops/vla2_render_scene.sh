#!/bin/bash
# Re-render on baked Infinigen rooms (2026-12-02, on the user's instruction): existing motions in ONE room, inside
# the halo-npu container, CPU only. The environment and the three steps of ops/vla_post_one.sh (render -> stitch ->
# the formal loader, which extracts the frame tensors) with one render call per room, as the official stage does
# (the room is built once and every episode of the list is placed and rendered in that process), then a per-episode
# check.   vla2_render_scene.sh SCENE_DIR OUT_ROOT MOTION_ROOT GID [GID ...]
# Output under OUT_ROOT/<room>/: episodes/episode_<gid>/ (fpv, tpv, oak, meta), dataset/ (parquet, videos, specs,
# frames), logs/scene.log (one line per step), logs/render.log, logs/check.{log,json}.
S=$1; OUTR=$2; EPR=$3; shift 3
KEY=$(basename "$S"); OUT=$OUTR/$KEY; L=$OUT/logs; NPY=$OUT/_npy
mkdir -p "$L" "$NPY"
log(){ echo "SCENE $KEY $(date +%s) $*" >> "$L/scene.log"; }
[ -e $L/SCENE-DONE ] && { log "ALREADY-RENDERED"; exit 0; }
export MUJOCO_GL=osmesa LP_NUM_THREADS=${LP_NUM_THREADS:-2} CHECKPOINT_DIR=/tmp/kimodo_ckpt HALO_S3_ROOT=/data/halo/data
# one render is about one core; without these limits the numeric libraries of every worker start one thread per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1
export HF_HOME=/data/halo/hf-cache LOCAL_CACHE=true PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset ASCEND_RT_VISIBLE_DEVICES
cd /data/halo/halo-repo/datagen || exit 1
for G in "$@"; do E=$NPY/episode_$G; mkdir -p "$E"; cp "$EPR/episode_$G/g1_qpos.npy" "$EPR/episode_$G/meta.json" "$EPR/episode_$G/episode_spec.json" "$E/"; done
T0=$(date +%s)
python render/render_episodes.py --backend mujoco --npy-dir "$NPY" --scene-dir "$S" --scene-key "$KEY" --output-dir "$OUT" --render-batch vla2 </dev/null > "$L/render.log" 2>&1; RC=$?
log "RENDER rc=$RC seconds=$(( $(date +%s) - T0 )) episodes=$# fallbacks=$(grep -c "no path-free placement" "$L/render.log")"
[ "$RC" = 0 ] || { log "RENDER-FAILED"; tail -n 6 "$L/render.log" | cut -c1-200 >> "$L/scene.log"; exit 1; }
python -m render.stitch --mode stitch --source-prefix "$OUT/dataset" </dev/null > "$L/stitch.log" 2>&1; RC=$?
log "STITCH rc=$RC seconds=$(( $(date +%s) - T0 ))"
[ "$RC" = 0 ] || { log "STITCH-FAILED"; exit 1; }
PYTHONPATH=/data/halo/halo-repo/generator /data/halo/envs/gen-venv/bin/python /data/halo/ops/vla2_check.py "$OUT/dataset" "$EPR" "$@" </dev/null > "$L/check.log" 2>&1; RC=$?
log "CHECK rc=$RC seconds=$(( $(date +%s) - T0 )) $(grep -c -E "MISMATCH|LOAD-FAILED" "$L/check.log") unreadable $(grep -c FALLBACK "$L/check.log") fallback"
[ "$RC" = 0 ] || { log "CHECK-FAILED"; exit 1; }
log "SCENE-DONE"
