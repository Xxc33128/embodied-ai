#!/bin/bash
# VLA data expansion, post chain of ONE generator-accepted episode (inside the halo-npu container, CPU only).
# The chain of R22 (ops/r22_post.sh) with the on-disk re-check in front: the formal gate once more on the file that
# was written -> MuJoCo render in room01 -> stitch -> the formal loader (which also extracts the frame tensors).
#   vla_post_one.sh GID
# Everything the chain needs to know later is in one line per step of $V/post/one_<GID>.log.
G=$1; V=/data/halo/diag/vla; EP=/data/halo/data/motion/vla_sit5k/episode_$G
RR=/data/halo/data/motion/vla_rr/rr_$G; OUT=/data/halo/data/renders/vla5k/ep_$G; L=$V/post
mkdir -p "$L"
log(){ echo "POST $G $(date +%s) $*" >> "$L/one_$G.log"; }
[ -s "$EP/meta.json" ] && [ -s "$EP/g1_qpos.npy" ] || { log "NO-EPISODE"; exit 1; }
[ -d "$OUT/dataset" ] && { log "ALREADY-RENDERED"; exit 0; }
T0=$(date +%s)
source /data/halo/ops/r22_env.sh 0 >/dev/null 2>&1            # imports and the production cwd for the re-check only
python /data/halo/ops/r22_recheck.py "$G=$EP" "--out=$L/recheck_$G.json" > "$L/recheck_$G.stdout" 2>&1; RC=$?
OK=$(python3 - "$L/recheck_$G.json" "$G" <<'PY'
import json, os, sys
p, g = sys.argv[1], int(sys.argv[2])
rows = [r for r in json.load(open(p)) if r.get("id") == g and r.get("present")] if os.path.isfile(p) else []
print("yes" if rows and rows[0].get("generator_accepted") and rows[0].get("recheck_passed") else "no")
PY
)
log "RECHECK rc=$RC seconds=$(( $(date +%s) - T0 )) ok=$OK $(grep -a -o 'blocking=\[[^]]*\]' "$L/recheck_$G.stdout" | tail -n 1 | cut -c1-140)"
[ "$OK" = yes ] || { log "RECHECK-FAILED not rendered"; exit 2; }
export MUJOCO_GL=osmesa LP_NUM_THREADS=${LP_NUM_THREADS:-2} CHECKPOINT_DIR=/tmp/kimodo_ckpt HALO_S3_ROOT=/data/halo/data
# one render is about one core; without these limits the numeric libraries of every worker start one thread per machine core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1                                        # OpenCV would otherwise start one thread per machine core
export HF_HOME=/data/halo/hf-cache LOCAL_CACHE=true PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset ASCEND_RT_VISIBLE_DEVICES
cd /data/halo/halo-repo/datagen || exit 1
mkdir -p "$RR" && rm -rf "$RR/episode_$G" && mkdir "$RR/episode_$G" \
  && cp "$EP/g1_qpos.npy" "$EP/meta.json" "$EP/episode_spec.json" "$RR/episode_$G/" \
  && { [ ! -f "$EP/plan.npy" ] || cp "$EP/plan.npy" "$RR/episode_$G/"; }
cmp -s "$EP/g1_qpos.npy" "$RR/episode_$G/g1_qpos.npy" || { log "COPY-FAILED"; exit 1; }
T0=$(date +%s)
python render/render_episodes.py --backend mujoco --npy-dir "$RR" --scene-dir /data/halo/data/scenes/room01 --scene-key room01 \
  --output-dir "$OUT" </dev/null > "$L/render_$G.log" 2>&1; RC=$?
log "RENDER rc=$RC seconds=$(( $(date +%s) - T0 ))"
[ "$RC" = 0 ] || { log "RENDER-FAILED"; tail -n 5 "$L/render_$G.log" | cut -c1-200 >> "$L/one_$G.log"; exit 1; }
T0=$(date +%s)
python -m render.stitch --mode stitch --source-prefix "$OUT/dataset" </dev/null > "$L/stitch_$G.log" 2>&1; RC=$?
log "STITCH rc=$RC seconds=$(( $(date +%s) - T0 ))"
[ "$RC" = 0 ] || { log "STITCH-FAILED"; exit 1; }
T0=$(date +%s)
PYTHONPATH=/data/halo/halo-repo/generator /data/halo/envs/gen-venv/bin/python - "$OUT/dataset" "$G" <<'EOF' 2>&1 | grep -v -E "Warning|warn|^  " | cut -c1-300 >> "$L/one_$G.log"
import sys, time
sys.path.insert(0, "/data/halo/halo-repo/generator")
from data.dataset import MotionDataset
t0 = time.time()
ds = MotionDataset(data_dir=sys.argv[1], image_size=[224, 224], trajectory_length=150, cache_frames=True)
s = ds[0]
print(f"POST {sys.argv[2]} {int(t0)} LOADER episodes={len(ds)} samples={len(ds)} rgb={tuple(s['rgb'].shape)} "
      f"traj={tuple(s['trajectory'].shape)} seconds={time.time() - t0:.0f}")
EOF
rm -rf "$RR"
log "POST-DONE"
