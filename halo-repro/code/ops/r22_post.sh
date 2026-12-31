#!/bin/bash
# R22 post-generation chain for one accepted episode, inside the halo-npu container, CPU only.
#   r22_post.sh GID EPISODE_DIR OUT_NAME     -> /data/halo/data/renders/OUT_NAME
# copy (the renderer takes a directory that holds this episode alone) -> MuJoCo render in room01
# -> stitch -> the formal loader. The render's seconds are reported on their own; they are not part
# of the 32 card-hour generation cap.
G=$1; EP=$2; NAME=$3
RR=/data/halo/data/motion/rr_$G
OUT=/data/halo/data/renders/$NAME
export MUJOCO_GL=osmesa CHECKPOINT_DIR=/tmp/kimodo_ckpt HALO_S3_ROOT=/data/halo/data HF_HOME=/data/halo/hf-cache LOCAL_CACHE=true
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset ASCEND_RT_VISIBLE_DEVICES
cd /data/halo/halo-repo/datagen || exit 1
[ -d "$OUT" ] && { echo "POST $G: $OUT already exists, not overwritten"; exit 1; }
mkdir -p "$RR"
rm -rf "$RR/episode_$G" && mkdir "$RR/episode_$G" && cp "$EP"/g1_qpos.npy "$EP"/meta.json "$EP"/episode_spec.json "$RR/episode_$G/" \
  && { [ ! -f "$EP/plan.npy" ] || cp "$EP/plan.npy" "$RR/episode_$G/"; }
[ -s "$RR/episode_$G/g1_qpos.npy" ] && cmp -s "$EP/g1_qpos.npy" "$RR/episode_$G/g1_qpos.npy" || { echo "POST $G: copy failed"; exit 1; }
echo "POST-START gid=$G $(date -Iseconds) copy ok"
T0=$(date +%s)
python render/render_episodes.py --backend mujoco --npy-dir "$RR" --scene-dir /data/halo/data/scenes/room01 --scene-key room01 \
  --output-dir "$OUT" </dev/null > "/data/halo/diag/r22/render_$G.log" 2>&1
RC=$?; T1=$(date +%s)
echo "RENDER gid=$G rc=$RC seconds=$((T1 - T0)) -> $OUT"
[ $RC -eq 0 ] || { tail -15 "/data/halo/diag/r22/render_$G.log"; exit 1; }
T0=$(date +%s)
python -m render.stitch --mode stitch --source-prefix "$OUT/dataset" </dev/null > "/data/halo/diag/r22/stitch_$G.log" 2>&1
RC=$?; T1=$(date +%s)
echo "STITCH gid=$G rc=$RC seconds=$((T1 - T0))"
[ $RC -eq 0 ] || { tail -15 "/data/halo/diag/r22/stitch_$G.log"; exit 1; }
T0=$(date +%s)
PYTHONPATH=/data/halo/halo-repo/generator /data/halo/envs/gen-venv/bin/python - "$OUT/dataset" "$G" <<'EOF' 2>&1 | grep -v "Warning\|warn\|^  "
import sys, time
sys.path.insert(0, "/data/halo/halo-repo/generator")
from data.dataset import MotionDataset
t0 = time.time()
ds = MotionDataset(data_dir=sys.argv[1], image_size=[224, 224], trajectory_length=150, cache_frames=True)
s = ds[0]
print(f"LOADER gid={sys.argv[2]} episodes={len(ds)} samples={len(ds)} first sample: episode {int(s['episode_idx'])} "
      f"frame {int(s['frame_idx'])} rgb {tuple(s['rgb'].shape)} trajectory {tuple(s['trajectory'].shape)} "
      f"language='{s['language']}' ({time.time() - t0:.0f}s)")
EOF
echo "LOADER gid=$G rc=${PIPESTATUS[0]} seconds=$(( $(date +%s) - T0 ))"
echo "POST-DONE gid=$G $(date -Iseconds)"
