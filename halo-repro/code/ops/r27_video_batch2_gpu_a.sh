#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-A: second batch of comparison recordings (2026-12-09, user: “最新权重的视频再多录几条 成功失败都可以”),
# all with the latest replayed checkpoint model_13199 (iteration 13,200); one Isaac process per card.
#   setsid nohup bash /data/halo/ops/r27_video_batch2_gpu_a.sh > /data/halo/diag/r27/logs/video_batch2_GPU-A.log 2>&1 < /dev/null &
# The first four clips are the ones model_4699 failed on in the first batch (videos 03-05 and ep_200278): their reference
# recordings already exist here with the close frame given below, so only the tracker is recorded, same cameras.
# The last two are new clips: reference and tracker, close frame = the clip's seated end frame.
D=/data/halo/data/r27/dev; K=/data/halo/diag/r27/share/ckpt/model_13199.pt
echo "BATCH2-T0 ${GPU_A} $(date -Iseconds)"
bash /data/halo/ops/r27_video.sh n13199_200298 $D/labsofa_datagen_episode_200298.npz tracker $K 70
bash /data/halo/ops/r27_video.sh n13199_200278 $D/labsofa_datagen_episode_200278.npz tracker $K 300
bash /data/halo/ops/r27_video.sh n13199_205025 $D/labsofa_datagen_episode_205025.npz tracker $K 332
bash /data/halo/ops/r27_video.sh n13199_200246 $D/labsofa_datagen_episode_200246.npz tracker $K 343
bash /data/halo/ops/r27_video.sh ref_201194 $D/labsofa_datagen_episode_201194.npz reference "" 310
bash /data/halo/ops/r27_video.sh n13199_201194 $D/labsofa_datagen_episode_201194.npz tracker $K 310
bash /data/halo/ops/r27_video.sh ref_203281 $D/labsofa_datagen_episode_203281.npz reference "" 383
bash /data/halo/ops/r27_video.sh n13199_203281 $D/labsofa_datagen_episode_203281.npz tracker $K 383
echo "BATCH2-DONE ${GPU_A} $(date -Iseconds)"
