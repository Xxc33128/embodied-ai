#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-B: the comparison recordings of 2026-12-09, one after another (one Isaac process per card).
#   setsid nohup bash /data/halo/ops/r27_video_batch_gpu_b.sh > /data/halo/diag/r27/logs/video_batch_GPU-B.log 2>&1 < /dev/null &
# Right panel only (the tracker); model_4699 and model_1699 were fetched from GPU-A's read-only share beforehand.
# Close frames as in ops/r27_video_batch_gpu_a.sh (frame 265: where model_1699 exits on ep_200010, at frame 279).
D=/data/halo/data/r27/dev; K=/data/halo/diag/r27/eval
echo "BATCH-T0 ${GPU_B} $(date -Iseconds)"
bash /data/halo/ops/r27_video.sh trk13199_200010 $D/labsofa_datagen_episode_200010.npz tracker $K/ckpt_model_13199.pt
bash /data/halo/ops/r27_video.sh trk4699_200298 $D/labsofa_datagen_episode_200298.npz tracker $K/ckpt_model_4699.pt 70
bash /data/halo/ops/r27_video.sh trk4699_200278 $D/labsofa_datagen_episode_200278.npz tracker $K/ckpt_model_4699.pt 300
bash /data/halo/ops/r27_video.sh trk4699_200246 $D/labsofa_datagen_episode_200246.npz tracker $K/ckpt_model_4699.pt
bash /data/halo/ops/r27_video.sh trk1699_200010 $D/labsofa_datagen_episode_200010.npz tracker $K/ckpt_model_1699.pt 265
echo "BATCH-DONE ${GPU_B} $(date -Iseconds)"
