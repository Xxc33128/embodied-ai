#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-B: second batch of comparison recordings (2026-12-09), all with model_13199 (iteration 13,200), one Isaac
# process per card. The four clips are the ones the latest weights follow worst on the development list (see
# ops/r27_rank_clips.py on dev_it13200): reference and tracker, close frame = the clip's seated end frame.
#   setsid nohup bash /data/halo/ops/r27_video_batch2_gpu_b.sh > /data/halo/diag/r27/logs/video_batch2_GPU-B.log 2>&1 < /dev/null &
# model_13199 here is the copy the worker fetched for the it13200 replay (sha 810feee0…), same weights as GPU-A's.
D=/data/halo/data/r27/dev; K=/data/halo/diag/r27/eval/ckpt_model_13199.pt
echo "BATCH2-T0 ${GPU_B} $(date -Iseconds)"
bash /data/halo/ops/r27_video.sh ref_204095 $D/labsofa_datagen_episode_204095.npz reference "" 330
bash /data/halo/ops/r27_video.sh n13199_204095 $D/labsofa_datagen_episode_204095.npz tracker $K 330
bash /data/halo/ops/r27_video.sh ref_206071 $D/labsofa_datagen_episode_206071.npz reference "" 307
bash /data/halo/ops/r27_video.sh n13199_206071 $D/labsofa_datagen_episode_206071.npz tracker $K 307
bash /data/halo/ops/r27_video.sh ref_205249 $D/labsofa_datagen_episode_205249.npz reference "" 385
bash /data/halo/ops/r27_video.sh n13199_205249 $D/labsofa_datagen_episode_205249.npz tracker $K 385
bash /data/halo/ops/r27_video.sh ref_204221 $D/labsofa_datagen_episode_204221.npz reference "" 413
bash /data/halo/ops/r27_video.sh n13199_204221 $D/labsofa_datagen_episode_204221.npz tracker $K 413
echo "BATCH2-DONE ${GPU_B} $(date -Iseconds)"
