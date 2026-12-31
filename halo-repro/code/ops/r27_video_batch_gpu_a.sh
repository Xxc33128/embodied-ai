#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-A: the comparison recordings of 2026-12-09, one after another (one Isaac process per card).
#   setsid nohup bash /data/halo/ops/r27_video_batch_gpu_a.sh > /data/halo/diag/r27/logs/video_batch_GPU-A.log 2>&1 < /dev/null &
# Left panel = the reference motion itself (--reference mode), right panel = the tracker; see ops/r27_video.sh.
# The 5th argument is the clip frame the close camera looks at: the seat by default, the place a tracker fails for
# the two clips on which model_4699 exits early (frames 84 and 313). The reference and the tracker of one clip must
# be given the same close frame.
D=/data/halo/data/r27/dev; K=/data/halo/diag/r27/share/ckpt
echo "BATCH-T0 ${GPU_A} $(date -Iseconds)"
bash /data/halo/ops/r27_video.sh ref_200010 $D/labsofa_datagen_episode_200010.npz reference
bash /data/halo/ops/r27_video.sh ref_200298 $D/labsofa_datagen_episode_200298.npz reference "" 70
bash /data/halo/ops/r27_video.sh ref_200246 $D/labsofa_datagen_episode_200246.npz reference
bash /data/halo/ops/r27_video.sh ref_200278 $D/labsofa_datagen_episode_200278.npz reference "" 300
bash /data/halo/ops/r27_video.sh trk4699_200010 $D/labsofa_datagen_episode_200010.npz tracker $K/model_4699.pt
echo "BATCH-DONE ${GPU_A} $(date -Iseconds)"
