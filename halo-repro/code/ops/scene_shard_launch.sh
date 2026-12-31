#!/bin/bash
# One scene_gen shard of the official datagen pipeline (launch/run_stage.sh scene_gen single), detached, on a T4 host.
#   scene_shard_launch.sh SHARD LOG [more run_stage.sh arguments]
# The overrides go in as KEY=VALUE (run_stage.sh applies them again after the stage's env file, which sets the
# install paths itself): this machine keeps Blender, Infinigen and its env under /data/halo/opt because the system
# disk is 40 GB; and the generation pool's floor is 60 GB of free memory before it starts a scene, more than this
# machine's whole memory (31 GB), so with the default nothing is ever generated (2026-12-02, 17:04: the pool held
# for good at "MemAvailable 22GB"). Temporary files go to the data disk for the same reason.
cd /data/halo/halo-repo/datagen || exit 1
export HALO_S3_ROOT=/data/halo_scene_assets PIP_CACHE_DIR=/data/halo/opt/pip-cache TMPDIR=/data/halo/diag/scene_gen_tmp
mkdir -p "$TMPDIR"
SHARD=$1; LOG=$2; shift 2
setsid nohup bash launch/run_stage.sh scene_gen single --shard "$SHARD" --num-shards 300 LIGHT_GAIN=2.0 \
    BLENDER_DIR=/data/halo/opt/blender52 INFINIGEN_ROOT=/data/halo/opt/infinigen_src \
    INFINIGEN_ENV=/data/halo/opt/infinigen_env CONDA_DIR=/data/halo/opt/miniconda \
    GEN_MEM_FLOOR_GB="${GEN_MEM_FLOOR_GB:-16}" "$@" > "$LOG" 2>&1 < /dev/null &
echo "$(date -Iseconds) launched scene_gen shard $SHARD pid $! log $LOG"
