#!/bin/bash
# Housekeeping for the scene shards' queue markers (2026-12-02).   scene_ready_gc.sh [SECONDS=60]
# gen_worker.py starts no new scene while the shard's queue holds GEN_MAX_READY (3) or more *.ready markers, and
# nothing in the official pipeline removes a marker: once three rooms of a shard are ready, the pool falls silent and
# the main loop waits for a marker that never comes (2026-12-02 21:46: both shards on GPU-A idle after their third
# room, GPU-B's shard 3 about to follow). A marker whose room has its _done marker is of no use to anybody; it is
# moved to queue_done/ here, once a minute. Start detached on each T4 host:
#   setsid nohup bash /data/halo/ops/scene_ready_gc.sh > /data/halo/diag/scene_ready_gc.log 2>&1 < /dev/null &
D=/data/halo/halo-repo/datagen/outputs/scene_gen_single
DONE=/data/halo_scene_assets/scenes/single/_done
step=${1:-60}
say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
say "ready-marker housekeeping started: every $step s"
while :; do
    for q in "$D"/shard_*/work/queue; do
        [ -d "$q" ] || continue
        for f in "$q"/*.ready; do
            [ -e "$f" ] || continue
            n=$(basename "$f" .ready)
            [ -e "$DONE/$n.json" ] || continue
            mkdir -p "$q/../queue_done"
            mv "$f" "$q/../queue_done/$n.ready.$(date +%H%M%S)" && say "moved aside the marker of a finished room: $(basename "$(dirname "$(dirname "$q")")") $n"
        done
    done
    sleep "$step"
done
