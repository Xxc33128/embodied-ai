#!/bin/bash
# Before a scene_gen shard is relaunched for its failed rooms (2026-12-02).   scene_shard_clean_ready.sh SHARD
# The shard's queue keeps a <room>.ready marker from the earlier run while the room's generated scene is gone
# (run_shard.sh deletes it when the room fails), and a relaunched shard trusts the marker, fails the room's prep at
# once and goes on without regenerating it. Such markers are moved aside here, so the generation pool makes the
# scene again. Only run it while the shard is not running.
K=$1
[ -n "$K" ] || { echo "usage: scene_shard_clean_ready.sh SHARD" >&2; exit 2; }
W=/data/halo/halo-repo/datagen/outputs/scene_gen_single/shard_$(printf '%03d' "$K")/work
D=/data/halo_scene_assets/scenes/single/_done
mkdir -p "$W/queue_stale"
for f in "$W"/queue/*.ready; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .ready)
    [ -s "$W/gen/$n/scene.blend" ] && continue
    [ -e "$D/$n.json" ] && continue
    mv "$f" "$W/queue_stale/$n.ready.$(date +%H%M%S)" && echo "stale marker moved aside: $n"
done
