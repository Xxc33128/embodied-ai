#!/bin/bash
# Pull a finished room from the second T4 host and start its render in the container (host side of NPU-A, 2026-12-02).
# That host is reached with NPU-A's own key for its subnet, so the room streams over ssh (tar through ssh); the
# first T4 host has no key from here and is served by ops/vla2_room_pull.sh instead.
#   SCENE_HOST=user@host vla2_room_pull2.sh SCENE GID_FILE [OUT_ROOT]
# The room is pulled only with its _done marker and lands under /data/halo/data/scenes/vla2/<SCENE>; the render,
# stitch and per-episode check are those of ops/vla2_render_scene.sh, under OUT_ROOT/<SCENE>.
: "${SCENE_HOST:?user at the second T4 host}"; S=$1; LIST=$2; OUTR=${3:-/data/halo/diag/vla2/test}
B=/data/halo/data/scenes/vla2; EPR=${MOTION_ROOT:-/data/halo/data/motion/vla_sit5k}; R=/data/halo_scene_assets/scenes/single
mkdir -p $B $OUTR
ssh -o BatchMode=yes -o ConnectTimeout=15 "$SCENE_HOST" "test -e $R/_done/$S.json" || { echo "NOT-DONE $S"; exit 1; }
if [ ! -s $B/$S/asset/scan.obj ] || [ ! -s $B/$S/scene_analysis.json ]; then
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$SCENE_HOST" "tar -cf - -C $R $S" | tar -xf - -C $B || { echo "PULL-FAILED $S"; exit 1; }
fi
echo "$(date -Iseconds) $S: $(ls $B/$S | tr '\n' ' ')"
echo "asset: $(ls $B/$S/asset | tr '\n' ' ') tex: $(ls $B/$S/asset/tex | wc -l) files, $(du -sh $B/$S/asset/tex | cut -f1)"
GIDS=$(grep -v -E "^\s*$" $LIST | tr "\n" " ")
docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_render_scene.sh $B/$S $OUTR $EPR $GIDS </dev/null >$OUTR/${S}_wrap.log 2>&1 &"
echo "$(date -Iseconds) render started: $S, $(wc -w <<< "$GIDS") motions, log $OUTR/${S}_wrap.log"
