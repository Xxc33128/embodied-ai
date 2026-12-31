#!/bin/bash
# Pull a finished room from GPU-A and start its render in the container (host side of NPU-A, 2026-12-02).
#   SCENE_HTTP=http://<GPU-A>:<port> vla2_room_pull.sh SCENE GID_FILE [OUT_ROOT]
# The room lands under /data/halo/data/scenes/vla2/<SCENE> (asset/scan.obj, scan.mtl, tex, scene_analysis.json); the
# render, stitch and per-episode check are those of ops/vla2_render_scene.sh, under OUT_ROOT/<SCENE> (the test
# renders in /data/halo/diag/vla2/test). One render call per room, as the official stage does: the episodes go one
# after the other in that process (the driver keeps its per-episode scene files in the output directory, so two calls
# must not share it). No apostrophes in the code lines: the host bash reads the one inside "${VAR:?...}" as a quote.
: "${SCENE_HTTP:?base url of the read-only scene server on GPU-A}"; S=$1; LIST=$2; OUTR=${3:-/data/halo/diag/vla2/test}
B=/data/halo/data/scenes/vla2; EPR=${MOTION_ROOT:-/data/halo/data/motion/vla_sit5k}
mkdir -p $B $OUTR
if [ ! -s $B/$S/asset/scan.obj ] || [ ! -s $B/$S/scene_analysis.json ]; then
  curl -s -f -m 1800 -o $B/$S.tar.part $SCENE_HTTP/$S.tar && mv $B/$S.tar.part $B/$S.tar && tar -xf $B/$S.tar -C $B || { echo "PULL-FAILED $S"; exit 1; }
fi
echo "$(date -Iseconds) $S: $(ls $B/$S | tr '\n' ' ')"
echo "asset: $(ls $B/$S/asset | tr '\n' ' ') tex: $(ls $B/$S/asset/tex | wc -l) files, $(du -sh $B/$S/asset/tex | cut -f1)"
GIDS=$(grep -v -E "^\s*$" $LIST | tr "\n" " ")
docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_render_scene.sh $B/$S $OUTR $EPR $GIDS </dev/null >$OUTR/${S}_wrap.log 2>&1 &"
echo "$(date -Iseconds) render started: $S, $(wc -w <<< "$GIDS") motions, log $OUTR/${S}_wrap.log"
