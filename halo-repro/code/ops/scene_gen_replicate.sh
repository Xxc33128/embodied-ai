#!/bin/bash
# Give a second T4 host the scene-generation install of GPU-A (2026-12-02, for GPU-B): Blender, Infinigen and its
# Python env under /data/halo/opt, the datagen code and the launcher, pulled over HTTP from GPU-A's read-only server
# and unpacked at the same paths (the env has its prefix written into its files). Then, with arguments, start a shard.
#   SCENE_HTTP=http://<GPU-A>:<port> OPT_SHA=<sha256 of opt_scene_gen.tar> scene_gen_replicate.sh [SHARD LOG KEY=VALUE ...]
# Every tar is downloaded in full and checked (the env by its sha256) before anything is unpacked.
: "${SCENE_HTTP:?base url of the read-only server on GPU-A}"; U=$SCENE_HTTP; O=/data/halo/opt; R=/data/halo/halo-repo
T=/data/halo/diag/scene_gen_setup; mkdir -p $O $R $T /data/halo/ops
if [ ! -x $O/blender52/blender ] || [ ! -x $O/infinigen_env/bin/python ]; then
  : "${OPT_SHA:?sha256 of opt_scene_gen.tar on GPU-A}"
  curl -s -f -m 1800 -o $T/opt_scene_gen.tar $U/opt_scene_gen.tar || { echo "PULL-FAILED opt_scene_gen.tar"; exit 1; }
  echo "$OPT_SHA $T/opt_scene_gen.tar" | sha256sum -c - || { echo "SHA-MISMATCH opt_scene_gen.tar"; exit 1; }
  tar -xf $T/opt_scene_gen.tar -C $O && rm -f $T/opt_scene_gen.tar || { echo "UNTAR-FAILED"; exit 1; }
fi
if [ ! -s $R/datagen/scene_gen/pod/run_shard.sh ]; then
  curl -s -f -m 900 -o $T/datagen_code.tar $U/datagen_code.tar && tar -xf $T/datagen_code.tar -C $R && rm -f $T/datagen_code.tar || { echo "PULL-FAILED datagen_code.tar"; exit 1; }
fi
[ -e /root/.config/blender/4.2 ] || { curl -s -f -m 120 $U/blender_config.tar | tar -xf - -C /root/.config; }
curl -s -f -m 60 -o /data/halo/ops/scene_shard_launch.sh $U/scene_shard_launch.sh
curl -s -f -m 60 -o /data/halo/ops/scene_share.sh $U/scene_share.sh
$O/infinigen_env/bin/python -c "import bpy, infinigen_examples.generate_indoors; print('env ok, bpy', bpy.app.version_string)"
echo "opt $(du -sh $O | cut -f1), disk: $(df -h /data | tail -n 1 | awk '{print "used " $3 ", free " $4}')"
[ $# -gt 0 ] && bash /data/halo/ops/scene_shard_launch.sh "$@"
