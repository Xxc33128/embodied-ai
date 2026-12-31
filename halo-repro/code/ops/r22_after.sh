#!/bin/bash
# R22: what follows one finished id (host side of NPU-A). First the on-disk re-check of the written
# episode; then, if the generator accepted it and the re-check accepts it too, the post chain (copy,
# MuJoCo render, stitch, formal loader), detached, logging to /data/halo/diag/r22/post_<GID>.log.
#   r22_after.sh GID EPISODE_DIR [OUT_NAME]        -> /data/halo/data/renders/OUT_NAME (default r22_<GID>)
G=$1; EP=$2; NAME=${3:-r22_$G}
R22=/data/halo/diag/r22
# r22_env.sh is sourced for the generation imports; it changes directory, hence the absolute path
docker exec -w /data/halo/ops halo-npu bash -c "source /data/halo/ops/r22_env.sh 0 >/dev/null 2>&1; python /data/halo/ops/r22_recheck.py $G=$EP 2>&1 | grep -v Warning | cut -c1-400" | tee "$R22/after_$G.log"
OK=$(python3 -c "
import json, os
p = '$R22/recheck.json'
rows = [x for x in json.load(open(p)) if x['id'] == $G and x.get('present')] if os.path.isfile(p) else []
if not rows:
    raise SystemExit('missing')
r = rows[0]
print('yes' if r.get('generator_accepted') and r.get('recheck_passed') else 'no')" 2>/dev/null)
if [ -z "$OK" ]; then
  echo "AFTER $G: the re-check did not run to a result; nothing started" | tee -a "$R22/after_$G.log"
  exit 1
elif [ "$OK" = yes ]; then
  if [ -d "/data/halo/data/renders/$NAME" ]; then
    echo "AFTER $G: accepted by the generator and the re-check; $NAME already rendered" | tee -a "$R22/after_$G.log"
  else
    echo "AFTER $G: accepted by the generator and the re-check -> post chain to /data/halo/data/renders/$NAME" | tee -a "$R22/after_$G.log"
    docker exec -d halo-npu bash -c "bash /data/halo/ops/r22_post.sh $G $EP $NAME </dev/null >$R22/post_$G.log 2>&1"
  fi
else
  echo "AFTER $G: not rendered (generator accepted and re-check passed: $OK)" | tee -a "$R22/after_$G.log"
fi
