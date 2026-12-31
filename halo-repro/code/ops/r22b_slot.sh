#!/bin/bash
# R22 second batch, one slot (inside the halo-npu container): every NSLOTS-th id of the pre-registered
# list, one after another, on one card. After each id: the on-disk re-check; when the generator and the
# re-check both accept, the post chain (copy, render, stitch, loader) is started detached.
#   r22b_slot.sh CARD SLOT NSLOTS OUT_DIR
CARD=$1; SLOT=$2; NSLOTS=$3; OUT=$4
source /data/halo/ops/r22_env.sh "$CARD" >/dev/null 2>&1 || exit 1     # for $R22 and the production cwd
LIST=/data/halo/diag/r22/batch2_ids.txt
i=0
for GID in $(cat "$LIST"); do
  if [ $(( i % NSLOTS )) -ne "$SLOT" ]; then i=$((i + 1)); continue; fi
  i=$((i + 1))
  SHARD=$(( GID / 1000 )); LOCAL=$(( GID % 1000 ))
  echo "SLOT $SLOT card $CARD -> $GID $(date -Iseconds)"
  bash /data/halo/ops/r22b_one.sh "$CARD" "$SHARD" "$LOCAL" "$OUT"
  EP="$OUT/episode_$GID"
  if [ -s "$EP/meta.json" ] && [ -s "$EP/g1_qpos.npy" ]; then
    RC="/data/halo/diag/r22/recheck_b2_$GID.json"
    python /data/halo/ops/r22_recheck.py "$GID=$EP" "--out=$RC" 2>&1 | grep -v Warning | cut -c1-300
    OK=$(python -c "
import json, sys
rows = [r for r in json.load(open(sys.argv[1])) if r.get('present')]
print('yes' if rows and rows[0].get('generator_accepted') and rows[0].get('recheck_passed') else 'no')" "$RC" 2>/dev/null)
    if [ "$OK" = yes ] && [ ! -d "/data/halo/data/renders/r22b_$GID" ]; then
      setsid nohup bash /data/halo/ops/r22_post.sh "$GID" "$EP" "r22b_$GID" </dev/null >"$R22/post_$GID.log" 2>&1 &
      echo "SLOT $SLOT: $GID accepted by the generator and the re-check -> post chain r22b_$GID"
    else
      echo "SLOT $SLOT: $GID not rendered (generator accepted and re-check passed: $OK)"
    fi
  else
    echo "SLOT $SLOT: $GID wrote no episode"
  fi
done
echo "SLOT $SLOT DONE card $CARD $(date -Iseconds)"
