#!/bin/bash
# Third trajectory batch: the on-disk re-check (ops/r22_recheck.py, the formal motion gate once more on the saved
# g1_qpos.npy) for the accepted episodes listed in IDS_FILE, in NPARTS parallel processes in the container (CPU only).
#   vla3_recheck.sh OUT_ROOT IDS_FILE WORK_DIR [NPARTS=32]      -> WORK_DIR/recheck.json (one row per episode)
# The form is ops/vla2_recheck.sh's with the episode root, the ids and the working directory as arguments.
set -u
OUT=$1; IDS=$2; V=$3; NP=${4:-32}
mkdir -p $V; rm -f $V/recheck_*.json $V/part_[0-9][0-9]
split -n l/$NP -d -a 2 $IDS $V/part_
for f in $V/part_[0-9][0-9]; do
  ARGS=$(awk -v o="$OUT" '{printf "%d=%s/episode_%d ", $1, o, $1}' "$f")
  N=$(basename "$f" | cut -d_ -f2)
  docker exec halo-npu bash -c "source /data/halo/ops/r22_env.sh 0 >/dev/null 2>&1; python /data/halo/ops/r22_recheck.py $ARGS --out=$V/recheck_$N.json > $V/recheck_$N.stdout 2>&1" &
done
wait
python3 - "$V" <<'PY'
import glob, json, sys
v = sys.argv[1]
rows = {}
for f in sorted(glob.glob(f"{v}/recheck_*.json")):
    try:
        for r in json.load(open(f)):
            rows[r["id"]] = r
    except ValueError as ex:
        print(f"{f} not read: {ex!r}")
rows = [rows[k] for k in sorted(rows)]
json.dump(rows, open(f"{v}/recheck.json", "w"), indent=1)
acc = sum(1 for r in rows if r.get("generator_accepted"))
ok = sum(1 for r in rows if r.get("generator_accepted") and r.get("recheck_passed"))
print(f"re-check: {len(rows)} rows, generator-accepted {acc}, re-check passed {ok} -> {v}/recheck.json")
PY
