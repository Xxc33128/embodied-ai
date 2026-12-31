#!/bin/bash
# Second trajectory batch: the on-disk re-check (ops/r22_recheck.py, the formal motion gate once more on the saved
# g1_qpos.npy) for every episode the generator accepted, in 32 parallel processes (host side of NPU-A, 2026-12-02).
#   vla2_recheck.sh [NPARTS]       -> /data/halo/diag/vla2/recheck_b.json (one row per episode, like the first batch's)
V=/data/halo/diag/vla2/recheck_b; OUT=/data/halo/data/motion/vla_sit5k_b; NP=${1:-32}
mkdir -p $V
python3 - "$OUT" "$V/ids.txt" <<'PY'
import json, os, sys
out, path = sys.argv[1], sys.argv[2]
ids = []
for d in sorted(os.listdir(out)):
    p = os.path.join(out, d, "meta.json")
    if d.startswith("episode_") and os.path.isfile(p) and json.load(open(p)).get("final_gen_accepted"):
        ids.append(int(d[8:]))
open(path, "w").write("".join(f"{g}\n" for g in ids))
print("accepted episodes to re-check:", len(ids))
PY
split -n l/$NP -d -a 2 $V/ids.txt $V/part_
for f in $V/part_[0-9][0-9]; do
  ARGS=$(awk -v o="$OUT" '{printf "%d=%s/episode_%d ", $1, o, $1}' "$f")
  N=$(basename "$f" | cut -d_ -f2)
  docker exec halo-npu bash -c "source /data/halo/ops/r22_env.sh 0 >/dev/null 2>&1; python /data/halo/ops/r22_recheck.py $ARGS --out=$V/recheck_$N.json > $V/recheck_$N.stdout 2>&1" &
done
wait
python3 - "$V" "$V/../recheck_b.json" <<'PY'
import glob, json, sys
v, merged = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(f"{v}/recheck_*.json")):
    for r in json.load(open(f)):
        rows[r["id"]] = r
rows = [rows[k] for k in sorted(rows)]
json.dump(rows, open(merged, "w"), indent=1)
acc = sum(1 for r in rows if r.get("generator_accepted"))
ok = sum(1 for r in rows if r.get("generator_accepted") and r.get("recheck_passed"))
print(f"re-check: {len(rows)} rows, generator-accepted {acc}, re-check passed {ok} -> {merged}")
PY
