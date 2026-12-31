#!/bin/bash
# After the overnight soak ends: its checks and throughput, then the 16-rank cross-node rehearsal (2026-12-04).
# Started detached with A5_ADDR in the environment (the address is never written to any file); waits for the soak
# driver's "soak done" line so NPU-A's cards do not idle between the soak and the rehearsal. If the soak dies
# without that line, or its checks fail, it exits without starting the rehearsal (the cards are left for diagnosis).
S=/data/halo/diag/vla2/sync5k
LOGS=$S/logs
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOGS/post_soak.log; }
PY(){ docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python "$@"; }
: "${A5_ADDR:?A5_ADDR is not set}"
log "post-soak chain up, waiting for the soak"
while :; do
  grep -a -q "soak done" $LOGS/soak_driver.log 2>/dev/null && { log "soak done seen"; break; }
  pgrep -f "[s]oak_driver" >/dev/null || { log "soak driver gone without soak done — rehearsal NOT started"; exit 2; }
  sleep 120
done
log "soak checks"
PY /data/halo/ops/sync5k_compare.py ranks $S/runs/d1000_8r_soak >> $LOGS/compare.log 2>&1
rc=$?; log "soak ranks rc=$rc"
PY /data/halo/ops/sync5k_compare.py epochs $S/runs/d1000_8r_soak --pool $S/prep/d1000/pool.json --seed 42 \
  --out $S/validation/soak_epochs_result.json >> $LOGS/compare.log 2>&1
rc2=$?; log "soak epochs rc=$rc2"
python3 - >> $LOGS/post_soak.log 2>&1 <<'PYP'
import json
rows = [json.loads(l) for l in open("/data/halo/diag/vla2/sync5k/runs/d1000_8r_soak/updates.jsonl")]
t = [max(r["time_s_by_rank"]) for r in rows]
w = [max(r["data_wait_s_by_rank"]) for r in rows]
print("soak updates %d | s/update mean %.1f last50 %.1f min %.1f max %.1f | data wait mean %.1f s" % (
    len(rows), sum(t)/len(t), sum(t[-50:])/50, min(t), max(t), sum(w)/len(w)))
PYP
[ $rc = 0 ] && [ $rc2 = 0 ] || { log "soak checks failed — rehearsal NOT started"; exit 3; }
log "starting the 16-rank rehearsal"
bash /data/halo/ops/sync5k_16r_rehearsal.sh >> $LOGS/rehearsal16.stdout.log 2>&1
log "rehearsal rc=$?"
