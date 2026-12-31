#!/bin/bash
# Several ranks a card: the speed series (2026-12-08, on the node whose eight cards are free; inside its halo-npu
# container). One run of ops/sync5k_k_test.sh per layout, three updates on d1000 (the pages of the morning's test are
# still in the host's cache, so this is the warm regime), then a table. The job of this container must have been
# stopped first: the layouts take all eight cards. The user asked for 2, 3 and 4 ranks a card; 1 is the baseline.
#   bash sync5k_k_series.sh "1 8 40" "2 16 20" "3 24 20" "4 32 10"      entries are "K NRANKS ACCUM"; default that list
# Log: sync5k/logs/k_series.log
S=/data/halo/diag/vla2/sync5k
CODE=${SYNC5K_CODE:-$S/code_pp/generator}
LOG=$S/logs/k_series.log
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
[ $# -gt 0 ] || set -- "1 8 40" "2 16 20" "3 24 20" "4 32 10"
[ "$(docker exec halo-npu bash -c 'ps -eo args | grep -a -c "[t]rain_sync"')" = 0 ] || { log "train_sync runs in this container: stop it first"; exit 3; }
log "=== ranks-a-card speed series: $* (code $CODE)"
foreign(){ bash /data/halo/ops/sync5k_cards.sh none-of-this-run | awk '{print $1}'; }
for e in "$@"; do
  bash /data/halo/ops/sync5k_k_clean.sh | tee -a $LOG          # a test that timed out must not share the cards with the next
  f=$(foreign); [ "${f:-x}" = 0 ] || { log "another job holds $f card(s) of this node: the series stops here"; exit 3; }
  read -r k n a <<< "$e"
  bash /data/halo/ops/sync5k_k_test.sh "$k" "$n" "$a" "$(seq -s, 0 $((n / k - 1)))" "$CODE" 2>&1 | tee -a $LOG
done
log "=== series table (mean of the last two updates, slowest rank; samples/s over the job = global batch / that)"
python3 - "$S" "$@" <<'PY' 2>&1 | tee -a $LOG
import glob, json, os, sys
S = sys.argv[1]
for d in sorted(glob.glob(S + "/runs/k[0-9]_*x*"), key=os.path.getmtime):
    name = os.path.basename(d)
    try:
        rows = [json.loads(l) for l in open(d + "/updates.jsonl")]
    except FileNotFoundError:
        rows = []
    if not rows:
        continue
    last = [max(r["time_s_by_rank"]) for r in rows[-2:]]
    t = sum(last) / len(last)
    k, rest = name[1], name[3:]
    n, a = rest.split("x")
    verdict = ""
    p = S + "/validation/" + name + "_vs_reference.json"
    if os.path.isfile(p):
        c = json.load(open(p))["comparisons"][0]
        verdict = " | vs reference passed %s (micro loss %.1e, grad rel %.1e, param %.1e)" % (
            c["passed"], max(u.get("micro_loss_abs_max") or 0 for u in c["updates"]),
            max(u.get("grad", {}).get("rel") or 0 for u in c["updates"]), max(u.get("param", {}).get("abs_max") or 0 for u in c["updates"]))
    print("%-14s %s ranks a card: %5.1f s/update, %5.0f samples/s, data wait %2.0f%%%s" % (
        name, k, t, rows[-1]["global_batch"] / t, 100 * max(rows[-1]["data_wait_s_by_rank"]) / max(rows[-1]["time_s_by_rank"]), verdict))
PY
