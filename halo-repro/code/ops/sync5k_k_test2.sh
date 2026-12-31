#!/bin/bash
# Several ranks a card: the speed and the numerics of one layout, beside the series (2026-12-08; on the node whose cards
# are used, inside its halo-npu container). The same measurement as ops/sync5k_k_test.sh under another name, so that
# the series' runs and verdicts stay as they are: SYNC5K_TEST_TAG is required and ends the run's name
# (runs/k<K>_<N>x<A><TAG>, validation/k<K>_<N>x<A><TAG>_vs_reference.json); ops/sync5k_k_best.py skips such runs.
#   SYNC5K_TEST_TAG=b bash sync5k_k_test2.sh K NRANKS ACCUM [CARDS] [CODE_DIR] [UPDATES]
# e.g. SYNC5K_TEST_TAG=h bash sync5k_k_test2.sh 4 32 10 0,1,2,3,4,5,6,7 /data/halo/diag/vla2/sync5k/code_pp2/generator
# for another code tree (the HCCL-among-the-cards'-first-ranks variant, 2026-12-08 afternoon).
#
# Several ranks a card: the speed and the numerics of one layout (2026-12-08; on the node whose cards are used, inside
# its halo-npu container). One run on d1000 of three updates with the kept gradients and weights, its time per update,
# npu-smi sampled while it runs, and — when the global batch is 5120 — the comparison with the single-process reference
# runs/ho_ref (ops/sync5k_compare.py joint at the registered tolerances; ho_ref is five updates at a constant 1e-3,
# ops/sync5k_handover_test.sh).
#   bash sync5k_k_test.sh K NRANKS ACCUM [CARDS] [CODE_DIR] [UPDATES]
#     K ranks a card, NRANKS processes, ACCUM micro-batches a rank; CARDS defaults to 0 .. NRANKS/K - 1, CODE_DIR to the
#     job's tree. e.g.  1 8 40  (8 x 40),  2 16 20  (16 x 20 on eight cards),  3 24 20  (a throughput probe only: 24 x 20
#     is not 5120 and is not compared),  4 32 10  (32 x 10). A second master port, so it can run beside a job of this
#     container (the probe 2 4 80 0,1 on two cards of a running job measures the numerics, not the speed).
# Output: runs/k<K>_<NRANKS>x<ACCUM>/, logs/k<K>_<NRANKS>x<ACCUM>.log and .smi, validation/k<K>_<NRANKS>x<ACCUM>_vs_reference.json
S=/data/halo/diag/vla2/sync5k
K=$1; N=$2; A=$3; CARDS=${4:-$(seq -s, 0 $((N / K - 1)))}; CODE=${5:-$S/code/generator}; UPD=${6:-3}
TAG=${SYNC5K_TEST_TAG:?set a tag -- one letter -- or this script replaces the runs of the series}
NAME=k${K}_${N}x${A}${TAG}
RUN=$S/runs/$NAME
LOG=$S/logs/$NAME.log
PORT=${SYNC5K_TEST_PORT:-$((29701 + 10 * K))}
PLAN='[{"from":1,"until":5,"type":"constant","start":0.001,"end":0.001}]'
log(){ echo "[$(date +%H:%M:%S)] $*"; }
alive(){ docker exec halo-npu bash -c "ps -eo args | grep -a -c '[t]rain_sync.py.*runs/$NAME'" 2>/dev/null; }
[ -e $RUN ] && { mkdir -p $S/runs/_to_delete; mv $RUN $S/runs/_to_delete/${NAME}_$(date +%Y%m%d_%H%M%S); }
mkdir -p $RUN; : > $S/logs/$NAME.smi
docker exec -d -w $CODE -e ASCEND_RT_VISIBLE_DEVICES=$CARDS -e PYTHONPATH=$CODE -e SYNC5K_RANKS_PER_CARD=$K \
  -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 \
  -e GLOO_SOCKET_IFNAME=lo \
  halo-npu /bin/bash -c "/data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=$N \
    --master_addr=127.0.0.1 --master_port=$PORT --max_restarts=0 $CODE/scripts/train_sync.py --config $S/cfg/d1000_sync.yaml \
    --prep-dir $S/prep/d1000 --run-dir $RUN --max-updates $UPD --accum $A --milestone-every 0 --diag-updates 0,1,2 \
    --record-keys --own-records --log-every 1 --plan '$PLAN' > $LOG 2>&1"
( while :; do npu-smi info 2>/dev/null | grep -a "0000:" | awk -v t="$(date +%s)" '{printf "%s %s %s %s\n", t, NR, $6, $10}' >> $S/logs/$NAME.smi; sleep 3; done ) &
SAMPLER=$!
log "$NAME started: $N ranks, $K a card, $A micro-batches a rank, cards $CARDS, code $CODE"
t0=$(date +%s)
while [ "$(alive)" != 0 ]; do
  if [ $(( $(date +%s) - t0 )) -gt 1500 ]; then kill $SAMPLER 2>/dev/null; log "$NAME TIMEOUT after 25 min: the series stops what is left of it (ops/sync5k_k_clean.sh)"; exit 124; fi
  sleep 10
done
kill $SAMPLER 2>/dev/null
T=$(( $(date +%s) - t0 ))
log "$NAME ended after ${T} s (startup included): $(grep -a -c '"update"' $RUN/updates.jsonl 2>/dev/null) updates; $(grep -a 'attempt .* ended' $LOG | tail -n 1 | cut -c1-160)"
python3 - "$RUN" "$S/logs/$NAME.smi" <<'PY'
import json, sys
run, smi = sys.argv[1], sys.argv[2]
try:
    rows = [json.loads(l) for l in open(run + "/updates.jsonl")]
except FileNotFoundError:
    rows = []
for r in rows:
    t, w = max(r["time_s_by_rank"]), max(r["data_wait_s_by_rank"])
    print("  update %d: loss %.4f grad norm %.3f | slowest rank %.1f s, fastest %.1f | data wait %.1f s = %.0f%% | %.0f samples/s over the job" % (
        r["update"], r["loss_mean"], r["grad_norm"], t, min(r["time_s_by_rank"]), w, 100 * w / t, r["global_batch"] / t))
last2 = [max(r["time_s_by_rank"]) for r in rows[-2:]]
print("  mean of the last %d updates: %.1f s per update (slowest rank) = %.0f samples/s over the job" % (
    len(last2), sum(last2) / len(last2), rows[-1]["global_batch"] / (sum(last2) / len(last2))) if rows else "  no update recorded")
card_t, card_a, card_m = {}, {}, {}
for line in open(smi):
    p = line.split()
    if len(p) != 4 or not p[1].isdigit():
        continue
    card_t[p[1]] = card_t.get(p[1], 0) + 1
    card_a[p[1]] = card_a.get(p[1], 0) + int(p[2])
    card_m[p[1]] = max(card_m.get(p[1], 0), int(p[3].rstrip("/") or 0))
print("  npu-smi over the whole run (startup included), per card: mean AICore " +
      " ".join("%d%%" % (card_a[c] / card_t[c]) for c in sorted(card_t, key=int)) + " | max HBM " +
      " ".join("%.1f" % (card_m[c] / 1024.) for c in sorted(card_m, key=int)) + " GB")
PY
if [ $((N * A * 16)) = 5120 ]; then
  docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/sync5k_compare.py joint \
    $S/validation/joint_update_prereg.json $S/runs/ho_ref $RUN --out $S/validation/${NAME}_vs_reference.json \
    > $S/logs/${NAME}_compare.log 2>&1
  log "$NAME against the single-process reference: rc=$?"
else
  log "$NAME: global batch $((N * A * 16)), a throughput probe (not compared)"
fi
