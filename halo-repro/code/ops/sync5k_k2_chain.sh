#!/bin/bash
# Ranks a card over two nodes: stop the formal run, measure the two-node layout on d1000, continue the run on one node
# (2026-12-08; host side of NPU-A, detached). The supervisor is stopped for the time; the run is stopped at an update
# boundary (a full checkpoint) and its STOP stays; once this host's cards are free of other processes, a test run of the
# layout starts over both nodes (node 0 here, node 1 on the second host; 16 x K ranks, 320 / (16 K) micro-batches a
# rank; the code tree CODE_DIR, inside the existing halo-npu containers over the VXLAN link as ops/sync5k_formal.sh run2
# does it), three updates on d1000 with the kept gradients and weights; then the comparison with the single-process
# reference runs/ho_ref at the registered tolerances (ops/sync5k_compare.py joint). The verdict is written. With
# SYNC5K_ADOPT=1 and that verdict "passed", the tested code (CODE_DIR's training/trainer.py, training/sync_trainer.py,
# scripts/train_sync.py; the files it replaces go to code_prev_<time>) is deployed in sync5k/code and K is registered in
# sync5k/best_k2, so that the run continues over both nodes; otherwise the code and sync5k/best_k2 are not touched and
# the run continues on one node (ops/sync5k_formal.sh auto: without sync5k/best_k2 that is the second host at best_k a
# card). The supervisor is started again in both cases. Only when the ranks do not stand still does this script leave
# the run stopped. The one-node path of CODE_DIR must have passed its own comparison before (ops/sync5k_k_test2.sh):
# a shrink (ops/sync5k_supervisor.sh) continues the run with that code at best_k a card on one node.
#   A5_ADDR=... SYNC5K_ADOPT=1 setsid nohup bash sync5k_k2_chain.sh [K [CODE_DIR [TAG]]] > /dev/null 2>&1 &
#     default 4, code_pp2/generator, n
# Output: runs/k<K>_<16K>x<A><TAG>/, logs/<that>.node0.log and .node1.log, validation/<that>_vs_reference.json
# Log: sync5k/logs/k2_chain.log
S=/data/halo/diag/vla2/sync5k
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
NAME=$(basename $RUN)
LOG=$S/logs/k2_chain.log
KEY=~/.ssh/id_rsa_jump
K=${1:-4}; CODE=${2:-$S/code_pp2/generator}; TAG=${3:-n}; ADOPT=${SYNC5K_ADOPT:-0}
MASK(){ sed -E "s/${A5_ADDR:-none-set}/a5-host/g"; }
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
there(){ ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "$1" 2>&1 | MASK; }
cards(){ # cards here|there RUN: "<cards other processes hold> <processes of RUN>" (ops/sync5k_cards.sh)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh "$2"
  else echo "$(there "bash /data/halo/ops/sync5k_cards.sh $2" | tail -n 1)"; fi
}
taken(){ local t o; read -r t o <<< "$(cards "$1" "$NAME")"; echo "${t:-x}"; }
idle(){ local t o; read -r t o <<< "$(cards "$1" "${2:-$NAME}")"; [ "${o:-x}" = 0 ]; }
nupdates(){ local n; n=$(wc -l < $RUN/updates.jsonl 2>/dev/null); echo "${n:-0}"; }
standstill(){ # standstill [RUN]: wait until no process of RUN (the formal run by default) is left on either node
  local t0=$(date +%s)
  until idle here "${2:-}" && idle there "${2:-}"; do
    if [ $(( $(date +%s) - t0 )) -gt ${1:-2400} ]; then log "the ranks did not stand still within ${1:-2400} s (STOP stays)"; return 5; fi
    sleep 15
  done
}
: "${A5_ADDR:?A5_ADDR is not set}"
LOCK=$S/tmp/k2_chain.pid
if [ -e $LOCK ] && kill -0 "$(cat $LOCK 2>/dev/null)" 2>/dev/null; then log "another two-node chain (pid $(cat $LOCK)) runs"; exit 3; fi
echo $$ > $LOCK
trap 'rm -f $LOCK' EXIT
N=$((16 * K)); A=$((320 / N)); [ $((N * A)) = 320 ] || { log "$K ranks a card over two nodes make $N ranks: 320 micro-batches do not split evenly"; exit 2; }
TNAME=k${K}_${N}x${A}${TAG}; TRUN=$S/runs/$TNAME
PORT=${SYNC5K_TEST_PORT:-29581}
PLAN='[{"from":1,"until":5,"type":"constant","start":0.001,"end":0.001}]'
log "=== two-node chain: $N ranks x $A micro-batches ($K a card on sixteen cards), code $CODE"
bash /data/halo/ops/sync5k_supervisor.sh stop >> $LOG 2>&1
touch $RUN/STOP; log "STOP written at update $(nupdates): the ranks checkpoint and exit at the next update boundary"
standstill || { log "the run stays stopped: nothing continues it by itself"; exit 5; }
log "the run stands still; latest checkpoint $(cat $RUN/train_ckpt/latest 2>/dev/null); cards here '$(cards here $NAME)', second host '$(cards there $NAME)'"
t0=$(date +%s)
until [ "$(taken here)" = 0 ]; do            # another job may hold this host's cards: wait for it (up to 40 min), then give up
  if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then
    log "this host's cards are still held by other processes: no two-node test; the run goes on on one node"
    rm -f $RUN/STOP; A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh auto 2>&1 | MASK | tee -a $LOG
    A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null &
    log "supervisor started again; === two-node chain done without a test"; exit 4
  fi
  sleep 20
done
there "bash /data/halo/ops/sync5k_k_clean.sh" | tee -a $LOG
[ -e $TRUN ] && { mkdir -p $S/runs/_to_delete; mv $TRUN $S/runs/_to_delete/${TNAME}_$(date +%Y%m%d_%H%M%S); }
mkdir -p $TRUN
MASTER=$(bash /data/halo/ops/sync5k_crossnet.sh ip); [ -n "$MASTER" ] || { log "this host's cross link is down: no two-node test"; rm -rf $TRUN; rm -f $RUN/STOP; A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh auto 2>&1 | MASK | tee -a $LOG; A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null & log "supervisor started again; === two-node chain done without a test"; exit 4; }
inner(){ # inner NODE_RANK: what the container's shell runs
  echo "/data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=2 --node_rank=$1 --nproc_per_node=$((N / 2)) --master_addr=$MASTER --master_port=$PORT --max_restarts=0 $CODE/scripts/train_sync.py --config $S/cfg/d1000_sync.yaml --prep-dir $S/prep/d1000 --run-dir $TRUN --max-updates 3 --accum $A --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 --plan '$PLAN' > $S/logs/$TNAME.node$1.log 2>&1"
}
exec_line(){ # exec_line NODE_RANK: the host's docker command
  echo "docker exec -d -w $CODE -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=$CODE -e SYNC5K_RANKS_PER_CARD=$K -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 -e GLOO_SOCKET_IFNAME=peer-halo -e HCCL_SOCKET_IFNAME=peer-halo halo-npu /bin/bash -c $(printf '%q' "$(inner "$1")")"
}
log "--- test $TNAME started on both nodes (node 0 here, node 1 on the second host)"
bash -c "$(exec_line 0)"; sleep 15
there "$(exec_line 1)" | MASK
t0=$(date +%s)
until [ "$(cards here $TNAME | awk '{print ${2:-0}}')" != 0 ] && [ "$(cards there $TNAME | awk '{print ${2:-0}}')" != 0 ] || [ $(( $(date +%s) - t0 )) -gt 120 ]; do
  sleep 5                                   # the processes have to show up before their absence can mean "ended"
done
t0=$(date +%s); sampled=
while ! idle here $TNAME || ! idle there $TNAME; do
  if [ -z "$sampled" ] && [ -s $TRUN/updates.jsonl ]; then      # the first update is in: sample both nodes while the next ones run
    sampled=1
    ( bash /data/halo/ops/sync5k_node_status.sh $TNAME 10 > $S/logs/$TNAME.here.status 2>&1 ) &
    ( there "bash /data/halo/ops/sync5k_node_status.sh $TNAME 10" > $S/logs/$TNAME.there.status 2>&1 ) &
  fi
  if [ $(( $(date +%s) - t0 )) -gt 1500 ]; then
    log "$TNAME did not end within 25 min: what is left of it is stopped"
    bash /data/halo/ops/sync5k_k_clean.sh $TNAME | tee -a $LOG; there "bash /data/halo/ops/sync5k_k_clean.sh $TNAME" | tee -a $LOG
    break
  fi
  sleep 10
done
sleep 40                                     # the samplers finish
log "$TNAME ended after $(( $(date +%s) - t0 )) s: $(grep -a -c '"update"' $TRUN/updates.jsonl 2>/dev/null) updates; $(grep -a -h -E 'attempt .* ended|Traceback|EI[0-9]{4}|EZ[0-9]{4}' $S/logs/$TNAME.node0.log $S/logs/$TNAME.node1.log 2>/dev/null | sort -u | tail -n 2 | cut -c1-200)"
python3 - "$TRUN" "$S/logs/$TNAME.here.status" "$S/logs/$TNAME.there.status" <<'PY' 2>&1 | tee -a $LOG
import json, sys
run, here, there = sys.argv[1:4]
try:
    rows = [json.loads(l) for l in open(run + "/updates.jsonl")]
except OSError:
    rows = []
for r in rows:
    t, w, ph = r["time_s_by_rank"], r["data_wait_s_by_rank"], r.get("phases_by_rank") or [None] * len(t)
    def mean(k):
        return sum(p[k] for p in ph if p) / max(1, sum(1 for p in ph if p))
    extra = (" | mean over the ranks: loader wait %.1f s, averaging %.1f s, step %.1f s, micro-batches %.1f s" % (
        sum(w) / len(w), mean("avg"), mean("step"), sum(t) / len(t) - sum(w) / len(w) - mean("avg") - mean("step"))) if ph[0] else ""
    print("  update %d: loss %.4f grad norm %.3f | slowest rank %.1f s, fastest %.1f | norm spread over ranks %.1e%s" % (
        r["update"], r["loss_mean"], r["grad_norm"], max(t), min(t), max(r["grad_norm_by_rank"]) - min(r["grad_norm_by_rank"]), extra))
last = [max(r["time_s_by_rank"]) for r in rows[-2:]]
if last:
    print("  mean of the last %d updates: %.1f s per update (slowest rank) = %.0f samples/s over the job" % (len(last), sum(last) / len(last), rows[-1]["global_batch"] / (sum(last) / len(last))))
for f in (here, there):
    try:
        print("  " + [l for l in open(f) if "npu-smi," in l][-1].strip())
    except (OSError, IndexError):
        pass
PY
if grep -a -c '"update"' $TRUN/updates.jsonl >/dev/null 2>&1; then
  docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/sync5k_compare.py joint \
    $S/validation/joint_update_prereg.json $S/runs/ho_ref $TRUN --out $S/validation/${TNAME}_vs_reference.json \
    > $S/logs/${TNAME}_compare.log 2>&1; log "$TNAME against the single-process reference: rc=$?"
fi
bash /data/halo/ops/sync5k_k_clean.sh $TNAME | tee -a $LOG; there "bash /data/halo/ops/sync5k_k_clean.sh $TNAME" | tee -a $LOG
verdict=$(python3 -c "import json; print(int(bool(json.load(open('$S/validation/${TNAME}_vs_reference.json'))['comparisons'][0]['passed'])))" 2>/dev/null || echo 0)
if [ "$ADOPT" = 1 ] && [ "$verdict" = 1 ]; then
  PREV=$S/code_prev_$(date +%Y%m%d_%H%M); mkdir -p $PREV/training $PREV/scripts
  cp -p $S/code/generator/training/trainer.py $S/code/generator/training/sync_trainer.py $PREV/training/ && cp -p $S/code/generator/scripts/train_sync.py $PREV/scripts/
  for f in training/trainer.py training/sync_trainer.py scripts/train_sync.py; do
    cp $CODE/$f $S/code/generator/$f.k2 && mv $S/code/generator/$f.k2 $S/code/generator/$f
  done
  echo "$K" > $S/best_k2
  log "ADOPTED: the tested code is in sync5k/code (what it replaced is in $PREV; now $(sha256sum $S/code/generator/training/trainer.py $S/code/generator/training/sync_trainer.py $S/code/generator/scripts/train_sync.py | awk '{print substr($1,1,16)}' | tr '\n' ' ')), sync5k/best_k2 = $K"
else
  log "not adopted (verdict $verdict, SYNC5K_ADOPT $ADOPT): the code and sync5k/best_k2 are not touched"
fi
rm -f $RUN/STOP
A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh auto 2>&1 | MASK | tee -a $LOG; log "formal.sh auto rc=${PIPESTATUS[0]}"
A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null &
log "supervisor started again; === two-node chain done (best_k2: $(cat $S/best_k2 2>/dev/null || echo "not set"))"
