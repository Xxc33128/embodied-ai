#!/bin/bash
# Ranks a card: stop the formal run, measure the layouts on its node, continue the run (2026-12-08; host side of
# NPU-A, detached). The supervisor is stopped for the time (it would continue the run by itself); the run is stopped
# at an update boundary (a full checkpoint) and its STOP stays; the speed series ops/sync5k_k_series.sh runs on the
# node the run was on; what the series left in that node's container is stopped (ops/sync5k_k_clean.sh: the test runs
# only); the run continues on that node at the fastest layout whose numerics passed against the single-process
# reference (ops/sync5k_k_best.py; 1 = one rank a card when none did) — with the code that can put several ranks a card
# only when that is not 1 (sync5k/code_pp -> code: training/trainer.py, training/sync_trainer.py,
# scripts/train_sync.py; the files it replaces go to code_prev_<time>). The registered tolerances are not widened
# here: a layout that failed one of them is not used, whatever the reason (sync5k_k_best.py reads the verdicts), and
# the run is only moved to several ranks a card when the handover into them passes too (ops/sync5k_k_handover.sh:
# a checkpoint made at one rank a card, resumed there, against the straight run).
# The run is continued whatever the series did; only when the ranks do not stand still does this script leave it
# stopped (STOP present, supervisor stopped). If the continued run shows no update for 35 minutes at several ranks a
# card (a cold d5000 start took 17) it is stopped again and continued at one rank a card with the code it ran before.
#   A5_ADDR=... setsid nohup bash sync5k_k_chain.sh ["K NRANKS ACCUM" ...] > /dev/null 2>&1 &     default: "2 16 20" "4 32 10" "3 24 20" "1 8 40"
#     (3 is a throughput probe only: 24 x 20 is not the global batch, so it can never be chosen)
# Log: sync5k/logs/k_chain.log
S=/data/halo/diag/vla2/sync5k
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
NAME=$(basename $RUN)
LOG=$S/logs/k_chain.log
KEY=~/.ssh/id_rsa_jump
MASK(){ sed -E "s/${A5_ADDR:-none-set}/a5-host/g"; }
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
there(){ ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "$1" 2>&1 | MASK; }
cards(){ # cards here|there: "<cards other processes hold> <our processes>" (ops/sync5k_cards.sh)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh $NAME
  else echo "$(there "bash /data/halo/ops/sync5k_cards.sh $NAME" | tail -n 1)"; fi
}
idle(){ local t o; read -r t o <<< "$(cards $1)"; [ "${o:-x}" = 0 ]; }
nupdates(){ local n; n=$(wc -l < $RUN/updates.jsonl 2>/dev/null); echo "${n:-0}"; }
standstill(){ # standstill: wait until no rank is left on either node
  local t0=$(date +%s)
  until idle here && idle there; do
    if [ $(( $(date +%s) - t0 )) -gt ${1:-2400} ]; then log "the ranks did not stand still within ${1:-2400} s (STOP stays)"; return 5; fi
    sleep 15
  done
}
: "${A5_ADDR:?A5_ADDR is not set}"
LOCK=$S/tmp/k_chain.pid                         # one chain at a time (a launch that is retried over a broken link must not start a second)
if [ -e $LOCK ] && kill -0 "$(cat $LOCK 2>/dev/null)" 2>/dev/null; then
  log "another chain (pid $(cat $LOCK)) runs: a second one is not started"; exit 3
fi
echo $$ > $LOCK
trap 'rm -f $LOCK' EXIT
[ $# -gt 0 ] || set -- "2 16 20" "4 32 10" "3 24 20" "1 8 40"
log "=== ranks-a-card chain: series $*"
bash /data/halo/ops/sync5k_supervisor.sh stop >> $LOG 2>&1
touch $RUN/STOP; log "STOP written at update $(nupdates): the ranks checkpoint and exit at the next update boundary"
standstill || { log "the run stays stopped: nothing continues it by itself"; exit 5; }
log "the run stands still; latest checkpoint $(cat $RUN/train_ckpt/latest 2>/dev/null); cards here '$(cards here)', second host '$(cards there)'"
PREV=$S/code_prev_$(date +%Y%m%d_%H%M); mkdir -p $PREV/training $PREV/scripts
cp -p $S/code/generator/training/trainer.py $S/code/generator/training/sync_trainer.py $PREV/training/ && cp -p $S/code/generator/scripts/train_sync.py $PREV/scripts/
log "the code the run ran with kept in $PREV"
Q=$(printf ' %q' "$@")
log "--- speed series on the second host (the node the run was on)"
there "bash /data/halo/ops/sync5k_k_series.sh$Q" | tee -a $LOG; log "speed series rc=${PIPESTATUS[0]}"
there "bash /data/halo/ops/sync5k_k_clean.sh" | tee -a $LOG
best=$(python3 /data/halo/ops/sync5k_k_best.py "$S" 2>>$LOG) || best=1
case "$best" in [1-4]) ;; *) best=1 ;; esac
log "--- best ranks a card: $best (1 = the layout of this morning)"
if [ "$best" != 1 ]; then            # the run resumes a checkpoint made at one rank a card at that layout: measured first
  log "--- handover into $best ranks a card (update 0 at 8 x 40 with a full checkpoint, updates 1 and 2 resumed at $best a card, against the straight run)"
  there "bash /data/halo/ops/sync5k_k_handover.sh $best" | tee -a $LOG
  passed=$(python3 -c "import json; print(json.load(open('$S/validation/kh_1to${best}_vs_straight.json'))['comparisons'][0]['passed'])" 2>>$LOG)
  there "bash /data/halo/ops/sync5k_k_clean.sh" | tee -a $LOG
  if [ "$passed" = True ]; then
    for f in training/trainer.py training/sync_trainer.py scripts/train_sync.py; do
      cp $S/code_pp/generator/$f $S/code/generator/$f.kchain && mv $S/code/generator/$f.kchain $S/code/generator/$f
    done
    log "code with several ranks a card deployed (trainer.py, sync_trainer.py, train_sync.py): $(sha256sum $S/code/generator/training/trainer.py $S/code/generator/training/sync_trainer.py $S/code/generator/scripts/train_sync.py | awk '{print substr($1,1,16)}' | tr '\n' ' ')"
  else
    log "the handover into $best ranks a card did not pass against the straight run (registered tolerances, not widened): one rank a card"
    best=1
  fi
fi
echo "$best" > $S/best_k
n0=$(nupdates)
rm -f $RUN/STOP
A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh resume1 "$best" 2>&1 | MASK | tee -a $LOG; log "formal.sh resume1 $best rc=${PIPESTATUS[0]}"
A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null &
log "supervisor started again"
[ "$best" != 1 ] || { log "=== chain done at one rank a card"; exit 0; }
t0=$(date +%s)
while [ "$(nupdates)" = "$n0" ]; do                    # the continued run must show an update within 35 min
  if [ $(( $(date +%s) - t0 )) -gt 2100 ]; then
    log "no update within 35 min at $best ranks a card: back to one rank a card"
    bash /data/halo/ops/sync5k_supervisor.sh stop >> $LOG 2>&1
    touch $RUN/STOP; standstill 600 || log "the ranks did not exit in 10 min: what is left of them is stopped by hand (the last full checkpoint is what counts)"
    there "bash /data/halo/ops/sync5k_k_clean.sh $NAME" | tee -a $LOG
    idle there || { log "processes of $NAME are still alive on the second host: the run stays stopped"; exit 5; }
    cp $PREV/training/trainer.py $PREV/training/sync_trainer.py $S/code/generator/training/ && cp $PREV/scripts/train_sync.py $S/code/generator/scripts/
    echo 1 > $S/best_k
    rm -f $RUN/STOP
    A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh resume1 1 2>&1 | MASK | tee -a $LOG; log "formal.sh resume1 1 rc=${PIPESTATUS[0]}"
    A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null &
    log "=== chain done: back at one rank a card"
    exit 1
  fi
  sleep 30
done
log "=== chain done: the run goes on at $best ranks a card (update $(nupdates) recorded)"
