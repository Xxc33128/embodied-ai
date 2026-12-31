#!/bin/bash
# Layout handover of the synchronous job, tested on d1000 (2026-12-08): a checkpoint made at 8 ranks x 40 micro-batches
# is resumed at 4 x 80 and then at 8 x 40 again, on one node's eight cards. Every update is held against ONE process
# that takes the same 320 micro-batches (the reference of ops/sync5k_joint_update_prereg.json) at the registered
# tolerances, and so is the 8 x 40 run that never restarted; the switch run is also held against that one directly.
# Why: the formal run of the second batch starts on the eight cards that are free and goes to 16 ranks (two nodes)
# when the other eight free up, so training/sync_trainer.py resume() now accepts another layout with the same global
# batch. Run it on the node whose cards are free; the ranks run inside its halo-npu container.
#   bash sync5k_handover_test.sh                                  about half an hour
#   FROM=straight8|switch|compare bash sync5k_handover_test.sh     start at a step
# Steps: straight8 (updates 0..4 at 8 x 40 in one attempt; the reference runs beside it on card 7), switch (0,1 at
# 8 x 40 with a planned stop, 2 at 4 x 80 with a planned stop, 3,4 at 8 x 40), compare. The learning rate is a constant
# 1e-3: over five updates a cosine ends near 1e-5, where param_abs_max_over_lr fails for every layout (2026-12-03,
# validation/joint_update_result.json).
S=/data/halo/diag/vla2/sync5k
CFG=$S/cfg/d1000_sync.yaml
PREP=$S/prep/d1000
LOGS=$S/logs
VAL=$S/validation
N=5
PLAN='[{"from":1,"until":5,"type":"constant","start":0.001,"end":0.001}]'
COMMON=(--config $CFG --prep-dir $PREP --max-updates $N --milestone-every 0 --diag-updates 0,1,2,3,4 --record-keys
        --own-records --log-every 1 --plan "$PLAN")
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOGS/handover_test.log; }
PY(){ docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python "$@"; }
alive(){ docker exec halo-npu bash -c "ps -eo args | grep -a -c \"[t]rain_sync.*runs/$1\"" 2>/dev/null; }
any_alive(){ docker exec halo-npu bash -c "ps -eo args | grep -a -c \"[t]rain_sync\"" 2>/dev/null; }
busy_cards(){ # cards of this node that have a process on them (rows of npu-smi's process table, by card)
  npu-smi info | awk '/^\| +[0-9]+ +[0-9]+ +\| +[0-9]+ +\|/ {gsub(/ /, "", $2); if (!seen[$2]++) c++} END {print c + 0}'; }
busy_selftest(){ # the pattern must count NPU-A's cards when another user's vLLM batch holds them, and nothing here
  printf '%s\n' "| NPU     Chip              | Process id    | Process name             |" \
    "| 0       0                 | 2268610       | VLLMEngineCor            | 55484                   |" \
    "| 0                         | 0000:C1:00.0  | 100         0    / 0          58956/ 65536         |" \
    "| No running processes found in NPU 1                                                            |" \
    "| 7       0                 | 2266616       | python3                  | 106                    |" \
    | awk '/^\| +[0-9]+ +[0-9]+ +\| +[0-9]+ +\|/ {gsub(/ /, "", $2); if (!seen[$2]++) c++} END {print c + 0}'
}
nupdates(){ local c; c=$(grep -a -c '"update"' $S/runs/$1/updates.jsonl 2>/dev/null); echo "${c:-0}"; }
gate(){ # gate NAME: after FROM matches (or when FROM is unset) every later gate passes
  if [ -z "${FROM:-}" ] || [ "$FROM" = "$1" ]; then FROM=; return 0; fi
  return 1
}
fresh(){ # fresh NAME: a run directory of an earlier pass of this test goes to runs/_to_delete with a time stamp
  [ -e $S/runs/$1 ] || return 0
  mkdir -p $S/runs/_to_delete
  mv $S/runs/$1 $S/runs/_to_delete/${1}_$(date +%Y%m%d_%H%M%S)
}
wait_run(){ # wait_run NAME TIMEOUT_S: until no rank of runs/NAME is left
  local name=$1 tmo=$2 t0=$(date +%s)
  while :; do
    [ "$(alive $name)" = 0 ] && { log "$name ended, $(nupdates $name) updates"; return 0; }
    if [ $(( $(date +%s) - t0 )) -gt "$tmo" ]; then log "$name TIMEOUT after ${tmo}s ($(nupdates $name) updates)"; return 124; fi
    sleep 20
  done
}
leg(){ # leg NAME NRANKS CARDS LOG TIMEOUT WANT -- ARGS: start, wait for the end, count the updates
  local name=$1 n=$2 cards=$3 lg=$4 tmo=$5 want=$6; shift 6; [ "${1:-}" = -- ] && shift
  SYNC5K_CARDS=$cards SYNC5K_LOG=$lg bash /data/halo/ops/sync5k_launch.sh incontainer $n -- "$@" \
    || { log "launch of $name failed"; return 9; }
  wait_run $name $tmo || return 9
  [ "$(nupdates $name)" = "$want" ] || { log "$name: $(nupdates $name) updates, want $want"; return 1; }
}

[ "$(any_alive)" = 0 ] || { log "train_sync already runs in this container ($(any_alive) processes): not starting"; exit 3; }
[ "$(busy_cards)" = 0 ] || { log "$(busy_cards) cards of this node have a process on them: not starting"; exit 3; }
log "=== layout handover test on d1000 (FROM=${FROM:-start}): straight8, switch 8x40 -> 4x80 -> 8x40, reference, compare"
if gate straight8; then
  fresh ho_straight8; fresh ho_ref; mkdir -p $S/runs/ho_straight8 $S/runs/ho_ref
  SYNC5K_CARD=7 SYNC5K_LOG=$LOGS/ho_ref.log bash /data/halo/ops/sync5k_launch.sh incontainer single -- \
    --config $CFG --prep-dir $PREP --run-dir $S/runs/ho_ref --max-updates $N --accum 320 --milestone-every 0 \
    --diag-updates 0,1,2,3,4 --record-keys --own-records --log-every 1 --plan "$PLAN" \
    || { log "the reference was not started"; exit 9; }
  leg ho_straight8 8 0,1,2,3,4,5,6,7 $LOGS/ho_straight8.log 2400 $N -- "${COMMON[@]}" \
    --run-dir $S/runs/ho_straight8 --accum 40 || { log "=== test stopped at straight8"; exit 1; }
fi
if gate switch; then
  fresh ho_switch; mkdir -p $S/runs/ho_switch
  leg ho_switch 8 0,1,2,3,4,5,6,7 $LOGS/ho_switch_8x40a.log 1800 2 -- "${COMMON[@]}" \
    --run-dir $S/runs/ho_switch --accum 40 --stop-after 2 || { log "=== test stopped at switch leg 1 (8 x 40)"; exit 1; }
  rm -f $S/runs/ho_switch/STOP
  leg ho_switch 4 0,1,2,3 $LOGS/ho_switch_4x80.log 1800 3 -- "${COMMON[@]}" \
    --run-dir $S/runs/ho_switch --accum 80 --stop-after 3 --resume || { log "=== test stopped at switch leg 2 (4 x 80)"; exit 1; }
  rm -f $S/runs/ho_switch/STOP
  leg ho_switch 8 0,1,2,3,4,5,6,7 $LOGS/ho_switch_8x40b.log 1800 $N -- "${COMMON[@]}" \
    --run-dir $S/runs/ho_switch --accum 40 --resume || { log "=== test stopped at switch leg 3 (8 x 40)"; exit 1; }
  wait_run ho_ref 3600 || { log "=== the reference did not end"; exit 1; }
  [ "$(nupdates ho_ref)" = $N ] || { log "the reference: $(nupdates ho_ref) updates, want $N"; exit 1; }
fi
if gate compare; then
  PY /data/halo/ops/sync5k_compare.py joint $VAL/joint_update_prereg.json $S/runs/ho_ref $S/runs/ho_straight8 \
     $S/runs/ho_switch --out $VAL/handover_vs_reference.json >> $LOGS/handover_compare.log 2>&1
  rc=$?; log "compare straight8 and switch against the single-process reference: rc=$rc"
  PY /data/halo/ops/sync5k_compare.py joint $VAL/joint_update_prereg.json $S/runs/ho_straight8 $S/runs/ho_switch \
     --out $VAL/handover_switch_vs_straight.json >> $LOGS/handover_compare.log 2>&1
  rc2=$?; log "compare switch against the uninterrupted 8 x 40 run: rc=$rc2"
  PY /data/halo/ops/sync5k_compare.py epochs $S/runs/ho_switch --pool $PREP/pool.json --seed 42 \
     --out $VAL/handover_epochs.json >> $LOGS/handover_compare.log 2>&1
  rc3=$?; log "check_epochs switch rc=$rc3"
  for r in ho_switch ho_straight8; do
    PY /data/halo/ops/sync5k_compare.py ranks $S/runs/$r >> $LOGS/handover_compare.log 2>&1
    log "check_ranks $r rc=$?"
  done
  [ $rc = 0 ] && [ $rc2 = 0 ] && [ $rc3 = 0 ] || { log "=== handover test FAILED (see $LOGS/handover_compare.log)"; exit 1; }
  log "=== handover test green: 8 x 40 -> 4 x 80 -> 8 x 40 matches the reference and the uninterrupted 8 x 40 run"
fi
