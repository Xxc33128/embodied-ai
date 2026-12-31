#!/bin/bash
# The validation chain of the synchronous job on d1000 (host side of NPU-A; 2026-12-03, HALO-VLA转向执行单 sections 3-4).
# One step at a time, the rc of each recorded, the first failure stops the chain. Everything runs INSIDE the container
# (ops/sync5k_launch.sh incontainer: a host daemon kills nsenter-started processes, and a single node needs no host
# network), so the eight-rank steps are safe next to the arms of the first batch, which end about 19:00.
#   sync5k_tests.sh STEP [STEP ...]
#   steps: smoke8 joint_ref joint_ref2 joint8 long resume_a resume_b resume_c extend_a extend_b
#          compare_joint compare_resume check_epochs check_ranks
S=/data/halo/diag/vla2/sync5k
CFG=$S/cfg/d1000_sync.yaml
PREP=$S/prep/d1000
LOGS=$S/logs
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOGS/tests.log; }
WAIT_S=${WAIT_S:-5400}
wait_run(){  # wait_run NAME: until no train_sync of this run is alive in the container
  local name=$1 t0=$(date +%s)
  until [ "$(docker exec halo-npu bash -c "ps -eo args | grep -a -c \"[t]rain_sync.*runs/$name\"")" = 0 ]; do
    sleep 20
    if [ $(( $(date +%s) - t0 )) -gt "$WAIT_S" ]; then log "$name TIMEOUT after $WAIT_S s"; return 124; fi
  done
  return 0
}
run8(){  # run8 NAME -- ARGS   (eight ranks on this node, inside the container)
  local name=$1; shift; [ "${1:-}" = -- ] && shift
  rm -rf $S/runs/$name; mkdir -p $S/runs/$name
  SYNC5K_LOG=$LOGS/$name.log SYNC5K_PORT=${PORT:-29500} bash /data/halo/ops/sync5k_launch.sh incontainer 8 -- \
    --config $CFG --run-dir $S/runs/$name --prep-dir $PREP "$@" || return 9
  wait_run "$name"; local rc=$?
  log "$name rc=$rc $(grep -a -c '"update"' $S/runs/$name/updates.jsonl 2>/dev/null || echo 0) updates"
  return $rc
}
run1(){  # run1 NAME CARD -- ARGS   (one process on one card, inside the container)
  local name=$1 card=$2; shift 2; [ "${1:-}" = -- ] && shift
  rm -rf $S/runs/$name; mkdir -p $S/runs/$name
  SYNC5K_CARD=$card SYNC5K_LOG=$LOGS/$name.log bash /data/halo/ops/sync5k_launch.sh incontainer single -- \
    --config $CFG --run-dir $S/runs/$name --prep-dir $PREP "$@" || return 9
  wait_run "$name"; local rc=$?
  log "$name rc=$rc $(grep -a -c '"update"' $S/runs/$name/updates.jsonl 2>/dev/null || echo 0) updates"
  return $rc
}
PY(){ docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python "$@"; }
step(){
  case $1 in
  smoke8)      run8 smoke8 -- --max-updates 3 --accum 4 --milestone-every 0 --diag-updates 0,2 --record-keys --own-records --log-every 1 ;;
  joint_ref)   run1 joint_ref 5 -- --max-updates 3 --accum 320 --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 ;;
  joint_ref2)  run1 joint_ref2 5 -- --max-updates 3 --accum 320 --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 ;;
  joint8)      run8 joint8 -- --max-updates 3 --accum 40 --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 ;;
  long)        run8 long60 -- --max-updates 60 --accum 40 --milestone-every 30 --record-keys --own-records --log-every 5 ;;
  resume_a)    run8 resume_a -- --max-updates 21 --accum 40 --milestone-every 0 --diag-updates 20 --record-keys --own-records --log-every 5 ;;
  resume_b)    run8 resume_b -- --max-updates 21 --accum 40 --milestone-every 0 --diag-updates 20 --record-keys --own-records --log-every 5 --stop-after 20 ;;
  resume_c)    rm -f $S/runs/resume_b/STOP
               SYNC5K_LOG=$LOGS/resume_b.log SYNC5K_PORT=${PORT:-29500} bash /data/halo/ops/sync5k_launch.sh incontainer 8 -- \
                 --config $CFG --run-dir $S/runs/resume_b --prep-dir $PREP --max-updates 21 --accum 40 --milestone-every 0 \
                 --diag-updates 20 --record-keys --own-records --log-every 5 --resume || return 9
               wait_run resume_b; local rc=$?
               log "resume_c rc=$rc"; return $rc ;;
  extend_a)    run8 extend -- --max-updates 3 --accum 40 --milestone-every 0 --record-keys --own-records --log-every 1 ;;
  extend_b)    SYNC5K_LOG=$LOGS/extend.log SYNC5K_PORT=${PORT:-29500} bash /data/halo/ops/sync5k_launch.sh incontainer 8 -- \
                 --config $CFG --run-dir $S/runs/extend --prep-dir $PREP --max-updates 5 --accum 40 --milestone-every 0 \
                 --record-keys --own-records --log-every 1 --resume \
                 --extend-plan '[{"from":4,"until":5,"type":"constant","start":1e-05,"end":1e-05}]' || return 9
               wait_run extend; local rc=$?
               log "extend_b rc=$rc"; return $rc ;;
  compare_joint)
               PY /data/halo/ops/sync5k_compare.py joint $S/validation/joint_update_prereg.json \
                 $S/runs/joint_ref $S/runs/joint8 --floor $S/runs/joint_ref2 --out $S/validation/joint_update_result.json >> $LOGS/compare.log 2>&1
               log "compare_joint rc=$?" ;;
  compare_resume)
               PY /data/halo/ops/sync5k_compare.py resume $S/validation/joint_update_prereg.json \
                 $S/runs/resume_a $S/runs/resume_b --updates 20 >> $LOGS/compare.log 2>&1
               log "compare_resume rc=$?" ;;
  check_epochs)
               PY /data/halo/ops/sync5k_compare.py epochs $S/runs/long60 --pool $PREP/pool.json --seed 42 \
                 --out $S/validation/epochs_result.json >> $LOGS/compare.log 2>&1
               log "check_epochs rc=$?" ;;
  check_ranks)
               local rc=0
               for r in long60 resume_a joint8 smoke8; do
                 PY /data/halo/ops/sync5k_compare.py ranks $S/runs/$r >> $LOGS/compare.log 2>&1 || rc=1
                 log "check_ranks $r rc=$?"
               done
               return $rc ;;
  *) echo "unknown step $1" >&2; return 2 ;;
  esac
}
[ $# -ge 1 ] || { echo "usage: sync5k_tests.sh STEP [STEP ...]" >&2; exit 2; }
for s in "$@"; do
  log "=== step $s"
  step "$s" || { log "=== chain stopped at $s"; exit 1; }
done
log "=== all steps done"
