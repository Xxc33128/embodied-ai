#!/bin/bash
# The 16-rank cross-node rehearsal of the synchronous job on d1000 (2026-12-04, HALO-VLA转向执行单 section 3: the
# 2x8 comm, the joint update against the single-process reference, and a cross-node stop+resume). Runs after the
# overnight soak has freed NPU-A's cards; the second host's cards are idle. Every rank runs in the existing
# halo-npu containers; the cross-node traffic goes over the VXLAN link (ops/sync5k_crossnet.sh, HCCL pinned to
# peer-halo). The 16-rank launches go through ops/sync5k_formal.sh, which starts node 1 over ssh from A5_ADDR
# (env only, never written down). New run dirs (joint_ref16...): the 8-rank runs of 2026-12-03 stay untouched as
# the evidence of that chain. The reference runs are redone with the current code (the duplicate-key fix touched
# the recorder), so the comparison is end-to-end against the code that will run d5000.
#   A5_ADDR=... sync5k_16r_rehearsal.sh                     the whole chain; each step's rc logged, first failure stops
#   A5_ADDR=... FROM=joint16 sync5k_16r_rehearsal.sh        resume the chain at a step (the steps before it are skipped)
# Steps: canaries joint_ref16 joint_ref16b joint16 compare_joint16 long16 resume_long16 checks
# 2026-12-04 06:51: the first run died at joint16 — step16 passed its empty STOP_AFTER unquoted, the word collapsed
# and "--" landed in the slot; formal.sh then appended "--stop-after --". The empty parameter is quoted now.
S=/data/halo/diag/vla2/sync5k
CFG=$S/cfg/d1000_sync.yaml
PREP=$S/prep/d1000
LOGS=$S/logs
KEY=~/.ssh/id_rsa_jump
MASK(){ sed -E "s/$A5_ADDR/a5-host/g"; }
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOGS/rehearsal16.log; }
PY(){ docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python "$@"; }
: "${A5_ADDR:?A5_ADDR is not set}"
gate(){ # gate NAME: after FROM matches (or when FROM is unset) every later gate passes
  if [ -z "${FROM:-}" ] || [ "$FROM" = "$1" ]; then FROM=; return 0; fi
  return 1
}
IP=$(bash /data/halo/ops/sync5k_crossnet.sh ip)
[ -n "$IP" ] || { log "this host's cross link is down"; exit 1; }
IP1=$(ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 root@$A5_ADDR "bash /data/halo/ops/sync5k_crossnet.sh ip" 2>/dev/null | MASK)
[ -n "$IP1" ] || { log "the second host's cross link is down"; exit 1; }
log "cross link up: $IP here, $IP1 there"

alive(){ docker exec halo-npu bash -c "ps -eo args | grep -a -c \"[t]rain_sync.*runs/$1\"" 2>/dev/null; }
alive1(){ ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 root@$A5_ADDR "docker exec halo-npu bash -c 'ps -eo args | grep -a -c \"[t]rain_sync.*runs/$1\"'" 2>/dev/null | MASK; }
nupdates(){ grep -a -c '"update"' $S/runs/$1/updates.jsonl 2>/dev/null || echo 0; }
wait16(){ # wait16 NAME TIMEOUT_S: until no rank of runs/NAME on either node
  local name=$1 tmo=$2 t0=$(date +%s) a b
  while :; do
    a=$(alive $name); b=$(alive1 $name)
    if [ "$a" = 0 ] && [ "$b" = 0 ]; then log "$name ended, $(nupdates $name) updates"; return 0; fi
    if [ $(( $(date +%s) - t0 )) -gt "$tmo" ]; then log "$name TIMEOUT after ${tmo}s (node0=$a node1=$b updates=$(nupdates $name))"; return 124; fi
    sleep 30
  done
}
run1(){ # run1 NAME -- ARGS: single process on card 5 inside halo-npu
  local name=$1; shift; [ "${1:-}" = -- ] && shift
  rm -rf $S/runs/$name; mkdir -p $S/runs/$name
  SYNC5K_CARD=5 SYNC5K_LOG=$LOGS/$name.log bash /data/halo/ops/sync5k_launch.sh incontainer single -- \
    --config $CFG --run-dir $S/runs/$name --prep-dir $PREP "$@" || return 9
  local t0=$(date +%s)
  until [ "$(docker exec halo-npu bash -c "ps -eo args | grep -a -c \"[t]rain_sync.*runs/$name\"")" = 0 ]; do
    sleep 20
    if [ $(( $(date +%s) - t0 )) -gt 3600 ]; then log "$name TIMEOUT"; return 124; fi
  done
  log "$name rc=0 $(nupdates $name) updates"
}
start16(){ # start16 NAME MAXUPD MILESTONE [STOP_AFTER] -- EXTRA
  local name=$1 maxu=$2 mile=$3 stop=${4:-}; shift 4; [ "${1:-}" = -- ] && shift
  rm -rf $S/runs/$name; mkdir -p $S/runs/$name
  SYNC5K_RUN=$S/runs/$name SYNC5K_CFG=$CFG SYNC5K_PREP=$PREP SYNC5K_MAXUPD=$maxu SYNC5K_MILESTONE=$mile \
    SYNC5K_EXTRA="$*" A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh start $stop || return 9
}
resume16(){ # resume16 NAME MAXUPD MILESTONE -- EXTRA
  local name=$1 maxu=$2 mile=$3; shift 3; [ "${1:-}" = -- ] && shift
  rm -f $S/runs/$name/STOP
  SYNC5K_RUN=$S/runs/$name SYNC5K_CFG=$CFG SYNC5K_PREP=$PREP SYNC5K_MAXUPD=$maxu SYNC5K_MILESTONE=$mile \
    SYNC5K_EXTRA="$*" A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh resume || return 9
}
step16(){ # step16 NAME MAXUPD MILESTONE [STOP_AFTER] TIMEOUT -- EXTRA
  local name=$1 maxu=$2 mile=$3 stop=${4:-} tmo=$5 want=${4:-$2}; shift 5; [ "${1:-}" = -- ] && shift
  start16 "$name" "$maxu" "$mile" "$stop" -- "$@" || return 9
  wait16 "$name" "$tmo" || return 9
  [ "$(nupdates $name)" = "$want" ] || { log "$name: $(nupdates $name) updates, want $want"; return 1; }
}

log "=== 16-rank rehearsal on d1000: canaries, reference, joint, long+resume, checks (FROM=${FROM:-start})"
if gate canaries; then
  PY -c "import torch, torch_npu; torch.npu.set_device(0); x=torch.randn(64,64,device='npu:0'); print('canary NPU-A dev0 ok', float(x.sum()))" >> $LOGS/rehearsal16.log 2>&1 \
    || { log "canary failed on this host"; exit 1; }
  ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 root@$A5_ADDR \
    "docker exec halo-npu /data/halo/envs/gen-venv/bin/python -c \"import torch, torch_npu; torch.npu.set_device(0); x=torch.randn(64,64,device='npu:0'); print('canary a5 dev0 ok', float(x.sum()))\"" 2>&1 | MASK | tee -a $LOGS/rehearsal16.log | grep -a -q "canary a5 dev0 ok" \
    || { log "canary failed on the second host"; exit 1; }
  log "canaries ok"
fi
if gate joint_ref16; then
  run1 joint_ref16 -- --max-updates 3 --accum 320 --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 \
    || { log "=== chain stopped at joint_ref16"; exit 1; }
fi
if gate joint_ref16b; then
  run1 joint_ref16b -- --max-updates 3 --accum 320 --milestone-every 0 --diag-updates 0,1,2 --record-keys --own-records --log-every 1 \
    || { log "=== chain stopped at joint_ref16b"; exit 1; }
fi
if gate joint16; then
  step16 joint16 3 0 "" 1500 -- --diag-updates 0,1,2 --own-records --log-every 1 \
    || { log "=== chain stopped at joint16"; exit 1; }
fi
if gate compare_joint16; then
  PY /data/halo/ops/sync5k_compare.py joint $S/validation/joint_update_prereg.json \
    $S/runs/joint_ref16 $S/runs/joint16 --floor $S/runs/joint_ref16b --out $S/validation/joint16_result.json >> $LOGS/compare.log 2>&1
  rc=$?; log "compare_joint16 rc=$rc"; [ $rc = 0 ] || { log "=== chain stopped at compare_joint16"; exit 1; }
fi
if gate long16; then
  step16 long16 65 30 60 5400 -- --own-records --log-every 5 \
    || { log "=== chain stopped at long16 attempt 1"; exit 1; }
fi
if gate resume_long16; then
  resume16 long16 65 30 -- --own-records --log-every 5 || { log "=== chain stopped at long16 resume"; exit 1; }
  wait16 long16 1800 || { log "=== chain stopped at long16 resume wait"; exit 1; }
  [ "$(nupdates long16)" = 65 ] || { log "long16 after resume: $(nupdates long16) updates, want 65"; exit 1; }
fi
if gate checks; then
  PY /data/halo/ops/sync5k_compare.py epochs $S/runs/long16 --pool $PREP/pool.json --seed 42 \
    --out $S/validation/epochs16_result.json >> $LOGS/compare.log 2>&1
  rc=$?; log "check_epochs16 rc=$rc"; [ $rc = 0 ] || exit 1
  for r in long16 joint16; do
    PY /data/halo/ops/sync5k_compare.py ranks $S/runs/$r >> $LOGS/compare.log 2>&1
    rc=$?; log "check_ranks16 $r rc=$rc"; [ $rc = 0 ] || exit 1
  done
fi
log "=== rehearsal done: joint16 vs reference green, long16 stop@60 + resume to 65 green, checks green"
