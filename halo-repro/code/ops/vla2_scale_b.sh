#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Mac side: seeds 48-53 of the staged VLA wave on the second NPU host (2026-12-03).
#   A5_ADDR=<its address> vla2_scale_b.sh SIZE [SIZE ...]          e.g.  A5_ADDR=... vla2_scale_b.sh 3 100
# Seeds 42-47 and 54-55 of every size run on NPU-A (ops/vla2_scale_prepare.sh); these are the other eight, per the standing
# rule that spare cards go into more seeds. The sets, sample orders and configs live on the shared disk and are made on
# NPU-A; then one real-data smoke on the second host's card 7 (27 updates); then the arms on its cards with the
# fewest arms, at most three per card. The address comes from the environment and is written into no file.
# The second host is reached through NPU-A with NPU-A's own key for its subnet.
R=/data/halo/diag/vla2/farm5k; S=$R/stage; G=/data/halo/halo-repo/generator; PY=/data/halo/envs/gen-venv/bin/python
: "${A5_ADDR:?A5_ADDR, the address of the second NPU host, is not set}"
S=/data/halo/diag/vla2/farm5k/stage
SEEDS="48 49 50 51 52 53 56 57 62 63 64 65 70 71 72 73"   # this host's sixteen seeds of every size (NPU-A has 42-47, 54-55, 58-61 and 66-69)
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
# RETIRED 2026-12-03 16:20 (HALO-VLA转向执行单-20261203, section 1): the sync5k main line alone launches training now.
$SSH "$NPU_A_SSH" "[ -e $S/SYNC5K-ONLY ]" 2>/dev/null && { echo "RETIRED: vla2_scale_b.sh belongs to the retired per-arm queue (stage/SYNC5K-ONLY)"; exit 3; }
H=/data/halo/ops/vla2_scale_b_host.sh
a5() { $SSH "$NPU_A_SSH" "ssh -i ~/.ssh/id_rsa_jump -o BatchMode=yes -o ConnectTimeout=15 root@$A5_ADDR \"$*\""; }
step(){ echo "=== $(date -Iseconds) $*"; }
[ $# -gt 0 ] || { echo "usage: A5_ADDR=... vla2_scale_b.sh SIZE [SIZE ...]"; exit 2; }
step "configs (twelve seeds) and sample orders of seeds 48-53 on NPU-A"
$SSH "$NPU_A_SSH" "docker exec -w $G halo-npu $PY /data/halo/ops/vla2_scale_cfg.py 2>&1 | grep -v -E 'Warning|warn' | tail -n 3 | cut -c1-160"
pids=()
for sd in $SEEDS; do
  for size in "$@"; do
    $SSH "$NPU_A_SSH" "[ -s $S/manifest_d${size}_s$sd.json ] || docker exec -e PYTHONPATH=$G -w $G halo-npu $PY /data/halo/ops/vla_manifest_build.py $S/manifest_d${size}_s$sd.json --dataset $S/data/d$size/dataset --batch 16 --seed $sd --note 'VLA data-scale wave on the re-render, staged, $size episodes' > $S/log/manifest_d${size}_s$sd.log 2>&1" &
    pids+=($!)
  done
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
miss=$($SSH "$NPU_A_SSH" "for sd in $SEEDS; do for z in $*; do [ -s $S/manifest_d\${z}_s\$sd.json ] && [ -s $S/cfg/vla_d\${z}_s\$sd.yaml ] || echo missing_d\${z}_s\$sd; done; done")
[ -z "$miss" ] || { echo "PREPARE-FAILED on NPU-A: $miss"; exit 1; }
smoke=${@: -1}
if ! $SSH "$NPU_A_SSH" "[ -s $S/ckpt/smoke_${NPU_B}_d$smoke/final_model.pt ]"; then
  step "real-data smoke on the second host: d$smoke, 27 updates, card 7"
  N0=$($SSH "$NPU_A_SSH" "wc -l < $S/log/card_${NPU_B}_7.log 2>/dev/null || echo 0" | tr -d " ")
  a5 "bash $H smoke $smoke"
  a5 "bash $H wait 7 $N0"
  $SSH "$NPU_A_SSH" "[ -s $S/ckpt/smoke_${NPU_B}_d$smoke/final_model.pt ]" || { echo "SMOKE-FAILED on the second host (no $S/ckpt/smoke_${NPU_B}_d$smoke/final_model.pt)"; exit 1; }
  $SSH "$NPU_A_SSH" "grep -a -E '^\[mirror\]|Train samples|run_record\]' $S/log/train_smoke_${NPU_B}_d$smoke.log | cut -c1-200"
fi
step "launch seeds 48-53 and 56-57"
# Every arm placed by this run counts on its card at once and the arms alive there are read again before each
# placement (the first form counted the live arms once and, with none alive, put all six arms of d1000 on card 0).
planned=()      # per card (numeric indices: the Mac's bash 3.2 has no associative arrays)
for size in "$@"; do
  for sd in $SEEDS; do
    ARM=vla_d${size}_s$sd
    $SSH "$NPU_A_SSH" "[ -e $S/ckpt/$ARM/final_model.pt ]" && { echo "TRAINED $ARM: not started again"; continue; }
    LIVE=$(a5 "bash $H alive")     # only arms still training here hold their card
    echo "$LIVE" | grep -q -x "$ARM" && { echo "RUNNING $ARM: not started again"; continue; }
    CARD=""; best=99
    for c in 0 1 2 3 4 5 6 7; do
      n=$(echo "$arms" | grep "^$c " | awk '{print $2}' | while read -r a; do echo "$LIVE" | grep -q -x "$a" && echo x; done | wc -l | tr -d ' ')
      n=$((n + ${planned[$c]:-0}))
      if [ "$n" -lt 3 ] && { [ -z "$CARD" ] || [ "$n" -lt "$best" ]; }; then CARD=$c; best=$n; fi
    done
    [ -n "$CARD" ] || { echo "LAUNCH-STOPPED: every card of the second host has three arms ($ARM not started)"; exit 1; }
    echo "LAUNCH card=$CARD arm=$ARM (arms on that card after the launch: $((best + 1))) $(date -Iseconds)"
    planned[$CARD]=$(( ${planned[$CARD]:-0} + 1 ))
    [ "${DRY:-0}" = 1 ] && continue
    arms=$(echo "$arms" | grep -v " $ARM ")
    arms="$arms
$CARD $ARM"
    a5 "bash $H arm $CARD $ARM"
  done
  [ "${DRY:-0}" = 1 ] || $SSH "$NPU_A_SSH" "echo \"\$(date -Iseconds) eight arms of d$size (seeds 48-53 and 56-57) launched on the second host\" > $S/LAUNCHED_${NPU_B}_d$size"
done
echo "$(date -Iseconds) STAGE-DONE (second host) $*"
