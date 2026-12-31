#!/bin/bash
# VLA data-scale wave on the re-render, staged: prepare and launch one stage (host side of NPU-A).
#   vla2_scale_prepare.sh SIZE [SIZE ...]          e.g.  vla2_scale_prepare.sh 3 100
# For the sizes given and not launched yet: the nested set (ops/vla2_staged_subsets.py; a size the complete rooms
# cannot fill stops the run with SUBSETS-NOT-READY and nothing is launched), eight sample orders, eight configs
# (ops/vla2_scale_cfg.py: the R22 recipe with the changes of 2026-12-02); one real-data smoke of the largest size on
# a free card (27 updates); then the arms, eight seeds per size (42-47 and 54-55), on the cards with the fewest arms, at most three per
# card (measured fine on 2026-12-02; an arm placed by this run counts on its card at once, see the launch step).
# DRY=1 stops after printing where every arm would go. A failed step stops the run there, so nothing is built on a missing product.
# RETIRED 2026-12-03 16:20 (HALO-VLA转向执行单-20261203, section 1): the sync5k main line alone launches training now.
# The old fan-out launchers refuse while stage/SYNC5K-ONLY exists; arms already training end by themselves.
[ -e /data/halo/diag/vla2/farm5k/stage/SYNC5K-ONLY ] && { echo "RETIRED: $(basename "$0") belongs to the retired per-arm queue (stage/SYNC5K-ONLY); the sync5k main line launches training"; exit 3; }
R=/data/halo/diag/vla2/farm5k; S=$R/stage; PY=/data/halo/envs/gen-venv/bin/python; G=/data/halo/halo-repo/generator
SEEDS="42 43 44 45 46 47 54 55 58 59 60 61 66 67 68 69"   # this host's sixteen seeds of every size (the second host has 48-53, 56-57, 62-65 and 70-73)
mkdir -p $S/data $S/cfg $S/log $S/ckpt
step(){ echo "=== $(date -Iseconds) $*"; }
[ $# -gt 0 ] || { echo "usage: vla2_scale_prepare.sh SIZE [SIZE ...]"; exit 2; }
todo=()
for size in "$@"; do [ -e $S/LAUNCHED_d$size ] || todo+=("$size"); done
[ "${#todo[@]}" -gt 0 ] || { echo "all given sizes launched already"; exit 0; }
step "nested sets: ${todo[*]}"
python3 /data/halo/ops/vla2_staged_subsets.py $R "${todo[@]}" | tee -a $S/subsets.log
for size in "${todo[@]}"; do [ -s $S/data/d$size/dataset/SOURCES.json ] || { echo "SUBSETS-NOT-READY d$size"; exit 1; }; done
step "sample orders (eight seeds per size)"
pids=()
for sd in $SEEDS; do
  for size in "${todo[@]}"; do
    [ -s $S/manifest_d${size}_s$sd.json ] && continue
    docker exec -e PYTHONPATH=$G -w $G halo-npu $PY /data/halo/ops/vla_manifest_build.py $S/manifest_d${size}_s$sd.json \
      --dataset $S/data/d$size/dataset --batch 16 --seed $sd --note "VLA data-scale wave on the re-render, staged, $size episodes" \
      > $S/log/manifest_d${size}_s$sd.log 2>&1 &
    pids+=($!)
  done
done
bad=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=$((bad + 1)); done
[ "$bad" -eq 0 ] || { echo "MANIFEST-FAILED: $bad sample orders (logs $S/log/manifest_d*_s*.log)"; exit 1; }
for size in "${todo[@]}"; do for sd in $SEEDS; do
  [ -s $S/manifest_d${size}_s$sd.json ] || { echo "MANIFEST-FAILED d$size s$sd"; exit 1; }
done; done
grep -h -v -E "Warning|warn|_deprecated" $S/log/manifest_d*_s*.log | tail -n 12 | cut -c1-230 | tee -a $S/subsets.log
step "configs"
docker exec -w $G halo-npu $PY /data/halo/ops/vla2_scale_cfg.py 2>&1 | grep -v -E "Warning|warn" | tee $S/log/configs.log | tail -n 16
for size in "${todo[@]}"; do for sd in $SEEDS; do
  [ -s $S/cfg/vla_d${size}_s$sd.yaml ] || { echo "CONFIG-FAILED d$size s$sd"; exit 1; }
done; done
smoke=${todo[-1]}
if [ ! -e $S/SMOKE-DONE_d$smoke ]; then
  step "real-data smoke: the $smoke-episode set, 27 updates, one arm on a free card"
  CARD=""; for c in 7 6 5 4 3 2 1 0; do grep -q "^$c " $S/arms.txt 2>/dev/null || { CARD=$c; break; }; done
  [ -n "$CARD" ] || CARD=7
  docker exec halo-npu bash -c "cd $G && sed -e 's|  max_updates: 16200|  max_updates: 27|' -e 's|vla2/farm5k/stage/ckpt/vla_d${smoke}_s42|vla2/farm5k/stage/smoke/ckpt|' $S/cfg/vla_d${smoke}_s42.yaml > $S/cfg/smoke_d${smoke}.yaml"
  bash /data/halo/ops/vla_watch.sh start --max-seconds 28800     # the arms and their evaluations outlast the default of four hours
  N0=$(wc -l < $S/log/card_$CARD.log 2>/dev/null || echo 0)      # the card log holds earlier runs too: only what this smoke writes counts
  docker exec halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_scale_train.sh $CARD smoke_d$smoke $S/cfg/smoke_d$smoke.yaml $S/manifest_d${smoke}_s42.json 0 </dev/null >$S/log/smoke_wrap_d$smoke.log 2>&1 &"
  for i in $(seq 1 150); do
    tail -n +$((N0 + 1)) $S/log/card_$CARD.log 2>/dev/null | grep -q -E "CARD-DONE|TRAIN-FAILED|NO-CONFIG|ALREADY-TRAINED" && break
    sleep 20
  done
  tail -n +$((N0 + 1)) $S/log/card_$CARD.log 2>/dev/null | tail -n 4 | cut -c1-200
  [ -s $S/ckpt/smoke_d$smoke/final_model.pt ] || { echo "SMOKE-FAILED (no $S/ckpt/smoke_d$smoke/final_model.pt)"; exit 1; }
  grep -a -E "^\[mirror\]|Train samples|run_record\]" $S/log/train_smoke_d$smoke.log | cut -c1-200
  echo "$(date -Iseconds) smoke of d$smoke on card $CARD" > $S/SMOKE-DONE_d$smoke
fi
step "launch"
# 2026-12-03 08:47, the first form put all six arms of d1000 on card 0 (they failed for want of HBM): it counted, once,
# the arms alive at that moment, and with none alive every card looked equally empty. Now every arm placed counts on
# its card from the moment it is launched, and the alive arms are read again before each placement. DRY=1 only prints.
alive() { docker exec halo-npu ps -eo args | grep -a -o -E -- "--arm vla_d[0-9]+_s[0-9]+" | awk '{print $2}' | sort -u; }
card_of() { awk -v a="$1" '$2 == a {c = $1} END {print c}' $S/arms.txt 2>/dev/null; }
planned=()      # per card (numeric indices: the Mac's bash 3.2 has no associative arrays)
for size in "${todo[@]}"; do
  for sd in $SEEDS; do
    ARM=vla_d${size}_s$sd
    [ -e $S/ckpt/$ARM/final_model.pt ] && { echo "TRAINED $ARM: not started again"; continue; }
    LIVE=$(alive)
    echo "$LIVE" | grep -q -x "$ARM" && { echo "RUNNING $ARM: not started again"; continue; }
    CARD=""; best=99
    for c in 0 1 2 3 4 5 6 7; do
      n=$(echo "$LIVE" | while read -r a; do [ "$(card_of "$a")" = "$c" ] && echo x; done | wc -l)
      n=$((n + ${planned[$c]:-0}))
      if [ "$n" -lt 3 ] && { [ -z "$CARD" ] || [ "$n" -lt "$best" ]; }; then CARD=$c; best=$n; fi
    done
    [ -n "$CARD" ] || { echo "LAUNCH-STOPPED: every card has three arms ($ARM not started)"; exit 1; }
    echo "LAUNCH card=$CARD arm=$ARM (arms on that card after the launch: $((best + 1))) $(date -Iseconds)"
    planned[$CARD]=$(( ${planned[$CARD]:-0} + 1 ))
    [ "${DRY:-0}" = 1 ] && continue
    sed -i "/ $ARM /d" $S/arms.txt        # the line of an earlier start that did not end in a model
    docker exec halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_scale_train.sh $CARD $ARM </dev/null >$S/log/wrap_$ARM.log 2>&1 &"
    echo "$CARD $ARM $(date -Iseconds)" >> $S/arms.txt
  done
  [ "${DRY:-0}" = 1 ] || echo "$(date -Iseconds) $(echo $SEEDS | wc -w) arms of d$size (seeds $SEEDS) launched" > $S/LAUNCHED_d$size
done
echo "$(date -Iseconds) STAGE-DONE ${todo[*]}"
