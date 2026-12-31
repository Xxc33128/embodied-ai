#!/bin/bash
# THIS node for the synchronous job (2026-12-08): what runs in its container, the run's log, the host's memory and load,
# and npu-smi sampled SAMPLES times 3 s apart (per card: the mean AICore % and the largest HBM, from the line npu-smi
# prints for each card). Host side of NPU-A or of the second host; nothing is changed.
#   bash sync5k_node_status.sh [RUN_NAME] [SAMPLES]        default d5000_s42, 10 samples
NAME=${1:-d5000_s42}; N=${2:-10}
S=/data/halo/diag/vla2/sync5k
echo "[$(date +%H:%M:%S)] train_sync processes in the container: $(docker exec halo-npu bash -c 'ps -eo args | grep -a -c "[t]rain_sync"' 2>/dev/null); of $NAME: $(docker top halo-npu -eo pid,args 2>/dev/null | awk -v n="$NAME" '$0 ~ n && /train_sync/ && !/awk/' | wc -l); cards held by others: $(bash /data/halo/ops/sync5k_cards.sh none | awk '{print $1}')"
echo "updates recorded in runs/$NAME: $(wc -l < $S/runs/$NAME/updates.jsonl 2>/dev/null); latest checkpoint $(cat $S/runs/$NAME/train_ckpt/latest 2>/dev/null); STOP $( [ -e $S/runs/$NAME/STOP ] && echo present || echo absent)"
for l in formal_there.log formal_here.log formal_node0.log formal_node1.log; do
  [ -f $S/logs/$l ] && echo "$l (last written $(date -r $S/logs/$l +%H:%M:%S)): $(grep -a -E 'resumed from|synchronous training|attempt .* ended|Traceback|Error|EI[0-9]{4}' $S/logs/$l | tail -n 1 | cut -c1-220)"
done
L=$S/logs/formal_there.log; [ "$(cat $S/best_k2 2>/dev/null)" ] && L=$S/logs/formal_node1.log
if [ -f "$L" ]; then   # a start that has not reached its first update yet: what the ranks are doing
  echo "message kinds in the last 300 lines of $(basename $L) ($(wc -l < "$L") lines):"
  tail -n 300 "$L" | cut -c1-90 | sed -E 's/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -n 5
fi
docker exec halo-npu bash -c "ps -eo stat,pcpu,rss,args | grep -a '[t]rain_sync.py'" 2>/dev/null | awk '
  { n++; st[$1]++; c += $2; r += $3 } END { if (n) { printf "train_sync processes: %d, mean CPU %.0f%% each, RSS altogether %.0f GB, states:", n, c / n, r / 1048576;
  for (k in st) printf " %s x%d", k, st[k]; print "" } }'
free -g | awk 'NR==2{print "host memory: used " $3 " GB, available " $7 " GB of " $2}'; uptime | sed -E 's/.*load/load/'
for i in $(seq 1 "$N"); do npu-smi info 2>/dev/null | grep -a "0000:" | awk '{printf "%s %s %s\n", NR - 1, $6, $10}'; sleep 3; done | awk -v n="$N" -v secs=$((3 * N)) '
  { c[$1]++; a[$1] += $2; if ($3 + 0 > m[$1]) m[$1] = $3 }
  END { printf "npu-smi, %d samples over %d s, per card: mean AICore", n, secs; for (i = 0; i < 8; i++) printf " %d%%", a[i] / c[i];
        printf " | max HBM"; for (i = 0; i < 8; i++) printf " %.1f", m[i] / 1024; print " GB" }'
