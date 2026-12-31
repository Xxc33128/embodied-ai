#!/bin/bash
# One-shot evaluation of a frozen manifest, host side of NPU-A. Tasks = (weight, shard of the
# manifest's sources), dealt round-robin over the queues, one task at a time per queue. A card may
# carry several queues (list it several times). Every task writes into OUT (its own weight / episode
# folders) and its own pre-flight record. The reporter is not run here: it refuses an incomplete set.
#   r22_eval_launch.sh MANIFEST OUT NSSHARD CARD [CARD ...]      (evaluation time is not generation cap)
MAN=$1; OUT=$2; NS=$3; shift 3
CARDS=("$@")
[ ${#CARDS[@]} -ge 1 ] && [ -s "$MAN" ] || { echo "usage: r22_eval_launch.sh MANIFEST OUT NSSHARD CARD..."; exit 1; }
mkdir -p "$OUT"
FILES=$(python3 - "$MAN" "$NS" "$OUT" "${CARDS[@]}" <<'EOF'
import json
import sys

man, ns, out, cards = json.load(open(sys.argv[1])), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
srcs = [s["episode_id"] for s in man["sources"]]
shards = [sorted(srcs[i::ns]) for i in range(ns)]
queues = [(c, []) for c in cards]
k = 0
for w in man["weights"]:                                   # weights first: a slow queue still completes whole weights late
    for sh in shards:
        queues[k % len(queues)][1].append("--manifest %s --out %s --weights %s --sources %s" % (sys.argv[1], out, w["name"], " ".join(map(str, sh))))
        k += 1
for i, (c, lines) in enumerate(queues):
    with open("%s/queue_%d_card%s.txt" % (out, i, c), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("%s/queue_%d_card%s.txt" % (out, i, c))
EOF
)
echo "$FILES" | xargs -n 1 sh -c 'echo "$(wc -l < "$0") tasks: $0"'
while IFS= read -r Q; do
  CARD=${Q##*_card}; CARD=${CARD%.txt}
  setsid nohup bash /data/halo/ops/r22_eval_queue.sh "$CARD" "$Q" </dev/null >"${Q%.txt}.log" 2>&1 &
  echo "queue $(basename "$Q") on card $CARD started"
  sleep 2
done <<< "$FILES"
