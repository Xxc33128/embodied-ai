#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# VLA data-scale wave on the re-render: start the evaluation of a weight list on cards (host side, 2026-12-03).
#   vla2_scale_eval_launch.sh LIST_FILE CARD [CARD ...]        e.g.  vla2_scale_eval_launch.sh $S/weights_snapshots.txt 0 1 2 3
#   VLA2_HOST=NPU-B on the second NPU host (names the host in logs and the ledger); without it the host is NPU-A.
# The list (NAME=CHECKPOINT a line, ops/vla2_scale_eval.sh) is dealt round-robin to the cards given, one process per
# card inside the container; the manifests are the lines of stage/eval_manifests.txt. A weight whose checkpoint or
# the run record next to it does not exist yet (an arm still training writes its run record at the end) is skipped, so
# run the launcher again later: evaluated weights are skipped by their DONE file. Run when the cards' training
# arms have ended or left room (npu-smi first): an evaluation takes a card's slot next to the arms.
# A side run on another evaluation set (ops/vla2_scale_eval.sh) passes VLA2_EVAL_DIR, VLA2_MANIFESTS and VLA2_EVAL_TAG
# through to the cards.
S=/data/halo/diag/vla2/farm5k/stage; HOST=${VLA2_HOST:-$NPU_A}
LIST=$1; shift
[ -s "$LIST" ] && [ $# -gt 0 ] || { echo "usage: vla2_scale_eval_launch.sh LIST_FILE CARD [CARD ...]"; exit 2; }
mkdir -p $S/eval_lists $S/log
grep -v -E "^\s*$" "$LIST" > $S/eval_lists/$(basename "$LIST" .txt).all
B=$(basename "$LIST" .txt)__$HOST
i=0; for c in "$@"; do awk -v k=$i -v n=$# 'NR > k && (NR - 1 - k) % n == 0' $S/eval_lists/$(basename "$LIST" .txt).all > $S/eval_lists/${B}_card$c.txt; i=$((i + 1)); done
for c in "$@"; do
  echo "card $c: $(wc -l < $S/eval_lists/${B}_card$c.txt) weights; live arms in this host's container altogether: $(docker exec halo-npu ps -eo args | grep -a -o -E -- '--arm vla_d[0-9]+_s[0-9]+' | sort -u | wc -l)"
  docker exec -e VLA2_HOST=$HOST -e VLA2_EVAL_DIR -e VLA2_MANIFESTS -e VLA2_EVAL_TAG halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_scale_eval.sh $c $S/eval_lists/${B}_card$c.txt </dev/null >$S/log/eval_wrap_${B}_card$c.log 2>&1 &"
done
echo "$(date -Iseconds) evaluation of $(wc -l < $S/eval_lists/$(basename "$LIST" .txt).all) weights started on $HOST cards: $*"
