#!/bin/bash
# R22 one-shot evaluation (host side of NPU-A): the nine frozen weights on the new sources of the
# frozen manifest, three cards in parallel (three weights each), then the reporter.
#   r22_final.sh [C1 C2 C3]     (default cards 6 7 5)
# Started only when every id of the batch is closed and its sources are locked in
# /data/halo/diag/r22/manifest.json. Evaluation time is reported on its own (not generation cap).
MAN=/data/halo/diag/r22/manifest.json
OUT=/data/halo/diag/r22/eval
C1=${1:-6}; C2=${2:-7}; C3=${3:-5}
[ -s "$MAN" ] || { echo "no manifest: $MAN"; exit 1; }
mkdir -p "$OUT"
for G in "g1 $C1 h3_m_t0_s42 h3_n_t0_s42 eq3t_u214" "g2 $C2 h3_m_t0_s43 h3_m_t0_s44 h3_n_t0_s43" "g3 $C3 h3_m_t0_s45 h3_m_t0_s46 h3_n_t0_s44"; do
  set -- $G; TAG=$1; CARD=$2; shift 2
  docker exec -d halo-npu bash -c "bash /data/halo/ops/r22_eval.sh $CARD r22_eval.py --manifest $MAN --out $OUT --weights $* </dev/null >$OUT/eval_$TAG.log 2>&1"
  echo "launched eval $TAG on card $CARD: $*"
done
