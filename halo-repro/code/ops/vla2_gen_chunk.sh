#!/bin/bash
# Second trajectory batch, chunk form (2026-12-02 17:40, on both Ascend machines): SEVERAL episodes of ONE shard in ONE
# process on ONE card. The generator loads its models once and loops over --local-eps, so one process per episode
# (vla2_gen_one.sh, the first form) paid the model load for every candidate: median 74 s per episode against about 53 s
# per episode for the long-lived processes of the R27 batch, with the card holding two loaded processes most of the
# time instead of three. Production arguments and seeds are unchanged; an episode's seeds depend on the shard and its
# own local index only, not on which other episodes share its process.
#   vla2_gen_chunk.sh CARD SHARD_ID EP_CSV OUT_DIR [GEN_DIR]        (inside the halo-npu container)
# EP_CSV: comma-separated local indices of that shard. Ledger (GEN_DIR/card_seconds.jsonl): a start line for every
# episode when the process starts, an end line for each when it ends, the process's seconds split evenly; accepted is
# read from each episode's meta.json. Exits with the generator's return code.
CARD=$1; SHARD=$2; EPS=$3; OUT=$4; V=${GEN_DIR:-/data/halo/diag/vla}
source /data/halo/ops/r22_env.sh "$CARD" || exit 1        # card, paths and the production working directory
IFS=, read -r -a E <<< "$EPS"; N=${#E[@]}; FIRST=${E[0]}; LAST=${E[N-1]}
mkdir -p "$V" "$OUT"; LOG="$V/gen_${SHARD}_${FIRST}-${LAST}.log"; T0=$(date +%s)
for L in "${E[@]}"; do echo "{\"kind\": \"gen\", \"card\": $CARD, \"id\": $(( SHARD * 1000 + L )), \"host\": \"$HOST_TAG\", \"t0\": $T0, \"event\": \"start\"}" >> "$V/card_seconds.jsonl"; done
timeout 45m python /data/halo/ops/fast/motion_gen/generate_sit_traj.py --local-eps "$EPS" --shard-id "$SHARD" --device npu:0 \
    --steps 15 --turn-steps 50 --sit-steps 50 --out "$OUT" </dev/null > "$LOG" 2>&1
RC=$?; T1=$(date +%s); S=$(( (T1 - T0 + N / 2) / N ))
for L in "${E[@]}"; do
  GID=$(( SHARD * 1000 + L )); META="$OUT/episode_${GID}/meta.json"; ACC=none
  [ -s "$META" ] && ACC=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('final_gen_accepted'))" "$META" 2>/dev/null)
  echo "{\"kind\": \"gen\", \"card\": $CARD, \"id\": $GID, \"host\": \"$HOST_TAG\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $S, \"rc\": $RC, \"accepted\": \"$ACC\", \"event\": \"end\"}" >> "$V/card_seconds.jsonl"
  echo "GEN-DONE id=$GID card=$CARD rc=$RC accepted=$ACC chunk=$N seconds=$S"
done
exit $RC
