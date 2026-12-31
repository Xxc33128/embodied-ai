#!/bin/bash
# R22: one pre-registered ID on one card, inside the halo-npu container, started in its own session.
#
#   r22_one.sh CARD SHARD_ID LOCAL_EP OUT_DIR      -> episode id = SHARD_ID * 1000 + LOCAL_EP
#
# Production parameters of qual05 / qual06 are unchanged: WALK / TURN / SIT denoising 15 / 50 / 50,
# walk best-of-16, formal gate (motion_check, tier industry, MuJoCo), at most 6 walk rounds, up to
# 3 tries each for TURN and SIT. --local-eps runs one episode per process; the ids and the
# per-episode seeds are the ones the shard loop would use, so the scenario is still a pure function
# of the seed (the pre-registered one).
# Card time goes to card_seconds.jsonl for the watchdog (ops/r22_watch.py): a start line now, an
# end line when the generator exits, however it exits.
source /data/halo/ops/r22_env.sh "$1" || exit 1
GID=$(( $2 * 1000 + $3 ))
LOG="$R22/gen_${GID}.log"
T0=$(date +%s)
echo "{\"kind\": \"gen\", \"card\": $1, \"id\": $GID, \"shard_id\": $2, \"local_ep\": $3, \"t0\": $T0, \"event\": \"start\"}" >> "$R22/card_seconds.jsonl"
echo "ONE-T0 $(date -Iseconds) card=$1 id=$GID shard=$2 local_ep=$3 out=$4"
python motion_gen/generate_sit_traj.py --local-eps "$3" --shard-id "$2" --device npu:0 \
    --steps 15 --turn-steps 50 --sit-steps 50 --out "$4" </dev/null > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
META="$4/episode_${GID}/meta.json"
ACC=none
[ -s "$META" ] && ACC=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('final_gen_accepted'))" "$META" 2>/dev/null)
echo "{\"kind\": \"gen\", \"card\": $1, \"id\": $GID, \"shard_id\": $2, \"local_ep\": $3, \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC, \"accepted\": \"$ACC\", \"event\": \"end\"}" >> "$R22/card_seconds.jsonl"
echo "ONE-DONE id=$GID rc=$RC accepted=$ACC seconds=$((T1 - T0))"
grep -a "^\[sit\]" "$LOG" | tail -8 | cut -c1-400
