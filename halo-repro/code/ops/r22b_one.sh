#!/bin/bash
# R22 second batch: one pre-registered id on one card with the fast-path launcher (inside the halo-npu
# container).   r22b_one.sh CARD SHARD_ID LOCAL_EP OUT_DIR      -> episode id = SHARD_ID * 1000 + LOCAL_EP
# Production arguments and seeds unchanged; the launcher switches off the fused transformer-encoder
# fast path, so the denoiser runs on the NPU. Card time is logged as kind "gen2" (own ceiling).
CARD=$1; SHARD=$2; LOCAL=$3; OUT=$4
source /data/halo/ops/r22_env.sh "$CARD" || exit 1
GID=$(( SHARD * 1000 + LOCAL ))
LOG="$R22/gen2_${GID}.log"
T0=$(date +%s)
echo "{\"kind\": \"gen2\", \"card\": $CARD, \"id\": $GID, \"shard_id\": $SHARD, \"local_ep\": $LOCAL, \"t0\": $T0, \"event\": \"start\"}" >> "$R22/card_seconds.jsonl"
python /data/halo/ops/fast/motion_gen/generate_sit_traj.py --local-eps "$LOCAL" --shard-id "$SHARD" --device npu:0 \
    --steps 15 --turn-steps 50 --sit-steps 50 --out "$OUT" </dev/null > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
META="$OUT/episode_${GID}/meta.json"
ACC=none
[ -s "$META" ] && ACC=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('final_gen_accepted'))" "$META" 2>/dev/null)
echo "{\"kind\": \"gen2\", \"card\": $CARD, \"id\": $GID, \"shard_id\": $SHARD, \"local_ep\": $LOCAL, \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC, \"accepted\": \"$ACC\", \"event\": \"end\"}" >> "$R22/card_seconds.jsonl"
echo "ONE-DONE id=$GID rc=$RC accepted=$ACC seconds=$((T1 - T0)) $(grep -a '^\[sit\] ep' "$LOG" | grep -a DONE | tail -1 | cut -c1-90)"
