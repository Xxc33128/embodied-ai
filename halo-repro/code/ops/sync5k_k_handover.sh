#!/bin/bash
# Several ranks a card: the handover into the layout (2026-12-08; on the node whose eight cards are free, inside its
# halo-npu container). The formal run will resume a checkpoint that was made at one rank a card at K ranks a card, so
# that is what is measured on d1000: update 0 at 8 x 40, stopped with a full checkpoint (--stop-after 1); updates 1 and
# 2 resumed at 8K x (320 / 8K) with --resume (the ranks beyond the eighth have no random state file of their own: the
# handover branch of training/sync_trainer.py resume); then ops/sync5k_compare.py joint against the straight run of that
# layout (runs/k<K>_<8K>x<A> from ops/sync5k_k_test.sh — the reference here, as in the morning's switch test) at the
# registered tolerances. The job of this container must have been stopped first: both legs take all eight cards.
#   bash sync5k_k_handover.sh K [CODE_DIR]
# Output: runs/kh_1to<K>/, logs/kh_1to<K>.log and _compare.log, validation/kh_1to<K>_vs_straight.json; exit 0 when it passed
S=/data/halo/diag/vla2/sync5k
K=${1:?ranks a card}; CODE=${2:-$S/code_pp/generator}
A=$((320 / (8 * K))); [ $((8 * K * A)) = 320 ] || { echo "$K ranks a card do not split the 320 micro-batches of an update" >&2; exit 2; }
NAME=kh_1to$K; STRAIGHT=k${K}_$((8 * K))x$A
RUN=$S/runs/$NAME; LOG=$S/logs/$NAME.log
PORT=${SYNC5K_TEST_PORT:-$((29561 + 10 * K))}
PLAN='[{"from":1,"until":5,"type":"constant","start":0.001,"end":0.001}]'
BASE="--config $S/cfg/d1000_sync.yaml --prep-dir $S/prep/d1000 --run-dir $RUN --max-updates 3 --milestone-every 0 --record-keys --own-records --log-every 1 --plan '$PLAN'"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
alive(){ docker exec halo-npu bash -c "ps -eo args | grep -a -c '[t]rain_sync.py.*runs/$NAME'" 2>/dev/null; }
wait_end(){ local t0=$(date +%s); while [ "$(alive)" != 0 ]; do
  [ $(( $(date +%s) - t0 )) -gt 1500 ] && { log "$NAME: a leg did not end within 25 min"; return 124; }; sleep 10; done; }
[ -e $S/runs/$STRAIGHT/updates.jsonl ] || { echo "no straight run $STRAIGHT (ops/sync5k_k_test.sh $K $((8 * K)) $A first)" >&2; exit 2; }
[ "$(docker exec halo-npu bash -c 'ps -eo args | grep -a -c "[t]rain_sync"')" = 0 ] || { echo "train_sync runs in this container: stop it first" >&2; exit 3; }
[ -e $RUN ] && { mkdir -p $S/runs/_to_delete; mv $RUN $S/runs/_to_delete/${NAME}_$(date +%Y%m%d_%H%M%S); }
mkdir -p $RUN; : > $LOG
log "$NAME: update 0 at 8 x 40, then a full checkpoint (--stop-after 1)"
docker exec -d -w $CODE -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=$CODE -e SYNC5K_RANKS_PER_CARD=1 \
  -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 \
  -e GLOO_SOCKET_IFNAME=lo \
  halo-npu /bin/bash -c "/data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_addr=127.0.0.1 --master_port=$PORT --max_restarts=0 $CODE/scripts/train_sync.py $BASE --stop-after 1 --accum 40 \
    --diag-updates 0 >> $LOG 2>&1"
wait_end || exit 124
[ -s $RUN/train_ckpt/latest ] && log "checkpoint $(cat $RUN/train_ckpt/latest) after $(grep -a -c '"update"' $RUN/updates.jsonl) update(s)" \
  || { log "no checkpoint: the second leg is not started; $(grep -a -i -E 'error|traceback|refus' $LOG | tail -n 3 | cut -c1-200)"; exit 5; }
log "$NAME: updates 1 and 2 resumed at $((8 * K)) x $A ($K a card)"
docker exec -d -w $CODE -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=$CODE -e SYNC5K_RANKS_PER_CARD=$K \
  -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 \
  -e GLOO_SOCKET_IFNAME=lo \
  halo-npu /bin/bash -c "/data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=$((8 * K)) \
    --master_addr=127.0.0.1 --master_port=$((PORT + 1)) --max_restarts=0 $CODE/scripts/train_sync.py $BASE --resume --accum $A \
    --diag-updates 0,1,2 >> $LOG 2>&1"
wait_end || exit 124
log "$NAME ended: $(grep -a -c '"update"' $RUN/updates.jsonl) updates; $(grep -a 'attempt .* ended' $LOG | tail -n 1 | cut -c1-160); $(grep -a 'layout' $LOG | tail -n 1 | cut -c1-200)"
docker exec -w $S/code/generator halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/sync5k_compare.py joint \
  $S/validation/joint_update_prereg.json $S/runs/$STRAIGHT $RUN --out $S/validation/${NAME}_vs_straight.json \
  > $S/logs/${NAME}_compare.log 2>&1
log "$NAME against the straight run $STRAIGHT: rc=$?"
