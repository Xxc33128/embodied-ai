#!/bin/bash
# R27: one node of the two-node training, under torchrun (one process per node, one T4 each).
#   r27_ddp_node.sh NODE MASTER ITERS NUM_ENVS SEED RUN_NAME [TRAIN_ARGS...]
# NODE 0 is GPU-A (rank 0: its checkpoints are the ones that count), NODE 1 is GPU-B. The seeds differ so the two
# halves sample different clips, start frames and perturbations; RSL-RL broadcasts rank 0's initial parameters and
# averages the gradients, so both nodes carry one model. Env R27_RESUME="LOAD_RUN CHECKPOINT" continues a run from
# that checkpoint on both nodes (each node must have it under the same relative path). Training data goes through
# the TRAIN_ARGS (--motion_data_folder ...). Logs: /data/halo/diag/r27/logs/ddp_node<N>_<time>_<RUN_NAME>.log
. /data/halo/ops/r27_t4_env.sh
NODE=$1; MASTER=$2; ITERS=$3; NENV=$4; SEED=$5; RUN=$6; shift 6
PORT=29505
for i in $(seq 1 24); do        # after a killed process the card takes a few seconds to let go; wait for it
  [ "$(r27_busy)" -eq 0 ] && [ "$(r27_free_mb)" -gt 14000 ] && break; sleep 5
done
[ "$(r27_busy)" -eq 0 ] || { echo "DDP: GPU busy ($(r27_busy) compute apps), not started"; exit 3; }
cd "$TRK" || exit 1
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_PIN_ENV_CLIP MOTION_START_SAMPLING
export MOTION_STORE=cpu OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp
mkdir -p "$R27/tmp" "$R27/logs"
LOG=$R27/logs/ddp_node${NODE}_$(date +%m%d_%H%M%S)_$RUN.log
RESUME=()
if [ -n "${R27_RESUME:-}" ]; then read -r LR CKPT <<< "$R27_RESUME"; RESUME=(--resume --load_run "$LR" --checkpoint "$CKPT"); fi
TMO=$(( ITERS * 60 + 2400 ))
H=$(hostname); T0=$(date +%s)
echo "DDP-T0 $(date -Iseconds) node=$NODE host=$H iters=$ITERS envs=$NENV seed=$SEED run=$RUN resume=${R27_RESUME:-none} timeout=$TMO train_sha=$(sha256sum training/scripts/rsl_rl/train.py | cut -c1-16) commands_sha=$(sha256sum training/source/halo_tracker/halo_tracker/tasks/manager_based/tracking/g1/mdp/commands.py | cut -c1-16) args=$*"
timeout -s INT --kill-after=120 "$TMO" "$PY_DIR/torchrun" --nnodes 2 --nproc_per_node 1 --node_rank "$NODE" \
  --master_addr "$MASTER" --master_port "$PORT" training/scripts/rsl_rl/train.py --distributed --headless \
  --task Halo-MotionTracking-Robot_Terrain-PreRL --num_envs "$NENV" --max_iterations "$ITERS" --seed "$SEED" \
  --run_name "$RUN" "${RESUME[@]}" "$@" > "$LOG" 2>&1 &
PID=$!
PEAK=$(r27_monitor "$PID" "$LOG.mon" | tail -n 1)
wait "$PID"; RC=$?
T1=$(date +%s)
RUNDIR=$(ls -dt logs/rsl_rl/motion_tracking_scene_prerl/*_"$RUN" 2>/dev/null | head -1)
echo "DDP-DONE $(date -Iseconds) node=$NODE host=$H rc=$RC seconds=$((T1 - T0)) peak_mb=$PEAK run=$RUNDIR ckpts=$(ls "$RUNDIR"/model_*.pt 2>/dev/null | xargs -n1 basename 2>/dev/null | sort -V | tail -n 3 | tr '\n' ' ')"
echo "{\"host\": \"$H\", \"kind\": \"train_ddp\", \"node\": $NODE, \"run\": \"$RUN\", \"iters\": $ITERS, \"num_envs\": $NENV, \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"peak_mb\": \"$PEAK\", \"rc\": $RC}" >> "$R27/logs/seconds.jsonl"
grep -a "Traceback\|Error\]\|Learning iteration" "$LOG" | cut -c1-260 | tail -n 5
exit $RC
