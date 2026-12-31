#!/bin/bash
# The synchronous training script with absolute paths and the environment every rank needs (host side of NPU-A or of
# the second NPU host; 2026-12-03).  The code is the job's own copy under /data/halo/diag/vla2/sync5k/code, not the
# tree the arms of the first batch read, so their running processes and automatic evaluations see no change.
#   SYNC5K_CARD=7 SYNC5K_LOG=... sync5k_launch.sh incontainer single -- ARGS     one process INSIDE the container
#   SYNC5K_LOG=... sync5k_launch.sh incontainer 8 -- ARGS                          eight ranks on this node, INSIDE
#   SYNC5K_RANKS_PER_CARD=2 SYNC5K_LOG=... sync5k_launch.sh incontainer 16 -- ARGS   sixteen ranks on this node's eight cards (two a card)
#   SYNC5K_LOG=... sync5k_launch.sh crossnet 8 -- ARGS                             eight ranks INSIDE, master on the VXLAN link
#   SYNC5K_CARD=7 sync5k_launch.sh single -- ARGS                                  one process through nsenter (DEAD, see below)
#   sync5k_launch.sh NODE_RANK NNODES MASTER_ADDR MASTER_PORT -- ARGS              one node's eight ranks through nsenter (DEAD)
# 2026-12-03 16:20: a host daemon (sysmonitor) kills nsenter-started processes within about two minutes (two smoke
# runs, SIGTERM then SIGKILL, journal has the records; docker exec -d processes like the arms and the farm survive),
# so everything that does not need the host network runs INSIDE the container: single-node tests in the incontainer
# mode, with torchrun's master on the container's own 127.0.0.1. The nsenter modes are dead for the cross-node job
# too (2026-12-04): the driver's UDA layer rejects NPU opens from the host namespace — use crossnet instead.
S=/data/halo/diag/vla2/sync5k
SCRIPT=$S/code/generator/scripts/train_sync.py
ENVV="ASCEND_RT_VISIBLE_DEVICES=\${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} PYTHONPATH=$S/code/generator HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1"
if [ "$1" = crossnet ]; then
    # 2026-12-04: the cross-node form. The ranks run in the EXISTING halo-npu container (proven device access; the
    # driver rejects host-network containers and freshly created ones while another container holds the cards) and
    # reach the other node through the VXLAN link of ops/sync5k_crossnet.sh — the interface inside the containers
    # is always peer-halo, and HCCL pins to it. The host-network and macvlan/ipvlan forms are dead: see that script.
    shift
    mode=$1; shift
    [ "${1:-}" = -- ] && shift
    LOG=${SYNC5K_LOG:?SYNC5K_LOG is not set}
    [ "$mode" = 8 ] || { echo "crossnet mode: 8" >&2; exit 2; }
    Q=$(printf ' %q' "$@")
    exec docker exec -d -w $S/code/generator halo-npu /bin/bash -c \
        "export $ENVV HCCL_SOCKET_IFNAME=peer-halo SYNC5K_RANKS_PER_CARD=${SYNC5K_RANKS_PER_CARD:-1} GLOO_SOCKET_IFNAME=${SYNC5K_GLOO_IFNAME:-peer-halo};
         /data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=${SYNC5K_NNODES:?} --node_rank=${SYNC5K_NODE_RANK:?} --nproc_per_node=${SYNC5K_NPROC:-8} --master_addr=${SYNC5K_MASTER:?} --master_port=${SYNC5K_PORT:-29500} --max_restarts=0 $SCRIPT$Q >> $LOG 2>&1"
fi
if [ "$1" = incontainer ]; then
    shift
    mode=$1; shift
    [ "${1:-}" = -- ] && shift
    LOG=${SYNC5K_LOG:?SYNC5K_LOG is not set (docker exec -d detaches; the job writes this log itself)}
    case "$mode" in
      single)
        Q=$(printf ' %q' "$@")
        exec docker exec -d -w $S/code/generator -e ASCEND_RT_VISIBLE_DEVICES=${SYNC5K_CARD:-0} \
            -e PYTHONPATH=$S/code/generator -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 \
            halo-npu /bin/bash -c "/data/halo/envs/gen-venv/bin/python $SCRIPT$Q >> $LOG 2>&1" ;;
      *[!0-9]*|'') echo "incontainer mode: single or a number of ranks (8, or 4 for the 4 x 80 layout of a test)" >&2; exit 2 ;;
    esac
    # N ranks on this node's cards (SYNC5K_CARDS names others): 8 for the 8 x 40 layout of one node; with several ranks
    # a card (SYNC5K_RANKS_PER_CARD=k, 2026-12-08: 16 x 20 with k = 2, 32 x 10 with k = 4) the cards are N / k
    Q=$(printf ' %q' "$@")
    exec docker exec -d -w $S/code/generator halo-npu /bin/bash -c \
        "export ASCEND_RT_VISIBLE_DEVICES=${SYNC5K_CARDS:-$(seq -s, 0 $((mode / ${SYNC5K_RANKS_PER_CARD:-1} - 1)))} PYTHONPATH=$S/code/generator HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 SYNC5K_RANKS_PER_CARD=${SYNC5K_RANKS_PER_CARD:-1} GLOO_SOCKET_IFNAME=${SYNC5K_GLOO_IFNAME:-lo};
         /data/halo/envs/gen-venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=$mode --master_addr=127.0.0.1 --master_port=${SYNC5K_PORT:-29500} --max_restarts=0 $SCRIPT$Q >> $LOG 2>&1"
fi
export SYNC5K_ENV="ASCEND_RT_VISIBLE_DEVICES=${SYNC5K_CARD:-0,1,2,3,4,5,6,7} PYTHONPATH=$S/code/generator HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1"
if [ "$1" = single ]; then
    shift
    [ "${1:-}" = -- ] && shift
    exec bash /data/halo/ops/sync5k_exec.sh /data/halo/envs/gen-venv/bin/python "$SCRIPT" "$@"
fi
[ $# -ge 5 ] && [ "$5" = -- ] || { echo "usage: see the header of this script" >&2; exit 2; }
set -- "$1" "$2" "$3" "$4" "$SCRIPT" "${@:6}"
exec bash /data/halo/ops/sync5k_torchrun.sh "$@"
