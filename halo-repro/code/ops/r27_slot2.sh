#!/bin/bash
# R27: one slot of the candidate batch, inside the halo-npu container, with a tag for its logs (the first launch's
# script, r27_slot.sh, names its logs by card and slot only; a rerun with a wider local range would overwrite them).
# The generator runs ONCE for all the slot's episodes (its start-up is paid once), with the fast-path launcher and
# the production arguments of R22: WALK / TURN / SIT denoising 15 / 50 / 50, walk best-of-16, formal gate
# (motion_check, industry).
#   r27_slot2.sh TAG CARD SLOT N_LOCAL SLOTS        episode id = (200 + CARD) * 1000 + local,
#                                                 local = SLOT, SLOT+SLOTS, ... below N_LOCAL
# Seeds are the generator's own function of --seed 0, the shard id and the local index, so an episode is the same
# whichever slot or process makes it; --skip-existing skips episodes whose spec and qpos exist already (accepted or
# rejected alike), so a wider range only makes the new ones. Card time is measured by the watchdog
# (ops/r27_watch.py) from what runs on each card, not by this script.
TAG=$1; CARD=$2; SLOT=$3; N=$4; SLOTS=${5:-3}
source /data/halo/ops/r22_env.sh "$CARD" || exit 1
SHARD=$(( 200 + CARD ))
OUT=/data/halo/data/motion/r27_cand
R27=/data/halo/diag/r27
mkdir -p "$OUT" "$R27/log"
EPS=$(seq "$SLOT" "$SLOTS" "$((N - 1))" | tr '\n' ',' | sed 's/,$//')
N_EPS=$(( (N - SLOT + SLOTS - 1) / SLOTS ))
LOG=$R27/log/slot_${TAG}_card${CARD}_$SLOT.log
echo "SLOT-T0 $(date -Iseconds) tag=$TAG card=$CARD slot=$SLOT shard=$SHARD episodes=$N_EPS of_local_max=$N slots=$SLOTS first=${EPS:0:40} omp=${OMP_NUM_THREADS:-1}"
python /data/halo/ops/fast/motion_gen/generate_sit_traj.py --local-eps "$EPS" --shard-id "$SHARD" --device npu:0 \
    --steps 15 --turn-steps 50 --sit-steps 50 --skip-existing --out "$OUT" </dev/null > "$LOG" 2>&1
RC=$?
echo "SLOT-DONE $(date -Iseconds) tag=$TAG card=$CARD slot=$SLOT rc=$RC"
