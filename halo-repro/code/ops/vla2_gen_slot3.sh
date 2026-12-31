#!/bin/bash
# Second trajectory batch, chunk form, one slot (inside the halo-npu container), corrected partition (2026-12-02 19:00).
# It takes the ids of the list whose POSITION modulo NSLOTS equals N -- the position is the id's place in the list,
# the same for every slot at every moment -- groups consecutive ones of the same shard into chunks of CHUNK episodes
# and runs the chunks one after another on one card (ops/vla2_gen_chunk.sh); an id that has a directory when its turn
# comes is skipped. The first chunk-form slots (vla2_gen_slot2.sh) counted the position only over the ids without a
# directory at that moment, so the positions shifted while other slots finished their episodes: 381 ids were generated
# twice (two slots of the same card) and 167 were never visited; ops/vla2_gen_fixup.py lists both for a rerun.
# Stops taking chunks once the stop file of its drive directory exists. A chunk whose process did not end well has its
# episodes without a directory tried once more, one per process.
#   vla2_gen_slot3.sh CARD N NSLOTS LIST OUT_DIR GEN_DIR [CHUNK]
CARD=$1; N=$2; NS=$3; LIST=$4; OUTD=$5; D=$6; CH=${7:-8}
i=0; n=0; ids=()
run_chunk(){   # the pending ids as one chunk
  [ ${#ids[@]} -gt 0 ] || return 0
  if [ -e "$D/GEN-STOP" ]; then echo "SLOT $N: stop file present, not starting chunk ${ids[0]}-${ids[${#ids[@]}-1]}"; ids=(); return 0; fi
  SHARD=$(( ${ids[0]} / 1000 )); EPS=""
  for G in "${ids[@]}"; do EPS="$EPS,$(( G % 1000 ))"; done; EPS=${EPS#,}
  GEN_DIR="$D" HOST_TAG=$(hostname -s) bash /data/halo/ops/vla2_gen_chunk.sh "$CARD" "$SHARD" "$EPS" "$OUTD"; RC=$?
  if [ "$RC" != 0 ]; then
    echo "SLOT $N: chunk $EPS ended with rc $RC; its episodes without a directory are tried once more, one per process"
    for G in "${ids[@]}"; do
      [ -e "$D/GEN-STOP" ] && break
      [ -d "$OUTD/episode_$G" ] && continue
      GEN_DIR="$D" HOST_TAG=$(hostname -s) bash /data/halo/ops/vla2_gen_chunk.sh "$CARD" "$SHARD" "$(( G % 1000 ))" "$OUTD"
    done
  fi
  n=$(( n + ${#ids[@]} )); ids=()
}
for GID in $(cat "$LIST"); do
  MINE=$(( i % NS )); i=$(( i + 1 ))          # the position counts every id of the list, done or not
  [ "$MINE" -ne "$N" ] && continue
  [ -d "$OUTD/episode_$GID" ] && { echo "SLOT $N: id $GID has a directory already, skipped"; continue; }
  [ ${#ids[@]} -gt 0 ] && [ $(( ${ids[${#ids[@]}-1]} / 1000 )) -ne $(( GID / 1000 )) ] && run_chunk
  ids+=("$GID"); [ ${#ids[@]} -ge "$CH" ] && run_chunk
done
run_chunk
echo "SLOT $N DONE card $CARD generated $n ids $(date -Iseconds)"
