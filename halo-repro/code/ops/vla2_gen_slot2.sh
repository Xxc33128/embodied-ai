#!/bin/bash
# Second trajectory batch, chunk form: one slot (inside the halo-npu container). It takes the ids of the list that have
# no episode directory yet and whose index modulo NSLOTS equals N, groups consecutive ones of the same shard into
# chunks of CHUNK episodes, and runs the chunks one after another on one card (ops/vla2_gen_chunk.sh). Stops taking
# chunks once the stop file of its drive directory exists. A chunk whose process did not end well has its episodes
# without a directory tried once more, one per process.
#   vla2_gen_slot2.sh CARD N NSLOTS LIST OUT_DIR GEN_DIR [CHUNK]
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
  [ -d "$OUTD/episode_$GID" ] && continue
  if [ $(( i % NS )) -ne "$N" ]; then i=$(( i + 1 )); continue; fi
  i=$(( i + 1 ))
  [ ${#ids[@]} -gt 0 ] && [ $(( ${ids[${#ids[@]}-1]} / 1000 )) -ne $(( GID / 1000 )) ] && run_chunk
  ids+=("$GID"); [ ${#ids[@]} -ge "$CH" ] && run_chunk
done
run_chunk
echo "SLOT $N DONE card $CARD generated $n ids $(date -Iseconds)"
