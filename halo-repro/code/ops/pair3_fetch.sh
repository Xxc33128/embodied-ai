#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Pairing test (Mac side, 2026-12-09): fetch recordings from one T4 host into ops/pair3/video/raw/.
#   bash ops/pair3_fetch.sh GPU-A|GPU-B json [NAME ...]     the per-step records (.json) only — for the readout
#   bash ops/pair3_fetch.sh GPU-A|GPU-B all [NAME ...]      records, both videos and the two last-frame images
#   bash ops/pair3_fetch.sh GPU-A|GPU-B seconds             logs/seconds.jsonl and the GPU samples
# Without NAME: everything in /data/halo/diag/pair3/video on that host (for "seconds": the logs). GPU-A is reached
# directly; GPU-B through NPU-A (its address is read from the parent workspace's AGENTS.md and never printed).
# The files are packed on the host, the archive's sha256 is compared after the transfer, and files already in raw/
# are not replaced.
W=$HALO_WORKSPACE
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
RAW="$(cd "$(dirname "$0")/pair3/video/raw" && pwd)"
SCR="$W/_to_delete/pair3_scratch_20261209"
HOST=$1; WHAT=$2; shift 2
[ "$#" -eq 0 ] && set -- ""
mkdir -p "$RAW" "$SCR/fetch_$HOST"
tgz=/data/halo/diag/pair3/fetch_$HOST.tgz
if [ "$HOST" = "$GPU_A" ]; then
  pack() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'bash -s' <<EOF
$PACK && cd /data/halo/diag/pair3 && rm -f $tgz && tar czf $tgz $LIST && sha256sum $tgz | cut -c1-64 && stat -c %s $tgz
EOF
  }
  stream() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" "cat $tgz"; }
elif [ "$HOST" = "$GPU_B" ]; then
  IP2=$GPU_B_ADDR
  [ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }
  pack() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'bash -s'" <<EOF
$PACK && cd /data/halo/diag/pair3 && rm -f $tgz && tar czf $tgz $LIST && sha256sum $tgz | cut -c1-64 && stat -c %s $tgz
EOF
  }
  stream() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'cat $tgz'"; }
else
  echo "usage: pair3_fetch.sh $GPU_A|$GPU_B json|all|seconds [NAME ...]"; exit 2
fi
case "$WHAT" in
  json)   PACK='cd /data/halo/diag/pair3/video'; LIST=$(for n in "$@"; do [ -n "$n" ] && echo "video/$n.json"; done | tr '\n' ' ')
          [ -n "$LIST" ] || LIST="$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'ls /data/halo/diag/pair3/video/*.json 2>/dev/null | wc -l' 2>/dev/null | sed 's/.*/video\/*.json/')";;
  all)    PACK='cd /data/halo/diag/pair3'; LIST=$(for n in "$@"; do [ -n "$n" ] && for s in .json .mp4 _close.mp4 _last_wide.png _last_close.png; do echo "video/$n$s"; done; done | tr '\n' ' ')
          [ -n "$LIST" ] || LIST="video";;
  seconds) PACK='cd /data/halo/diag/pair3'; LIST="logs/seconds.jsonl $( [ "$HOST" = "$GPU_A" ] && echo verify_npz.json logs/gpu_$GPU_A.log logs/extract.log logs/npz.sha256 || echo logs/gpu_$GPU_B.log )";;
  *) echo "unknown what: $WHAT"; exit 2;;
esac
info=$(pack 2>&1 | sed -E "$MASK") || { echo "packing failed on $HOST:"; echo "$info"; exit 1; }
RSHA=$(echo "$info" | sed -n 1p | tr -d '[:space:]'); RSZ=$(echo "$info" | sed -n 2p | tr -d '[:space:]')
[ "${#RSHA}" = 64 ] && [ -n "$RSZ" ] || { echo "packing failed on $HOST:"; echo "$info"; exit 1; }
stream > "$SCR/fetch_$HOST/fetch_$HOST.tgz" 2>/dev/null
LSHA=$(shasum -a 256 "$SCR/fetch_$HOST/fetch_$HOST.tgz" | cut -c1-64); LSZ=$(stat -f %z "$SCR/fetch_$HOST/fetch_$HOST.tgz")
echo "$HOST: archive $RSZ bytes on the host, $LSZ bytes here; sha256 $([ "$RSHA" = "$LSHA" ] && echo matches || echo DOES NOT MATCH)"
[ "$RSHA" = "$LSHA" ] || exit 1
mkdir -p "$SCR/fetch_$HOST/x" && tar xzf "$SCR/fetch_$HOST/fetch_$HOST.tgz" -C "$SCR/fetch_$HOST/x" || exit 1
got=0; skipped=0
if [ "$WHAT" = seconds ]; then
  mkdir -p "$RAW/../logs_$HOST"
  while IFS= read -r f; do [ -n "$f" ] && cp "$SCR/fetch_$HOST/x/$f" "$RAW/../logs_$HOST/" && got=$((got + 1)); done < <(cd "$SCR/fetch_$HOST/x" && find logs verify_npz.json -type f 2>/dev/null)
else
  while IFS= read -r f; do
    b=$(basename "$f"); [ -s "$SCR/fetch_$HOST/x/$f" ] || { echo "empty or missing in the archive: $f"; continue; }
    [ -e "$RAW/$b" ] && { skipped=$((skipped + 1)); continue; }
    cp "$SCR/fetch_$HOST/x/$f" "$RAW/$b" && got=$((got + 1))
  done < <(cd "$SCR/fetch_$HOST/x" && find video -type f)
fi
echo "copied $got files into $RAW$([ "$skipped" -gt 0 ] && echo " ($skipped existed already, not replaced)")"
