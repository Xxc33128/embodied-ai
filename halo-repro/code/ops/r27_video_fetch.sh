#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): fetch recordings made by ops/r27_video.sh from one T4 host into ops/r27_t4/video/raw/.
#   bash ops/r27_video_fetch.sh GPU-A NAME [NAME ...]        (direct ssh)
#   bash ops/r27_video_fetch.sh GPU-B NAME [NAME ...]        (through NPU-A; the address is read from the parent
#                                                           workspace's AGENTS.md, GPU-B entry, and never printed)
# For every NAME the wide view (.mp4), the close view (_close.mp4) and the record (.json) are packed on the host, the
# archive's sha256 is compared after the transfer, and the files are copied into raw/ (an existing file is not replaced).
W=$HALO_WORKSPACE
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
RAW="$(cd "$(dirname "$0")/../ops/r27_t4/video/raw" && pwd)"
SCR="$HALO_WORKSPACE/_to_delete/r27_video_scratch_20261209"
HOST=$1; shift
[ "$#" -gt 0 ] || { echo "usage: r27_video_fetch.sh $GPU_A|$GPU_B NAME..."; exit 2; }
mkdir -p "$RAW" "$SCR/fetch_$HOST"
tgz=/data/halo/diag/r27/video/fetch_$HOST.tgz
if [ "$HOST" = "$GPU_A" ]; then
  SSH=(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH")
  pack() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'bash -s' <<EOF
cd /data/halo/diag/r27/video && rm -f $tgz && tar czf $tgz $LIST && sha256sum $tgz | cut -c1-64 && stat -c %s $tgz
EOF
  }
  stream() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" "cat $tgz"; }
elif [ "$HOST" = "$GPU_B" ]; then
  IP2=$GPU_B_ADDR
  [ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }
  pack() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'bash -s'" <<EOF
cd /data/halo/diag/r27/video && rm -f $tgz && tar czf $tgz $LIST && sha256sum $tgz | cut -c1-64 && stat -c %s $tgz
EOF
  }
  stream() { ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'cat $tgz'"; }
else
  echo "unknown host $HOST"; exit 2
fi
FILES=(); LIST=""
for n in "$@"; do for s in .mp4 _close.mp4 .json; do FILES+=("$n$s"); LIST="$LIST $n$s"; done; done
info=$(pack 2>&1 | sed -E "$MASK") || { echo "packing failed on $HOST:"; echo "$info"; exit 1; }
RSHA=$(echo "$info" | sed -n 1p | tr -d '[:space:]'); RSZ=$(echo "$info" | sed -n 2p | tr -d '[:space:]')
[ "${#RSHA}" = 64 ] && [ -n "$RSZ" ] || { echo "packing failed on $HOST:"; echo "$info"; exit 1; }
stream > "$SCR/fetch_$HOST/fetch_$HOST.tgz"
LSHA=$(shasum -a 256 "$SCR/fetch_$HOST/fetch_$HOST.tgz" | cut -c1-64); LSZ=$(stat -f %z "$SCR/fetch_$HOST/fetch_$HOST.tgz")
echo "$HOST: archive $RSZ bytes on the host, $LSZ bytes here; sha256 $([ "$RSHA" = "$LSHA" ] && echo matches || echo DOES NOT MATCH)"
[ "$RSHA" = "$LSHA" ] || exit 1
tar xzf "$SCR/fetch_$HOST/fetch_$HOST.tgz" -C "$SCR/fetch_$HOST" || exit 1
got=0
for f in "${FILES[@]}"; do
  [ -s "$SCR/fetch_$HOST/$f" ] || { echo "missing in the archive: $f"; continue; }
  [ -e "$RAW/$f" ] && { echo "exists already, not replaced: $f"; continue; }
  cp "$SCR/fetch_$HOST/$f" "$RAW/$f" && got=$((got + 1))
done
echo "copied $got of ${#FILES[@]} files into $RAW"
