#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/../hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Run the read-only body given as $1 on NPU-A; a connection the jump host closes is tried again (up to 8, 15 s
# apart). Addresses are masked in what is printed.   bash ops/daily/run_npu.sh <body script>
# The body is a script for `bash -s`: wrap it in { ... } < /dev/null, and give every awk an input or a BEGIN block.
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
BODY=${1:?body script}
out=""
for i in 1 2 3 4 5 6 7 8; do
  out=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" 'bash -s' < "$BODY" 2>&1)
  if ! echo "$out" | grep -q 'Connection closed\|Connection timed out\|Connection reset'; then break; fi
  echo "try $i closed at $(date '+%H:%M:%S')"; sleep 15
done
echo "$out" | sed -E "$MASK" | cut -c1-250
