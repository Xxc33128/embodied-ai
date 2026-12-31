#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/../hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Run the read-only body given as $1 on both T4 hosts (GPU-A directly, GPU-B through NPU-A); a connection
# the jump host closes is tried again (up to 8, 15 s apart). The second host's address comes from the workspace
# AGENTS.md above the repository and is masked with every other address in what is printed.
#   bash ops/daily/run_t4_both.sh <body script>        the body: a script for `bash -s`, wrapped in { ... } < /dev/null
W=$HALO_WORKSPACE   # the workspace above the repository (hosts.env); the second host's address is GPU_B_ADDR
BODY=${1:?body script}
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
IP2=$GPU_B_ADDR
[ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }

go() {   # name, command...: up to 8 tries, 15 s apart, while the connection is closed
  local name=$1; shift; local out="" i
  for i in 1 2 3 4 5 6 7 8; do
    out=$("$@" < "$BODY" 2>&1)
    if ! echo "$out" | grep -q 'Connection closed\|Connection timed out\|Connection reset'; then echo "$out" | sed -E "$MASK" | cut -c1-250; return 0; fi
    echo "  ($name: try $i closed at $(date '+%H:%M:%S'))"; sleep 15
  done
  echo "$out" | sed -E "$MASK" | cut -c1-250
}

echo "########## ${GPU_A}"
go "$GPU_A" $SSH "$GPU_A_SSH" 'bash -s'
echo "########## ${GPU_B}"
go "$GPU_B" $SSH "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'bash -s'"
