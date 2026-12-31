#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-B: pull the three tarballs from GPU-A's temporary server (ops/r27_pack.sh) and verify them.
#   r27_gpu_b_pull.sh <GPU-A LAN address>
IP1=$1
X=/data/halo/diag/r27/xfer
mkdir -p "$X" && cd "$X" || exit 1
curl -s -m 30 -o SHA256SUMS "http://$IP1:18765/SHA256SUMS" || { echo "no server at ${GPU_A} port 18765"; exit 1; }
for f in env.tar repo.tar test.tar; do
  curl -s -o "$f" -w "$f http=%{http_code} bytes=%{size_download} B_per_s=%{speed_download} s=%{time_total}\n" "http://$IP1:18765/$f" \
    || echo "$f FAILED rc=$?"
done
sha256sum -c SHA256SUMS
echo "PULL-DONE $(date -Iseconds) rc=$?"
