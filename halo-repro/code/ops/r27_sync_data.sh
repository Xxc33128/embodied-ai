#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): copy the split data set from GPU-A to GPU-B over the LAN, through GPU-A's share server, so both
# nodes train and replay on identical files at identical paths: /data/halo/data/r27 (train_p*, dev, test, the two
# lists, phases.json, split.json) with the clips it links to dereferenced. Counts and hashes at both ends.
#   r27_sync_data.sh
W=$HALO_WORKSPACE
IP2=$(sed -n '83,86p' "$W/AGENTS.md" | grep -oE 'root@[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1 | cut -d@ -f2)
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
COUNT='for d in train_p0 train_p1 train_p2 train_p3 dev test; do printf "%s=%s " $d $(ls /data/halo/data/r27/$d/*.npz 2>/dev/null | wc -l); done; echo; sha256sum /data/halo/data/r27/phases.json /data/halo/data/r27/dev_list.txt /data/halo/data/r27/test_list.txt | cut -c1-12 | tr "\n" " "; echo'
ssh -o BatchMode=yes gpu "set -e; X=/data/halo/diag/r27/share/xfer; mkdir -p \$X; rm -f \$X/data_r27.tar \$X/data_r27.sha
  tar -chf \$X/data_r27.tar -C /data/halo data/r27
  ( cd \$X && sha256sum data_r27.tar > data_r27.sha )
  echo ${GPU_A} \$(du -sh \$X/data_r27.tar | cut -f1); $COUNT"
ssh -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'set -e; IP1=\$(cat /data/halo/diag/r27/master_addr); X=/data/halo/diag/r27/xfer; mkdir -p \$X /data/halo/data; rm -rf /data/halo/data/r27; cd \$X; curl -s -m 60 -O http://\$IP1:18765/xfer/data_r27.sha; curl -s -m 1800 -O http://\$IP1:18765/xfer/data_r27.tar; sha256sum -c data_r27.sha; tar -xf data_r27.tar -C /data/halo; rm -f data_r27.tar; echo ${GPU_B}; $COUNT'" 2>&1 | sed -E "$MASK"
