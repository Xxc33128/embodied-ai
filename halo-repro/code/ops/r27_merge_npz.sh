#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): bring the NPZ files GPU-B converted back to GPU-A (through GPU-B's read-only status server on
# port 18766), checked by sha256, so that /data/halo/diag/r27/npz on GPU-A holds every converted clip.
W=$HALO_WORKSPACE
IP2=$(sed -n '83,86p' "$W/AGENTS.md" | grep -oE 'root@[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1 | cut -d@ -f2)
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
ssh -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'cd /data/halo/diag/r27 && rm -f status/npz_${GPU_B}.tar status/npz_${GPU_B}.sha && tar -cf status/npz_${GPU_B}.tar npz && ( cd status && sha256sum npz_${GPU_B}.tar > npz_${GPU_B}.sha ); echo \"${GPU_B}: \$(ls npz/*.npz | wc -l) npz, tar \$(du -h status/npz_${GPU_B}.tar | cut -f1)\"'" 2>&1 | sed -E "$MASK"
ssh -o BatchMode=yes "$GPU_A_SSH" "set -e; cd /data/halo/diag/r27; before=\$(ls npz/*.npz | wc -l); curl -s -m 60 -o npz_${GPU_B}.sha http://$IP2:18766/npz_${GPU_B}.sha; curl -s -m 900 -o npz_${GPU_B}.tar http://$IP2:18766/npz_${GPU_B}.tar; sed 's/  npz_${GPU_B}.tar/  npz_${GPU_B}.tar/' npz_${GPU_B}.sha | sha256sum -c; tar -xf npz_${GPU_B}.tar; rm -f npz_${GPU_B}.tar npz_${GPU_B}.sha; echo \"${GPU_A}: \$before -> \$(ls npz/*.npz | wc -l) npz\"" 2>&1 | sed -E "$MASK"
ssh -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'rm -f /data/halo/diag/r27/status/npz_${GPU_B}.tar /data/halo/diag/r27/status/npz_${GPU_B}.sha; echo ${GPU_B}-cleaned'" 2>&1 | sed -E "$MASK"
