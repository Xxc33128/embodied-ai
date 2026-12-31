#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): move the converted CSVs and the gate record from NPU-A to GPU-A over the LAN (GPU-A reaches NPU-A's
# LAN address; NPU-A serves /data/halo/diag/r27 read-only for the duration through a temporary HTTP server on port
# 18767, by pid file). GPU-A pulls one tar, checks its sha256 against NPU-A's, and replaces its csv/ with it.
#   r27_csv_pull.sh
set -u
NIP=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "hostname -I | tr -s ' ' '\n' | head -1")
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
ssh -o BatchMode=yes "$NPU_A_SSH" 'set -e; cd /data/halo/diag/r27; rm -f r27_csv.tar; tar -cf r27_csv.tar csv meta_r27.json meta_rejected.json; sha256sum r27_csv.tar | cut -c1-64 > r27_csv.sha
  P=r27_http.pid; if [ -s $P ] && kill -0 $(cat $P) 2>/dev/null; then :; else setsid -f bash -c "cd /data/halo/diag/r27 && exec python3 -m http.server 18767 --bind '"$NIP"' > r27_http.log 2>&1 </dev/null"; sleep 2; ss -ltnp | grep ":18767 " | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2 > $P; fi
  echo "NPU-A: $(ls csv/*.csv | wc -l) csv, server pid $(cat $P), $(ls -la r27_csv.tar | awk "{print \$5}") bytes"'
ssh -o BatchMode=yes gpu "set -e; cd /data/halo/diag/r27; curl -s -m 600 -o r27_csv.tar http://$NIP:18767/r27_csv.tar; curl -s -m 30 -o r27_csv.sha http://$NIP:18767/r27_csv.sha
  echo \"\$(cat r27_csv.sha | tr -d '\n')  r27_csv.tar\" | sha256sum -c; rm -rf csv; tar -xf r27_csv.tar; rm -f r27_csv.tar r27_csv.sha; echo \"GPU-A: \$(ls csv/*.csv | wc -l) csv, meta \$(sha256sum meta_r27.json | cut -c1-16)\"" 2>&1 | sed -E "$MASK"
ssh -o BatchMode=yes "$NPU_A_SSH" 'P=/data/halo/diag/r27/r27_http.pid; [ -s $P ] && kill $(cat $P) 2>/dev/null; rm -f $P /data/halo/diag/r27/r27_csv.tar /data/halo/diag/r27/r27_csv.sha; echo "NPU-A: meta $(sha256sum /data/halo/diag/r27/meta_r27.json | cut -c1-16), server stopped"'
