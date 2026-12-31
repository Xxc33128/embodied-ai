#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Second trajectory batch, audit of both drives (host side of NPU-A; the drive directories are on the shared disk).
#   bash /data/halo/ops/vla2_gen_audit.sh
python3 /data/halo/ops/vla2_gen_audit.py /data/halo/diag/vla2/$NPU_A 50000 51999
python3 /data/halo/ops/vla2_gen_audit.py /data/halo/diag/vla2/$NPU_B 52000 53999
for h in "$NPU_A" "$NPU_B"; do
  D=/data/halo/diag/vla2/$h
  echo "== $h slot logs: $(ls $D/slots2 | wc -l) files; stop messages $(cat $D/slots2/*.log | grep -c 'stop file present'); chunks ended badly $(cat $D/slots2/*.log | grep -c 'ended with rc')"
  echo "   per-slot generated: $(cat $D/slots2/*.log | grep -o -E 'generated [0-9]+ ids' | awk '{printf "%s ", $2}')"
  echo "   chunk sizes: $(cat $D/slots2/*.log | grep -o -E 'chunk=[0-9]+' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
done
