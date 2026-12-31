#!/bin/bash
# Second trajectory batch, after ops/vla2_gen_fixup.py has written the fix-up list of this machine's drive directory:
# start the corrected chunk-form drive (ops/vla2_gen_slot3.sh through ops/vla2_gen_drive3.sh) on that list and restart
# the watchdog on the same ledger (2026-12-02 19:05).   vla2_gen_fixup.sh D      (host side: NPU-A and the new machine)
# The target is set far above the total so that the monitor's stop rule (accepted over the whole ledger) never fires.
D=$1; OUT=/data/halo/data/motion/vla_sit5k_b; L=$D/ids_fixup.txt
[ -s $L ] || { echo "no fix-up list $L"; exit 1; }
[ -e $D/GEN-DONE ] && mv $D/GEN-DONE $D/GEN-DONE.second_form
rm -f $D/GEN-STOP
setsid nohup bash /data/halo/ops/vla2_gen_drive3.sh 999999 $D $OUT $L 8 > $D/drive3.log 2>&1 < /dev/null &
sleep 20
bash /data/halo/ops/vla2_watch.sh $D stop
bash /data/halo/ops/vla2_watch.sh $D start --cap 3600000 --max-seconds 7200
echo "$(date -Iseconds) $(tail -n 1 $D/GEN-STATUS)"
