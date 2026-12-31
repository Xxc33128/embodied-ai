#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Mac side: restart the two keepers of the data extension with the current /data/halo/ops/vla3_keeper.py
# (2026-12-10, third form). The slots and generator processes the keepers opened go on running; the logs are appended to.
#   bash ops/vla3_keeper_restart.sh
# The script that runs on NPU-A asks the second Ascend machine itself (reached from NPU-A; its address is read there at
# run time and printed nowhere) whether its keeper runs, waits until both have ended, starts both and checks both.
# Why it exists: the 18:12 restart of 12-10 sent the second machine's start script through a heredoc followed by
# "< /dev/null" -- the later redirection won and the machine got an empty script -- and did not look at what came back;
# that keeper was down for 35 minutes. The second form waited 240 s for a keeper that was not running, because "running"
# was matched inside "not running".
set -u
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
read -r -d '' REMOTE <<'EOF'
set -u
W=/data/halo/diag/vla3; FARM=/data/halo/diag/vla2/farm_ext
A5=$(ip -d link show vx-halo 2>/dev/null | sed -n 's/.*remote \([0-9.]*\).*/\1/p' | head -1)
[ -n "$A5" ] || { echo "no peer address on vx-halo: nothing done"; exit 1; }
H1="ssh -i $HOME/.ssh/id_rsa_jump -o BatchMode=yes -o ConnectTimeout=15"
ask1() {            # does the keeper of host 1 run there
  $H1 "root@$A5" 'bash -s' <<EOF2
p=\$(cat $W/keeper/host1.pid 2>/dev/null)
if [ -n "\$p" ] && kill -0 \$p 2>/dev/null; then echo "host 1 keeper running, pid \$p on \$(hostname -s)"; else echo "host 1 keeper not running on \$(hostname -s)"; fi
EOF2
}
start1() {
  $H1 "root@$A5" 'bash -s' <<EOF2
cd $W || exit 1
setsid nohup python3 /data/halo/ops/vla3_keeper.py loop $FARM 1 60 >> $W/keeper/host1.log 2>&1 < /dev/null &
sleep 8
echo "host 1 started on \$(hostname -s) at \$(date +%H:%M:%S): pid \$(cat $W/keeper/host1.pid)"
EOF2
}
alive0() { local p; p=$(cat $W/keeper/host0.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
N0=$(wc -l < $W/keeper/host0.log); N1=$(wc -l < $W/keeper/host1.log)
before=$(ask1 2>&1 | tail -n 1); echo "before: host 0 keeper $(alive0 && echo running || echo not running); $before"
was1=0; case "$before" in *"keeper running,"*) was1=1;; esac      # "host 1 keeper running, pid N on M" -- not the "not running" line
touch $W/KEEPER-STOP
for i in $(seq 1 48); do
  a0=$(alive0 && echo 1 || echo 0)
  a1=0; [ "$was1" = 1 ] && a1=$(tail -n +$((N1 + 1)) $W/keeper/host1.log | grep -c "KEEPER-STOP seen")
  [ "$a0" = 0 ] && [ "$a1" = "$was1" ] && break
  sleep 5
done
echo "stopped after $((i * 5)) s: host 0 still running=$a0, host 1 ended=$a1 (it ran before: $was1)"
if [ "$a0" = 0 ] && [ "$a1" = "$was1" ]; then
  rm -f $W/KEEPER-STOP
  echo "KEEPER-STOP removed; keeper file $(sha256sum /data/halo/ops/vla3_keeper.py | cut -c1-12)"
  cd $W
  setsid nohup python3 /data/halo/ops/vla3_keeper.py loop $FARM 0 60 >> $W/keeper/host0.log 2>&1 < /dev/null &
  sleep 3
  echo "start of host 1: $(start1 2>&1 | tail -n 1)"
  sleep 6
  echo "after: host 0 keeper $(alive0 && echo "running, pid $(cat $W/keeper/host0.pid)" || echo NOT RUNNING), new 'keeper started' lines: $(tail -n +$((N0 + 1)) $W/keeper/host0.log | grep -c 'keeper started'); $(ask1 2>&1 | tail -n 1)"
else
  echo "not both ended: nothing started, KEEPER-STOP stays (host 0 still running=$a0, host 1 ended=$a1)"
fi
echo "--- host0 log"; tail -n 5 $W/keeper/host0.log | cut -c1-240
echo "--- host1 log"; tail -n +$((N1 - 1)) $W/keeper/host1.log | cut -c1-200
EOF
out=""
for i in 1 2 3; do
  out=$($SSH "$NPU_A_SSH" 'bash -s' <<< "$REMOTE" 2>&1)
  case "$out" in *"Connection closed"*|*"Connection reset"*|*"timed out"*) sleep $((5 * i));; *) break;; esac
done
echo "$out" | sed -E 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' | cut -c1-300
