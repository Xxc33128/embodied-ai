#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-B (a daemon in its own session): follow GPU-A's segment file over the LAN and run GPU-B's share of
# every job.   nohup bash /data/halo/ops/r27_worker.sh > /data/halo/diag/r27/worker.log 2>&1 </dev/null &
# GPU-A (the driver, ops/r27_driver.sh) publishes /data/halo/diag/r27/ctrl/segment.json through a read-only HTTP
# server on port $R27_PORT1, 18775; this daemon polls it, runs node 1 of a training segment or its half of a replay, fetches the
# checkpoint it needs from the same server, and publishes its own state as /data/halo/diag/r27/status/latest.json
# through a read-only HTTP server on port 18766. The two hosts hold no key for each other; nothing here touches a
# process this daemon did not start (a job's training processes are stopped through ops/r27_tree.sh, by parent
# pid). It exits on a segment of kind "quit", or when GPU-A's heartbeat has been stale for an hour while idle.
. /data/halo/ops/r27_t4_env.sh
. /data/halo/ops/r27_tree.sh
IP1=$(cat "$R27/master_addr")
IP2=$(hostname -I | awk '{print $1}')
C=$R27/ctrl; S=$R27/status; DATA=${DATA:-/data/halo/data/r27}; export DATA
mkdir -p "$S" "$R27/logs" "$R27/tmp" "$R27/eval"
PYJ="$PY"
jget() { "$PYJ" -c 'import json, sys
j = json.loads(sys.argv[1]); v = j.get(sys.argv[2])
print("" if v is None else (json.dumps(v) if isinstance(v, (list, dict)) else v))' "$1" "$2" 2>/dev/null; }
jlist() { "$PYJ" -c 'import json, sys
for a in json.loads(sys.argv[1]).get(sys.argv[2], []) or []: print(a)' "$1" "$2" 2>/dev/null; }
put() { printf '%s\n' "$1" > "$S/.tmp" && mv "$S/.tmp" "$S/latest.json"; echo "$(date -Iseconds) $1" >> "$R27/logs/worker_status.log"; }
fetch() {                                     # fetch URL DEST SHA256: download unless DEST already has that sha
  [ -s "$2" ] && [ "$(sha256sum "$2" | cut -c1-64)" = "$3" ] && return 0
  curl -s -m 600 -o "$2.part" "$1" && [ "$(sha256sum "$2.part" | cut -c1-64)" = "$3" ] && mv "$2.part" "$2" && return 0
  rm -f "$2.part"; return 1
}
serve_status() {                              # the status directory, read-only, on GPU-B's LAN address
  ss -ltn 2>/dev/null | grep -q ":18766 " && return 0
  ( cd "$S" && nohup python3 -m http.server 18766 --bind "$IP2" > "$R27/logs/http_status.log" 2>&1 </dev/null & )
  sleep 1
}
START=$(date +%s)
hb_age() { local H; H=$(curl -s -m 10 "http://$IP1:$R27_PORT1/ctrl/heartbeat" 2>/dev/null); echo $(( $(date +%s) - ${H:-$START} )); }   # no heartbeat yet: counted from the start

train_one() {
  local ITERS NENV SEED RUN LR CK SHA D RC=1 WP ST
  ITERS=$(jget "$SEG" iters); NENV=$(jget "$SEG" num_envs); SEED=$(jget "$SEG" seed); RUN=$(jget "$SEG" run)
  LR=$(jget "$SEG" resume_run); CK=$(jget "$SEG" resume_ckpt); SHA=$(jget "$SEG" resume_sha)
  if [ -n "$LR" ] && [ -n "$CK" ]; then
    D=$TRK/logs/rsl_rl/motion_tracking_scene_prerl/$LR; mkdir -p "$D"
    fetch "http://$IP1:$R27_PORT1/ckpt/$CK" "$D/$CK" "$SHA" || { put "{\"n\": $N, \"state\": \"failed\", \"why\": \"checkpoint download\"}"; return; }
    export R27_RESUME="$LR $CK"
  else
    unset R27_RESUME
  fi
  mapfile -t ARGS < <(jlist "$SEG" args)
  put "{\"n\": $N, \"state\": \"armed\", \"host\": \"$(hostname)\", \"t\": \"$(date -Iseconds)\"}"
  setsid bash /data/halo/ops/r27_ddp_node.sh 1 "$IP1" "$ITERS" "$NENV" "$SEED" "$RUN" "${ARGS[@]}" > "$R27/logs/worker_node1_$N.out" 2>&1 < /dev/null &
  WP=$!
  put "{\"n\": $N, \"state\": \"running\", \"pid\": $WP}"
  while kill -0 "$WP" 2>/dev/null; do        # node 0 gone down -> stop node 1 instead of waiting on the collectives
    ST=$(curl -s -m 10 "http://$IP1:$R27_PORT1/ctrl/node0.json" 2>/dev/null | "$PYJ" -c 'import json, sys
j = json.load(sys.stdin); print(j.get("state", "") if j.get("n") == int(sys.argv[1]) else "")' "$N" 2>/dev/null)
    if [ "$ST" = "failed" ]; then echo "$(date -Iseconds) node 0 failed: stopping node 1"; r27_stop_tree "$WP" || kill -KILL -- -"$WP" 2>/dev/null; fi
    sleep 10
  done
  wait "$WP"; RC=$?
  [ "$RC" = 0 ] && ST=done || ST=failed
  put "{\"n\": $N, \"state\": \"$ST\", \"rc\": $RC, \"t\": \"$(date -Iseconds)\"}"
}

eval_one() {
  local CK SHA OUT F RC NCLIP
  CK=$(jget "$SEG" eval_ckpt); SHA=$(jget "$SEG" eval_sha); OUT=$(jget "$SEG" eval_out)
  mapfile -t CLIPS < <(jlist "$SEG" eval_clips)
  NCLIP=${#CLIPS[@]}
  F=$R27/eval/ckpt_$CK; mkdir -p "$R27/eval"
  fetch "http://$IP1:$R27_PORT1/ckpt/$CK" "$F" "$SHA" || { put "{\"n\": $N, \"state\": \"failed\", \"why\": \"checkpoint download\"}"; return; }
  put "{\"n\": $N, \"state\": \"armed\", \"kind\": \"eval\", \"clips\": $NCLIP, \"t\": \"$(date -Iseconds)\"}"
  put "{\"n\": $N, \"state\": \"running\", \"kind\": \"eval\"}"
  ( cd "$TRK" && env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp MOTION_STORE=cpu timeout 30m "$PY" training/scripts/rsl_rl/r27_eval.py \
      --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless --num_envs "$NCLIP" --seed 7 --checkpoint "$F" \
      --motion_data "${CLIPS[@]}" --out "$OUT.json" --phases "$DATA/phases.json" > "$OUT.log" 2>&1 )
  RC=$?
  if [ "$RC" = 0 ] && [ -s "$OUT.json" ]; then cp "$OUT.json" "$S/eval_$N.json"; ST=done; else ST=failed; fi
  put "{\"n\": $N, \"state\": \"$ST\", \"rc\": $RC, \"kind\": \"eval\", \"t\": \"$(date -Iseconds)\"}"
}

( while :; do [ -s "$R27/logs/seconds.jsonl" ] && cp "$R27/logs/seconds.jsonl" "$S/.sec" && mv "$S/.sec" "$S/seconds.jsonl"; sleep 600; done ) &   # for the receipts
serve_status
echo "WORKER-T0 $(date -Iseconds) host=$(hostname) master-set pid=$$"
LAST="-1:"                                   # last job handled, as "<number>:<kind>" (a probe and a
while :; do                                            # segment can share a number)
  SEG=$(curl -s -m 10 "http://$IP1:$R27_PORT1/ctrl/segment.json" 2>/dev/null)
  if [ -z "$SEG" ]; then
    A=$(hb_age); [ "$A" -gt 3600 ] && { echo "WORKER-EXIT $(date -Iseconds) ${GPU_A} heartbeat stale ${A}s"; break; }
    sleep 15; continue
  fi
  KIND=$(jget "$SEG" kind); N=$(jget "$SEG" n)
  if [ "$KIND" = "quit" ]; then put "{\"n\": $N, \"state\": \"quit\"}"; echo "WORKER-EXIT $(date -Iseconds) told to quit"; break; fi
  if [ "$N:$KIND" != "$LAST" ]; then
    LAST="$N:$KIND"
    echo "WORKER-JOB n=$N kind=$KIND $(date -Iseconds)"
    case "$KIND" in
      train) train_one ;;
      eval) eval_one ;;
      *) put "{\"n\": $N, \"state\": \"idle\"}" ;;
    esac
    echo "WORKER-JOB-DONE n=$N kind=$KIND $(date -Iseconds)"
  fi
  sleep 10
done
