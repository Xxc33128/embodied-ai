#!/bin/bash
# Runs scene_gen shards one after another in one slot of a T4 host (2026-12-02).   scene_shard_queue.sh QUEUE_FILE
# Each line of the queue file is a shard number; the first line is taken out when its shard is taken up. A shard that
# is running on this host already (started by hand) is waited for first. A shard that ends with failed rooms is
# relaunched for them (the official script leaves no marker for a failed room, so the next run does it again), up to
# RETRIES times; before each relaunch the stale queue markers are moved aside (scene_shard_clean_ready.sh).
# Start detached:  GEN_DISK_FLOOR_GB=15 setsid nohup bash /data/halo/ops/scene_shard_queue.sh /data/halo/diag/scene_queue_A.txt \
#                      > /data/halo/diag/scene_queue_A.log 2>&1 < /dev/null &
set -u
Q=$1
LOGDIR=/data/halo/diag
RETRIES=2
DISK_FLOOR=${GEN_DISK_FLOOR_GB:-15}
say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
running() {   # pid of the run_shard process of shard $1 on this host: its session leader, known by SHARD_IDX in its environment (a subshell of the same script, e.g. an uploader loop that outlives the leader, is not the shard)
    local p pid
    for p in /proc/[0-9]*; do
        pid=${p#/proc/}
        grep -q -z "SHARD_IDX=$1\$" "$p/environ" 2>/dev/null || continue
        grep -q -a -E "run_stage\.sh|run_shard\.sh" "$p/cmdline" 2>/dev/null || continue
        [ "$(ps -o sid= -p "$pid" | tr -d " ")" = "$pid" ] && echo "$pid"
    done
}
result() {   # "ok=N failed=M" from the newest log of shard $1, or nothing
    local L
    L=$(ls -t "$LOGDIR"/scene_gen_shard"$1"*.log 2>/dev/null | head -n 1)
    [ -n "$L" ] && grep -o -E "complete: ok=[0-9]+ failed=[0-9]+" "$L" | tail -n 1
}
run_shard() {
    local k=$1 tries=0 r launched=0
    while :; do
        while [ -n "$(running "$k")" ]; do sleep 60; done
        r=$(result "$k")
        say "shard $k ended: ${r:-no completion line}"
        case "$r" in *"failed=0"*) return 0;; esac
        if [ "$launched" = 0 ] && [ -z "$r" ]; then
            say "shard $k: starting it"     # new to this slot and no log of its own yet: the first start is not a retry (22:59: the first form counted it)
        else
            tries=$((tries + 1))
            [ "$tries" -le "$RETRIES" ] || { say "shard $k: still failed after $RETRIES retries, giving up"; return 1; }
            say "shard $k: relaunch $tries for its failed rooms; $(bash /data/halo/ops/scene_shard_clean_ready.sh "$k" | tr '\n' ';')"
        fi
        bash /data/halo/ops/scene_shard_launch.sh "$k" "$LOGDIR/scene_gen_shard${k}_$(date +%m%d_%H%M).log" \
            GEN_MEM_FLOOR_GB=12 GEN_DISK_FLOOR_GB="$DISK_FLOOR"
        launched=1
        sleep 30
    done
}
say "queue runner started: $Q, disk floor $DISK_FLOOR GB, retries $RETRIES"
while :; do
    k=""
    [ -s "$Q" ] && k=$(head -n 1 "$Q" | tr -d "[:space:]")
    if [ -z "$k" ]; then
        sleep 300      # nothing queued for now; more lines may be appended
        continue
    fi
    sed -i "1d" "$Q"
    say "slot takes shard $k"
    run_shard "$k"
done
