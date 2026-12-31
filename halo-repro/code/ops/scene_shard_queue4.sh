#!/bin/bash
# Second form of the queue runner (2026-12-03 07:45; 07:43 the launch pid starts as an empty string, the first form of this
# file stopped on it under set -u; 07:50 a line "N!" forces one launch of shard N after the run that may be on the go). Runs scene_gen shards one after another in one slot of a T4 host.
#   scene_shard_queue4.sh QUEUE_FILE        (deployed under a new name each time: a runner reads its script as it goes)
# Each line of the queue file is a shard number; the first line is taken out when its shard is taken up. A shard of this
# slot that runs on this host already (started by hand) is waited for first. A line "N!" waits the same way and then
# launches shard N once more whatever its last log says (2026-12-03: scene_000181 had been marked done by the official
# script after its projection step was killed; its marker was moved aside, so the launch redoes that room alone). A shard that ends with failed rooms is
# relaunched for them, up to RETRIES times; before each relaunch the stale queue markers are moved aside
# (scene_shard_clean_ready.sh).
# What went wrong with the first form (ops/scene_shard_queue.sh; 2026-12-03 06:39, GPU-A, shard 8): it told whether
# the shard was running from SHARD_IDX in /proc/<pid>/environ, which appears only once launch/run_stage.sh has handed
# over to run_shard.sh. Checked half a minute after the launch, that was not always the case yet; the shard was taken
# for ended and launched again. Two pipelines of shard 8 then worked an hour in the same directories, three bakes at
# once took the host to 0 GB of free memory, and one process was killed for it. This form waits for the pid the launch
# printed (the session leader, since the launch uses setsid), then for anything left that carries the shard's id.
# Start detached:  GEN_DISK_FLOOR_GB=15 setsid nohup bash /data/halo/ops/scene_shard_queue4.sh /data/halo/diag/scene_queue_A4.txt \
#                      > /data/halo/diag/scene_queue_A4.log 2>&1 < /dev/null &
set -u
Q=$1
LOGDIR=/data/halo/diag
RETRIES=2
DISK_FLOOR=${GEN_DISK_FLOOR_GB:-15}
say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
running() {   # pids of the run_stage/run_shard processes of shard $1 on this host, known by SHARD_IDX in their environment
    local p
    for p in /proc/[0-9]*; do
        grep -q -z "SHARD_IDX=$1\$" "$p/environ" 2>/dev/null || continue
        grep -q -a -E "run_stage\.sh|run_shard\.sh" "$p/cmdline" 2>/dev/null && echo "${p#/proc/}"
    done
}
result() {   # "ok=N failed=M" from the newest log of shard $1 itself, or nothing (the pattern must not take shard 10 for shard 1)
    local L
    L=$(ls -t "$LOGDIR"/scene_gen_shard"$1"_*.log "$LOGDIR"/scene_gen_shard"$1".log 2>/dev/null | head -n 1)
    [ -n "$L" ] && grep -o -E "complete: ok=[0-9]+ failed=[0-9]+" "$L" | tail -n 1
}
run_shard() {
    local k=$1 tries=0 r lp="" was force=0
    k=${k%"!"}; [ "$1" != "$k" ] && force=1
    was=$(running "$k" | tr '\n' ' ')
    while :; do
        while [ -n "$(running "$k")" ]; do sleep 60; done
        r=$(result "$k")
        if [ -n "$was" ]; then say "shard $k (running already, pid $was) ended: ${r:-no completion line}"; was=""
        elif [ -n "$lp" ]; then say "shard $k ended: ${r:-no completion line}"
        else say "shard $k: starting it"; fi
        if [ "$force" = 1 ]; then
            force=0; say "shard $k: launched again on request (queue line with !)"
        else
            case "$r" in *"failed=0"*) return 0;; esac
        fi
        if [ -n "$lp" ]; then
            tries=$((tries + 1))
            [ "$tries" -le "$RETRIES" ] || { say "shard $k: still failed after $RETRIES retries, giving up"; return 1; }
            say "shard $k: relaunch $tries for its failed rooms"
        fi
        say "shard $k: stale queue markers moved aside: $(bash /data/halo/ops/scene_shard_clean_ready.sh "$k" | tr '\n' ';')"   # harmless for a shard never run
        lp=$(bash /data/halo/ops/scene_shard_launch.sh "$k" "$LOGDIR/scene_gen_shard${k}_$(date +%m%d_%H%M).log" \
            GEN_MEM_FLOOR_GB=12 GEN_DISK_FLOOR_GB="$DISK_FLOOR" | awk '/ launched scene_gen shard / {print $7}')
        say "shard $k: launched, leader pid ${lp:-not printed by the launch}"
        if [ -n "$lp" ]; then
            while kill -0 "$lp" 2>/dev/null; do sleep 60; done     # the leader of the launch: no reading of environments
        else
            sleep 120; while [ -n "$(running "$k")" ]; do sleep 60; done
        fi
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
