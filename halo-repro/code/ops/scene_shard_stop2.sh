#!/bin/bash
# Stop one of our scene_gen shards on a T4 host (2026-12-02).   scene_shard_stop.sh SHARD
# The shard was started with setsid (ops/scene_shard_launch.sh): Blender, the generation pool and the uploader are
# in the session of its run_stage/run_shard process. The four shards have the same command line, so the shard is
# told apart by SHARD_IDX in /proc/<pid>/environ. Processes are signalled one by one by pid and never as a group,
# and nothing in this script's own session is touched: the first form read the group id wrongly, signalled group 0
# (its own) and cut the ssh session off.
K=$1
[ -n "$K" ] || { echo "usage: scene_shard_stop.sh SHARD" >&2; exit 2; }
MINE=$(ps -o sid= -p $$ | tr -d " ")
SIDS=""
for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    grep -q -z "SHARD_IDX=$K\$" "$p/environ" 2>/dev/null || continue
    grep -q -a -E "run_stage\.sh|run_shard\.sh" "$p/cmdline" 2>/dev/null || continue
    s=$(ps -o sid= -p "$pid" | tr -d " ")
    [ -n "$s" ] || continue
    [ "$s" = "$MINE" ] && { echo "refusing: shard $K leader $pid sits in this session $MINE"; exit 1; }
    case " $SIDS " in *" $s "*) ;; *) SIDS="$SIDS $s"; echo "shard $K: leader $pid, session $s";; esac
done
[ -n "$SIDS" ] || echo "shard $K: no run_stage/run_shard process"
TAG="scene_gen_single/shard_$(printf '%03d' "$K")/"
list_victims() {   # everything in those sessions, and everything carrying this shard's output path, outside this session
    ps -eo pid=,sid=,args= | while read -r pid sid args; do
        hit=0
        for s in $SIDS; do [ "$sid" = "$s" ] && hit=1; done
        [[ "$args" == *"$TAG"* ]] && hit=1
        if [ "$hit" = 1 ] && [ "$pid" != "$$" ] && [ "$sid" != "$MINE" ]; then echo "$pid $args"; fi
    done
}
VICTIMS=$(list_victims | sort -u -n)
PIDS=""; while read -r pid _; do [ -n "$pid" ] && PIDS="$PIDS $pid"; done <<< "$VICTIMS"
if [ -n "$PIDS" ]; then
    echo "stopping (pid, command):"; echo "$VICTIMS" | cut -c1-150 | sed 's/^/    /'
    kill -TERM $PIDS 2>/dev/null
    sleep 5
    ALIVE=""
    for pid in $PIDS; do
        [ -d "/proc/$pid" ] || continue
        grep -q "^State:.*Z" "/proc/$pid/status" 2>/dev/null && continue
        ALIVE="$ALIVE $pid"
    done
    [ -n "$ALIVE" ] && { echo "still alive after TERM, KILL:$ALIVE"; kill -KILL $ALIVE 2>/dev/null; }
    # what the shard started between the listing and its end (2026-12-03 00:28: an uploader loop that the old shard-1
    # run started while handling TERM outlived its leader and kept the slot's queue runner waiting half an hour)
    sleep 3
    LATE=$(list_victims | sort -u -n)
    if [ -n "$LATE" ]; then
        echo "started in the meantime, killed:"; echo "$LATE" | cut -c1-150 | sed 's/^/    /'
        kill -KILL $(echo "$LATE" | while read -r pid _; do echo "$pid"; done) 2>/dev/null
    fi
fi
echo "shard $K stopped $(date +%H:%M:%S); GPU processes now:"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/    /'
