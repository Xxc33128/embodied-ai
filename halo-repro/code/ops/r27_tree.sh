# R27: stopping the training processes under a node wrapper, sourced by r27_driver.sh (node 0) and r27_worker.sh
# (node 1).   . /data/halo/ops/r27_tree.sh
# A wrapper started with `setsid ... &` cannot pass a stop signal on: SIGINT is ignored in that tree, and `timeout`,
# `torchrun` and `train.py` each sit in a process group / session of their own, so `kill -- -<wrapper pgid>` reaches
# the wrapper alone (2026-12-02). The tree is walked by parent pid (never by command line) and the processes whose
# command line holds MATCH get TERM first, KILL once WAIT seconds have passed. A train.py that sits in a collective
# or in the distributed teardown does not act on TERM, so the KILL is the part that always works.

r27_descendants() { local p; for p in $(pgrep -P "$1" 2>/dev/null); do r27_descendants "$p"; echo "$p"; done; }

r27_stop_tree() {                  # r27_stop_tree WRAPPER_PID [MATCH=train.py] [WAIT=30]
  local w=$1 match=${2:-train.py} wait=${3:-30} pids=() alive=() p i
  for p in $(r27_descendants "$w"); do
    tr "\0" " " < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "$match" && pids+=("$p")
  done
  [ ${#pids[@]} -gt 0 ] || { echo "r27_stop_tree: no '$match' under wrapper $w"; return 1; }
  echo "r27_stop_tree: TERM ${pids[*]} ($(date -Iseconds))"
  kill -TERM "${pids[@]}" 2>/dev/null
  for ((i = 5; i <= wait; i += 5)); do
    sleep 5; alive=()
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
    [ ${#alive[@]} -eq 0 ] && { echo "r27_stop_tree: exited ${i}s after TERM"; return 0; }
  done
  echo "r27_stop_tree: still alive after ${wait}s, KILL ${alive[*]}"
  kill -KILL "${alive[@]}" 2>/dev/null
}
