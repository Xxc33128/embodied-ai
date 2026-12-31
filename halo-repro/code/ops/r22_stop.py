#!/usr/bin/env python3
"""Stop the generator of one episode id of ours (host side of NPU-A).

  r22_stop.py SHARD_ID LOCAL_EP

SIGTERM to every process of the halo-npu container whose command line is the generator with this
--shard-id and --local-eps (found through /proc and the container's cgroup, never through pgrep -f),
SIGKILL after 90 s. The wrapper (ops/r22_one.sh) is left alone: it writes the job's end line.
"""
import os
import signal
import subprocess
import sys
import time

GEN = "motion_gen/generate_sit_traj.py"


def targets(container, shard, local):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open("/proc/" + p + "/cgroup") as f:
                if container not in f.read():
                    continue
            with open("/proc/" + p + "/cmdline", "rb") as f:
                cmd = [c.decode(errors="replace") for c in f.read().split(b"\0")]
        except OSError:
            continue
        if GEN in cmd and "--shard-id" in cmd and "--local-eps" in cmd:
            arg = lambda name: cmd[cmd.index(name) + 1]
            if int(arg("--shard-id")) == shard and arg("--local-eps") == str(local):
                out.append(int(p))
    return out


def alive(pids):
    return [p for p in pids if os.path.isdir("/proc/%d" % p)]


def main():
    shard, local = int(sys.argv[1]), int(sys.argv[2])
    container = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", "halo-npu"], capture_output=True, text=True).stdout.strip()
    pids = targets(container, shard, local)
    print("ep%d: %d generator process(es) %s" % (shard * 1000 + local, len(pids), pids), flush=True)
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    t0 = time.time()
    while alive(pids) and time.time() - t0 < 90:
        time.sleep(2)
    left = alive(pids)
    for p in left:
        os.kill(p, signal.SIGKILL)
    print("ep%d: stopped, %.0f s, killed hard: %s" % (shard * 1000 + local, time.time() - t0, left))


if __name__ == "__main__":
    main()
