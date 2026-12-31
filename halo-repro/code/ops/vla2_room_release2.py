#!/usr/bin/env python3
"""(Second form, 2026-12-09: verifies with ops/vla2_room_verify2.py under the run directory given, for the extension run.)
Free the T4 hosts of the rooms the farm has pulled and verified (host side of NPU-A, standard library only; 2026-12-03).
NOTHING is removed unless RUN_DIR/RELEASE-APPROVED exists: the user's approval of that day, quoted in the file.

  python3 /data/halo/ops/vla2_room_release.py RUN_DIR verify            verify every pulled room (ops/vla2_room_verify.py), then plan
  python3 /data/halo/ops/vla2_room_release.py RUN_DIR GPU-B             on the second host: remove the room directories whose NPU-A copy is verified
  python3 /data/halo/ops/vla2_room_release.py RUN_DIR list              write release/GPU-A.txt (GPU-A fetches it: ops/scene_release_gc.sh there)
  python3 /data/halo/ops/vla2_room_release.py RUN_DIR serve PORT ADDR   the read-only HTTP server of that list (pid file release/http.pid)
  python3 /data/halo/ops/vla2_room_release.py RUN_DIR servestop

A room is released only when its copy is on NPU-A (the scene directory), pulled/<room>.json says identical and was
written less than a day ago, the copy still passes the projection check (ops/vla2_farm.py), and on the host the room is
still a finished room (its _done marker). The _done markers stay where they are: the official shard script needs them to
skip finished rooms when a shard is launched again. Every removal is a line in release/log.
A released room (release/done_<host>/<room>) is not verified again: its record of the time stays as it was. On GPU-A the
release tool learns that a listed room is gone from the pack server's listing (its pack is removed with the room).
ops/vla2_release_loop.sh runs verify, GPU-B and list every ten minutes.
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402

SCENES = f.SCENES
REMOTE = f.REMOTE
DAY = 24 * 3600


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def farm_env(run):
    """(SCENE_HTTP, SCENE_HOST) of the running farm loop: the addresses are read there, never printed."""
    pid = open(f"{run}/farm.pid").read().strip()
    env = {}
    for item in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
        if b"=" in item:
            k, v = item.decode(errors="replace").split("=", 1)
            env[k] = v
    return env.get("SCENE_HTTP"), env.get("SCENE_HOST")


def stamp(text):
    """Seconds of a record's time (2026-12-03T04:40:51 or with a space); 0 when it cannot be read (then the room is not old enough a verification)."""
    try:
        return time.mktime(time.strptime(text.replace("T", " "), "%Y-%m-%d %H:%M:%S"))
    except (AttributeError, ValueError):
        return 0.0


def releasable(run, where):
    """Rooms of one host whose NPU-A copy is verified identical recently and still passes the projection check."""
    out = []
    for q in sorted(os.listdir(f"{run}/pulled")) if os.path.isdir(f"{run}/pulled") else []:
        m = re.match(r"(scene_\d{6})\.json$", q)
        if not m:
            continue
        room = m.group(1)
        rec = f.load(f"{run}/pulled/{q}") or {}
        checked = stamp(rec.get("checked"))
        if rec.get("host") == where and rec.get("identical") and time.time() - checked < DAY \
                and os.path.isdir(f"{SCENES}/{room}") and f.projection_complete(f"{SCENES}/{room}") \
                and not os.path.exists(f"{run}/release/done_{where}/{room}"):
            out.append(room)
    return out


def log(run, line):
    os.makedirs(f"{run}/release/log", exist_ok=True)
    with open(f"{run}/release/log/release.log", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {line}\n")
    print(line, flush=True)


def main():
    run = sys.argv[1].rstrip("/")
    cmd = sys.argv[2]
    if cmd == "servestop":
        p = f"{run}/release/http.pid"
        if os.path.isfile(p):
            sh(["kill", open(p).read().strip()])
            os.remove(p)
            print("server stopped")
        return
    if cmd == "serve":
        port, addr = sys.argv[3], sys.argv[4]
        os.makedirs(f"{run}/release", exist_ok=True)
        srv = subprocess.Popen(["python3", "-m", "http.server", port, "--bind", addr, "--directory", f"{run}/release"],
                               stdout=open(f"{run}/release/http.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        open(f"{run}/release/http.pid", "w").write(str(srv.pid))
        print(f"list server on port {port}, pid {srv.pid}")
        return
    if not os.path.isfile(f"{run}/RELEASE-APPROVED"):
        sys.exit("RELEASE-REFUSED: no RELEASE-APPROVED file in the run directory (the user's approval)")
    os.makedirs(f"{run}/release", exist_ok=True)
    if cmd == "verify":
        rooms = sorted(d for d in os.listdir(SCENES) if re.match(r"scene_\d{6}$", d) and os.path.isdir(f"{SCENES}/{d}"))
        released = {q for h in (GPU_A, GPU_B) for q in (os.listdir(f"{run}/release/done_{h}") if os.path.isdir(f"{run}/release/done_{h}") else [])}
        # a room is taken up only once the farm has started on it (its state.json): a room still being extracted is left alone
        todo = [r for r in rooms if r not in released and os.path.isfile(f"{run}/{r}/state.json")
                and (not os.path.isfile(f"{run}/pulled/{r}.json") or time.time() - os.path.getmtime(f"{run}/pulled/{r}.json") > 6 * 3600)]
        print(f"{len(rooms)} rooms on NPU-A, {len(released)} released, {len(todo)} to (re)verify")
        if todo:
            subprocess.run([sys.executable, "/data/halo/ops/vla2_room_verify2.py"] + todo, env=dict(os.environ, VLA2_RUN=run))
        for where in (GPU_A, GPU_B):
            print(where, "releasable:", releasable(run, where))
    elif cmd == GPU_B:
        host = farm_env(run)[1]
        if not host:
            sys.exit("RELEASE-STOPPED: no second host in the farm's environment")
        n = 0
        for room in releasable(run, GPU_B):
            if not re.match(r"scene_\d{6}$", room):
                continue
            r = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host,
                    f"test -d '{REMOTE}/{room}' && test -e '{REMOTE}/_done/{room}.json' && rm -rf -- '{REMOTE}/{room}' && echo removed"])
            if r.stdout.strip() == "removed":
                os.makedirs(f"{run}/release/done_{GPU_B}", exist_ok=True)
                open(f"{run}/release/done_{GPU_B}/{room}", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
                log(run, f"{GPU_B} removed {REMOTE}/{room}")
                n += 1
            else:
                log(run, f"{GPU_B} NOT removed {room}: {r.stdout.strip()[:60]} {r.stderr.strip()[:120]}")
        print(f"{GPU_B}: {n} room directories removed")
    elif cmd == "list":
        http = farm_env(run)[0]
        served = set(re.findall(r'href="(scene_\d+)\.tar"', sh(["curl", "-s", "-m", "20", http + "/"]).stdout)) if http else set()
        os.makedirs(f"{run}/release/listed_{GPU_A}", exist_ok=True)
        for q in sorted(os.listdir(f"{run}/release/listed_{GPU_A}")):     # listed before and no longer served: gone from GPU-A
            room = q[:-7] if q.endswith(".listed") else q
            if http and re.match(r"scene_\d{6}$", room) and room not in served:
                os.makedirs(f"{run}/release/done_{GPU_A}", exist_ok=True)
                open(f"{run}/release/done_{GPU_A}/{room}", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
                os.remove(f"{run}/release/listed_{GPU_A}/{q}")
                log(run, f"{GPU_A} released {room} (its pack is no longer served)")
        rooms = []
        for room in releasable(run, GPU_A):
            tar = f"{SCENES}/{room}.tar"
            if not http or not os.path.isfile(tar):
                continue
            head = sh(["curl", "-s", "-I", "-m", "20", f"{http}{room}.tar"]).stdout.lower()
            size = [int(l.split(":", 1)[1]) for l in head.splitlines() if l.startswith("content-length")]
            if size and size[0] == os.path.getsize(tar):
                rooms.append(room)
        tmp = f"{run}/release/{GPU_A}.txt.tmp"
        open(tmp, "w").write("".join(r + "\n" for r in rooms))
        os.replace(tmp, f"{run}/release/{GPU_A}.txt")
        for room in rooms:
            open(f"{run}/release/listed_{GPU_A}/{room}.listed", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"{GPU_A}: {len(rooms)} rooms listed for release (release/{GPU_A}.txt)")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
