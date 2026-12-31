#!/usr/bin/env python3
"""Offload of finished rooms to NPU-A ahead of the farm's plan (host side of NPU-A, standard library only;
2026-12-12; user: keep the rooms coming, and when a T4 host cannot hold its data, keep it on NPU-A's shared disk first).

The farm pulls a finished room as soon as it is in the plan (ops/vla2_farm.py tick), and the release loop frees the
T4 copy once the farm has started on the room and every file was verified (ops/vla2_room_release2.py). A room that is
finished but not in the plan yet -- a class of motions is short, or no card is free to make it -- stays on the T4
host, twice over on GPU-A (the room and its pack), until the plan reaches it. This pulls such a room to NPU-A once
its done marker is OFFLOAD_AFTER seconds old, has it verified by the verifier of the release rule, and leaves the
release to the release loop: nothing is removed anywhere here.

  python3 /data/halo/ops/vla2_offload.py RUN_DIR dry                what a pass would do; nothing is moved
  python3 /data/halo/ops/vla2_offload.py RUN_DIR pass               one pass
  python3 /data/halo/ops/vla2_offload.py RUN_DIR loop [SECONDS]     passes until RUN_DIR/offload/STOP (pid offload/offload.pid)
  python3 /data/halo/ops/vla2_offload.py RUN_DIR status

A pass: the finished rooms that are still on a T4 host (the packs listed on GPU-A: a pack exists only while the room
is there and marked done; on the second host the done markers whose room directory is still there), that are not on
NPU-A, that the farm has not refused, and whose done marker is OFFLOAD_AFTER seconds old at least; up to PER_PASS
of them, the oldest first, one at a time. The pack, or the tar stream, goes to SCENES/offload_tmp/, is extracted
there and must be a complete room (scene_analysis.json, asset/scan.obj and a complete projection: the farm's own
test); then the directory is renamed into SCENES under the room's name (a room the farm has pulled meanwhile is
left to it) and the tar with it. The rooms of the pass are verified (ops/vla2_room_verify2.py; its record
pulled/<room>.json is what the release loop reads), and so is an offloaded room again when that record is
REVERIFY_S old and its T4 copy is still there (the release rule wants a record less than a day old).
A room that turns out incomplete is set down in offload/incomplete/ and left alone until its done marker changes.
The addresses of the T4 hosts are read from the environment of the running farm loop (never printed).
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402

OFFLOAD_AFTER = 1800        # a finished room the farm has not pulled this long after its done marker is not in the plan
PER_PASS = 8                # rooms pulled in one pass
REVERIFY_S = 6 * 3600       # the verifier's record of an offloaded room is made anew at this age while the T4 copy is there
VERIFY = "/data/halo/ops/vla2_room_verify2.py"


def say(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def sh(args, **kw):
    # stdin is never inherited: a script that reaches this tool over ssh's standard input would otherwise be eaten by
    # the ssh calls made here (the second host's listings)
    return subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, **kw)


def farm_env(run):
    """(SCENE_HTTP, SCENE_HOST) of the running farm loop: the addresses are read there, never printed."""
    pid = open(f"{run}/farm.pid").read().strip()
    env = {}
    for item in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
        if b"=" in item:
            k, v = item.decode(errors="replace").split("=", 1)
            env[k] = v
    return env.get("SCENE_HTTP"), env.get("SCENE_HOST")


def present(host):
    """Rooms whose directory is still on the second T4 host (a done marker outlives its directory: the release rule keeps it)."""
    out = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, f"ls -d {f.REMOTE}/scene_0*"])
    return set(x for x in (os.path.basename(l) for l in out.stdout.split()) if re.match(r"scene_\d{6}$", x))


def finished(http, host):
    """{room: host} of the finished rooms that are still on a T4 host."""
    if http:
        os.environ["SCENE_HTTP"] = http
    if host:
        os.environ["SCENE_HOST"] = host
    done = f.remote_done()
    out = {r: GPU_A for r in done[GPU_A]}
    if host:
        for r in done[GPU_B] & present(host):
            out[r] = GPU_B
    return out


def released(run, room):
    return any(os.path.exists(f"{run}/release/done_{h}/{room}") for h in (GPU_A, GPU_B))


def waiting(run, fin):
    """Finished rooms on the T4 hosts that are not on NPU-A, that the farm has not refused and that nobody is pulling."""
    have = set(os.listdir(f.SCENES)) if os.path.isdir(f.SCENES) else set()
    return [r for r in sorted(fin) if r not in have and f"{r}.tar.part" not in have and not os.path.isfile(f"{run}/rejected/{r}.json")]


def candidates(run, fin):
    """[(room, host, age in s)] of the waiting rooms whose done marker can be read, oldest first."""
    out = []
    for room in waiting(run, fin):
        t = f.marker_time(room, fin[room])
        if t is None:
            continue
        if (f.load(f"{run}/offload/incomplete/{room}.json") or {}).get("marker_time") == t:
            continue            # set aside before, and not made anew
        out.append((room, fin[room], time.time() - t))
    return sorted(out, key=lambda x: -x[2])


def offload(run, room, where):
    """'offloaded', 'the farm has it', 'incomplete' or 'failed: ...'."""
    tmp = f"{f.SCENES}/offload_tmp/{room}"
    os.makedirs(tmp, exist_ok=True)
    tar, src = f"{tmp}/{room}.tar", f"{tmp}/{room}"
    if where == GPU_A:
        r = sh(["curl", "-s", "-f", "-m", "1800", "-o", tar, f"{os.environ['SCENE_HTTP']}/{room}.tar"])
    else:
        with open(tar, "wb") as fh:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", os.environ["SCENE_HOST"],
                                f"tar -cf - -C {f.REMOTE} {room}"], stdout=fh, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        return "failed: the copy from the T4 host did not end well"
    r = sh(["tar", "-xf", tar, "-C", tmp])
    whole = (r.returncode == 0 and os.path.isfile(f"{src}/scene_analysis.json") and os.path.isfile(f"{src}/asset/scan.obj")
             and f.projection_complete(src))
    t = f.marker_time(room, where)
    if not whole:
        shutil.rmtree(tmp, ignore_errors=True)
        f.save(f"{run}/offload/incomplete/{room}.json", {"room": room, "host": where, "marker_time": t,
                                                       "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return "incomplete"
    try:
        os.rename(src, f"{f.SCENES}/{room}")
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)       # the farm pulled it in the meantime: it is the farm's
        return "the farm has it"
    if not os.path.exists(f"{f.SCENES}/{room}.tar"):
        os.rename(tar, f"{f.SCENES}/{room}.tar")
    shutil.rmtree(tmp, ignore_errors=True)
    f.save(f"{run}/offload/{room}.json", {"room": room, "host": where, "marker_time": t, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return "offloaded"


def verify(run, rooms):
    """({room: identical}, number of lines the verifier did not account for) from the verifier of the release rule."""
    r = subprocess.run([sys.executable, VERIFY] + rooms, env=dict(os.environ, VLA2_RUN=run), stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = {}
    for l in r.stdout.splitlines():
        m = re.match(r"(scene_\d{6}) (" + re.escape(GPU_A) + "|" + re.escape(GPU_B) + r"|\?) +files ", l)
        if m:
            out[m.group(1)] = l.rstrip().endswith("identical")
    return out, len(rooms) - len(out)


def one_pass(run, dry=False):
    """(rooms offloaded, rooms verified identical, rooms that differ or were not accounted for)."""
    http, host = farm_env(run)
    fin = finished(http, host)
    cand = candidates(run, fin)
    due = [c for c in cand if c[2] >= OFFLOAD_AFTER][:PER_PASS]
    say(f"{len(fin)} finished rooms on the T4 hosts ({GPU_A} {sum(1 for w in fin.values() if w == GPU_A)}, the second "
        f"{sum(1 for w in fin.values() if w == GPU_B)}); {len(cand)} of them not on NPU-A; {len(due)} to offload"
        + (" (dry: nothing is moved)" if dry else ""))
    done = []
    for room, where, age in due:
        if dry:
            say(f"would offload {room} from {where} (done {age / 60:.0f} min ago)")
            continue
        how = offload(run, room, where)
        say(f"offload {room} from {where} (done {age / 60:.0f} min ago): {how}")
        if how == "offloaded":
            done.append(room)
    again = [q[:-5] for q in (os.listdir(f"{run}/offload") if os.path.isdir(f"{run}/offload") else []) if q.endswith(".json")]
    again = [r for r in again if r not in done and not released(run, r)
             and (not os.path.isfile(f"{run}/pulled/{r}.json") or time.time() - os.path.getmtime(f"{run}/pulled/{r}.json") > REVERIFY_S)]
    todo = done + again[:PER_PASS]
    if dry or not todo:
        return 0, 0, 0
    res, missing = verify(run, todo)
    good = sum(1 for r in todo if res.get(r))
    bad = [r for r in todo if not res.get(r)]
    say(f"verified {len(todo)} offloaded rooms: {good} identical" + (f"; differ or not accounted for: {bad}" if bad else ""))
    return len(done), good, len(bad)


def loop(run, seconds):
    os.makedirs(f"{run}/offload", exist_ok=True)
    open(f"{run}/offload/offload.pid", "w").write(str(os.getpid()))
    say(f"offload loop started: {run}, a pass every {seconds} s, a room is taken {OFFLOAD_AFTER} s after its done marker at the earliest")
    while not os.path.exists(f"{run}/offload/STOP"):
        try:
            one_pass(run)
        except Exception as ex:       # one bad pass must not end the loop
            say(f"pass error: {ex!r}")
        for _ in range(max(1, seconds // 10)):
            time.sleep(10)
            if os.path.exists(f"{run}/offload/STOP"):
                break
    say("offload loop: STOP seen, exiting")


def status(run):
    pid = f"{run}/offload/offload.pid"
    alive = os.path.isfile(pid) and os.path.exists(f"/proc/{open(pid).read().strip()}")
    recs = [q[:-5] for q in (os.listdir(f"{run}/offload") if os.path.isdir(f"{run}/offload") else []) if q.endswith(".json")]
    rel = sum(1 for r in recs if released(run, r))
    print(f"offload loop: {'running pid ' + open(pid).read().strip() if alive else 'NOT RUNNING'}; "
          f"rooms offloaded ahead of the plan {len(recs)} (released from the T4 hosts {rel}, still there {len(recs) - rel})")
    try:
        fin = finished(*farm_env(run))
        print(f"finished rooms still on the T4 hosts: {GPU_A} {sum(1 for w in fin.values() if w == GPU_A)}, the second "
              f"{sum(1 for w in fin.values() if w == GPU_B)}; of them not on NPU-A {len(waiting(run, fin))} "
              f"(the farm's tick line counts every done marker of the second host, released rooms included)")
    except Exception as ex:
        print(f"finished rooms on the T4 hosts not read: {ex!r}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    # Nothing here reads stdin, and no child may either: a script that calls this tool over ssh's standard input would
    # otherwise be eaten from here on by the ssh calls made for the second host (the listings of vla2_farm.py too).
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    run, cmd = sys.argv[1].rstrip("/"), sys.argv[2]
    if cmd == "status":
        status(run)
        return
    if not os.path.isfile(f"{run}/RELEASE-APPROVED"):
        sys.exit("OFFLOAD-REFUSED: no RELEASE-APPROVED file in the run directory (an offloaded room is released by the rule the user approved)")
    if cmd == "dry":
        one_pass(run, dry=True)
    elif cmd == "pass":
        one_pass(run)
    elif cmd == "loop":
        loop(run, int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
