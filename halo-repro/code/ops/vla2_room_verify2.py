#!/usr/bin/env python3
"""(Second form, 2026-12-09: the run directory comes from the environment variable VLA2_RUN, so that the extension run
ops/vla2_farm_ext.py has its own records; the first form reads farm5k.)
Check that every room the farm pulled lies on NPU-A complete and identical to the T4 host's copy (host side of
NPU-A, standard library only; 2026-12-03).   python3 /data/halo/ops/vla2_room_verify.py [ROOM ...]

One JSON per room in RUN_DIR/pulled/. Content is compared by the SHA-256 of every file, never by timestamps (on NPU-A's
/data, an NFS mount, the time of a large file is that of the write-back, not the original). A room of GPU-A came as a
pack: the pack on NPU-A is hashed member by member (tar --to-command), its size is compared with what the pack server
reports (HTTP HEAD), and the working copy with it. A room of the second host came as a tar stream: the working copy is
compared with the tar on NPU-A and with the listing the T4 host computes itself (nice there). The addresses are read
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
from the environment of the running farm loop (never printed). A room is "identical" only when every check passes;
nothing is removed anywhere here. The T4 copy of an identical room is redundant.
After the release rule of 2026-12-03 (ops/vla2_room_release.py) a released room is not checked again: the T4 copy is
gone on purpose, and its record here must keep saying that it was identical when it was.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

RUN = os.environ.get("VLA2_RUN", "/data/halo/diag/vla2/farm5k")
SCENES = "/data/halo/data/scenes/vla2"
REMOTE = "/data/halo_scene_assets/scenes/single"


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def farm_env():
    pid = open(f"{RUN}/farm.pid").read().strip()
    env = {}
    for item in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
        if b"=" in item:
            k, v = item.decode(errors="replace").split("=", 1)
            env[k] = v
    return env.get("SCENE_HTTP"), env.get("SCENE_HOST")


def parse(lines):
    return {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in lines.splitlines() if "  " in l}


def listing(base, room, parallel):
    r = sh(["bash", "-c", f"cd '{base}' && find '{room}' -type f -print0 | LC_ALL=C sort -z | xargs -0 -P {parallel} sha256sum"])
    return parse(r.stdout)


def members(tar):
    """SHA-256 of every regular member of the tar, read through tar itself (no extraction; this file is tar's --to-command)."""
    r = sh(["tar", "-xf", tar, "--to-command=python3 /data/halo/ops/vla2_room_verify.py --member"])
    return parse(r.stdout)


def member():
    """tar --to-command mode: the member's content on stdin, its name in TAR_FILENAME (regular files only)."""
    if os.environ.get("TAR_FILETYPE") != "f":
        return
    h = hashlib.sha256()
    with open(0, "rb", closefd=False) as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    print(f"{h.hexdigest()}  {os.environ['TAR_FILENAME']}")


def main():
    http, host = farm_env()
    on01 = set(re.findall(r'href="(scene_\d+)\.tar"', sh(["curl", "-s", "-m", "20", http + "/"]).stdout)) if http else set()
    on02 = set()
    if host:
        out = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, f"ls '{REMOTE}/_done'"]).stdout
        on02 = {x[:-5] for x in out.split() if x.endswith(".json")}
    want = sys.argv[1:] or sorted(d for d in os.listdir(SCENES) if d.startswith("scene_") and os.path.isdir(f"{SCENES}/{d}"))
    os.makedirs(f"{RUN}/pulled", exist_ok=True)
    bad = 0
    for room in want:
        if any(os.path.exists(f"{RUN}/release/done_{h}/{room}") for h in (GPU_A, GPU_B)):
            print(f"{room} released on its T4 host (ops/vla2_room_release.py): not checked again, its record of the time stays")
            continue
        rec = {"room": room, "checked": time.strftime("%Y-%m-%dT%H:%M:%S"), "differences": []}
        local = listing(SCENES, room, 12)
        rec.update(files=len(local), bytes=sum(os.path.getsize(f"{SCENES}/{p}") for p in local))
        tar = f"{SCENES}/{room}.tar"
        rec["host"] = GPU_A if room in on01 else GPU_B if room in on02 else None
        if not local:
            rec["differences"].append("nothing on NPU-A under " + SCENES)
        elif os.path.isfile(tar):
            t0 = time.time()
            in_tar = members(tar)
            rec.update(tar_files=len(in_tar), tar_sha256=hashlib.sha256(open(tar, "rb").read()).hexdigest(), tar_seconds=round(time.time() - t0, 1))
            if rec["host"] == GPU_A and http:
                head = sh(["curl", "-s", "-I", "-m", "20", f"{http}{room}.tar"]).stdout.lower()
                size = [int(l.split(":", 1)[1]) for l in head.splitlines() if l.startswith("content-length")]
                rec["served_bytes"] = size[0] if size else None
                if not size or size[0] != os.path.getsize(tar):
                    rec["differences"].append(f"the pack server reports {size} bytes, the pulled copy {os.path.getsize(tar)}")
            if in_tar != local:
                rec["differences"] += [f"tar vs working copy: {p}: " + ("missing in the working copy" if p not in local else "missing in the tar" if p not in in_tar else "content differs")
                                       for p in sorted(set(local) | set(in_tar)) if local.get(p) != in_tar.get(p)][:10]
        if rec["host"] == GPU_B and host and local:
            remote = parse(sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host,
                               f"cd '{REMOTE}' && find '{room}' -type f -print0 | LC_ALL=C sort -z | xargs -0 -P 2 nice -n 19 sha256sum"]).stdout)
            rec["remote_files"] = len(remote)
            if remote != local:
                rec["differences"] += [f"T4 host vs NPU-A: {p}: " + ("missing on NPU-A" if p not in local else "missing on the host" if p not in remote else "content differs")
                                       for p in sorted(set(local) | set(remote)) if local.get(p) != remote.get(p)][:10]
        if rec["host"] is None:
            rec["differences"].append("the room is on neither T4 host's list of finished rooms")
        if rec["host"] == GPU_B and not host:
            rec["differences"].append("no second host in the farm's environment")
        rec["identical"] = not rec["differences"]
        bad += not rec["identical"]
        json.dump(rec, open(f"{RUN}/pulled/{room}.json", "w"), indent=1)
        print(f"{room} {rec['host'] or '?':6s} files {rec['files']:4d} {rec['bytes'] / 1e9:6.2f} GB  {'identical' if rec['identical'] else 'DIFFERENT: ' + '; '.join(rec['differences'][:3])[:220]}", flush=True)
    print(f"{len(want)} rooms checked, {bad} not identical")


if __name__ == "__main__":
    member() if sys.argv[1:] == ["--member"] else main()
