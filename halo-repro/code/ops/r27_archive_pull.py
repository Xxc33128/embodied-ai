#!/usr/bin/env python3
"""R27: the receiving side of moving the paused tracker line's old runs between GPU-A and the Ascend server
(2026-12-21; the user asked for the whole paused line to go to the Ascend server, verified file by file, GPU-A
keeping pointers).

GPU-A and the Ascend server share no ssh key either way, so the files travel over a read-only HTTP directory that
the sending side puts up for the time of the move: on GPU-A ops/r27_archive_stage.sh, on the Ascend server
`python3 -m http.server` on the archive. This script runs on the receiving side and needs only the standard library:

    r27_archive_pull.py --base http://<the sender's address and port> --manifest <its URL, or a local copy>
                        --dest /data/halo/data/r27_from_<GPU-A>_20261221            the way out: files land under <dest>
    r27_archive_pull.py … --in-place                                                the way back: at the old absolute path
    options: --workers 4  --tries 6  --timeout 120  --only <a path prefix, again>…  --dry  --quiet

A line of the manifest is what sha256sum prints: the digest, two spaces, the absolute path on the sending side.
Only paths of the three directories this move is about are accepted. A file is fetched to <name>.part and renamed
once its digest is the manifest's; one that is in place with the right digest already is left alone, so a second run
reads everything back from disk and compares it again. The end says how many files were verified now, were there
already, or failed, with the bytes; one failure makes the exit code 1. --only takes a prefix of the path (a whole
experiment directory, say); --dry counts and writes nothing.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOTS = ("/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/",
         "/data/halo/diag/r27/share/ckpt/", "/data/halo/diag/r27_dry/share/ckpt/")
LINE = re.compile(r"^\\?([0-9a-f]{64}) [ *](/+)(.*)$")
ADDRESS = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")


def scrub(text):
    return ADDRESS.sub("<addr>", str(text))


def read_manifest(src):
    if os.path.isfile(src):
        text = open(src, encoding="utf-8").read()
    else:
        with urllib.request.urlopen(src, timeout=60) as r:
            text = r.read().decode("utf-8")
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        m = LINE.match(line)
        if not m:
            raise SystemExit("manifest line %d is not in sha256sum's form: %r" % (n, line[:80]))
        digest, _, path = m.groups()
        path = "/" + path                    # the slashes were matched on their own, so that only absolute paths pass
        if ".." in path.split("/") or not path.startswith(ROOTS):
            raise SystemExit("manifest line %d is not a path this move is about: %s" % (n, path))
        out.append((digest, path))
    return out, hashlib.sha256(text.encode("utf-8")).hexdigest()      # the clear on the sending side compares it


def digest_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Tally:
    def __init__(self):
        self.lock = threading.Lock()
        self.count = {"verified": 0, "there": 0, "failed": 0}
        self.bytes = {"verified": 0, "there": 0, "failed": 0}
        self.failed = []
        self.started = time.time()

    def add(self, kind, size, path, why):
        with self.lock:
            self.count[kind] += 1
            self.bytes[kind] += size
            if kind == "failed":
                self.failed.append((path, why))
            done = sum(self.count.values())
            if done % 40 == 0 or kind == "failed":
                rate = sum(self.bytes.values()) / max(1e-9, time.time() - self.started) / 1e6
                sys.stderr.write("  %d done: %s; %.0f MB/s\n" % (
                    done, ", ".join("%s %d (%.2f GB)" % (k, self.count[k], self.bytes[k] / 1e9) for k in self.count), rate))


def one(digest, path, a, tally):
    target = ("" if a.in_place else a.dest) + path
    if os.path.isfile(target):
        try:
            if digest_of(target) == digest:
                tally.add("there", os.path.getsize(target), path, None)
                return
        except OSError as e:
            tally.add("failed", 0, path, "cannot read what is there: %s" % scrub(e))
            return
    url = a.base.rstrip("/") + urllib.parse.quote(path)
    part = target + ".part"
    why = None
    for attempt in range(1, a.tries + 1):
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            h = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(url, timeout=a.timeout) as r, open(part, "wb") as f:
                for block in iter(lambda: r.read(4 << 20), b""):
                    h.update(block)
                    f.write(block)
                    size += len(block)
            got = h.hexdigest()
            if got != digest:
                raise IOError("digest %s… after %d bytes, the manifest has %s…" % (got[:12], size, digest[:12]))
            os.replace(part, target)
            tally.add("verified", size, path, None)
            return
        except Exception as e:                      # a connection the jump host or the sender dropped: once more
            why = scrub("%s: %s" % (type(e).__name__, e))
            time.sleep(min(60, 5 * attempt))
    tally.add("failed", 0, path, why)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True, help="http://<address:port> of the sending side's read-only directory")
    p.add_argument("--manifest", required=True, help="its URL, or a local copy of the manifest")
    p.add_argument("--dest", default="", help="the files land under this directory followed by their absolute path")
    p.add_argument("--in-place", action="store_true", help="store at the absolute path itself (the way back)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tries", type=int, default=6)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--only", action="append", default=[], help="a prefix of the paths to take (repeatable)")
    p.add_argument("--dry", action="store_true", help="count and write nothing")
    p.add_argument("--summary", default="", help="where to write the end as JSON (default: <dest>/PULL_SUMMARY.json)")
    a = p.parse_args()
    if a.in_place and a.dest:
        raise SystemExit("--in-place stores at the absolute paths: do not give --dest")
    if not a.in_place:
        a.dest = a.dest.rstrip("/")
        if not a.dest or not a.dest.startswith("/data/"):
            raise SystemExit("--dest must be a directory under /data")
    files, manifest_sha = read_manifest(a.manifest)
    if a.only:
        files = [f for f in files if any(f[1].startswith(o.rstrip("/")) for o in a.only)]
    total = len(files)
    if not total:
        raise SystemExit("nothing to take")
    if a.dry:
        there = sum(1 for _, path in files if os.path.isfile(("" if a.in_place else a.dest) + path))
        print("dry: %d files; %d of them in place already, %d to fetch" % (total, there, total - there))
        return 0
    if not a.in_place:
        os.makedirs(a.dest, exist_ok=True)
    tally = Tally()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(lambda f: one(f[0], f[1], a, tally), files))
    summary = {"files": total, "count": tally.count, "bytes": tally.bytes,
               "seconds": round(time.time() - tally.started, 1), "failed": tally.failed,
               "only": a.only, "in_place": a.in_place, "dest": a.dest, "at": time.strftime("%F %T"),
               "manifest_sha256": manifest_sha, "complete": not a.only}
    out = a.summary or (os.path.join(a.dest, "PULL_SUMMARY_%s.json" % time.strftime("%Y%m%d_%H%M%S")) if not a.in_place else "")
    if out:
        with open(out, "w") as f:
            json.dump(summary, f, indent=1)
    print("end: %d files; %s; %.1f GB; %d s; summary %s" % (
        total, ", ".join("%s %d" % (k, v) for k, v in sorted(tally.count.items())),
        sum(tally.bytes.values()) / 1e9, summary["seconds"], out or "not written"))
    for path, why in tally.failed[:10]:
        print("   failed: %s (%s)" % (path, why))
    return 1 if tally.count["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
