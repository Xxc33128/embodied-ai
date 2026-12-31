#!/usr/bin/env python3
"""R27, on GPU-A (2026-12-21): clear what went to the Ascend server, once the Ascend server has it.
    r27_archive_clear.py dry                 list what would go; nothing is removed
    r27_archive_clear.py go                  start it detached (it reads every file once more: about 47 GB)
    r27_archive_clear.py after FILE          the same, and only when FILE, the end summary of r27_archive_pull.py
                                            copied from the Ascend server, says that every file of this very
                                            manifest is there with its digest
    r27_archive_clear.py unpoint            after ops/r27_archive_restore.sh brought files back: the pointer of a
                                            directory whose files are all in place with their digest goes

The top-level paths are those of /data/halo/diag/r27_move_20261221/move_list.txt, and each must be one the move is
about: an experiment directory of the line under the tracker's log folder (its name says r27, or it is the line's
ddp smoke of 2026-12-01), not the newest segment, or one of the two checkpoint directories published for the second
host. A file under them goes only when the manifest has its path and its digest now is the manifest's; anything
else there stays and is listed. Symlinks are never followed or removed. Then the empty directories inside a moved
experiment directory are removed, and when the directory itself is empty a pointer file takes its place; the two
checkpoint directories stay (the driver links the resume checkpoint into them) and get a pointer file inside.
Every file removed is a line of clear.log with its size.
"""
import hashlib
import json
import os
import sys
import time

W = "/data/halo/diag/r27_move_20261221"
M, LIST, LOG = W + "/manifest.tsv", W + "/move_list.txt", W + "/clear.log"
EXP = "/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/"
KEEP = "2026-12-09_09-24-55_r27_main_s42"
CKPTS = ("/data/halo/diag/r27/share/ckpt", "/data/halo/diag/r27_dry/share/ckpt")
POINTER = "MOVED-20261221.txt"
NOTE = """Moved to the Ascend server on 2026-12-21 at the user's request (the whole paused line), after every file of the
manifest had been verified there by its sha256, and read once more here before it was removed.
On NPU-A it is at /data/halo/data/r27_from_<GPU-A>_20261221 followed by the file's absolute path on GPU-A.
The files with their digests: /data/halo/diag/r27_move_20261221/manifest.tsv here, MANIFEST.tsv there.
To have it back, before the line is resumed or an acceptance run over the old segments: ops/r27_archive_restore.sh
(Mac side).
"""


def say(text):
    line = "%s %s" % (time.strftime("%F %T"), text)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def digest_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load():
    manifest = {}
    for line in open(M, encoding="utf-8"):
        digest, _, path = line.rstrip("\n").partition("  ")
        if len(digest) == 64 and path.startswith("/"):
            manifest[path] = digest
    items = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]
    for it in items:
        ok = (it.startswith(EXP) and "/" not in it[len(EXP):] and it[len(EXP):] != KEEP
              and ("r27" in it[len(EXP):] or it[len(EXP):] == "2026-12-01_11-02-46_ddp_smoke")) or it in CKPTS
        if not ok:
            raise SystemExit("move_list.txt names a path this move is not about: %s" % it)
    return manifest, items


def summary_allows(path, manifest):
    j = json.load(open(path, encoding="utf-8"))
    if j.get("only"):
        raise SystemExit("that summary is of part of the manifest only")
    if j.get("manifest_sha256") != hashlib.sha256(open(M, "rb").read()).hexdigest():
        raise SystemExit("that summary is of another manifest")
    c = j["count"]
    if c.get("failed") or c.get("verified", 0) + c.get("there", 0) != j["files"] or j["files"] != len(manifest):
        raise SystemExit("that summary does not say that every file is there: %s of %d" % (c, j["files"]))
    return j


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("dry", "go", "after", "unpoint"):
        print(__doc__)
        return 2
    manifest, items = load()
    if mode == "unpoint":            # after a restore: the pointer of a directory whose files are all back with their digest
        for it in items:
            pointer = os.path.join(it, POINTER) if it in CKPTS else it + "." + POINTER
            if not os.path.exists(pointer):
                continue
            files = [p for p in manifest if p.startswith(it.rstrip("/") + "/")]
            if files and all(os.path.isfile(p) and digest_of(p) == manifest[p] for p in files):
                os.remove(pointer)
                say("complete again, pointer removed: %s" % it)
                print("complete again: %s" % it)
            else:
                print("still incomplete, pointer kept: %s" % it)
        return 0
    if mode == "after":
        if len(sys.argv) != 3:
            raise SystemExit("after FILE: the end summary of the pull on the Ascend server")
        j = summary_allows(sys.argv[2], manifest)
        mode = "go"
        say("the Ascend server's summary of %s: %s" % (j.get("at"), j["count"]))
    removed = kept = 0
    size = 0
    say("%s: %d top-level items, %d files in the manifest" % ("dry" if mode == "dry" else "clear", len(items), len(manifest)))
    for it in items:
        gone = stay = 0
        for root, dirs, files in os.walk(it, followlinks=False):
            for name in files:
                path = os.path.join(root, name)
                if os.path.islink(path) or name == POINTER or name.endswith(".part"):
                    continue
                digest = manifest.get(path)
                if digest is None:
                    stay += 1
                    say("  stays, not in the manifest: %s" % path)
                    continue
                try:
                    same = digest_of(path) == digest
                except OSError as e:                 # gone or unreadable since the listing a moment ago: not ours to judge
                    stay += 1
                    say("  stays, cannot be read: %s (%s)" % (path, e.strerror))
                    continue
                if not same:
                    stay += 1
                    say("  stays, changed since the manifest: %s" % path)
                    continue
                how = os.path.getsize(path)
                if mode == "go":
                    os.remove(path)
                gone += 1
                size += how
                say("  %s %d %s" % ("dry" if mode == "dry" else "removed", how, path))
        removed += gone
        kept += stay
        if it in CKPTS:
            if stay == 0 and mode == "go" and not os.path.exists(os.path.join(it, POINTER)):
                with open(os.path.join(it, POINTER), "w") as f:
                    f.write("The checkpoints that were in this directory were " + NOTE)
            say("%s: %d file(s) %s, %d stay; the directory stays" % (it, gone, "listed" if mode == "dry" else "removed", stay))
            continue
        if mode == "go" and stay == 0:
            for root, dirs, files in os.walk(it, topdown=False, followlinks=False):   # the empty directories inside
                if not os.path.islink(root) and not os.listdir(root):
                    os.rmdir(root)
            if not os.path.exists(it):
                with open(it + "." + POINTER, "w") as f:
                    f.write("The experiment directory that was here was " + NOTE)
        say("%s: %d file(s) %s, %d stay; %s" % (it, gone, "listed" if mode == "dry" else "removed", stay,
                                              "pointer in its place" if not os.path.exists(it) else "directory still here"))
    say("%s end: %d file(s) %s, %.2f GB; %d stay" % ("dry" if mode == "dry" else "clear", removed,
                                                   "listed" if mode == "dry" else "removed", size / 1e9, kept))
    print(open(LOG, encoding="utf-8").read().splitlines()[-1])


if __name__ == "__main__":
    sys.exit(main())
