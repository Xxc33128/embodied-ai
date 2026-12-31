#!/usr/bin/env python3
"""Evaluation manifest of the held-out rooms of the re-render (inside the halo-npu container; 2026-12-03).

  python /data/halo/ops/vla2_eval_manifest.py OUT_JSON SET_DIR SEEDS

Called by ops/vla2_eval_set.py: one source per line of SET_DIR/clips.txt (gid room class), each the single-episode view
SET_DIR/clips/<gid>, registered as in R22 (ops/r22_manifest.py: L, the eight-window rule, the GT of every window at its
last real frame, validity and class). SEEDS = the sampling seeds, comma separated. The file has the form ops/vla_eval.py
reads (sources, reference_sources, seeds, sha256 over the sorted body); "rooms" lists the held-out rooms in plan order.
"""
import hashlib
import json
import sys

sys.path.insert(0, "/data/halo/ops")
from r22_manifest import CLASSES, P, T, register_source  # noqa: E402


def main():
    out, d, seeds = sys.argv[1], sys.argv[2].rstrip("/"), [int(x) for x in sys.argv[3].split(",")]
    sources, rooms = [], []
    for line in open(f"{d}/clips.txt"):
        gid, room, cls = line.split()
        s = register_source(int(gid), f"{d}/clips/{gid}", "held-out room")
        s["room"], s["clip_class"] = room, cls
        sources.append(s)
        if room not in rooms:
            rooms.append(room)
    valid = [w for s in sources for w in s["windows"] if w["valid"]]
    man = {"T": T, "P": P, "seeds": seeds, "sources": sources, "reference_sources": [], "rooms": rooms, "set": d,
           "rule": "starts = range(0, L, ceil(L/8)); scores at the last real frame; valid = horizontal >= 0.10 m and "
                   "|lateral| >= 0.05 m; classes as R22 (near = |bearing| < 15 deg, clear = >= 15 deg)",
           "scope": "held-out rooms of the re-render, every counted clip; readouts pooled per room, then the equal-weight mean over rooms"}
    man["sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    json.dump(man, open(out, "w"), indent=1)
    cls = {c: sum(w["class"] == c for s in sources for w in s["windows"]) for c in CLASSES}
    print(f"manifest {out}: {len(sources)} clips of {len(rooms)} rooms, {len(valid)} valid windows of {sum(len(s['windows']) for s in sources)}, "
          f"windows by class {cls}, seeds {seeds}, {len(valid) * len(seeds)} predictions per weight, sha256 {man['sha256'][:16]}")


if __name__ == "__main__":
    main()
