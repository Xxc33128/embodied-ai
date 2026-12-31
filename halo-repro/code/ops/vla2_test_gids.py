#!/usr/bin/env python3
"""Test renders on the new rooms: which existing motions go into which room (fixed before any room is seen).

  python3 /data/halo/ops/vla2_test_gids.py PER_ROOM ROOMS OUT_PREFIX

Walks the order of the nested training subsets (ops/vla_scale_subsets.py: accepted, rendered and re-checked episodes
in a fixed permutation) and deals the motions out class by class, the class being the first lateral window of the
scenario scan (L_clear, R_clear, L_near, R_near): room r gets elements [r * k, (r + 1) * k) of every class,
k = PER_ROOM // 4, so each room sees all four kinds of start and no motion is used twice. Within a room the motions
alternate between the classes, so the first four rendered cover all four. Writes OUT_PREFIX_<r>.txt (one gid per line).
"""
import json
import os
import sys

V = "/data/halo/diag/vla"
CLASSES = ("L_clear", "R_clear", "L_near", "R_near")


def main():
    per_room, rooms, prefix = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    k = per_room // len(CLASSES)
    scan = {}
    for f in sorted(os.listdir(f"{V}/scan")):
        if f.startswith("candidate_scan_") and f.endswith(".json"):
            with open(f"{V}/scan/{f}") as fh:
                for r in json.load(fh):
                    if "error" not in r:
                        scan[r["gid"]] = r["first_class"]
    with open(f"{V}/scale/subsets.json") as fh:
        order = json.load(fh)["order"]
    by = {c: [g for g in order if scan.get(g) == c] for c in CLASSES}
    for room in range(rooms):
        ids = [by[c][room * k + j] for j in range(k) for c in CLASSES]
        with open(f"{prefix}_{room}.txt", "w") as fh:
            fh.write("".join(f"{g}\n" for g in ids))
        print(room, " ".join(f"{g}:{scan[g]}" for g in ids))
    print("pool per class:", {c: len(by[c]) for c in CLASSES})


if __name__ == "__main__":
    main()
