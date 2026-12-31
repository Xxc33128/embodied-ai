#!/usr/bin/env python3
"""Trim a farm run's plan.json to what its readers look up: every room keeps the classes of its own motions (its clips
and its spares), not the whole class table. The readers are ops/vla2_farm.py count_rows (a round's clips, their
replacements out of the spares) and the spare list of full rooms in its extend; none of them looks up another motion
for a room. ops/vla2_farm_ext.py addrooms has written new rooms this way since 2026-12-11; this trims the old ones.
Until then the whole table (26,786 motions) stood in every room: 605 KB a room, 92.5 MB for 153 rooms, read by the
keeper every round and by the farm every tick, and written again by every addrooms.

The old file is copied next to the plan (plan_before_shrink_<time>.json); the new one is written under a temporary
name and renamed into place, as the farm's own save does, so that nobody reads a half-written plan.

  python3 /data/halo/ops/vla2_plan_shrink.py RUN_DIR dry      sizes only, nothing written
  python3 /data/halo/ops/vla2_plan_shrink.py RUN_DIR
"""
import json
import os
import shutil
import sys
import time


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    run = sys.argv[1].rstrip("/")
    path = f"{run}/plan.json"
    old = json.load(open(path))
    new = json.loads(json.dumps(old))
    before = 0
    for room, pr in new["per_room"].items():
        table = pr["class"]
        own = {str(g) for g in pr["farm"] + pr["spares"]}
        before += len(table)
        pr["class"] = {k: v for k, v in table.items() if k in own}
        if not all(pr["class"].get(k) == table.get(k) for k in own):
            raise SystemExit(f"SHRINK-STOPPED: a motion of {room} would change its class")
    text = json.dumps(new, indent=1)
    after = sum(len(p["class"]) for p in new["per_room"].values())
    print(f"rooms {len(new['rooms'])}; class entries {before} -> {after}; file {os.path.getsize(path) / 1e6:.1f} MB -> {len(text) / 1e6:.1f} MB")
    if len(sys.argv) > 2 and sys.argv[2] == "dry":
        return
    keep = f"{run}/plan_before_shrink_{time.strftime('%Y%m%d_%H%M%S')}.json"
    tmp = f"{run}/plan.json.shrink"
    shutil.copy2(path, keep)
    open(tmp, "w").write(text)
    if os.path.getsize(path) != os.path.getsize(keep) or json.load(open(tmp)) != new:
        os.remove(tmp)
        raise SystemExit("SHRINK-STOPPED: the plan changed while it was being read, or the new file does not read back; nothing replaced")
    os.replace(tmp, path)
    print(f"plan.json trimmed; the old file is {os.path.basename(keep)}")


if __name__ == "__main__":
    main()
