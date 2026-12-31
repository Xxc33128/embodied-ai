#!/usr/bin/env python3
"""Motion pool of the re-render (host side of NPU-A, standard library only).

  python3 /data/halo/ops/vla2_pool.py RUN_DIR

A motion is usable when the generator accepted it, the on-disk re-check passed it (first batch: the per-episode
recheck_<gid>.json of ops/vla_post_one.sh; second batch: ops/vla2_recheck.sh's recheck_b.json), the second batch's
ledger holds exactly one end event for it (ops/vla2_gen_audit3.py tells why), and its planned first window has a class
(the scenario scans; 'invalid' starts are left out). Writes RUN_DIR/pool.txt (gid, class, motion directory),
RUN_DIR/pool.json (counts) and, under /data/halo/data/motion/vla2_pool/, one name per pooled motion (a symlink to
its batch directory) so that a single MOTION_ROOT serves both batches. Ids listed in RUN_DIR/exclude.txt are left out.
"""
import os as _os
NPU_A = _os.environ.get("NPU_A", "npu-a")   # role names of the two NPU hosts: code/README.md
NPU_B = _os.environ.get("NPU_B", "npu-b")
import glob
import json
import os
import sys
from collections import Counter, defaultdict

B1, B2 = "/data/halo/data/motion/vla_sit5k", "/data/halo/data/motion/vla_sit5k_b"
LINK = "/data/halo/data/motion/vla2_pool"
SCANS = ("/data/halo/diag/vla/scan/*.json", "/data/halo/diag/vla2/scan/*.json")
LEDGERS = (f"/data/halo/diag/vla2/{NPU_A}/card_seconds.jsonl", f"/data/halo/diag/vla2/{NPU_B}/card_seconds.jsonl")


def classes():
    cls = {}
    for pat in SCANS:
        for f in sorted(glob.glob(pat)):
            for r in json.load(open(f)):
                if "error" not in r:
                    cls[int(r["gid"])] = r["first_class"]
    return cls


def main():
    run = sys.argv[1]
    os.makedirs(run, exist_ok=True)
    os.makedirs(LINK, exist_ok=True)
    excl = set(int(x) for x in open(f"{run}/exclude.txt").read().split()) if os.path.isfile(f"{run}/exclude.txt") else set()
    cls = classes()
    ends, ends_fix = Counter(), Counter()
    for lg in LEDGERS:
        if not os.path.isfile(lg):
            continue
        # the fix-up drive (ops/vla2_gen_fixup.sh) regenerated the ids the first chunk-form slots had doubled or skipped:
        # after its start every id must have exactly one end event; before it, only the ids it did not touch count
        import time as _t
        t0 = 0
        log = os.path.join(os.path.dirname(lg), "drive3.log")
        if os.path.isfile(log):
            for line in open(log):
                if line.startswith("DRIVE-START "):
                    t0 = int(_t.mktime(_t.strptime(line.split()[1][:19], "%Y-%m-%dT%H:%M:%S")))
        for line in open(lg):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "gen" and r.get("event") == "end":
                ends[int(r["id"])] += 1
                # two minutes of slack: the drive stamps its start after it has launched the slots, and the two drives'
                # clocks differ by a second or so (2026-12-02: 103 good ids fell on the wrong side of a tight stamp)
                if r.get("t0", 0) >= t0 - 120:
                    ends_fix[int(r["id"])] += 1
    pool, why = {}, Counter()
    for root in (B1, B2):
        for d in sorted(os.listdir(root)):
            if not d.startswith("episode_"):
                continue
            g, meta_p = int(d[8:]), os.path.join(root, d, "meta.json")
            if not os.path.isfile(meta_p):
                why["no meta"] += 1
                continue
            if not json.load(open(meta_p)).get("final_gen_accepted"):
                why["generator refused"] += 1
                continue
            if root == B1:
                rp = f"/data/halo/diag/vla/post/recheck_{g}.json"
                rows = [r for r in json.load(open(rp)) if r.get("id") == g and r.get("present")] if os.path.isfile(rp) else []
                if not (rows and rows[0].get("recheck_passed")):
                    why["re-check refused (first batch)"] += 1
                    continue
            else:
                rp = "/data/halo/diag/vla2/recheck_b.json"
                rows = [r for r in json.load(open(rp)) if r.get("id") == g] if os.path.isfile(rp) else []
                if not (rows and rows[0].get("recheck_passed")):
                    why["re-check refused (second batch)"] += 1
                    continue
                if not ((ends_fix[g] == 1) or (ends_fix[g] == 0 and ends[g] == 1)):
                    why[f"ledger: {ends[g]} end events, {ends_fix[g]} after the fix-up"] += 1
                    continue
            if g in excl:
                why["excluded"] += 1
                continue
            c = cls.get(g, "unknown")
            if c == "invalid" or c == "unknown":
                why[f"class {c}"] += 1
                continue
            if not (os.path.isfile(f"{root}/{d}/g1_qpos.npy") and os.path.isfile(f"{root}/{d}/episode_spec.json")):
                why["files missing"] += 1
                continue
            pool[g] = (c, f"{root}/{d}")
    with open(f"{run}/pool.txt", "w") as fh:
        for g in sorted(pool):
            fh.write(f"{g} {pool[g][0]} {pool[g][1]}\n")
            lp = f"{LINK}/episode_{g}"
            if not os.path.islink(lp) and not os.path.exists(lp):
                os.symlink(pool[g][1], lp)
    summary = {"usable": len(pool), "left_out": dict(why), "per_class": dict(Counter(c for c, _ in pool.values())),
               "per_batch": {"first": sum(1 for _, p in pool.values() if p.startswith(B1 + "/")), "second": sum(1 for _, p in pool.values() if p.startswith(B2 + "/"))}}
    json.dump(summary, open(f"{run}/pool.json", "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
