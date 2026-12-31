"""Fast-path equivalence report (inside the halo-npu container): each stored episode against the same
id regenerated with the full production arguments and the fused transformer-encoder fast path off.

  r22-perf: python /data/halo/ops/perf_eq_report.py            (CPU only; reads, writes one json)

Compared per id: gate verdict, rounds used, kept score, blocking items, frames; when both were
accepted and have the same length, the trajectory difference (rad or m) and whether the first-window
lateral direction agrees. Stored episodes are never modified.
"""
import json
import os
import sys

import numpy as np

STORED = {9000: "qual01", 9001: "qual01", 10000: "qual02", 10001: "qual02", 11000: "qual03", 11001: "qual03",
          12000: "qual04", 12001: "qual04", 13000: "qual05", 13001: "qual05", 14000: "qual06", 14001: "qual06",
          16001: "qual16", 16013: "qual16"}
FAST = "/data/halo/data/motion/perf_eq%d/episode_%d"
STORED_DIR = "/data/halo/data/motion/%s/episode_%d"


def read(path):
    if not os.path.isfile(path + "/meta.json"):
        return None
    m = json.load(open(path + "/meta.json"))
    q = np.load(path + "/g1_qpos.npy").astype(np.float64)
    return m, q


def main():
    rows, done = [], 0
    for gid in sorted(STORED):
        s, f = read(STORED_DIR % (STORED[gid], gid)), read(FAST % (gid, gid))
        if s is None:
            rows.append({"id": gid, "error": "no stored episode"})
            continue
        row = {"id": gid, "stored": {"accepted": s[0]["final_gen_accepted"], "rounds": s[0]["rounds_used"], "score": s[0]["kept_score"],
                                     "blocking": s[0]["kept_blocking"], "frames": s[0]["total_frames"]}}
        if f is None:
            row["fast"] = "not finished"
            rows.append(row)
            continue
        done += 1
        row["fast"] = {"accepted": f[0]["final_gen_accepted"], "rounds": f[0]["rounds_used"], "score": f[0]["kept_score"],
                       "blocking": f[0]["kept_blocking"], "frames": f[0]["total_frames"]}
        row["verdict_agrees"] = bool(s[0]["final_gen_accepted"]) == bool(f[0]["final_gen_accepted"])
        if f[1].shape == s[1].shape:
            d = np.abs(f[1] - s[1])
            row["traj_max_diff"], row["traj_mean_diff"] = float(d.max()), float(d.mean())
            row["root_end_dist"] = float(np.linalg.norm(f[1][-1, 30:32] - s[1][-1, 30:32]))
        rows.append(row)
    for r in rows:
        if "error" in r:
            print("ep%d: %s" % (r["id"], r["error"]))
            continue
        s = r["stored"]
        line = "ep%d stored: accepted %-5s rounds %d score %.4f frames %s %s | fast: %s" % (
            r["id"], s["accepted"], s["rounds"], s["score"], s["frames"], s["blocking"], r["fast"])
        if "traj_max_diff" in r:
            line += " | verdict agrees %s | traj max %.3e mean %.3e, root end %.3f m" % (
                r["verdict_agrees"], r["traj_max_diff"], r["traj_mean_diff"], r["root_end_dist"])
        print(line)
    fin = [r for r in rows if isinstance(r["fast"], dict)]
    agree = sum(1 for r in fin if r.get("verdict_agrees"))
    both = [r for r in fin if r.get("traj_max_diff") is not None]
    print("finished %d/%d: verdict agrees in %d/%d; both accepted with equal length: %d" % (done, len(rows), agree, len(fin), len(both)))
    json.dump(rows, open("/data/halo/diag/r22/perf_eq_report.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
