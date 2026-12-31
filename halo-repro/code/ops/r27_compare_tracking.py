"""R27 (on GPU-A, inside the tracker's python): tracking fidelity of two replay half-records on the same clips.

    python ops/r27_compare_tracking.py TAG_A TAG_B        e.g.  it4700_GPU-A  it13200_GPU-A

Both records must come from the same replay list (same environments, same clips). For every clip the first pass
through it is taken from the per-step arrays (the rows before the reference frame number first drops back), and
compared: completed the clip, steps before a training rule fired, the largest of the four limbs' 3-D position
errors (ankles, wrists), the pelvis offset in the plane, all split by the clip's phases, the ankle and wrist errors
and the seat / ankle contact forces of the last 50 steps. Errors in centimetres, forces in newtons.
"""
import json
import os
import sys

import numpy as np

E = "/data/halo/diag/r27/eval"
phases = json.load(open("/data/halo/data/r27/phases.json"))


def first_pass(fr):
    d = np.diff(fr.astype(int))
    k = np.argmax(d <= 0) if (d <= 0).any() else len(fr) - 1
    return k + 1


def clip_stats(tag):
    z = np.load(os.path.join(E, tag + ".json.npz"))
    rows = []
    for r in json.load(open(os.path.join(E, tag + ".json")))["results"]:
        i = r["env"]
        clip = os.path.basename(r["clip"])
        n = first_pass(z["frame"][:, i])
        fr = z["frame"][:n, i].astype(int)
        L = r["clip_frames"]
        p = phases[clip]
        ee = z["ee_err"][:n, i] * 100
        d = z["robot_pos"][:n, i] - z["ref_pos"][:n, i]
        rule = z["rule"][:n, i] > 0.5
        f = np.linalg.norm(z["force"][:n, i], axis=-1)
        seat, ank = f[:, :3].sum(axis=1), f[:, 3:]
        mx = ee.max(axis=1)
        k = min(50, n)
        tail = slice(n - k, n)

        def seg(a, lo, hi):
            m = (fr >= lo) & (fr < hi)
            return float(a[m].mean()) if m.any() else float("nan")

        rows.append(dict(clip=clip[24:-4], n=n, L=L, comp=bool(fr.max() >= L - 2), strict=int((~rule.any(axis=1)).sum()),
                         mx=float(mx.mean()), p90=float(np.percentile(mx, 90)), gt10=float((mx > 10).mean()),
                         gt30=float((mx > 30).mean()),
                         xy=float(np.linalg.norm(d[:, :2], axis=1).mean() * 100),   # cm: the reference here is the motion's
                         # own global anchor (command.anchor_pos_w), not the re-anchored one, so this is the path drift
                         xy_walk=float(np.linalg.norm(d[fr < p["walk_end"], :2], axis=1).mean() * 100),
                         walk=seg(mx, 0, p["walk_end"]), turn=seg(mx, p["walk_end"], p["turn_end"]),
                         sit=seg(mx, p["turn_end"], p["sit_end"]), hold=seg(mx, p["sit_end"], L),
                         ankL=float(ee[tail, 0].mean()), ankR=float(ee[tail, 1].mean()),
                         wr=float((ee[tail, 2] + ee[tail, 3]).mean() / 2), seat=float(np.median(seat[tail])),
                         aL=float(np.median(ank[tail, 0])), aR=float(np.median(ank[tail, 1])),
                         rew=float(z["rew"][:n, i].sum())))
    return rows


HEAD = ("clip      L | done strict maxerr  p90 >10cm >30cm   xy  walk turn  sit hold  ankL/R   seat/aL/aR")


def half(r):
    return "{:1s} {:4d} {:6.1f} {:5.1f} {:5.0f} {:5.0f} {:5.1f} {:5.1f} {:5.1f} {:5.1f} {:5.1f} {:5.1f}/{:5.1f} {:5.0f}/{:4.0f}/{:4.0f}".format(
        "Y" if r["comp"] else "n", r["strict"], r["mx"], r["p90"], 100 * r["gt10"], 100 * r["gt30"], r["xy"],
        r["walk"], r["turn"], r["sit"], r["hold"], r["ankL"], r["ankR"], r["seat"], r["aL"], r["aR"])


def agg(R):
    return dict(n=len(R), done=sum(r["comp"] for r in R), strict_all=sum(r["strict"] == r["n"] for r in R),
                mx_med=float(np.median([r["mx"] for r in R])), mx_mean=float(np.mean([r["mx"] for r in R])),
                p90_med=float(np.median([r["p90"] for r in R])), gt10=float(np.mean([r["gt10"] for r in R])),
                gt30=float(np.mean([r["gt30"] for r in R])), xy_med=float(np.median([r["xy"] for r in R])),
                xy_walk=float(np.nanmedian([r["xy_walk"] for r in R])),
                walk=float(np.nanmean([r["walk"] for r in R])), turn=float(np.nanmean([r["turn"] for r in R])),
                sit=float(np.nanmean([r["sit"] for r in R])), hold=float(np.nanmean([r["hold"] for r in R])),
                ank=float(np.nanmean([(r["ankL"] + r["ankR"]) / 2 for r in R])), wr=float(np.nanmean([r["wr"] for r in R])),
                seat=float(np.nanmedian([r["seat"] for r in R])), aL=float(np.nanmedian([r["aL"] for r in R])),
                aR=float(np.nanmedian([r["aR"] for r in R])),
                ank_lt20=sum(r["aL"] < 20 and r["aR"] < 20 for r in R), rew=float(np.mean([r["rew"] for r in R])))


def main():
    ta, tb = sys.argv[1:3]
    A, B = clip_stats(ta), clip_stats(tb)
    print("same clips in the two records:", [a["clip"] for a in A] == [b["clip"] for b in B])
    print("{:7s} {:4s} | {:^77s} | {:^77s}".format("", "", "A: " + ta, "B: " + tb))
    print("{:7s} {:4s} | {} | {}".format("clip", "L", HEAD, HEAD))
    for a, b in zip(A, B):
        print("{:7s} {:4d} | {} | {}".format(a["clip"], a["L"], half(a), half(b)))
    for name, R in ((ta, A), (tb, B)):
        g = agg(R)
        print("\n{}: clips {} completed {} never-broke-a-rule {} | max-limb error median {:.1f} cm (mean {:.1f}), p90 median {:.1f}, "
              "steps >10 cm {:.0f}% >30 cm {:.0f}% | pelvis path drift median {:.1f} cm (while walking {:.1f}) | by phase walk/turn/sit/hold "
              "{:.1f}/{:.1f}/{:.1f}/{:.1f} cm | last 50 steps: ankle error {:.1f} wrist {:.1f} cm | last-50 forces median "
              "seat {:.0f} N, ankles {:.0f}/{:.0f} N, clips with both ankles <20 N {} | reward {:.1f}".format(
                  name, g["n"], g["done"], g["strict_all"], g["mx_med"], g["mx_mean"], g["p90_med"], 100 * g["gt10"],
                  100 * g["gt30"], g["xy_med"], g["xy_walk"], g["walk"], g["turn"], g["sit"], g["hold"], g["ank"], g["wr"],
                  g["seat"], g["aL"], g["aR"], g["ank_lt20"], g["rew"]))


if __name__ == "__main__":
    main()
