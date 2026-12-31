#!/usr/bin/env python3
"""Pairing test (2026-12-09): read the tracker's replays of the ten demo windows — prediction arm and truth arm.

    python3 ops/pair3_readout.py RAW_DIR NPZ_DIR CPU_INPUTS.json OUT_JSON

RAW_DIR holds the per-step records of tracker/training/scripts/rsl_rl/r27_video.py (trk_w<NN>_pred|gt.json,
ref_w<NN>_pred.json), NPZ_DIR the twenty motion files (the truth's own path and heading come from the *_gt.npz of the
window), CPU_INPUTS.json the input manifest of ops/pair3_inputs.py (class, the reporter's readouts, gt_fwd / gt_lat).

A recording starts at the window's frame 0 with the robot on the reference. After step j (50 Hz) the robot is
compared with reference frame j. Per tracker recording:
  followed      reached the end of the clip without a Play failure ("跟完"), or where and by which Play term it stopped
  first_rule    the first step at which one of the four rules of the training task fired
  anchor        pelvis distance between the robot and the reference it follows: mean / max over the followed steps
  limb          the larger of the four limbs' (ankles, wrists) 3-D tracking error: mean / max
  path          horizontal distance between the robot's pelvis and its reference's: mean / max
  *_after_context   the same over the generated part only (reference frames past the given 0.5 s)
  seat          contact force on the four seat bodies at the last step, and the longest run of at least 50 N (steps
                of 20 ms), with and without both ankles below 20 N — the registered thresholds of R27's "完整坐稳"
  direction     the robot's lateral displacement from the start, in the heading of the window's first frame (left
                positive, the dataset's convention): its sign against the truth's sign
  vs_truth      (prediction arm) pelvis distance between the robot and the truth at the same frame, at the last step
The lateral convention is checked on the truth itself: the truth's own forward / lateral displacement recomputed here
must equal the reporter's gt_fwd / gt_lat of the manifest.
"""
import argparse
import glob
import json
import os

import numpy as np

SEAT_N, ANKLE_N = 50.0, 20.0           # newtons; thresholds of the R27 pre-registration (12-01), readouts here
CONTEXT50 = 25                          # the given context is 15 frames at 30 Hz: 0.5 s = 25 steps here
LIMBS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def longest(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw")
    ap.add_argument("npz")
    ap.add_argument("cpu_inputs")
    ap.add_argument("out")
    a = ap.parse_args()
    man = json.load(open(a.cpu_inputs))
    wins = {w["window"]: w for w in man["windows"]}
    zfiles = {os.path.basename(p): p for p in glob.glob(f"{a.npz}/labsofa_*.npz")}
    rows, checks = [], []
    for k in sorted(wins):
        w = wins[k]
        stem = f"w{k:02d}_ep{w['episode']}_s{w['start']}"
        zg = np.load(zfiles[f"labsofa_{stem}_gt.npz"])
        ip = list(map(str, zg["body_names"])).index("pelvis")
        tq = zg["root_quat"].astype(np.float64)
        yaw0 = yaw_of(tq[0])
        fwd_axis, lat_axis = np.array([np.cos(yaw0), np.sin(yaw0)]), np.array([-np.sin(yaw0), np.cos(yaw0)])
        gtf, gtl = float(w["gt_fwd"]), float(w["gt_lat"])
        for arm in ("pred", "gt"):
            p = f"{a.raw}/trk_w{k:02d}_{arm}.json"
            if not os.path.exists(p):
                rows.append(dict(window=k, arm=arm, missing=True))
                continue
            r = json.load(open(p))
            st = r["steps"]
            n, L = len(st), int(r["clip_frames"])
            own = np.load(zfiles[r["clip"]])
            org = np.array(r["ref_path"][0], float) - own["body_pos_w"][0, ip].astype(np.float64)   # the env's origin
            truth = zg["body_pos_w"][:, ip].astype(np.float64) + org
            if arm == "gt":                                       # the lateral convention, checked on the truth
                d = truth[L - 1] - truth[0]
                checks.append(dict(window=k, gt_fwd_recomputed=float(d[:2] @ fwd_axis), gt_lat_recomputed=float(d[:2] @ lat_axis),
                                   gt_fwd=gtf, gt_lat=gtl, env_origin=org.round(4).tolist()))
            robot = np.array([s["robot_pos"] for s in st], float)
            ref = np.array([s["ref_pos"] for s in st], float)
            anchor = np.array([s["value"]["anchor_pos_3d"] for s in st])
            limb = np.array([max(s["ee_err"][b] for b in LIMBS) for s in st])
            ori = np.array([s["ori_err"] for s in st])
            path = np.linalg.norm((robot - ref)[:, :2], axis=1)
            seat = np.array([s["seat_n"] for s in st])
            ank = np.array([s["ankle_n"] for s in st])
            failed, ended = r["play_failed"], r["clip_end"] is not None or n >= L - 1
            after = np.array([s["judge_frame"] >= CONTEXT50 for s in st])        # the generated part: reference frames past the given 0.5 s
            complete = failed is None and ended
            d = robot[-1] - np.array(r["ref_path"][0], float)
            fwd, lat = float(d[:2] @ fwd_axis), float(d[:2] @ lat_axis)
            j = min(int(st[-1]["frame"]), L - 1)
            tail = slice(max(0, n - 25), n)
            plan = ref[-1] - ref[0]
            row = dict(window=k, arm=arm, cls=w["class"], clip=r["clip"], host_file=os.path.basename(p), checkpoint=r["checkpoint"],
                       clip_frames=L, steps=n, complete=complete,
                       outcome=("跟完" if complete else ("失跟" if failed else "提前结束")),
                       play_failed=failed, clip_end=r["clip_end"], first_rule=r["first_rule"], strict_steps=r["strict_steps"],
                       anchor_mean=float(anchor.mean()), anchor_max=float(anchor.max()), anchor_last=float(anchor[-1]),
                       limb_mean=float(limb.mean()), limb_max=float(limb.max()), limb_last=float(limb[-1]),
                       ori_mean=float(ori.mean()), path_mean=float(path.mean()), path_max=float(path.max()), path_last=float(path[-1]),
                       steps_after_context=int(after.sum()),
                       anchor_mean_after_context=float(anchor[after].mean()), anchor_max_after_context=float(anchor[after].max()),
                       path_mean_after_context=float(path[after].mean()), path_max_after_context=float(path[after].max()),
                       limb_mean_after_context=float(limb[after].mean()), limb_max_after_context=float(limb[after].max()),
                       dz_last=float(robot[-1, 2] - ref[-1, 2]), pelvis_z_last=float(robot[-1, 2]), pelvis_z_ref_last=float(ref[-1, 2]),
                       seat_last=float(seat[-1]), seat_tail25_mean=float(seat[tail].mean()), seat_max=float(seat.max()),
                       ankle_last=[float(v) for v in ank[-1]], ankle_tail25_mean=[float(v) for v in ank[tail].mean(0)],
                       seat_run_50n=longest(seat >= SEAT_N), seat_run_50n_ankles20=longest((seat >= SEAT_N) & (ank < ANKLE_N).all(1)),
                       seat_run_50n_ankles20_at_end=longest(((seat >= SEAT_N) & (ank < ANKLE_N).all(1))[::-1]),
                       robot_fwd=fwd, robot_lat=lat, robot_vs_truth_last=float(np.linalg.norm(robot[-1] - truth[j])),
                       plan_fwd=float(plan[:2] @ fwd_axis), plan_lat=float(plan[:2] @ lat_axis),
                       plan_vs_truth_last=float(np.linalg.norm(ref[-1] - truth[L - 1])),
                       direction_hit_vs_truth=bool(np.sign(lat) == np.sign(gtl)) if complete else None,
                       plan_direction_hit_vs_truth=bool(np.sign(plan[:2] @ lat_axis) == np.sign(gtl)),
                       gt_fwd=gtf, gt_lat=gtl, reporter_hit=w["read"]["hit"], reporter_fde=w["read"]["fde"],
                       mean_reward=float(np.mean([s["reward"] for s in st])), seed=r["seed"])
            rows.append(row)
        p = f"{a.raw}/ref_w{k:02d}_pred.json"
        if os.path.exists(p):
            r = json.load(open(p))
            st = r["steps"]
            res = np.linalg.norm(np.array([s["robot_pos"] for s in st]) - np.array([s["ref_pos"] for s in st]), axis=1)
            rows.append(dict(window=k, arm="reference", clip=r["clip"], clip_frames=int(r["clip_frames"]), steps=len(st),
                             play_failed=r["play_failed"], clip_end=r["clip_end"], residual_after_physics_max=float(res.max()),
                             residual_last=float(res[-1]), seed=r["seed"]))
    json.dump({"what": "pairing test readout (2026-12-09)", "thresholds": {"seat_n": SEAT_N, "ankle_n": ANKLE_N},
               "convention_checks": checks, "rows": rows}, open(a.out, "w"), indent=1)
    # the reporter's values are at the window's last 30 Hz frame; the 50 Hz file ends up to 6.7 ms earlier (its grid
    # stops short of the duration), so a few millimetres at walking speed are the grid, not the convention
    bad = [c for c in checks if abs(c["gt_fwd_recomputed"] - c["gt_fwd"]) > 1e-2 or abs(c["gt_lat_recomputed"] - c["gt_lat"]) > 1e-2]
    print("lateral convention on the truth: %d of %d windows recompute gt_fwd / gt_lat within 1 cm%s"
          % (len(checks) - len(bad), len(checks), "" if not bad else f"; OFF: {[(c['window'], c['gt_lat_recomputed'], c['gt_lat']) for c in bad]}"))
    print("truth displacement, recomputed vs the reporter (fwd, lat), max abs difference: %.4f m" % max(
        max(abs(c["gt_fwd_recomputed"] - c["gt_fwd"]), abs(c["gt_lat_recomputed"] - c["gt_lat"])) for c in checks))
    print("env origins seen:", sorted({tuple(c["env_origin"]) for c in checks}))
    print("%-11s %-5s %-9s %5s %-22s %-24s %6s %6s %6s %6s %6s %6s %5s %5s %6s %6s %-5s" % (
        "window", "arm", "class", "steps", "outcome", "first training rule", "anchMu", "anchMx", "limbMu", "limbMx",
        "pathMu", "pathMx", "seat", "ankL", "ankR", "vsTru", "dir"))
    for x in rows:
        if x.get("missing"):
            print("w%02d %-5s missing" % (x["window"], x["arm"]))
            continue
        if x["arm"] == "reference":
            continue
        fr = x["first_rule"]
        print("w%02d        %-5s %-9s %3d/%-3d %-9s %-24s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %5.0f %5.0f %5.0f %6.2f %s%s" % (
            x["window"], x["arm"], x["cls"], x["steps"], x["clip_frames"],
            x["outcome"] + (("@" + str(x["play_failed"]["step"]) + " " + ",".join(x["play_failed"]["terms"])) if x["play_failed"] else ""),
            ("f%d " % fr["step"] + ",".join(fr["rules"])) if fr else "none",
            x["anchor_mean"], x["anchor_max"], x["limb_mean"], x["limb_max"], x["path_mean"], x["path_max"],
            x["seat_last"], x["ankle_last"][0], x["ankle_last"][1], x["robot_vs_truth_last"],
            {True: "hit", False: "MISS", None: "-"}[x["direction_hit_vs_truth"]],
            "" if x["complete"] else "  (not complete: direction / vs-truth read at the last followed step)"))
    print("->", a.out)


if __name__ == "__main__":
    main()
