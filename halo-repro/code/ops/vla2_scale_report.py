"""VLA data-scale wave on the re-render: the held-out-room report (CPU, inside the halo-npu container; 2026-12-03).

  python /data/halo/ops/vla2_scale_report.py OUT_JSON MANIFEST [NAME ...]      (default: every evaluated arm and snapshot)
  python /data/halo/ops/vla2_scale_report.py OUT_JSON MANIFEST --chunk=I/K        the I-th of K parts of the default list
  python /data/halo/ops/vla2_scale_report.py --merge OUT_JSON MANIFEST PART_JSON ...   the by-size tables over the parts

NAME is an arm (its final weights: stage/eval/NAME) or any other evaluated weight name; default: every directory of
stage/eval with a DONE file (VLA2_EVAL_DIR names another directory). MANIFEST is one version of ops/vla2_eval_set.py;
a name is reported when its evaluation holds every source of that manifest (ops/r22_report.py counts the files; the
others are listed as incomplete).
Directions and FDE are R22's readouts (ops/r22_report.py: lateral sign at the last real frame of the valid windows,
balanced = mean of the left and right hit rates; FDE weighted equally per clip) over the clips of one held-out room,
rotation R25's (ops/r25_score.py: a frame-to-frame turn over 90 degrees or an invalid rotation, the share of raw-norm <
0.1 frames, the geodesic error to GT), then per weight the equal-weight mean over the held-out rooms. The two R22
baselines (hold = the last observed frame, noise = the registered noise) go through the same steps. By data size: the
mean and standard deviation over the training seeds of the final weights, and the paired change against the smallest
size by seed.
"""
import glob
import json
import os
import re
import sys
from multiprocessing import Pool
from statistics import mean, stdev

sys.path.insert(0, "/data/halo/ops")
import torch  # noqa: E402
from r22_manifest import CLASSES  # noqa: E402
from r22_report import load as rload, pooled  # noqa: E402
from r25_score import readouts  # noqa: E402

S = "/data/halo/diag/vla2/farm5k/stage"
E = os.environ.get("VLA2_EVAL_DIR", S + "/eval")      # a test run may point this elsewhere
ROT = ("jump_or_invalid", "low_rate", "geodesic")
POOL = None


def rot_one(job):
    r = torch.load(job[0], weights_only=False, map_location="cpu")
    x = readouts(r, job[1])
    return (x["scored"], int(x["fail"]), int(x.get("low_frames", 0)), max(x["pred_frames"], 0), float(x.get("geodesic_sum", 0.0)))


def rotation(dirs, by_ep):
    """Rotation readouts of every prediction below the episode directories (dirs: episode id -> directory)."""
    jobs = [(f, next(x for x in by_ep[ep]["windows"] if x["start"] == int(f.rsplit("__s", 1)[1][:-3])))
            for ep, d in dirs.items() for f in glob.glob(f"{d}/natural__*.pt")]
    res = POOL.map(rot_one, jobs, chunksize=256) if jobs else []
    scored, frames = sum(x[0] for x in res), sum(x[3] for x in res)
    return {"scored": scored, "jump_or_invalid": sum(x[1] for x in res) / scored if scored else None,
            "low_rate": sum(x[2] for x in res) / frames if frames else None, "geodesic": sum(x[4] for x in res) / frames if frames else None}


def room_view(rows, name, eps):
    a = pooled(rows, name, eps, CLASSES)
    return {"left": a["left"][0] / a["left"][1] if a["left"][1] else None, "right": a["right"][0] / a["right"][1] if a["right"][1] else None,
            "balanced": a["balanced"], "fde": a["fde_ew"], "lat_err": a["lat_err"],
            "valid": sum(a["classes"][c][1] for c in CLASSES), "classes": {c: a["classes"][c] for c in CLASSES}}


def rooms_mean(per_room, key):
    v = [x[key] for x in per_room.values() if x.get(key) is not None]
    return mean(v) if v else None


def parse(name):
    m = re.match(r"vla_d(\d+)_s(\d+)(?:_u(\d+))?$", name)      # vla_d<SIZE>_s<SEED>[_u<UPDATES>]: an arm's final weights, or a snapshot
    if not m:
        return (None, None, None)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None)


def f4(x):
    return "  NA  " if x is None else "%.4f" % x


def by_size(out):
    """The final weights by data size: mean and standard deviation over the seeds, paired change against the smallest size."""
    sizes = {}
    for name, x in out["names"].items():
        if x["data_size"] and x["updates"] is None and x["final"]["balanced"] is not None:
            sizes.setdefault(x["data_size"], []).append(name)
    out["by_size"] = {}
    print("\n== final weights by data size: mean over the training seeds (standard deviation); paired change against the smallest size by seed")
    low = min(sizes) if sizes else None
    for size in sorted(sizes):
        xs = [out["names"][n] for n in sizes[size]]
        val = lambda x, k: x["final"][k] if k in ("balanced", "fde") else x["rooms"][k]
        rec = {"arms": sizes[size], "seeds": sorted(x["seed"] for x in xs)}
        for k in ("balanced", "fde") + ROT:
            rec[k] = mean(val(x, k) for x in xs if val(x, k) is not None)
            rec[k + "_sd"] = stdev(val(x, k) for x in xs) if len(xs) > 1 else None
        if low is not None and size != low:
            ref = {out["names"][n]["seed"]: out["names"][n] for n in sizes[low]}
            for k in ("balanced", "fde", "geodesic"):
                d = [val(x, k) - val(ref[x["seed"]], k) for x in xs
                     if x["seed"] in ref and val(x, k) is not None and val(ref[x["seed"]], k) is not None]
                rec["paired_" + k] = {"n": len(d), "mean": mean(d) if d else None, "sd": stdev(d) if len(d) > 1 else None}
        out["by_size"][size] = rec
        sds = lambda k: "NA" if rec[k + "_sd"] is None else "%.4f" % rec[k + "_sd"]
        pf = lambda k: "NA" if rec.get("paired_" + k, {}).get("mean") is None else "%+.4f (sd %s, n %d)" % (
            rec["paired_" + k]["mean"], "NA" if rec["paired_" + k]["sd"] is None else "%.4f" % rec["paired_" + k]["sd"], rec["paired_" + k]["n"])
        print("  d%-5d n=%-2d balanced %.4f (sd %s) FDE %.4f (sd %s) | jump %.4f low %.4f geo %.4f | paired vs d%s: bal %s, FDE %s, geo %s" % (
            size, len(xs), rec["balanced"], sds("balanced"), rec["fde"], sds("fde"), rec["jump_or_invalid"], rec["low_rate"], rec["geodesic"],
            low, pf("balanced"), pf("fde"), pf("geodesic")))


def learning_curve(out):
    """Snapshots and final weights by data size and updates: mean (standard deviation) over the seeds."""
    rows = {}
    for name, x in out["names"].items():
        if x["data_size"] and x["final"]["balanced"] is not None:
            rows.setdefault((x["data_size"], x["updates"] if x["updates"] is not None else "final"), []).append(x)
    if not rows:
        return
    out["by_updates"] = {}
    print("\n== by data size and updates (snapshots, then the final weights at 16200): mean over seeds (sd)")
    print("  %-8s %-8s %-3s | %-18s | %-16s | %-8s %-8s" % ("size", "updates", "n", "balanced", "FDE", "jump", "geo"))
    for (size, upd) in sorted(rows, key=lambda t: (t[0], 10 ** 9 if t[1] == "final" else t[1])):      # the final weights after the snapshots
        xs = rows[(size, upd)]
        m = lambda f: mean(f(x) for x in xs)
        sd = lambda f: stdev(f(x) for x in xs) if len(xs) > 1 else None
        rec = {k: m(lambda x, k=k: x["final"][k]) for k in ("balanced", "fde")}
        rec.update({k + "_sd": sd(lambda x, k=k: x["final"][k]) for k in ("balanced", "fde")})
        for k in ROT:
            rec[k], rec[k + "_sd"] = m(lambda x, k=k: x["rooms"][k]), sd(lambda x, k=k: x["rooms"][k])
        out["by_updates"]["%s_%s" % (size, upd)] = rec
        print("  %-8d %-8s %-3d | %.4f (sd %s) | %.4f (sd %s) | %.4f   %.4f" % (
            size, upd, len(xs), rec["balanced"], "NA" if rec["balanced_sd"] is None else "%.4f" % rec["balanced_sd"], rec["fde"],
            "NA" if rec["fde_sd"] is None else "%.4f" % rec["fde_sd"], rec["jump_or_invalid"], rec["geodesic"]))


def main():
    global POOL
    if sys.argv[1] == "--merge":      # --merge OUT_JSON MANIFEST CHUNK_JSON ...: the tables over the parts of parallel runs
        out_path, man_path, chunks = sys.argv[2], sys.argv[3], sys.argv[4:]
        man = json.load(open(man_path))
        out = {"manifest": man_path, "manifest_sha256": man["sha256"], "seeds": man["seeds"], "rooms": man["rooms"],
               "clips": len(man["sources"]), "names": {}, "incomplete": []}
        for c in chunks:
            part = json.load(open(c))
            out["names"].update(part["names"])
            out["incomplete"] += part.get("incomplete", [])
        by_size(out)
        learning_curve(out)
        json.dump(out, open(out_path, "w"), indent=1)
        print("->", out_path)
        return
    out_path, man_path = sys.argv[1], sys.argv[2]
    man = json.load(open(man_path))
    default = [n for n in sorted(os.path.basename(os.path.dirname(d)) for d in glob.glob(f"{E}/*/DONE")) if parse(n)[0] is not None]
    given = sys.argv[3:]
    if len(given) == 1 and given[0].startswith("--chunk="):     # --chunk=I/K: the I-th of K parts of the default list, for a parallel run
        a, k = (int(x) for x in given[0].split("=")[1].split("/"))
        want = default[a::k]
    else:
        want = given or default
    cfgs = json.load(open(f"{S}/cfg/configs.json"))
    by_ep = {s["episode_id"]: s for s in man["sources"]}
    eps_of = {r: [s["episode_id"] for s in man["sources"] if s["room"] == r] for r in man["rooms"]}
    out = {"manifest": man_path, "manifest_sha256": man["sha256"], "seeds": man["seeds"], "rooms": man["rooms"],
           "clips": len(man["sources"]), "names": {}, "incomplete": []}
    POOL = Pool(16)
    print(f"{os.path.basename(os.path.dirname(man_path))}: {len(man['rooms'])} held-out rooms, {len(man['sources'])} clips, seeds {man['seeds']}; "
          f"per weight the mean over rooms of the room readouts (directions and FDE: balanced = mean of the left and right hit rates)")
    print("%-22s | %-24s | %-6s | %-8s %-7s %-6s" % ("weight", "left  right  balanced", "FDE", "jump", "low", "geo"))
    for name in want:
        try:
            rows = rload({"seeds": man["seeds"], "weights": [{"name": name}], "sources": man["sources"]}, E)
        except AssertionError as e:
            out["incomplete"].append({"name": name, "error": repr(e)[:200]})
            print(f"{name}: incomplete evaluation ({str(e)[:100]})")
            continue
        rec = {}
        for key, base in (("final", name), ("hold", "hold"), ("noise", "noise")):
            per_room = {r: room_view(rows, base, eps) for r, eps in eps_of.items()}
            rec[key] = {"per_room": per_room, "balanced": rooms_mean(per_room, "balanced"), "fde": rooms_mean(per_room, "fde"),
                        "left": rooms_mean(per_room, "left"), "right": rooms_mean(per_room, "right")}
        rec["rotation"] = {r: rotation({e: f"{E}/{name}/{e}" for e in eps}, by_ep) for r, eps in eps_of.items()}
        rec["rooms"] = {k: rooms_mean(rec["rotation"], k) for k in ROT}
        size, seed, upd = parse(name)
        rec.update(data_size=cfgs.get(name, {}).get("data_size", size), seed=cfgs.get(name, {}).get("seed", seed), updates=upd)
        out["names"][name] = rec
        v, q = rec["final"], rec["rooms"]
        print("%-22s | %5.3f %5.3f  %s  | %s | %s %s %s" % (
            name, v["left"] or 0, v["right"] or 0, f4(v["balanced"]), f4(v["fde"]), f4(q["jump_or_invalid"]), f4(q["low_rate"]), f4(q["geodesic"])))
        if name == want[0]:
            for b in ("hold", "noise"):
                print("%-22s | %5.3f %5.3f  %s  | %s |   (R22 baseline on the same files)" % (
                    b, rec[b]["left"] or 0, rec[b]["right"] or 0, f4(rec[b]["balanced"]), f4(rec[b]["fde"])))
        json.dump(out, open(out_path, "w"), indent=1)      # after every weight: a long run can be read as it goes
    POOL.close()
    POOL.join()
    by_size(out)
    learning_curve(out)
    json.dump(out, open(out_path, "w"), indent=1)
    print("->", out_path)


if __name__ == "__main__":
    main()
