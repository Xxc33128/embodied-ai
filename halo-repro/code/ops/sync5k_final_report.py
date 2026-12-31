#!/usr/bin/env python3
"""The formal comparison of the final weights against the reference, paired by held-out room (2026-12-08, HALO-VLA转向执行单
section 6 "第 6,000 步正式开环评估" and "判读"; standard library, host side or in the container).

  python3 /data/halo/ops/sync5k_final_report.py REPORT_JSON MANIFEST --eval-dir DIR --new NAME --ref NAME --out OUT_JSON
      [--observed ROOM [ROOM ...]] [--selection TEXT] > OUT_TXT

REPORT_JSON is ops/vla2_scale_report.py's output over the two names on MANIFEST (per-room readouts: R22's directions and
FDE at the last real frame of the valid windows, R25's rotation readouts over every prediction); DIR the evaluation tree
the report was made from (NAME/episode/natural__*.pt). The table gives, room by room, both models' absolute values and
the new minus the reference, then the equal-weight means over the ten rooms, over the rooms read before (the three of the
step-600 readout) and over the other seven. An inference seed or a repeated window is not another room: the paired
figures count rooms. The reading at the end follows the sheet: both leading readouts better and most rooms agreeing —
the new weights are recommended for the Tracker pairing; otherwise both candidates stay side by side and the rooms and
action classes that got worse are named.
"""
import argparse
import glob
import json
import math
import os
from statistics import mean, stdev

ROT = ("jump_or_invalid", "low_rate", "geodesic")
HIGHER = ("balanced", "left", "right")          # readouts of which more is better; of the others less


def f4(x):
    return "   NA  " if x is None else "%.4f" % x


def room_rows(rep, name, rooms):
    """room -> {left, right, balanced, fde, lat_err, valid, n_left, n_right, classes{c: [hits, n]}, jump, low, geo, scored}"""
    x = rep["names"][name]
    out = {}
    for r in rooms:
        a, q = x["final"]["per_room"][r], x["rotation"][r]
        out[r] = {"left": a["left"], "right": a["right"], "balanced": a["balanced"], "fde": a["fde"], "lat_err": a["lat_err"],
                  "valid": a["valid"], "classes": a["classes"], "left_n": a["classes"].get("L_clear", [0, 0])[1] + a["classes"].get("L_near", [0, 0])[1],
                  "right_n": a["classes"].get("R_clear", [0, 0])[1] + a["classes"].get("R_near", [0, 0])[1],
                  **{k: q.get(k) for k in ROT}, "scored": q.get("scored")}
    return out


def mean_over(rows, key):
    v = [x[key] for x in rows.values() if x.get(key) is not None]
    return mean(v) if v else None


def paired(rows_a, rows_b, key, rooms):
    """new (b) minus reference (a), room by room: mean, standard deviation, paired t, and how many rooms are better."""
    d = [(r, rows_b[r][key] - rows_a[r][key]) for r in rooms if rows_a[r].get(key) is not None and rows_b[r].get(key) is not None]
    if not d:
        return {"n": 0, "mean": None, "sd": None, "t": None, "better": 0, "worse": 0, "by_room": {}}
    v = [x for _, x in d]
    up = key in HIGHER
    better = sum(1 for _, x in d if (x > 0) == up and x != 0)
    worse = sum(1 for _, x in d if (x < 0) == up and x != 0)
    sd = stdev(v) if len(v) > 1 else None
    return {"n": len(v), "mean": mean(v), "sd": sd, "t": (mean(v) / (sd / math.sqrt(len(v))) if sd else None),
            "better": better, "worse": worse, "by_room": {r: x for r, x in d}}


def summarize(rows_a, rows_b, rooms):
    rec = {}
    for k in ("balanced", "fde", "left", "right", "lat_err") + ROT:
        rec[k] = {"ref": mean_over({r: rows_a[r] for r in rooms}, k), "new": mean_over({r: rows_b[r] for r in rooms}, k),
                  "paired": paired(rows_a, rows_b, k, rooms)}
    return rec


def classes(rows, rooms):
    out = {}
    for c in next(iter(rows.values()))["classes"]:
        h = sum((rows[r]["classes"][c][0] or 0) for r in rooms)
        n = sum(rows[r]["classes"][c][1] for r in rooms)
        out[c] = {"hits": h, "n": n, "rate": (h / n if n else None)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("manifest")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--new", default="vla_d5000_s42")
    ap.add_argument("--ref", default="vla_d1000_s42")
    ap.add_argument("--out", required=True)
    ap.add_argument("--observed", nargs="*", default=["scene_000852", "scene_000525", "scene_000500"],
                    help="rooms read before the final weights (the three of the step-600 readout)")
    ap.add_argument("--selection", default="none: the candidate is the final weights and the reference was pre-selected "
                    "(d1000, seed 42, final weights); the observed rooms were only read")
    a = ap.parse_args()
    rep = json.load(open(a.report))
    man = json.load(open(a.manifest))
    rooms = man["rooms"]
    new, ref = a.new, a.ref
    rows_ref, rows_new = room_rows(rep, ref, rooms), room_rows(rep, new, rooms)
    clips = {r: sum(1 for s in man["sources"] if s["room"] == r) for r in rooms}
    windows = {r: sum(len(s["windows"]) for s in man["sources"] if s["room"] == r) for r in rooms}
    observed = [r for r in a.observed if r in rooms]
    other = [r for r in rooms if r not in observed]
    seeds = man["seeds"]
    P = []

    def say(s=""):
        P.append(s)

    say(f"== {len(rooms)} held-out rooms (set {os.path.basename(os.path.dirname(a.manifest))}, sha256 {man['sha256'][:16]}): {len(man['sources'])} clips, "
        f"8 windows a clip, inference seeds {seeds}. Direction hit rates and the true last-frame FDE are read at the last real frame of the "
        f"valid windows; balanced = mean of the left and the right hit rate; rotation over every prediction. A room counts once however "
        f"many seeds and windows it has. valid = valid windows; (a/b) after the hit rates = left/right windows of the room.")
    say(f"new: {new} | reference: {ref}")
    say(f"{'room':<13} {'clips':>5} {'valid':>5} | {'left right (n)':^23} | {'balanced ref -> new (diff)':^28} | {'FDE m ref -> new (diff)':^26} | "
        f"{'jump ref -> new':^15} {'geo ref -> new':^15}")
    for r in rooms:
        x, y = rows_ref[r], rows_new[r]
        lr = lambda z: f"{f4(z['left']).strip():>5} {f4(z['right']).strip():>5} ({z['left_n']}/{z['right_n']})"
        pair = lambda k, sign="": (f"{f4(x[k])} -> {f4(y[k])} ({y[k] - x[k]:+.{3}f})" if x.get(k) is not None and y.get(k) is not None else "NA")
        say(f"{r:<13} {clips[r]:>5} {x['valid'] // len(seeds):>5} | {lr(x):<9} -> {lr(y):<9} | {pair('balanced'):^28} | {pair('fde'):^26} | "
            f"{f4(x['jump_or_invalid'])} -> {f4(y['jump_or_invalid']):^5} {f4(x['geodesic'])} -> {f4(y['geodesic']):^5}")
    groups = [("equal weight over every room", rooms), (f"the {len(observed)} rooms read before ({', '.join(r[-3:] for r in observed)})", observed),
              (f"the other {len(other)}" if observed else "", other)]
    out = {"report": a.report, "manifest": a.manifest, "manifest_sha256": man["sha256"], "new": new, "ref": ref, "seeds": seeds, "rooms": rooms,
           "observed_rooms": observed, "other_rooms": other, "clips": clips, "windows": windows, "per_room": {"ref": rows_ref, "new": rows_new},
           "groups": {}, "selection": a.selection}
    for title, rs in groups:
        if not rs:
            continue
        s = summarize(rows_ref, rows_new, rs)
        out["groups"][title] = s
        say()
        say(f"== {title}" + (f" (n = {len(rs)}; diff = new - reference; t over rooms)" if len(rs) > 1 else " (one room: no pairing)"))
        say(f"  {'':<14} {'reference':>10} {'new':>10} {'diff':>10} {'sd':>8} {'t':>7} | rooms better / worse")
        for k, label in (("balanced", "balanced hit"), ("fde", "FDE (m)"), ("left", "left hit"), ("right", "right hit"), ("lat_err", "lat err (m)"),
                         ("jump_or_invalid", "jump/invalid"), ("low_rate", "low norm"), ("geodesic", "geodesic")):
            v, p = s[k], s[k]["paired"]
            t = "     NA" if p["t"] is None else "%+.1f" % p["t"]
            dm = "        NA" if p["mean"] is None else "%+.4f" % p["mean"]
            sd = "      NA" if p["sd"] is None else "%.4f" % p["sd"]
            say(f"  {label:<14} {f4(v['ref']):>10} {f4(v['new']):>10} {dm:>12} {sd:>8} {t:>7} | {p['better']} / {p['worse']}" if p["n"] else
                f"  {label:<14} {f4(v['ref']):>10} {f4(v['new']):>10}")
    say()
    say("== action classes (clear = bearing of 15 degrees or more, near = under 15), hit rate reference -> new over the same windows")
    ca, cb = classes(rows_ref, rooms), classes(rows_new, rooms)
    out["classes"] = {"ref": ca, "new": cb}
    for c in ca:
        if ca[c]["n"]:
            say(f"  {c:<9} windows {ca[c]['n']:>5}   {f4(ca[c]['rate']).strip()} -> {f4(cb[c]['rate']).strip()} ({cb[c]['rate'] - ca[c]['rate']:+.4f})")
    hold, noise = rep["names"][new]["hold"], rep["names"][new]["noise"]
    out["baselines"] = {"hold": {k: hold[k] for k in ("balanced", "fde")}, "noise": {k: noise[k] for k in ("balanced", "fde")}}
    say(f"== R22's baselines on the same files: hold (the last observed frame) balanced {f4(hold['balanced'])}, FDE {f4(hold['fde'])} m; "
        f"noise {f4(noise['balanced'])}, {f4(noise['fde'])} m")
    files = {n: len(glob.glob(f"{a.eval_dir}/{n}/*/natural__*.pt")) for n in (new, ref)}
    n_win = sum(len(s["windows"]) for s in man["sources"])
    want = n_win * len(seeds)
    done = {n: json.load(open(f"{a.eval_dir}/{n}/DONE")) if os.path.isfile(f"{a.eval_dir}/{n}/DONE") else None for n in (new, ref)}
    missing = {}
    for n in (new, ref):
        missing[n] = sum(1 for s in man["sources"] for w in s["windows"] for _ in seeds
                         if not os.path.isfile(f"{a.eval_dir}/{n}/{s['episode_id']}/natural__{n}__{_}__s{w['start']}.pt"))
    inv_w = sum(1 for s in man["sources"] for w in s["windows"] if not w["valid"])
    out["counts"] = {"files": files, "expected": want, "missing": missing, "invalid_windows": inv_w, "windows": n_win,
                     "valid_windows": n_win - inv_w, "done": done}
    say(f"== archive: {want} predictions a weight ({len(man['sources'])} clips x 8 windows x {len(seeds)} seeds); files found new {files[new]}, "
        f"reference {files[ref]}; missing new {missing[new]}, reference {missing[ref]}; invalid windows {inv_w} of {n_win} "
        f"(not in the direction and FDE readouts)")
    say(f"== rooms read before the final weights: {', '.join(observed) if observed else 'none'}; used for model selection: {a.selection}")
    ten = out["groups"].get("equal weight over every room")
    if ten and len(rooms) > 1:
        b, f = ten["balanced"], ten["fde"]
        both = (b["paired"]["mean"] or 0) > 0 and (f["paired"]["mean"] or 0) < 0
        agree = min(b["paired"]["better"], f["paired"]["better"])
        if both and agree * 2 > len(rooms):
            verdict = (f"both leading readouts are better over the rooms (balanced {b['paired']['mean']:+.4f}, FDE {f['paired']['mean']:+.4f} m) and "
                       f"{agree} of {len(rooms)} rooms agree on both: by the sheet's rule the new weights are recommended for the Tracker pairing; "
                       f"model quality is reported apart from the acceptance of the training")
        else:
            worse_b = [r for r in rooms if (b["paired"]["by_room"].get(r) or 0) <= 0]
            worse_f = [r for r in rooms if (f["paired"]["by_room"].get(r) or 0) >= 0]
            verdict = (f"not both better with most rooms agreeing (balanced {b['paired']['mean']:+.4f}, {b['paired']['better']} of {len(rooms)} rooms better; "
                       f"FDE {f['paired']['mean']:+.4f} m, {f['paired']['better']} of {len(rooms)} rooms better; {agree} of {len(rooms)} on both): "
                       f"by the sheet's rule both candidates stay side by side; rooms that got worse: balanced {', '.join(worse_b) or 'none'}; "
                       f"FDE {', '.join(worse_f) or 'none'}")
        out["reading"] = verdict
        say("== reading: " + verdict)
    text = "\n".join(P) + "\n"
    print(text, end="")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
