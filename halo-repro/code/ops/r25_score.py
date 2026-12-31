"""R25 scorer (CPU, inside the halo-npu container): every arm's readouts, the four pairs, the verdict, and the
reproduction check of the original arms against the archived weights.

  python /data/halo/ops/r25_score.py MANIFEST EVAL_DIR OUT_JSON [CHECK_DIR] [LEDGER]

Per prediction (weight x source x window x sampling seed), on the real predicted frames only (positions P..real-1):
  fail            a frame-to-frame pelvis rotation over 90 degrees (unit-normalized quaternions, shortest arc; the
                  prefix's last frame 14 -> the first predicted frame 15 included), or an invalid rotation (raw
                  quaternion norm 0 or non-finite anywhere in 32:36)
  main            fraction of scored predictions that fail; also given without the 14->15 seam
  low             frames with raw quaternion norm < 0.1 / real predicted frames
  geodesic        mean shortest-arc angle to the GT quaternion over real predicted frames (an invalid frame is pi)
  fde, hit        R22: 3D pelvis distance and the lateral sign at the last real frame; balanced = mean of the left
                  and right hit rates (ops/r22_report.py)
Per source first, then the equal-weight mean over the four sources.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch

T, P = 150, 15
BIG_DEG, LOW = 90.0, 0.1
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r22_report import agg  # noqa: E402  the R22 direction readouts, unchanged (next to this file)


def selftest():
    """Synthetic predictions through readouts(): what counts as a jump, as invalid, as the seam."""
    g = torch.Generator().manual_seed(0)
    L = 60
    gt = torch.randn(T, 36, generator=g)
    gt[:, 32:36] = torch.tensor([1.0, 0.0, 0.0, 0.0]) + 0.01 * torch.randn(T, 4, generator=g)
    reg = {"class": "L_clear", "valid": True, "start": 0, "real": L}
    r0 = readouts({"pred": gt.clone(), "gt": gt, "real": L}, reg)
    assert not r0["fail"] and r0["geodesic_sum"] < 1e-3 and r0["turns_with_seam"] == 0 and r0["pred_frames"] == L - P, r0
    p = gt.clone()
    p[30, 32:36] *= -1.0                                        # the other sign of the same rotation: no jump
    r = readouts({"pred": p, "gt": gt, "real": L}, reg)
    assert not r["fail"] and r["turns_with_seam"] == 0 and r["max_turn_with_seam_deg"] == r0["max_turn_with_seam_deg"], r
    p = gt.clone()
    p[30, 32:36] = torch.tensor([0.0, 1.0, 0.0, 0.0])           # one frame turned by 180 degrees
    r = readouts({"pred": p, "gt": gt, "real": L}, reg)
    assert r["fail"] and r["turns_with_seam"] == 2 and r["fail_without_seam"] and not r["invalid_rotation"], r
    p = gt.clone()
    p[30, 32:36] = 0.0                                          # invalid rotation
    r = readouts({"pred": p, "gt": gt, "real": L}, reg)
    assert r["fail"] and r["invalid_rotation"] and r["invalid_frames"] == 1 and r["low_frames"] == 1, r
    p = gt.clone()
    p[P:, 32:36] = torch.tensor([0.0, 1.0, 0.0, 0.0])           # turned right after the prefix, then constant: the seam only
    r = readouts({"pred": p, "gt": gt, "real": L}, reg)
    assert r["fail"] and not r["fail_without_seam"] and r["turns_with_seam"] == 1, r
    p = gt.clone()
    p[P + 1:, 32:36] = torch.tensor([0.0, 1.0, 0.0, 0.0])       # turned one frame later: not the seam
    r = readouts({"pred": p, "gt": gt, "real": L}, reg)
    assert r["fail"] and r["fail_without_seam"] and r["turns_with_seam"] == r["turns_without_seam"] == 1 and r["seam_turn_deg"] < 5, r
    r = readouts({"pred": gt.clone(), "gt": gt, "real": P}, reg)
    assert not r["scored"] and r["pred_frames"] == 0 and r["fde"] == 0.0, r
    print("R25-SCORE-SELFTEST-OK")


def rel_angle(a, b):
    """Angle of conj(a) * b between unit quaternions (wxyz), row-wise; the same for b and -b."""
    w = np.abs(np.sum(a * b, axis=1))
    vec = a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:] - np.cross(a[:, 1:], b[:, 1:])
    return 2.0 * np.arctan2(np.linalg.norm(vec, axis=1), w)


def noise_for(seed, start, episode_id):
    g = torch.Generator(device="cpu").manual_seed(1_000_003 * seed + 1009 * start + episode_id)
    return torch.randn(1, T, 36, generator=g)


def readouts(r, reg):
    pred, gt, real = r["pred"].double().numpy(), r["gt"].double().numpy(), int(r["real"])
    n = real - P
    gp, x = gt[real - 1, 29:32], pred[real - 1, 29:32]
    out = {"start": int(r.get("frame_idx", -1)), "seed": int(r.get("seed", -1)), "cls": reg["class"], "valid": reg["valid"],
           "hit": bool(np.sign(x[1]) == np.sign(gp[1])) if reg["valid"] else None,
           "lat_err": abs(float(x[1] - gp[1])), "fde": float(np.linalg.norm(x - gp)),
           "scored": n > 0, "pred_frames": max(n, 0)}
    if n <= 0:
        return out
    pq = pred[P:real, 32:36]
    norms = np.linalg.norm(pq, axis=1)
    bad = ~np.isfinite(pq).all(axis=1) | (norms == 0)
    u = np.zeros_like(pq)
    u[~bad] = pq[~bad] / norms[~bad, None]
    gq = gt[P:real, 32:36]
    gu = gq / np.linalg.norm(gq, axis=1, keepdims=True)
    ang = np.full(n, np.pi)
    ang[~bad] = rel_angle(gu[~bad], u[~bad])
    seq = np.vstack([gt[P - 1:P, 32:36] / np.linalg.norm(gt[P - 1, 32:36]), u])
    ok = np.concatenate([[True], ~bad])
    a = np.full(n, np.nan)
    a[ok[1:] & ok[:-1]] = np.degrees(rel_angle(seq[1:][ok[1:] & ok[:-1]], seq[:-1][ok[1:] & ok[:-1]]))
    out.update({
        "geodesic_sum": float(ang.sum()), "invalid_frames": int(bad.sum()), "low_frames": int((norms < LOW).sum()),
        "norm_min": float(norms.min()) if np.isfinite(norms).all() else None,
        "seam_turn_deg": float(a[0]) if ok[0] and ok[1] else None,
        "turns_with_seam": int((a > BIG_DEG).sum()), "turns_without_seam": int((a[1:] > BIG_DEG).sum()),
        "max_turn_with_seam_deg": float(np.nanmax(a)) if np.isfinite(a).any() else None,
        "invalid_rotation": bool(bad.any()),
    })
    out["fail"] = bool(out["turns_with_seam"] > 0 or out["invalid_rotation"])
    out["fail_without_seam"] = bool(out["turns_without_seam"] > 0 or out["invalid_rotation"])
    return out


def source_metrics(rs, classes):
    sc = [r for r in rs if r["scored"]]
    frames = sum(r["pred_frames"] for r in sc)
    d = agg(rs, classes)
    return {
        "predictions": len(rs), "scored": len(sc), "not_scored": len(rs) - len(sc), "pred_frames": frames,
        "fail": sum(r["fail"] for r in sc), "main": mean(r["fail"] for r in sc) if sc else None,
        "fail_without_seam": sum(r["fail_without_seam"] for r in sc),
        "main_without_seam": mean(r["fail_without_seam"] for r in sc) if sc else None,
        "fail_seam_only": sum(r["fail"] and not r["fail_without_seam"] for r in sc),
        "invalid_rotation_predictions": sum(r["invalid_rotation"] for r in sc), "invalid_frames": sum(r["invalid_frames"] for r in sc),
        "turns_over_90": sum(r["turns_with_seam"] for r in sc), "low_frames": sum(r["low_frames"] for r in sc),
        "low_rate": sum(r["low_frames"] for r in sc) / frames if frames else None,
        "geodesic": sum(r["geodesic_sum"] for r in sc) / frames if frames else None,
        "max_turn_over_90_predictions": sum(1 for r in sc if r["max_turn_with_seam_deg"] is not None and r["max_turn_with_seam_deg"] > BIG_DEG),
        "left": d["left"], "right": d["right"], "balanced": d["balanced"],
        "classes": d["classes"], "fde": d["fde"], "lat_err": d["lat_err"],
    }


EW = ("main", "main_without_seam", "low_rate", "geodesic", "fde", "balanced")


def load_rows(man, eval_dir, name, weight):
    by_ep, missing = {}, []
    for s in man["sources"]:
        ep = s["episode_id"]
        files = sorted((Path(eval_dir) / name / str(ep)).glob("natural__*.pt"))
        if len(files) != len(s["starts"]) * len(man["seeds"]):
            missing.append([ep, len(files), len(s["starts"]) * len(man["seeds"])])
        rows = []
        for f in files:
            r = torch.load(f, weights_only=False, map_location="cpu")
            st, z, real = int(r["frame_idx"]), int(r["seed"]), int(r["real"])
            reg = next(x for x in s["windows"] if x["start"] == st)
            assert r["weight"] == name and int(r["episode_idx"]) == ep and real == reg["real"], (name, ep, st)
            assert torch.equal(r["noise"], noise_for(z, st, ep)), (name, ep, st, z)
            if "weight_sha256" in r:
                assert r["weight_sha256"] == weight["sha256"] and r["quat_sign_canon"] == weight["quat_sign_canon"], (name, ep, st, z)
            x = readouts(r, reg)
            x.update({"geodesic_mean": x.get("geodesic_sum", 0.0) / max(x["pred_frames"], 1)})
            rows.append(x)
        by_ep[ep] = rows
    return by_ep, missing


def weight_table(man, by_ep):
    per = {str(ep): source_metrics(rows, man["classes"]) for ep, rows in by_ep.items()}
    ew = {}
    for k in EW:                                   # equal weight per source; None when any source lacks the value
        vals = [per[str(ep)][k] for ep in by_ep if per[str(ep)][k] is not None]
        ew[k] = mean(vals) if vals and len(vals) == len(per) else None
    return per, ew


def num(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def main():
    man, eval_dir, out_path = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    check_dir, ledger = (sys.argv[4] if len(sys.argv) > 4 else None), (sys.argv[5] if len(sys.argv) > 5 else None)
    classes, v = man["classes"], man["verdict"]
    weights = {}
    for w in man["weights"]:
        h = hashlib.sha256()
        with open(w["path"], "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        weights[w["name"]] = dict(w, sha256=h.hexdigest())
    out = {"manifest": sys.argv[1], "manifest_sha256": man["sha256"], "weights": {}, "pairs": {}, "sources": {}}
    print("== per weight: main (with seam) | main without seam | seam-only fails | low-norm frame rate | geodesic rad | FDE m | balanced")
    rows_by = {}
    for name, w in weights.items():
        by_ep, missing = load_rows(man, eval_dir, name, w)
        rows_by[name] = by_ep
        per, ew = weight_table(man, by_ep)
        out["weights"][name] = {"group": w["group"], "training_seed": w["training_seed"], "sha256": w["sha256"],
                                "per_source": per, "equal_weight": ew, "missing": missing}
        print(f"{name:>16} {w['group']:>9}: {num(ew['main'])} | {num(ew['main_without_seam'])} | "
              f"{sum(p['fail_seam_only'] for p in per.values())} | {num(ew['low_rate'])} | {num(ew['geodesic'])} | {num(ew['fde'])} | {num(ew['balanced'])}"
              + (f"  MISSING {missing}" if missing else ""))
    print("\n== per weight x source: fail / scored, turn>90 count, invalid, low frames / predicted frames, geodesic, balanced, FDE")
    for name in weights:
        for ep, p in out["weights"][name]["per_source"].items():
            print(f"{name:>16} ep{ep:>5}: {p['fail']:>3}/{p['scored']:<3} turns {p['turns_over_90']:>4} invalid {p['invalid_rotation_predictions']:>2} "
                  f"low {p['low_frames']:>5}/{p['pred_frames']:<6} geo {num(p['geodesic'])} bal {num(p['balanced'])} fde {num(p['fde'], 3)} "
                  f"(L {p['left'][0]}/{p['left'][1]}, R {p['right'][0]}/{p['right'][1]})")
    print("\n== pairs (training seed): original -> canonical")
    passed = []
    for pr in man["pairs"]:
        o, c = out["weights"][pr["original"]], out["weights"][pr["canonical"]]
        oe, ce = o["equal_weight"], c["equal_weight"]
        needed = ("main", "geodesic", "balanced", "fde")
        if any(x is None for x in [oe[k] for k in needed] + [ce[k] for k in needed]):      # a value of exactly 0 is a value
            out["pairs"][str(pr["seed"])] = {"status": "incomplete"}
            continue
        cond = {"halved": bool(oe["main"] > 0 and ce["main"] <= oe["main"] / 2),
                "geodesic_not_higher": bool(ce["geodesic"] <= oe["geodesic"]),
                "balanced_drop_le_0p02": bool(ce["balanced"] >= oe["balanced"] - 0.02),
                "fde_increase_le_0p03": bool(ce["fde"] <= oe["fde"] + 0.03)}
        ok = all(cond.values())
        passed += [pr["seed"]] * int(ok)
        out["pairs"][str(pr["seed"])] = {"original": oe, "canonical": ce, "conditions": cond, "passes": ok,
                                         "failed_conditions": [k for k, v in cond.items() if not v],
                                         "d_balanced": ce["balanced"] - oe["balanced"], "d_fde": ce["fde"] - oe["fde"],
                                         "d_geodesic": ce["geodesic"] - oe["geodesic"]}
        print(f"   seed {pr['seed']}: main {num(oe['main'])} -> {num(ce['main'])} halved {cond['halved']} | geodesic {num(oe['geodesic'])} -> "
              f"{num(ce['geodesic'])} not higher {cond['geodesic_not_higher']} | balanced {num(oe['balanced'])} -> {num(ce['balanced'])} "
              f"drop<=0.02 {cond['balanced_drop_le_0p02']} | FDE {num(oe['fde'], 3)} -> {num(ce['fde'], 3)} rise<=0.03 {cond['fde_increase_le_0p03']}"
              f"  => {'passes' if ok else 'fails'}")
    only_jumps = [s for s, p in out["pairs"].items() if p.get("conditions") and p["conditions"]["halved"]
                  and not p["conditions"]["geodesic_not_higher"]]
    out["verdict"] = {"pairs_passing": len(passed), "pairs_total": len(man["pairs"]), "pairs_min": v["pairs_min"],
                      "promoted": bool(len(passed) >= v["pairs_min"]), "seeds": passed,
                      "only_jumps_fell_but_left_gt": only_jumps,
                      "text": ("PROMOTED: the canonical sign convention may move to the prediction -> NPZ -> old-teacher paired replay"
                               if len(passed) >= v["pairs_min"] else
                               "NOT PROMOTED: the original recipe stays the candidate" + (" (jumps fell but the predictions left the GT in pairs %s)" % only_jumps if only_jumps else ""))}
    print("\n== verdict")
    print(json.dumps(out["verdict"], indent=1))
    # the original arms against the archived weights of their seeds: run records, bitwise check, readouts on the dev source
    print("\n== original arms against the archived recipe weights (dev source 9001)")
    out["reproduction"] = {}
    for sd, arc in man["archived"].items():
        name = f"r25o_m_t0_s{sd}"
        rec = {"archived": arc["name"]}
        try:
            mine = json.load(open(f"/data/halo/diag/r25/npu/ckpt/{name}/run_record.json"))
            old = arc["run_record"]
            rec["run_record"] = {k: {"archived": old[k], "r25": mine.get(k), "equal": mine.get(k) == old[k]} for k in old}
            rec["run_record_equal"] = all(x["equal"] for x in rec["run_record"].values())
        except Exception as e:
            rec["run_record"] = repr(e)[:120]
        cs = Path(check_dir) / name / "check_summary.json" if check_dir else None
        if cs and cs.is_file():
            c = json.load(open(cs))
            rec["bitwise"] = {k: c[k] for k in ("files", "bitwise_equal", "noise_equal", "gt_equal", "max_abs_diff_pred", "all_bitwise_equal")}
        try:
            arows = []
            s = next(x for x in man["sources"] if x["episode_id"] == 9001)
            for st in s["starts"]:
                for z in man["seeds"]:
                    r = torch.load(f"{arc['archived_predictions']}/natural__{arc['name']}__{z}__s{st}.pt", weights_only=False, map_location="cpu")
                    reg = next(x for x in s["windows"] if x["start"] == st)
                    x = readouts(r, reg)
                    x.update({"geodesic_mean": x.get("geodesic_sum", 0.0) / max(x["pred_frames"], 1)})
                    arows.append(x)
            am, mm = source_metrics(arows, classes), out["weights"][name]["per_source"]["9001"]
            tol = man["reproduction_check"]["else_readouts_within"]
            rec["readouts_9001"] = {"archived": {k: am[k] for k in ("main", "geodesic", "fde", "balanced")},
                                    "r25": {k: mm[k] for k in ("main", "geodesic", "fde", "balanced")},
                                    "within": {"main": abs(am["main"] - mm["main"]) <= tol["main"],
                                               "geodesic_rad": abs(am["geodesic"] - mm["geodesic"]) <= tol["geodesic_rad"],
                                               "fde_m": abs(am["fde"] - mm["fde"]) <= tol["fde_m"],
                                               "balanced": am["balanced"] == mm["balanced"]}}
            rec["reproduces"] = bool(rec.get("bitwise", {}).get("all_bitwise_equal") or all(rec["readouts_9001"]["within"].values()))
        except Exception as e:
            rec["readouts_error"] = repr(e)[:160]
            rec["reproduces"] = None
        out["reproduction"][name] = rec
        print(f"   {name} vs {arc['name']}: run records equal {rec.get('run_record_equal')} | bitwise "
              f"{rec.get('bitwise', {}).get('bitwise_equal')}/{rec.get('bitwise', {}).get('files')} (max |diff| "
              f"{rec.get('bitwise', {}).get('max_abs_diff_pred')}) | readouts within {rec.get('readouts_9001', {}).get('within')} => {rec['reproduces']}")
    if ledger:
        jobs, per_card, fails = [], {}, []
        for line in open(ledger):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("event") == "end":
                jobs.append(d)
                per_card[d["card"]] = per_card.get(d["card"], 0) + int(d["seconds"])
                if d["rc"] != 0:
                    fails.append(d)
        out["card_time"] = {"per_card_seconds": {str(k): v for k, v in sorted(per_card.items())}, "total_card_seconds": sum(per_card.values()),
                            "total_card_hours": round(sum(per_card.values()) / 3600, 3), "jobs": jobs, "failed_jobs": fails}
        print(f"\n== NPU card time: {out['card_time']['total_card_seconds']} s = {out['card_time']['total_card_hours']} card-hours; "
              f"per card {out['card_time']['per_card_seconds']}; failed jobs {len(fails)}")
    json.dump(out, open(out_path, "w"), indent=1)
    print("->", out_path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        main()
