"""R22 reporter: the readouts of the frozen weights on natural sources, and the verdict of the first batch.

Reads the frozen manifest (sources, registered windows, weights, verdict thresholds) and the
prediction files of ops/r22_eval.py, and refuses an incomplete set. Readouts per prediction, all at
the last real frame of its window:
  hit        sign of the predicted lateral displacement equals the GT's (valid windows only)
  lat_err    |predicted - GT| lateral displacement (m)
  fde        3D pelvis distance (m)
Pooled per weight over the sources and sampling seeds: left and right hit rates, their mean (the
four-source balanced accuracy), hit rate per window class, FDE weighted equally per episode.
References without a weight: the GT prefix's last pelvis position held, the registered noise
denormalized. The verdict is the one written in the manifest (R22 execution order, item 5).

  python ops/r22_report.py MANIFEST EVAL_DIR OUT_JSON [MANIFEST2 EVAL_DIR2]

With a second manifest / prediction pair (the added batch) three scopes are reported with the same
tables: the first batch (the verdict), the second batch alone, and both pooled (evidence only).
"""
import json
import sys
from pathlib import Path
from statistics import mean

import torch

T, P = 150, 15
BASELINES = ("hold", "noise")
HEADER = (f"{'weight':>12} {'group':>9} | {'left':>10} {'right':>10} {'bal':>6} | {'L_clear':>9} {'R_clear':>9} {'near':>9} {'back':>6} | "
          f"{'FDE_ew':>6} {'lat_err':>7}")


def load(man, eval_dir):
    """rows[weight or baseline, episode] -> one dict per (start, seed)."""
    seeds, weights = man["seeds"], [w["name"] for w in man["weights"]]
    rows = {}
    for s in man["sources"]:
        ep = s["episode_id"]
        for w in man["weights"]:
            n = w["name"]
            files = sorted((Path(eval_dir) / n / str(ep)).glob("natural__*.pt"))
            assert len(files) == len(s["starts"]) * len(seeds), f"{n} ep{ep}: {len(files)} files"
            out = {b: [] for b in BASELINES}
            out[n] = []
            for f in files:
                r = torch.load(f, weights_only=False, map_location="cpu")
                st, z, real = int(r["frame_idx"]), int(r["seed"]), int(r["real"])
                assert r["weight"] == n and int(r["episode_idx"]) == ep
                reg = next(x for x in s["windows"] if x["start"] == st)
                assert real == reg["real"], (n, ep, st)
                g = torch.Generator().manual_seed(1_000_003 * z + 1009 * st + ep)
                assert torch.equal(r["noise"], torch.randn(1, T, 36, generator=g)), (n, ep, st, z)
                gt, pred, k = r["gt"], r["pred"], real - 1
                gp = gt[k, 29:32]
                assert abs(float(gp[0]) - reg["gt_fwd"]) < 5e-4 and abs(float(gp[1]) - reg["gt_lat"]) < 5e-4
                series = {n: pred[k, 29:32], "hold": gt[P - 1, 29:32],
                          "noise": r["noise"][0, k, 29:32] * r["pelvis_std"] + r["pelvis_mean"]}
                for name, x in series.items():
                    out[name].append({"start": st, "seed": z, "cls": reg["class"], "valid": reg["valid"],
                                      "hit": bool(x[1].sign() == gp[1].sign()) if reg["valid"] else None,
                                      "lat_err": abs(float(x[1] - gp[1])), "fde": float((x - gp).norm())})
            rows[n, ep] = out[n]
            for b in BASELINES:                       # same for every weight: recomputed per file, simply overwritten
                rows[b, ep] = out[b]
    return rows


def agg(rs, classes):
    v = [r for r in rs if r["valid"]]
    left = [r for r in v if r["cls"][0] == "L"]
    right = [r for r in v if r["cls"][0] == "R"]
    lr = sum(r["hit"] for r in left) / len(left) if left else None
    rr = sum(r["hit"] for r in right) / len(right) if right else None
    return {"left": [sum(r["hit"] for r in left), len(left)], "right": [sum(r["hit"] for r in right), len(right)],
            "balanced": (lr + rr) / 2 if lr is not None and rr is not None else None,
            "classes": {c: [sum(r["hit"] for r in v if r["cls"] == c), sum(r["cls"] == c for r in v)] for c in classes},
            "fde": mean(r["fde"] for r in rs) if rs else None,
            "lat_err": mean(r["lat_err"] for r in v) if v else None}


def pooled(rows, name, eps, classes, seed=None):
    """All sources of the scope pooled (optionally one sampling seed); FDE weighted equally per episode."""
    pick = lambda r: seed is None or r["seed"] == seed
    a = agg([r for ep in eps for r in rows[name, ep] if pick(r)], classes)
    per_ep = [mean(r["fde"] for r in rows[name, ep] if pick(r)) for ep in eps if any(pick(r) for r in rows[name, ep])]
    a["fde_ew"] = mean(per_ep) if per_ep else None
    return a


def pair(p):
    return "NA" if p is None else f"{p[0]}/{p[1]}"


def num(x, nd=3):
    return "NA" if x is None else f"{x:.{nd}f}"


def table(rows, names, group, eps, classes, res):
    print(HEADER)
    for n in names:
        a = pooled(rows, n, eps, classes)
        c = a["classes"]
        res[n] = a
        print(f"{n:>12} {group.get(n, 'baseline'):>9} | {pair(a['left']):>10} {pair(a['right']):>10} {num(a['balanced']):>6} | "
              f"{pair(c['L_clear']):>9} {pair(c['R_clear']):>9} {pair([c['L_near'][0] + c['R_near'][0], c['L_near'][1] + c['R_near'][1]]):>9} | "
              f"{pair(c['backward']):>6} | {num(a['fde_ew']):>6} {num(a['lat_err']):>7}")


def main():
    man = json.load(open(sys.argv[1]))
    eval_dir, out_path = sys.argv[2], sys.argv[3]
    classes, seeds, v = man["classes"], man["seeds"], man["verdict"]
    names = [w["name"] for w in man["weights"]] + list(BASELINES)
    group = {w["name"]: w["group"] for w in man["weights"]}
    cands = [w["name"] for w in man["weights"] if w["group"] == "candidate"]
    rows = load(man, eval_dir)
    by_id = {s["episode_id"]: ("b1", s) for s in man["sources"]}
    eps1 = [s["episode_id"] for s in man["sources"]]
    more = None
    if len(sys.argv) > 5:                                   # the added batch
        more = json.load(open(sys.argv[4]))
        assert more["weights"] == man["weights"] and more["seeds"] == seeds and more["verdict"] == v
        rows.update(load(more, sys.argv[5]))
        by_id.update({s["episode_id"]: ("b2", s) for s in more["sources"]})
    eps2 = [s["episode_id"] for s in more["sources"]] if more else []
    res = {"manifest": sys.argv[1], "manifest_sha256": man["sha256"], "seeds": seeds, "outcomes": man.get("outcomes", {})}

    print("== generation outcomes by id order (every pre-registered id without a rendered source)")
    for m, tag in [(man, "b1")] + ([(more, "b2")] if more else []):
        for gid, o in m.get("outcomes", {}).items():
            print(f"{tag} ep{gid}: {o.get('status')} | accepted={o.get('final_gen_accepted')} rounds={o.get('rounds_used')} "
                  f"frames={o.get('total_frames')} blocking={o.get('kept_blocking')}")
    for ep, (b, s) in sorted(by_id.items()):
        g = s.get("generation")
        if g:
            print(f"{b} ep{ep}: accepted={g.get('final_gen_accepted')} rounds={g.get('rounds_used')} steps={g.get('steps')}/"
                  f"{g.get('turn_steps')}/{g.get('sit_steps')} frames={g.get('total_frames')} blocking={g.get('kept_blocking')}")
    if man.get("scene"):
        print(f"scene {man['scene']['dir']}: {man['scene']['files']} files, sha256 {man['scene']['sha256']}")

    print("\n== sources: GT registered in the manifest (lateral at the last real frame, bearing, real frames)")
    for ep, (b, s) in sorted(by_id.items()):
        print(f"{b} ep{ep} L={s['L']} step={s['step']} classes={json.dumps(s['classes'])} parquet sha256 {s['parquet_sha256'][:16]}")
        print("     " + " | ".join(f"{r['start']}:{r['class']}{'' if r['valid'] else '(not scored)'}({r['gt_lat']:+.2f}m,{r['gt_deg']}deg,{r['real']}f)"
                                   for r in s["windows"]))

    def scope(title, eps, detail, verdict_text):
        r = {"pooled": {}, "per_episode": {}}
        print(f"\n== {title}: {len(eps)} sources x {len(seeds)} sampling seeds: left / right hits, balanced accuracy, hits by class, FDE (equal weight per episode)")
        table(rows, names, group, eps, classes, r["pooled"])
        if detail:
            print("\n-- per episode x window class: hits / denominator, real-end lateral error (m), 3D FDE (m); invalid windows count only in the pooled FDE")
            for ep in eps:
                for cls in classes:
                    if cls == "invalid" or not any(x["cls"] == cls for x in rows[cands[0], ep]):
                        continue
                    start = next(x["start"] for x in rows[cands[0], ep] if x["cls"] == cls)
                    print(f"{by_id[ep][0]} ep{ep} {cls:>7} (start {start}):")
                    for n in names:
                        a = agg([x for x in rows[n, ep] if x["cls"] == cls], classes)
                        r["per_episode"].setdefault(f"{by_id[ep][0]}_{ep}", {}).setdefault(cls, {})[n] = {
                            "hits": a["classes"][cls], "lat_err": a["lat_err"], "fde": a["fde"]}
                        print(f"      {n:>12} {pair(a['classes'][cls]):>9} lat {num(a['lat_err'])} fde {num(a['fde'])}")
        r["per_training_seed"] = {n: r["pooled"][n]["balanced"] for n in cands}
        vals = [x for x in r["per_training_seed"].values() if x is not None]
        print("\n-- training seed against sampling seed (five recipe weights): balanced accuracy")
        print("   per training seed: " + " | ".join(f"{n[-3:]} {num(x)}" for n, x in r["per_training_seed"].items())
              + (f"   mean {mean(vals):.4f}" if vals else ""))
        by_sampling = {}
        for z in seeds:
            by_sampling[str(z)] = agg([x for n in cands for ep in eps for x in rows[n, ep] if x["seed"] == z], classes)["balanced"]
        ok = [x for x in by_sampling.values() if x is not None]
        r["per_sampling_seed"] = by_sampling
        print(f"   per sampling seed (five weights pooled): min {num(min(ok))} median {num(sorted(ok)[len(ok) // 2])} max {num(max(ok))} over {len(ok)} seeds")
        print("\n-- matched pairs on these sources (nominal control -> mirrored)")
        r["pairs"], npairs = {}, 0
        for cn, mn in man["pairs"]:
            db = r["pooled"][mn]["balanced"] - r["pooled"][cn]["balanced"]
            df = r["pooled"][mn]["fde_ew"] - r["pooled"][cn]["fde_ew"]
            okp = bool(db >= v["pair_gain_min"] and df <= 0)
            npairs += int(okp)
            r["pairs"][f"{cn}->{mn}"] = {"d_balanced": db, "d_fde_ew": df, "meets": okp}
            print(f"   {cn} -> {mn}: balanced {num(r['pooled'][cn]['balanced'])} -> {num(r['pooled'][mn]['balanced'])} ({db:+.3f}), "
                  f"FDE_ew {num(r['pooled'][cn]['fde_ew'])} -> {num(r['pooled'][mn]['fde_ew'])} ({df:+.3f})  meets both: {okp}")
        with_valid = [ep for ep in eps if any(w["valid"] for w in by_id[ep][1]["windows"])]
        l_src = [ep for ep in with_valid if by_id[ep][1]["classes"]["L_clear"] > 0]
        r_src = [ep for ep in with_valid if by_id[ep][1]["classes"]["R_clear"] > 0]
        coverage = len(with_valid) >= 2 and bool(l_src) and bool(r_src) and any(l != rr for l in l_src for rr in r_src)
        n_cand = sum(1 for n in cands if r["pooled"][n]["balanced"] is not None and r["pooled"][n]["balanced"] >= v["candidates_balanced_min"])
        c_all = agg([x for n in cands for ep in eps for x in rows[n, ep]], classes)["classes"]
        clear = {c: (c_all[c][0] / c_all[c][1] if c_all[c][1] else None) for c in ("L_clear", "R_clear")}
        th3 = all(clear[c] is not None and clear[c] >= v["pooled_clear_hit_min"][c] for c in ("L_clear", "R_clear"))
        r["verdict"] = {
            "coverage": bool(coverage), "sources_with_valid_windows": len(with_valid), "clear_left_sources": l_src,
            "clear_right_sources": r_src, "two_sided": bool(any(l != rr for l in l_src for rr in r_src)),
            "candidates_balanced_ge_min": f"{n_cand}/{len(cands)} (need >= {v['candidates_min_count']})",
            "threshold_1": bool(n_cand >= v["candidates_min_count"]),
            "pairs_meeting_both": f"{npairs}/{len(man['pairs'])} (need >= {v['pairs_min_count']})", "threshold_2": bool(npairs >= v["pairs_min_count"]),
            "pooled_clear_hit_rate": clear, "threshold_3": bool(th3),
            "passes": bool(coverage and n_cand >= v["candidates_min_count"] and npairs >= v["pairs_min_count"] and th3),
            "verdict": verdict_text(coverage, n_cand, npairs, th3)}
        print("\n-- the locked thresholds")
        print(json.dumps(r["verdict"], ensure_ascii=False, indent=1))
        return r

    def first_text(coverage, n_cand, npairs, th3):
        ok = coverage and n_cand >= v["candidates_min_count"] and npairs >= v["pairs_min_count"] and th3
        return ("PASS: new natural sources hold; the recipe may move to the offline tracker-interface check" if ok
                else ("COVERAGE OK, THRESHOLDS NOT MET: report the failing geometries, freeze the scores" if coverage
                      else "COVERAGE INSUFFICIENT: report the denominators obtained and close the batch"))

    res["first"] = scope("first batch (the verdict)", eps1, True, first_text)
    if more:
        res["second"] = scope("second batch alone (evidence)", eps2, False,
                              lambda c, a, b, d: "passes the same thresholds: %s" % bool(c and a >= v["candidates_min_count"] and b >= v["pairs_min_count"] and d))
        res["both"] = scope("both batches pooled (evidence)", sorted(eps1 + eps2), False,
                            lambda c, a, b, d: "passes the same thresholds: %s" % bool(c and a >= v["candidates_min_count"] and b >= v["pairs_min_count"] and d))
        print("\n== per source (valid windows by class; for each weight left and right hits on that source)")
        print(" " * 58 + "".join(f"{n.replace('h3_', '').replace('_t0', ''):>11}" for n in names))
        res["per_source"] = {}
        for ep, (b, s) in sorted(by_id.items()):
            cls, cells = s["classes"], []
            res["per_source"][f"{b}_{ep}"] = {}
            for n in names:
                a = agg([x for x in rows[n, ep] if x["valid"]], classes)
                res["per_source"][f"{b}_{ep}"][n] = {"left": a["left"], "right": a["right"], "balanced": a["balanced"], "fde": a["fde"]}
                cells.append(f"{pair(a['left'])}/{pair(a['right'])}")
            print(f"{b} {ep:>5} L{s['L']:>3} cL{cls['L_clear']:>2} cR{cls['R_clear']:>2} nL{cls['L_near']:>2} nR{cls['R_near']:>2} bk{cls['backward']:>2}   "
                  + "".join(f"{c:>11}" for c in cells))
    json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
    print("\n->", out_path)


if __name__ == "__main__":
    main()
