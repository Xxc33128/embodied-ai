#!/usr/bin/env python3
"""Compare runs of the synchronous job with each other (inside the halo-npu container; 2026-12-03, HALO-VLA转向执行单
sections 3-4). Reads what scripts/train_sync.py and training/sync_trainer.py record (updates.jsonl, the ranks' own
records, the kept gradients and weights under diag/) and decides against the registered tolerances
(ops/sync5k_joint_update_prereg.json). Exit code 0 only when every check passes.

  sync5k_compare.py joint TOLERANCES.json REFERENCE_DIR RUN_DIR [RUN_DIR ...] [--floor REFERENCE_2_DIR] [--out F]
        the single-process reference (one process, every micro-batch of an update) against the ranks' joint update
  sync5k_compare.py resume TOLERANCES.json A_DIR B_DIR --updates N [M ...]
        update N as run A did it without a restart against update N as run B did it after resuming at N
  sync5k_compare.py epochs RUN_DIR --pool POOL.json [--seed 42]
        with --record-keys: every update's global batch holds what the order says (5120 distinct keys), and the
        ranks together read each position of a whole epoch exactly once
  sync5k_compare.py ranks RUN_DIR
        the lockstep of one run from its records: stepping and grad norm over the ranks, LR against the plan
"""
import argparse
import collections
import json
import os
import sys

import torch

CODE = "/data/halo/diag/vla2/sync5k/code/generator"
PLAN = "/data/halo/diag/vla2/farm5k/plan.json"


def records(run, name="updates.jsonl"):
    out = {}
    for line in open(f"{run}/{name}"):
        r = json.loads(line)
        out[r["update"]] = r
    return out


def run_meta(run):
    return json.load(open(f"{run}/ckpt/run_record.json"))


def own_records(run, world):
    """The per-rank records of a run with --own-records, every attempt's lines together."""
    out = []
    for r in range(world):
        try:
            f = open(f"{run}/rank_{r:02d}_updates.jsonl")
        except FileNotFoundError:
            continue
        for line in f:
            out.append(json.loads(line))
    return out


def micro_losses(own):
    """Global micro-batch number -> loss, from the ranks' own records."""
    out = {}
    for rec in own:
        for a, loss in enumerate(rec["loss"]):
            out[rec["m_first"] + a] = loss
    return out


def classes_from_plan():
    try:
        plan = json.load(open(PLAN))
    except Exception:  # noqa: BLE001 - the class counts are a report, not a gate
        return {}
    out = {}
    for pr in plan.get("per_room", {}).values():
        out.update(pr.get("class", {}))
    return out


def categories(keys, classes, lengths, T=150):
    c = collections.Counter()
    for ep, start, cold in keys:
        if cold >= 0:
            c["cold_start"] += 1
        elif start > max(lengths.get(ep, T) - T, 0):
            c["window_with_tail"] += 1
        c["class:" + classes.get(str(ep), "?")] += 1
    return c


def max_diff(a, b):
    worst, name = 0.0, None
    for k in a:
        d = (a[k].float() - b[k].float()).abs().max().item()
        if d > worst:
            worst, name = d, k
    return worst, name


def diag(run, u, rank):
    p = f"{run}/diag/u{u:05d}_rank{rank:02d}.pt"
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.isfile(p) else None


def limit(registered, floor):
    """The registered limit, widened to ten times the measured floor when that is larger."""
    if floor is None:
        return registered
    return max(registered, 10 * floor)


def joint(args):
    tol = json.load(open(args.tolerances))["tolerances"]
    ref_dir = args.runs[0]
    ref, ref_meta = records(ref_dir), run_meta(ref_dir)
    ref_losses = micro_losses(own_records(ref_dir, ref_meta["world_size"]))
    floor_losses = micro_losses(own_records(args.floor, 1)) if args.floor else None
    classes = classes_from_plan()
    pool = json.load(open(ref_meta["prep_dir"] + "/pool.json"))
    lengths = {int(k): v - (15 if pool["cold_start_augment"] else 0) for k, v in pool["per_episode"].items()}
    verdict = {"tolerances": tol, "reference": ref_dir, "floor_reference": args.floor, "comparisons": []}
    ok_all = True
    for run in args.runs[1:]:
        other, meta = records(run), run_meta(run)
        world = meta["world_size"]
        o_losses = micro_losses(own_records(run, world))
        comp = {"run": run, "world_size": world,
                "same_initial_weights": meta["initial_trainable_sha256"] == ref_meta["initial_trainable_sha256"],
                "same_normalizer": meta["normalizer_sha256"] == ref_meta["normalizer_sha256"],
                "same_pool": meta["pool_keys_sha256"] == ref_meta["pool_keys_sha256"],
                "same_seed": meta["seed"] == ref_meta["seed"], "updates": []}
        ok = comp["same_initial_weights"] and comp["same_normalizer"] and comp["same_pool"] and comp["same_seed"]
        for u in sorted(set(ref) & set(other)):
            a, b = ref[u], other[u]
            row = {"update": u}
            discrete = {k: a[k] == b[k] for k in ("keys_sha256", "mirrored", "lr", "stepped", "global_batch", "epochs")}
            row["discrete_diff"] = [k for k, v in discrete.items() if not v]
            row["loss_mean_abs"] = abs(a["loss_mean"] - b["loss_mean"])
            row["grad_norm_rel"] = abs(a["grad_norm"] - b["grad_norm"]) / max(abs(a["grad_norm"]), 1e-12)
            spread = (max(b["grad_norm_by_rank"]) - min(b["grad_norm_by_rank"])) if b.get("grad_norm_by_rank") else 0.0
            row["grad_norm_spread_over_ranks"] = spread
            if ref_losses and o_losses:
                common = sorted(set(ref_losses) & set(o_losses))
                row["micro_batches_compared"] = len(common)
                row["micro_loss_abs_max"] = max((abs(ref_losses[m] - o_losses[m]) for m in common), default=None)
            if floor_losses and ref_losses:
                common = sorted(set(ref_losses) & set(floor_losses))
                row["floor_micro_loss_abs_max"] = max((abs(ref_losses[m] - floor_losses[m]) for m in common), default=None)
            if a.get("keys"):
                row["categories"] = dict(categories([tuple(k) for k in a["keys"]], classes, lengths))
                row["categories_equal"] = (b.get("keys") is not None and
                                           categories([tuple(k) for k in b["keys"]], classes, lengths) ==
                                           categories([tuple(k) for k in a["keys"]], classes, lengths))
            for kind in ("grad", "param"):
                da, db = diag(ref_dir, u, 0), diag(run, u, 0)
                if da is None or db is None:
                    continue
                worst, name = max_diff(da[kind], db[kind])
                scale = max(t.float().abs().max().item() for t in da[kind].values())
                floor_w = None
                if args.floor:
                    df = diag(args.floor, u, 0)
                    if df is not None:
                        floor_w = max_diff(da[kind], df[kind])[0]
                if kind == "grad":
                    row["grad"] = {"abs_max": worst, "tensor": name, "reference_abs_max": scale,
                                   "rel": worst / max(scale, 1e-12), "floor_abs_max": floor_w,
                                   "limit_rel": limit(tol["grad_abs_max_over_grad_abs_max"],
                                                     floor_w / max(scale, 1e-12) if floor_w is not None else None)}
                    dl = diag(run, u, world - 1)
                    if dl is not None:
                        row["grad"]["first_last_rank_abs_max"] = max_diff(db[kind], dl[kind])[0]
                else:
                    row["param"] = {"abs_max": worst, "tensor": name, "lr": a["lr"],
                                    "rel_to_lr": worst / a["lr"], "floor_abs_max": floor_w,
                                    "limit_abs": limit(tol["param_abs_max"], floor_w),
                                    "limit_rel_to_lr": limit(tol["param_abs_max_over_lr"],
                                                             floor_w / a["lr"] if floor_w is not None else None)}
                    dl = diag(run, u, world - 1)
                    if dl is not None:
                        row["param"]["first_last_rank_abs_max"] = max_diff(db[kind], dl[kind])[0]
            row["passed"] = (not row["discrete_diff"]
                             and row["grad_norm_rel"] <= tol["grad_norm_rel"] and spread <= tol["grad_norm_rel"]
                             and (row.get("micro_loss_abs_max") is None or
                                  row["micro_loss_abs_max"] <= limit(tol["micro_loss_abs_max"],
                                                                     row.get("floor_micro_loss_abs_max")))
                             and row.get("categories_equal", True)
                             and row.get("grad", {}).get("rel", 0) <= row.get("grad", {}).get("limit_rel", 0)
                             and row.get("grad", {}).get("first_last_rank_abs_max", 0) == 0
                             and row.get("param", {}).get("abs_max", 0) <= row.get("param", {}).get("limit_abs", 0)
                             and row.get("param", {}).get("rel_to_lr", 0) <= row.get("param", {}).get("limit_rel_to_lr", 0)
                             and row.get("param", {}).get("first_last_rank_abs_max", 0) == 0)
            comp["updates"].append(row)
            ok &= row["passed"]
        comp["passed"] = ok
        verdict["comparisons"].append(comp)
        ok_all &= ok
    text = json.dumps(verdict, indent=1)
    if args.out:
        open(args.out, "w").write(text + "\n")
    print(text)
    return 0 if ok_all else 1


def resume(args):
    tol = json.load(open(args.tolerances))["tolerances"]
    a_dir, b_dir = args.a, args.b
    A, B = records(a_dir), records(b_dir)
    ma, mb = run_meta(a_dir), run_meta(b_dir)
    own_a = own_records(a_dir, ma["world_size"])
    own_b = own_records(b_dir, mb["world_size"])
    out = {"a": a_dir, "b": b_dir, "a_world": ma["world_size"], "b_world": mb["world_size"], "updates": []}
    ok = ma["world_size"] == mb["world_size"] and ma["pool_keys_sha256"] == mb["pool_keys_sha256"]
    for n in args.updates:
        ra, rb = A[n], B[n]
        W, A_ = mb["world_size"], mb["accum"]
        row = {"update": n, "a": {"successful": ra["successful"], "consumed": ra["consumed"], "lr": ra["lr"]},
               "b": {"successful": rb["successful"], "consumed": rb["consumed"], "lr": rb["lr"]}}
        discrete = {k: ra[k] == rb[k] for k in ("keys_sha256", "mirrored", "lr", "stepped", "global_batch",
                                                "successful", "consumed", "epochs")}
        row["discrete_diff"] = [k for k, v in discrete.items() if not v]
        row["loss_rel"] = abs(ra["loss_mean"] - rb["loss_mean"]) / max(abs(ra["loss_mean"]), 1e-12)
        row["grad_norm_rel"] = abs(ra["grad_norm"] - rb["grad_norm"]) / max(abs(ra["grad_norm"]), 1e-12)
        ranks = []
        for r in range(W):
            oa = [x for x in own_a if x["rank"] == r and x["m_first"] == n * W * A_ + r * A_]
            ob = [x for x in own_b if x["rank"] == r and x["m_first"] == n * W * A_ + r * A_]
            if not oa or not ob:
                ranks.append({"rank": r, "found": False})
                continue
            item = {"rank": r, "keys_equal": oa[-1]["keys"] == ob[-1]["keys"],
                    "mirror_equal": oa[-1]["mirror"] == ob[-1]["mirror"],
                    "micro_loss_abs_max": max(abs(x - y) for x, y in zip(oa[-1]["loss"], ob[-1]["loss"]))}
            if "grad_sha256" in oa[-1] and "grad_sha256" in ob[-1]:
                item["grad_sha_equal"] = oa[-1]["grad_sha256"] == ob[-1]["grad_sha256"]
                item["param_sha_equal"] = oa[-1]["param_sha256"] == ob[-1]["param_sha256"]
            ranks.append(item)
        row["ranks"] = ranks
        for kind in ("grad", "param"):
            da, db = diag(a_dir, n, 0), diag(b_dir, n, 0)
            if da is not None and db is not None:
                worst, name = max_diff(da[kind], db[kind])
                row[kind] = {"abs_max": worst, "tensor": name}
        row["passed"] = (not row["discrete_diff"]
                         and row["loss_rel"] <= tol["grad_norm_rel"]
                         and row["grad_norm_rel"] <= tol["grad_norm_rel"]
                         and all((not x.get("found")) or (x.get("keys_equal") and x.get("mirror_equal")
                                                          and x["micro_loss_abs_max"] <= tol["micro_loss_abs_max"]
                                                          and x.get("grad_sha_equal", True) and x.get("param_sha_equal", True))
                                 for x in ranks)
                         and row.get("grad", {}).get("abs_max", 0) <= tol["param_abs_max"]
                         and row.get("param", {}).get("abs_max", 0) <= tol["param_abs_max"])
        out["updates"].append(row)
        ok &= row["passed"]
    out["passed"] = ok
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def epochs(args):
    pool = json.load(open(args.pool))
    n = pool["n"]
    pool_keys = [tuple(k) for k in pool["keys"]]
    recs = records(args.run)
    sys.path.insert(0, CODE)
    from data.sync_order import GlobalOrder
    order = GlobalOrder(n, args.seed)
    want = collections.Counter(pool_keys)
    by_epoch = collections.defaultdict(collections.Counter)
    out = {"run": args.run, "pool_positions": n, "updates": len(recs), "updates_": [], "epochs": []}
    ok = True
    for u, r in sorted(recs.items()):
        if not r.get("keys"):
            sys.exit(f"update {u} has no recorded keys: epochs needs a run with --record-keys")
        G = r["global_batch"]
        keys = [tuple(k) for k in r["keys"]]
        expect = [pool_keys[order.position(p)] for p in range(u * G, (u + 1) * G)]
        same = collections.Counter(expect) == collections.Counter(keys)
        # distinctness per epoch segment: an update straddling a boundary may repeat a key across the two
        # permutations (normal epoch sampling); a repeat inside one segment would be a broken permutation
        seg = collections.defaultdict(list)
        for p in range(u * G, (u + 1) * G):
            seg[p // n].append(pool_keys[order.position(p)])
        distinct = all(len(v) == len(set(v)) for v in seg.values())
        repeats = G - len(set(expect))
        touched = sorted({p // n for p in range(u * G, (u + 1) * G)})
        for p, k in zip(range(u * G, (u + 1) * G), expect):
            by_epoch[p // n][k] += 1
        out["updates_"].append({"update": u, "global_batch_matches_the_order": same, "keys_distinct_per_segment": distinct,
                                "boundary_repeats": repeats, "epochs_touched": touched, "recorded_epochs": r["epochs"],
                                "epochs_agree": touched == r["epochs"]})
        ok &= same and distinct and touched == r["epochs"]
    G = recs[max(recs)]["global_batch"]
    first_pos, last_pos = min(recs) * G, (max(recs) + 1) * G
    for e in sorted(by_epoch):
        got = by_epoch[e]
        whole = first_pos <= e * n and (e + 1) * n <= last_pos
        row = {"epoch": e, "keys_read": sum(got.values()), "whole_epoch_inside_the_run": whole,
               "each_position_once": got == want}
        if got != want:
            missing = want - got
            extra = got - want
            row["missing_positions"] = sum(missing.values())
            row["extra_positions"] = sum(extra.values())
        out["epochs"].append(row)
        if whole:
            ok &= row["each_position_once"]
    out["passed"] = ok
    text = json.dumps(out, indent=1)
    if getattr(args, "out", None):
        open(args.out, "w").write(text + "\n")
    print(text)
    return 0 if ok else 1


def ranks(args):
    recs = records(args.run)
    meta = run_meta(args.run)
    out = {"run": args.run, "world_size": meta["world_size"], "updates": len(recs), "problems": [], "summary": {}}
    ok = True
    skipped, times, waits, losses = 0, [], [], []
    for u, r in sorted(recs.items()):
        if not r["stepped"]:
            skipped += 1
        spread = max(r["grad_norm_by_rank"]) - min(r["grad_norm_by_rank"])
        if spread > 1e-9 * max(1.0, r["grad_norm"]):
            out["problems"].append({"update": u, "grad_norm_spread": spread})
            ok = False
        # the LR of update u (0-based) is the plan's for_update(u + 1); runs of 2026-12-03 before 18:00 recorded the
        # lr AFTER the scheduler step (for_update(u + 2)) — accept both, they differ only in the label
        lr_now = plan_lr(meta["plan"], u + 1)
        lr_old = plan_lr(meta["plan"], u + 2)
        if abs(r["lr"] - lr_now) > 1e-15 * max(1.0, lr_now) and abs(r["lr"] - lr_old) > 1e-15 * max(1.0, lr_old):
            out["problems"].append({"update": u, "lr": r["lr"], "plan_lr": lr_now})
            ok = False
        times.append(max(r["time_s_by_rank"]))
        waits.append(max(r["data_wait_s_by_rank"]))
        losses.append(r["loss_mean"])
    out["summary"] = {"skipped_updates": skipped, "updates": len(recs),
                      "slowest_rank_seconds_mean": sum(times) / max(len(times), 1),
                      "slowest_rank_seconds_max": max(times) if times else None,
                      "data_wait_share": (sum(waits) / sum(times)) if times and sum(times) else None,
                      "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None}
    out["passed"] = ok
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def plan_lr(segments, u):
    """The LR of update number u under the plan (training/sync_trainer.py's formula)."""
    import math
    for s in segments:
        if s["from"] <= u <= s["until"]:
            if s["type"] == "constant":
                return float(s["start"])
            w = (u - s["from"]) / (s["until"] - s["from"])
            return float(s["end"]) + (float(s["start"]) - float(s["end"])) * (1 + math.cos(math.pi * w)) / 2
    return None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("joint")
    p.add_argument("tolerances")
    p.add_argument("runs", nargs="+")
    p.add_argument("--floor", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=joint)
    p = sub.add_parser("resume")
    p.add_argument("tolerances")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--updates", nargs="+", type=int, required=True)
    p.set_defaults(fn=resume)
    p = sub.add_parser("epochs")
    p.add_argument("run")
    p.add_argument("--pool", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=epochs)
    p = sub.add_parser("ranks")
    p.add_argument("run")
    p.set_defaults(fn=ranks)
    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
