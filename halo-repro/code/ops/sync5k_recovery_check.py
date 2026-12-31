#!/usr/bin/env python3
"""The end-of-run acceptance of the formal run's recovery file, read in a NEW process on the CPUs (2026-12-08,
HALO-VLA转向执行单 section 4 "期末交接验收" and section 6). Nothing here steps the optimizer: the check reads, rebuilds
and compares, and exits before any training forward.

  docker exec ... halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/sync5k_recovery_check.py \
      --run RUN --prep PREP --config TRAINING_YAML --manifest EVAL_MANIFEST --out OUT_JSON [--expect 6000] [--why budget]

One line a check, "ok NAME: ..." or "FAIL NAME: ..."; the exit status is 1 when one failed. The JSON holds the same.
  cursor        the latest complete checkpoint was made by the stop WHY at EXPECT successful updates: successful =
                consumed = EXPECT, next_update = EXPECT (the EXPECT+1-th update in the sheet's counting), lr_steps =
                EXPECT, and the learning rate after it is the plan's value
  ranks         a rank file a rank of the checkpoint's world, each with the same counters, its random states (python,
                numpy, torch, NPU) and the rank of its name; the (host, card) pairs are the cards the run was laid out on
  adamw         the optimizer file loads into the AdamW the trainer builds over the model's trainable tensors: a state
                a tensor, each moment of its parameter's shape and finite, each step EXPECT
  model         the trainable weights read back have the checkpoint's fingerprint; the frozen backbone built here from
                the code has the checkpoint's probe and the run record's fingerprint
  data          the pool of the training episodes read from the dataset again has the checkpoint's pool fingerprint and
                count (the training manifest); the normalizer of the preparation step, the one in the recovery file and
                the one in the inference weights have the checkpoint's fingerprint
  export        the published inference weights have the SHA in PUBLISHED, were made from this checkpoint, and their
                state dict holds the checkpoint's trainable weights bit for bit
  export-predict  one registered window of EVAL_MANIFEST, one registered noise: the model the evaluation entry reads
                from the inference weights (scripts/eval_openloop.load_model) and the model read from the recovery file
                predict the same trajectory
  extend        the learning rate the plan gives the first update of a next package when its segment is appended to
                the plan, and the resume command that passes it
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = "/data/halo/envs/gen-venv/bin/python"
SYNC = "/data/halo/diag/vla2/sync5k/code/generator"      # the job's own code tree (the one the attempts ran)
FARM = "/data/halo/halo-repo/generator"                  # the tree ops/vla_eval.py reads


def log(msg):
    print(msg, flush=True)


def window_of(man_path):
    """The first valid window of the manifest's first source, with the first registered seed."""
    man = json.load(open(man_path))
    s = man["sources"][0]
    row = next(w for w in s["windows"] if w["valid"])
    return {"manifest": man_path, "episode": s["episode_id"], "start": row["start"], "seed": man["seeds"][0],
            "T": man["T"], "P": man["P"], "dataset_dir": s["dataset_dir"], "language_start": s["starts"][0]}


def predict(side, a, w):
    """One prediction from one window: side "recovery" = the model of the recovery file, "weights" = what the evaluation
    entry loads. The two sides read two code trees, so each runs in its own process (main starts them)."""
    dev = a.device
    if side == "recovery":
        sys.path.insert(0, SYNC)
        sys.path.insert(0, SYNC + "/scripts")
        import torch  # noqa: F401  (cached first: the job's own modules)
        import numpy as np
        from configs.config import load_config
        from data.dataset import MotionDataset
        from data.transforms import MotionNormalizer
        from models.motion_generator import MotionGenerator
        import train as single
        from training.sync_trainer import trainable_state
        sys.path.insert(0, "/data/halo/ops")
        from r22_eval import CachedVLM, noise_for  # noqa: E402
        m = torch.load(Path(a.ckpt_dir) / "model.pt", map_location="cpu", weights_only=False)
        config = load_config(a.config)
        model = MotionGenerator(single.create_model_config(config))
        norm = MotionNormalizer()                              # as train_sync.py: the normalizer is given to the model
        norm.load_state_dict({k: np.asarray(v, dtype=np.float32) for k, v in m["normalizer"].items()})
        norm.quat_sign_canon = bool(m["quat_sign_canon"])
        model.normalizer = norm
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(m["trainable"][n].to(device=p.device, dtype=p.dtype))
        model.to(dev)
        model.eval()
        if any(not torch.equal(t, m["trainable"][n]) for n, t in trainable_state(model).items()):
            raise SystemExit("recovery side: the weights in the model are not the recovery file's")
    else:
        sys.path.insert(0, "/data/halo/ops")
        import torch
        from r22_eval import CachedVLM, noise_for  # noqa: E402  (as ops/vla_eval.py: it puts the farm tree first)
        sys.path.insert(0, FARM)
        from configs.config import load_config  # noqa: E402
        from data.dataset import MotionDataset  # noqa: E402
        from scripts.eval_openloop import load_model  # noqa: E402
        config = load_config(a.eval_config)
        model = load_model(str(Path(a.run) / "ckpt" / a.weights_name), config, dev)
        norm = model.normalizer
    T, P = w["T"], w["P"]
    ds = MotionDataset(data_dir=w["dataset_dir"], image_size=config.data.image_size, trajectory_length=T,
                       cache_frames=True, frames_mmap=True)
    ep, st = w["episode"], w["start"]
    sample = ds[st]
    rgb, gt = sample["rgb"], sample["trajectory"]
    assert int(sample["episode_idx"]) == ep and int(sample["frame_idx"]) == st
    language = ds[w["language_start"]]["language"]        # as ops/vla_eval.py: the clip's first registered start
    model.vlm_encoder = CachedVLM(model.vlm_encoder)
    model.vlm_encoder.key = f"{ep}_{st}"
    prev = norm.normalize(gt[:P].clone()).unsqueeze(0).to(dev)
    t0 = time.time()
    pred = model.predict(rgb.unsqueeze(0).to(dev), language, initial_noise=noise_for(w["seed"], st, ep).clone(),
                         prev_chunk=prev).squeeze(0).cpu()
    from r22_eval import normalizer_sha
    torch.save({"pred": pred, "gt": gt, "seconds": time.time() - t0, "side": side, "normalizer_sha256": normalizer_sha(norm)},
               w["out"][side])
    log(f"[{side}] predicted window start {st} of episode {ep}, seed {w['seed']}, shape {tuple(pred.shape)}, "
        f"{time.time() - t0:.0f} s on {dev}")


def main():
    global SYNC                                   # the sides read the tree main was told (--sync-code)
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="main", help="main | recovery | weights (the last two: one prediction)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--config", required=True, help="the run's training config")
    ap.add_argument("--manifest", required=True, help="an evaluation manifest (the window and the seed of export-predict)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=6000)
    ap.add_argument("--why", default="budget", help="the stop that made the checkpoint (budget | milestone)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-config", default="/data/halo/ops/eq3t.yaml")
    ap.add_argument("--sync-code", default=SYNC)
    ap.add_argument("--ckpt-dir", default="", help="side recovery: the checkpoint directory")
    ap.add_argument("--weights-name", default="", help="side weights: the inference weights' file name")
    a = ap.parse_args()
    SYNC = a.sync_code
    if a.side != "main":
        predict(a.side, a, {"episode": json.loads(os.environ["WIN_EP"]), "start": int(os.environ["WIN_ST"]),
                            "seed": int(os.environ["WIN_SEED"]), "T": int(os.environ["WIN_T"]), "P": int(os.environ["WIN_P"]),
                            "dataset_dir": os.environ["WIN_DS"], "language_start": int(os.environ["WIN_LS"]),
                            "out": {"recovery": a.out + ".recovery.pt", "weights": a.out + ".weights.pt"}})
        return

    sys.path.insert(0, SYNC)
    sys.path.insert(0, SYNC + "/scripts")
    import numpy as np
    import torch
    from torch.optim import AdamW
    from configs.config import load_config
    from data.dataset import MotionDataset
    from data.sync_order import keys_sha
    from data.transforms import MotionNormalizer, get_vlm_image_transform
    from models.motion_generator import MotionGenerator
    import train as single
    from training.sync_trainer import LrPlan, frozen_probe, frozen_state, tensors_sha
    sys.path.insert(0, "/data/halo/ops")
    from r22_eval import sha256_file  # noqa: E402

    t_all = time.time()
    run = Path(a.run)
    E = a.expect
    res = []

    def check(name, ok, detail):
        res.append({"name": name, "ok": bool(ok), "detail": detail})
        log(("ok   " if ok else "FAIL ") + f"{name}: {detail}")

    ck = run / "train_ckpt"
    latest = (ck / "latest").read_text().strip()
    d = ck / latest
    meta = json.load(open(d / "meta.json"))
    rec = json.load(open(run / "ckpt" / "run_record.json"))
    pub = json.load(open(run / "ckpt" / "PUBLISHED"))
    log(f"recovery file {d}, made {meta['finished']}; run record: status '{rec.get('status')}', why '{rec.get('why')}'")

    # ---- cursor
    plan = LrPlan(meta["plan"])
    lr_after = plan.after_steps(meta["lr_steps"])
    ok = (meta["why"] == a.why and meta["successful"] == E and meta["consumed"] == E and meta["next_update"] == E
          and meta["lr_steps"] == E and abs(lr_after - float(meta["lr"])) <= 1e-15 * max(1.0, lr_after)
          and (a.why != "budget" or (rec.get("status") == "ended" and rec.get("why") == "budget"
                                     and rec.get("successful_updates") == E and rec.get("consumed_updates") == E)))
    check("cursor", ok, f"made by '{meta['why']}' at successful {meta['successful']}, consumed {meta['consumed']}, skips {meta['skips']}; "
                        f"next update #{meta['next_update']} (the {meta['next_update'] + 1}-th), lr after it {lr_after:.3e}; "
                        f"run record status '{rec.get('status')}' why '{rec.get('why')}'; run record counters successful_updates "
                        f"{rec.get('successful_updates')} consumed_updates {rec.get('consumed_updates')} nonfinite_skipped_steps "
                        f"{rec.get('nonfinite_skipped_steps')} lr_after {rec.get('lr_after')} lr_steps {rec.get('lr_steps')}")

    # ---- ranks
    files = sorted(d.glob("rank_*.pt"))
    ranks = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    W = int(meta["world_size"])
    bad = [f.name for f, r in zip(files, ranks)
           if not (r["consumed"] == E and r["successful"] == E and r["lr_steps"] == E and r["rank"] == int(f.name[5:7])
                   and r["frozen_probe"] == meta["frozen_probe"]
                   and isinstance(r["rng"].get("torch"), torch.Tensor) and r["rng"]["torch"].numel() > 0
                   and isinstance(r["rng"].get("npu"), torch.Tensor) and r["rng"]["npu"].numel() > 0
                   and isinstance(r["rng"].get("python"), tuple) and len(r["rng"]["python"]) == 3
                   and isinstance(r["rng"].get("numpy"), tuple) and len(r["rng"]["numpy"]) == 5)]
    pairs = sorted({f"{r['host']} {r['device']}" for r in ranks})
    check("ranks", len(files) == W and not bad and pairs == sorted(set(meta["hosts"])),
          f"{len(files)} rank files for a world of {W}; consumed {E}, successful {E}, lr steps {E} and python/numpy/torch/NPU random "
          f"states in {'all' if not bad else 'NOT all'} ({len(bad)} bad{': ' + ', '.join(bad[:4]) if bad else ''}); "
          f"{len(pairs)} (host, card) pairs, {meta.get('ranks_per_card', 1)} ranks a card, {len({p.split()[0] for p in pairs})} hosts")

    # ---- the model, the optimizer, the data (as train_sync.py builds them)
    t0 = time.time()
    config = load_config(a.config)
    model_config = single.create_model_config(config)
    model = MotionGenerator(model_config)
    enc = getattr(model, "vlm_encoder", None)
    vision = enc.trainable_vlm_parameters() if enc is not None and getattr(enc, "vision_trainable", False) else []
    vids = {id(p) for p in vision}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in vids]
    groups = [{"params": other, "lr": float(config.training.learning_rate)}]
    if vision:
        groups.append({"params": vision, "lr": float(config.training.vlm_lr)})
    optimizer = AdamW(groups, lr=float(config.training.learning_rate), weight_decay=config.training.weight_decay,
                      betas=tuple(config.training.betas))
    m = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    o = torch.load(d / "optim.pt", map_location="cpu", weights_only=False)
    log(f"model and optimizer files read in {time.time() - t0:.0f} s")

    t0 = time.time()
    optimizer.load_state_dict(o["optimizer"])
    sd = optimizer.state_dict()
    ids = sd["param_groups"][0]["params"]
    probs = []
    if len(ids) != len(other) or len(sd["state"]) != len(other):
        probs.append(f"{len(sd['state'])} states for {len(ids)} parameters and {len(other)} trainable tensors")
    n_mom = 0
    for i, idx in enumerate(ids):
        st = sd["state"].get(idx)
        if st is None:
            probs.append(f"parameter {i} has no state")
            continue
        p = other[i]
        if float(st["step"]) != E:
            probs.append(f"parameter {i}: step {float(st['step'])}")
        for k in ("exp_avg", "exp_avg_sq"):
            if tuple(st[k].shape) != tuple(p.shape):
                probs.append(f"parameter {i}: {k} {tuple(st[k].shape)} against {tuple(p.shape)}")
            elif not bool(torch.isfinite(st[k]).all()):
                probs.append(f"parameter {i}: {k} has a non-finite element")
            else:
                n_mom += 1
    lr_ck = float(o["optimizer"]["param_groups"][0]["lr"])
    check("adamw", not probs and o["successful"] == E and o["consumed"] == E and o["lr_steps"] == E and o["plan"] == meta["plan"],
          f"the optimizer file loads into the AdamW over the {len(other)} trainable tensors ({sum(p.numel() for p in other):,} parameters): "
          f"{n_mom} of {2 * len(ids)} first/second moments of their parameters' shape and finite, every step {E}; file counters "
          f"successful {o['successful']} consumed {o['consumed']} skips {o['skips']} lr steps {o['lr_steps']}, lr {lr_ck:.3e}, "
          f"the plan the checkpoint's ({len(o['plan'])} segment){'; ' + '; '.join(probs[:4]) if probs else ''}")

    t0 = time.time()
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    sha = tensors_sha(m["trainable"].items())
    probe = frozen_probe(model)
    fsha = tensors_sha(frozen_state(model))
    check("model", sha == m["trainable_sha256"] == meta["trainable_sha256"] and set(m["trainable"]) == names
          and probe == m["frozen_probe"] == meta["frozen_probe"] and fsha == meta["frozen_sha256"] == rec.get("frozen_sha256"),
          f"{len(m['trainable'])} trainable tensors read back with the fingerprint {sha[:12]}; the frozen backbone built from the "
          f"code has the checkpoint's probe and the run record's fingerprint {fsha[:12]} ({time.time() - t0:.0f} s to hash)")

    t0 = time.time()
    prep = json.load(open(Path(a.prep) / "pool.json"))
    nfile = torch.load(Path(a.prep) / "normalizer.pt", map_location="cpu", weights_only=False)
    norm = MotionNormalizer()
    norm.load_state_dict({k: np.asarray(v, dtype=np.float32) for k, v in nfile["state"].items()})
    norm.quat_sign_canon = bool(nfile["quat_sign_canon"])
    ep_set = set(int(e) for e in prep["episodes"])
    skip_pool = bool(os.environ.get("SYNC5K_RC_TEST_SKIP_POOL"))       # a rehearsal of the later checks only (the pool takes 13 min)
    if skip_pool:
        keys, pool_sha = None, prep["keys_sha256"]
    else:
        ds = MotionDataset(data_dir=config.data.data_dir, image_size=tuple(config.data.image_size),
                           trajectory_length=config.data.trajectory_length, transform=get_vlm_image_transform(config.data.image_size),
                           normalize_motion=config.data.normalize_motion, cache_frames=config.data.cache_frames,
                           cache_dir=config.data.cache_dir, streaming=False, max_episodes=0,
                           prev_chunk_frames=config.model.prev_chunk_frames, cold_start_augment=config.data.cold_start_augment,
                           fit_normalizer=False, quat_sign_canon=config.data.quat_sign_canon, frames_mmap=config.data.frames_mmap)
        ds.set_normalizer(norm)
        keys = [tuple(int(v) for v in ds.samples[i]) for i, s in enumerate(ds.samples) if s[0] in ep_set]
        pool_sha = keys_sha(keys)
    nsha = single.normalizer_sha(norm)
    n_in = MotionNormalizer()
    n_in.load_state_dict({k: np.asarray(v, dtype=np.float32) for k, v in m["normalizer"].items()})
    n_in.quat_sign_canon = bool(m["quat_sign_canon"])
    wname = pub["weights"]
    w = torch.load(run / "ckpt" / wname, map_location="cpu", weights_only=False)
    shas = {"prep": nfile["sha256"], "prep read back": nsha, "checkpoint": meta["normalizer_sha256"],
            "recovery file": single.normalizer_sha(n_in), "run record": rec.get("normalizer_sha256")}
    check("data", pool_sha == prep["keys_sha256"] == meta["pool_keys_sha256"] == rec.get("pool_keys_sha256")
          and (keys is None or len(keys) == prep["n"] == rec.get("train_pool_samples")) and len(set(shas.values())) == 1,
          f"the training pool{' NOT read from the dataset again (test mode)' if skip_pool else ' read from the dataset again'}: {prep['n']} windows (positions) over {len(ep_set)} episodes, fingerprint "
          f"{pool_sha[:12]} = the preparation's = the checkpoint's = the run record's; the normalizer's fingerprint "
          f"{nsha[:12]} in the preparation, read back, the checkpoint, the recovery file and the run record "
          f"({len(set(shas.values())) == 1}); {time.time() - t0:.0f} s")

    t0 = time.time()
    diff = [n for n, t in m["trainable"].items() if not torch.equal(w["model_state_dict"].get(n, torch.empty(0)).to(torch.float32), t)]
    # the inference weights carry the trained part and the buffers, not the frozen VLM (ops/vla_eval.py's load_model takes
    # vlm_encoder.* from HuggingFace and refuses any other missing or unexpected key)
    want = {n for n, q in model.named_parameters() if q.requires_grad} | {n for n, _ in model.named_buffers() if not n.startswith("vlm_encoder.")}
    have = set(w["model_state_dict"])
    absent = sorted(want - have)
    left_out = len([n for n, q in model.named_parameters() if not q.requires_grad])
    fsha_w = sha256_file(run / "ckpt" / wname)
    check("export", fsha_w == pub["sha256"] and wname == f"u{E:06d}.pt" and pub["successful"] == E and pub["consumed"] == E
          and pub["checkpoint"] == d.name and w["opt_updates"] == E
          and w["sync"] == {"consumed": meta["consumed"], "skips": meta["skips"], "checkpoint": d.name, "why": meta["why"]}
          and not diff and not absent,
          f"{wname} sha256 {fsha_w[:12]} = PUBLISHED's; made from {w['sync']['checkpoint']} ({w['sync']['why']}) at {w['opt_updates']} "
          f"updates; its state dict holds the {len(m['trainable'])} trainable weights of the recovery file bit for bit"
          f"{'' if not diff else ' EXCEPT ' + ', '.join(diff[:4])}; {len(have)} entries = the {len(want)} trained tensors and buffers, "
          f"{len(have - want)} of the normalizer's; the frozen VLM's {left_out} tensors are left out, as the evaluation entry expects"
          f"{'' if not absent else '; MISSING ' + ', '.join(absent[:6])} ({time.time() - t0:.0f} s)")

    # ---- one window, one noise: the evaluation entry's model against the recovery file's (two processes: two code trees)
    win = window_of(a.manifest)
    env = dict(os.environ, WIN_EP=json.dumps(win["episode"]), WIN_ST=str(win["start"]), WIN_SEED=str(win["seed"]),
               WIN_T=str(win["T"]), WIN_P=str(win["P"]), WIN_DS=win["dataset_dir"], WIN_LS=str(win["language_start"]))
    sides = {}
    for side, extra in (("recovery", ["--ckpt-dir", str(d)]), ("weights", ["--weights-name", wname])):
        t0 = time.time()
        r = subprocess.run([PY, __file__, "--side", side, "--run", str(run), "--prep", a.prep, "--config", a.config, "--manifest", a.manifest,
                            "--out", a.out, "--expect", str(E), "--why", a.why, "--device", a.device, "--sync-code", SYNC, *extra],
                           env=env, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        sides[side] = (r.returncode, tail, time.time() - t0)
        log(f"[{side}] rc {r.returncode} in {time.time() - t0:.0f} s: " + " | ".join(x[:160] for x in tail))
    if all(v[0] == 0 for v in sides.values()):
        pr = torch.load(a.out + ".recovery.pt", map_location="cpu", weights_only=False)
        pw = torch.load(a.out + ".weights.pt", map_location="cpu", weights_only=False)
        same_gt = torch.equal(pr["gt"], pw["gt"])
        same = torch.equal(pr["pred"], pw["pred"])
        gap = float((pr["pred"] - pw["pred"]).abs().max()) if pr["pred"].shape == pw["pred"].shape else float("nan")
        shas["inference weights"] = pw["normalizer_sha256"]
        same_norm = len(set(shas.values())) == 1
        check("export-predict", same_gt and same and same_norm,
              f"episode {win['episode']}, window start {win['start']}, seed {win['seed']} on {a.device}: the same window and noise give "
              f"{'the same trajectory bit for bit' if same else f'trajectories up to {gap:.3e} apart'} "
              f"(shape {tuple(pr['pred'].shape)}, the truth {'the same' if same_gt else 'DIFFERENT'} on both sides); the normalizer of "
              f"the model the evaluation entry loads has {'the checkpoint\'s fingerprint' if same_norm else 'ANOTHER fingerprint: ' + pw['normalizer_sha256'][:12]}")
        for s in ("recovery", "weights"):
            os.remove(a.out + f".{s}.pt")
    else:
        check("export-predict", False, "a side did not run: " + " | ".join(f"{k} rc {v[0]}: {v[1][-1][:200] if v[1] else ''}" for k, v in sides.items()))

    # ---- the next package: the plan extended by a segment from its end value
    end = float(meta["plan"][-1]["end"])
    e0 = plan.last_update + 1                                   # the first update past the plan (at the budget: EXPECT + 1)
    seg = {"from": e0, "until": e0 + 999, "type": "constant", "start": end, "end": end}
    ext = LrPlan(meta["plan"] + [seg])
    first = ext.for_update(e0)
    command = ("SYNC5K_MAXUPD=<new budget> SYNC5K_EXTRA=\"--extend-plan " + json.dumps([dict(seg, until="<new-budget>")]).replace(" ", "")
               + "\" ops/sync5k_formal.sh resume")
    check("extend", e0 == E + 1 and abs(first - end) <= 1e-15 * end,
          f"the plan ends at update {plan.last_update} (the budget: {E}); the first update of a next package, #{e0}, runs at lr {first:.3e} with this constant segment appended to the plan "
          f"{json.dumps(seg).replace(' ', '')} (the old cosine alone gives {plan.after_steps(E):.3e} at and past its end); "
          f"resume command for a next package (<new-budget> = the budget of that package; the segment carries no spaces because "
          f"formal.sh splits SYNC5K_EXTRA into words; A5_ADDR in the environment): {command}")

    out = {"run": str(run), "checkpoint": d.name, "expect": E, "why": a.why, "device": a.device, "checks": res,
           "ok": all(r["ok"] for r in res), "seconds": round(time.time() - t_all, 1), "window": win,
           "weights": {"name": wname, "sha256": fsha_w, "sync": w["sync"]},
           "fingerprints": {"trainable": sha, "frozen": fsha, "pool": pool_sha, "normalizer": nsha, "config": meta.get("config_sha256"),
                            "code": meta.get("code_sha256")},
           "pool_positions": prep["n"], "episodes": len(ep_set), "pool_rebuilt_from_the_dataset": not skip_pool}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    log(("RECOVERY-CHECK-OK" if out["ok"] else "RECOVERY-CHECK-FAILED") + f": {sum(r['ok'] for r in res)} of {len(res)} checks, "
        f"{out['seconds']} s -> {a.out}")
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
