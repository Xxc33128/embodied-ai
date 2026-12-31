"""General paired evaluator (week-1 freeze target).

Usage:
  python ops/geneval.py --self-check                 # synthetic checks incl. SHA constants
  python ops/geneval.py --episode-id 9001 --dataset-dir <dir> --weights name=path ...
         --seeds 11,22,33 --out <dir>                # full paired evaluation

Protocol (pre-registered):
  starts  = range(0, L, ceil(L/8)) with L = parquet rows (ep9001: step 29; ep12000: 31)
  noise   = CPU fp32 randn[1,150,36], seed = 1_000_003*seed + 1009*start + episode_id
  window  = T=150, GT-prefix P=15, real = min(T, L-start)
  valid   = GT end horizontal displacement >= 0.10 AND |lateral| >= 0.05 (repo metric rule)
  saves   = per-window lossless .pt (raw fp32 pred/gt/noise) + per-window JSON rows
  aggregate = L/R/total hits from the same per-window table; assert L+R == total; NA if none
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys


def noise_for(seed, start, episode_id):
    import torch
    g = torch.Generator(device="cpu").manual_seed(1_000_003 * seed + 1009 * start + episode_id)
    return torch.randn(1, 150, 36, generator=g)


def sha256_file(p, n=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[: n or 64]


def _sha_eq(got: str, expect: str) -> bool:
    """Full 64-hex-digit equality (the old check compared only the first 8)."""
    return len(got) == 64 and len(expect) == 64 and got == expect


# Full noise-tensor SHA-256 constants (pre-registered in the handover doc)
SHA_9001_0_11 = "adb269fb1bf8701fce688d3ed81eec5caae12316fa841c34888f5e7707a9cc36"
SHA_12000_0_11 = "cb87938ed125625c42324c2e6ec1f1d22270232ca875a833614bdf73fc6a07f9"


def self_check():
    import torch
    ok = True
    # SHA constants from the plan (cover the old hardcoded-9001 bug)
    n1 = noise_for(11, 0, 9001)
    h1 = hashlib.sha256(n1.numpy().tobytes()).hexdigest()
    n2 = noise_for(11, 0, 12000)
    h2 = hashlib.sha256(n2.numpy().tobytes()).hexdigest()
    print("sha(9001,0,11) =", h1, "MATCH" if _sha_eq(h1, SHA_9001_0_11) else "MISMATCH")
    print("sha(12000,0,11)=", h2, "MATCH" if _sha_eq(h2, SHA_12000_0_11) else "MISMATCH")
    ok &= _sha_eq(h1, SHA_9001_0_11) and _sha_eq(h2, SHA_12000_0_11)
    # a value differing only in the last nibble must NOT pass
    last_nib = "0" if SHA_9001_0_11[-1] != "0" else "1"
    rejects = not _sha_eq(h1, SHA_9001_0_11[:-1] + last_nib)
    ok &= not _sha_eq(h1, SHA_9001_0_11[:8])  # a prefix alone is not a match
    print("last-nibble mismatch rejected:", rejects, "| 8-char prefix rejected:", not _sha_eq(h1, SHA_9001_0_11[:8]))
    ok &= rejects
    # window rule
    for L, step in ((230, 29), (244, 31)):
        got = math.ceil(L / 8)
        starts = list(range(0, L, got))
        print(f"L={L}: step ceil(L/8)={got} (expect {step})", "MATCH" if got == step else "MISMATCH",
              "starts:", starts)
        ok &= got == step
        ok &= all(s < L for s in starts)
    print("SELF-CHECK", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--episode-id", type=int)
    ap.add_argument("--dataset-dir")
    ap.add_argument("--weights", nargs="+", help="name=checkpoint.pt ...")
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--out")
    ap.add_argument("--config", default="/data/halo/ops/eq3t.yaml")
    args = ap.parse_args()
    if args.self_check:
        sys.exit(0 if self_check() else 1)

    import torch  # noqa
    sys.path.insert(0, "/data/halo/halo-repo/generator")
    import pandas as pd

    from scripts.eval_openloop import load_model
    from configs.config import load_config
    from data.dataset import MotionDataset
    from evaluation.metrics import compute_all_metrics

    # parquet opened BY EPISODE ID (the old first-glob could pick a neighbour)
    parquet = os.path.join(args.dataset_dir, "data", f"episode_{args.episode_id:06d}.parquet")
    if not os.path.isfile(parquet):
        sys.exit(f"no parquet for episode {args.episode_id}: {parquet}")
    L = len(pd.read_parquet(parquet))
    step = math.ceil(L / 8)
    starts = list(range(0, L, step))
    seeds = [int(x) for x in args.seeds.split(",")]
    os.makedirs(args.out, exist_ok=True)

    # pre-flight manifest BEFORE opening any model
    code_files = (
        "/data/halo/halo-repo/generator/models/motion_generator.py",
        "/data/halo/halo-repo/generator/data/dataset.py",
        "/data/halo/halo-repo/generator/data/traj_extract.py",
        "/data/halo/halo-repo/generator/data/quaternion.py",
        "/data/halo/halo-repo/generator/evaluation/metrics.py",
        "/data/halo/ops/geneval.py")
    manifest = {
        "episode_id": args.episode_id, "L": L, "step": step, "starts": starts,
        "seeds": seeds, "T": 150, "P": 15,
        "parquet": parquet,
        "code_sha": {f: sha256_file(f) for f in code_files},
        "config_sha": sha256_file(args.config),
        "data_sha": sha256_file(parquet),
        "weights_sha": {w.split("=")[0]: sha256_file(w.split("=")[1]) for w in args.weights},
        "protocol": "starts=range(0,L,ceil(L/8)); noise=1_000_003*seed+1009*start+episode_id",
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)

    cfg = load_config(args.config)
    ds = MotionDataset(data_dir=args.dataset_dir, image_size=cfg.data.image_size,
                       trajectory_length=150, cache_frames=True)
    PE = slice(29, 32)
    T, P = 150, 15
    tables = {}
    for w in args.weights:
        name, ckpt = w.split("=")
        model = load_model(ckpt, cfg, "npu:0")
        for ns in seeds:
            rows = []
            for s in starts:
                real = min(T, L - s)
                sample = ds[s]
                assert int(sample["episode_idx"]) == args.episode_id, (sample["episode_idx"], args.episode_id)
                assert int(sample["frame_idx"]) == s, (sample["frame_idx"], s)
                noise = noise_for(ns, s, args.episode_id)
                rgb = sample["rgb"].unsqueeze(0).to("npu:0")
                gt = sample["trajectory"]
                kw = {}
                if model.inpaint_prev_chunk:
                    prev = gt[:P].clone()
                    if model.normalizer is not None:
                        prev = model.normalizer.normalize(prev)
                    kw["prev_chunk"] = prev.unsqueeze(0).to("npu:0")
                pred = model.predict(rgb, sample["language"], initial_noise=noise.clone(), **kw).squeeze(0).cpu()
                m_full = compute_all_metrics(pred.unsqueeze(0), gt.unsqueeze(0))
                m_tail = compute_all_metrics(pred[P:].unsqueeze(0), gt[P:].unsqueeze(0))
                # lossless per-window dump
                torch.save({"pred": pred, "gt": gt, "noise": noise,
                            "episode_idx": int(sample["episode_idx"]), "frame_idx": s, "seed": ns},
                           os.path.join(args.out, f"{name}_{ns}_s{s}.pt"))
                gtp = gt[:, PE].numpy()
                horiz = float(((gtp[-1] - gtp[0])[:2] ** 2).sum() ** 0.5)
                lat = float(gtp[-1, 1] - gtp[0, 1])
                valid = horiz >= 0.10 and abs(lat) >= 0.05
                sign = None
                if valid:
                    pl = float(pred[T - 1, PE][1] - gt[0, PE][1])
                    sign = ("L" if lat > 0 else "R", "L" if pl > 0 else "R", pl * (1 if lat > 0 else -1) > 0)
                fde_real = float(((pred[real - 1, PE] - gt[real - 1, PE]) ** 2).sum() ** 0.5)
                rows.append({"start": s, "real_frames": real, "valid": valid,
                             "gt_horiz": round(horiz, 4), "gt_lat": round(lat, 4),
                             "sign": sign,
                             # lat_valid: GT horizontal displacement clears the repo
                             # min_displacement gate (lateral error is only defined there)
                             "lat_valid": bool(m_full["heading_n_valid"] > 0),
                             "lat_err": float(m_full["lateral_err_m"]),
                             "fde": float(m_full["pelvis_pos_fde"]),
                             "fde_real": fde_real,
                             "tail_ade": float(m_tail["pelvis_pos_ade"])})
            tables[f"{name}_{ns}"] = rows
            nl = sum(1 for r in rows if r["sign"] and r["sign"][0] == "L")
            nr = sum(1 for r in rows if r["sign"] and r["sign"][0] == "R")
            tot = sum(1 for r in rows if r["sign"])
            hits_l = sum(1 for r in rows if r["sign"] and r["sign"][0] == "L" and r["sign"][2])
            hits_r = sum(1 for r in rows if r["sign"] and r["sign"][0] == "R" and r["sign"][2])
            assert hits_l + hits_r == sum(1 for r in rows if r["sign"] and r["sign"][2])
            # lateral error: mean over valid-horizontal windows only; NA when none
            lat_rows = [r["lat_err"] for r in rows if r["lat_valid"]]
            lat_txt = (f"{sum(lat_rows) / len(lat_rows):.3f}" if lat_rows else "NA") + f"(n={len(lat_rows)})"
            fde_txt = f"{sum(r['fde'] for r in rows) / len(rows):.3f}"
            fde_real_txt = f"{sum(r['fde_real'] for r in rows) / len(rows):.3f}"
            print(f"[{name} seed{ns}] L {hits_l}/{nl if nl else 'NA'}  R {hits_r}/{nr if nr else 'NA'}  "
                  f"total {hits_l + hits_r}/{tot if tot else 'NA'}  lat={lat_txt} "
                  f"fde={fde_txt} fde_real={fde_real_txt}")
        del model
    json.dump(tables, open(os.path.join(args.out, "per_window.json"), "w"), indent=1)
    print("GENEVAL-DONE ->", args.out)


if __name__ == "__main__":
    main()
