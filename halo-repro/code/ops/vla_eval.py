"""VLA evaluator (one NPU card per invocation): new weights on the frozen validation sources of R22.

Same entry and numerics as ops/r22_eval.py (the 15-step model.predict path with the registered noise, one lossless
file per prediction, the same file names, so ops/r22_report.py reads the output). Two differences, both for weights
trained on more than the three old sources: the normalizer is no longer assumed to be the train3 one but checked
against the weight's own run record, and the quaternion sign convention the checkpoint carries is recorded.

  python /data/halo/ops/vla_eval.py --manifest /data/halo/diag/r22/manifest.json --manifest /data/halo/diag/r22/manifest_b2.json \
      --weights NAME=PATH [NAME=PATH ...] --out OUT_DIR [--device npu:0] [--sources ID ...] [--no-references]
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, "/data/halo/ops")
from r22_eval import CODE, P, T, CachedVLM, noise_for, normalizer_sha, sha256_file  # noqa: E402

sys.path.insert(0, "/data/halo/halo-repo/generator")
import torch  # noqa: E402

from configs.config import load_config  # noqa: E402
from data.dataset import MotionDataset  # noqa: E402
from scripts.eval_openloop import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--config", default="/data/halo/ops/eq3t.yaml")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--sources", nargs="*", type=int, default=None)
    ap.add_argument("--no-references", action="store_true", help="leave out the manifests' reference sources (the dev source)")
    a = ap.parse_args()
    t0 = time.time()
    sources, seeds = {}, None
    for path in a.manifest:
        man = json.load(open(path))
        body = {k: v for k, v in man.items() if k != "sha256"}
        assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == man["sha256"], f"manifest edited: {path}"
        seeds = seeds or man["seeds"]
        for s in man["sources"] + ([] if a.no_references else man["reference_sources"]):
            sources.setdefault(s["episode_id"], s)
    order = sorted(sources)
    sources = [sources[e] for e in order if a.sources is None or e in a.sources]
    assert sources, "no source selected"
    weights = []
    for w in a.weights:
        name, path = w.split("=", 1)
        ck_dir = path[: -len("final_model.pt")] if path.endswith("final_model.pt") else os.path.dirname(path) + "/"
        rec = json.load(open(ck_dir + "run_record.json"))
        weights.append({"name": name, "path": path, "sha256": sha256_file(path), "run_record": ck_dir + "run_record.json",
                        "normalizer_sha256": rec["normalizer_sha256"], "quat_sign_canon": bool(rec.get("quat_sign_canon", False))})
    os.makedirs(a.out, exist_ok=True)
    pre = {"manifests": a.manifest, "device": a.device, "code_sha": {c: sha256_file(c) for c in list(CODE) + ["/data/halo/ops/vla_eval.py", "/data/halo/halo-repo/generator/data/transforms.py"]},
           "config_sha": sha256_file(a.config), "weights": {w["name"]: w["sha256"] for w in weights},
           "sources": {str(s["episode_id"]): s["parquet_sha256"] for s in sources}, "seeds": seeds, "T": T, "P": P}
    json.dump(pre, open(f"{a.out}/preflight_{weights[0]['name']}.json", "w"), indent=1)
    cfg = load_config(a.config)
    datasets = {s["episode_id"]: MotionDataset(data_dir=s["dataset_dir"], image_size=cfg.data.image_size, trajectory_length=T,
                                               cache_frames=True, frames_mmap=True) for s in sources}
    n_pred = 0
    for w in weights:
        assert sha256_file(w["path"]) == w["sha256"], f"{w['name']}: checkpoint changed"
        model = load_model(w["path"], cfg, a.device)
        norm = model.normalizer
        nsha = normalizer_sha(norm)
        if nsha != w["normalizer_sha256"]:
            sys.exit(f"{w['name']}: checkpoint normalizer {nsha} is not the run record's {w['normalizer_sha256']}")
        canon = bool(getattr(norm, "quat_sign_canon", False))
        if canon != w["quat_sign_canon"]:
            sys.exit(f"{w['name']}: checkpoint sign convention {canon} differs from the run record's {w['quat_sign_canon']}")
        model.vlm_encoder = CachedVLM(model.vlm_encoder)
        mu = torch.tensor(norm.pelvis_pos_mean).reshape(3).clone()
        sigma = torch.tensor(norm.pelvis_pos_std).reshape(3).clone()
        t1, k = time.time(), 0
        for s in sources:
            ep, ds = s["episode_id"], datasets[s["episode_id"]]
            language = ds[s["starts"][0]]["language"]
            d = f"{a.out}/{w['name']}/{ep}"
            os.makedirs(d, exist_ok=True)
            for row in s["windows"]:
                st = row["start"]
                sample = ds[st]
                rgb, gt = sample["rgb"], sample["trajectory"]
                assert int(sample["episode_idx"]) == ep and int(sample["frame_idx"]) == st
                real = min(T, s["L"] - st)
                assert real == row["real"], (ep, st)
                g = gt[real - 1, 29:32]
                assert abs(float(g[0]) - row["gt_fwd"]) < 5e-4 and abs(float(g[1]) - row["gt_lat"]) < 5e-4, (ep, st)
                model.vlm_encoder.key = f"{ep}_{st}"
                prev = norm.normalize(gt[:P].clone()).unsqueeze(0).to(a.device)
                rgb_b = rgb.unsqueeze(0).to(a.device)
                for ns in seeds:
                    noise = noise_for(ns, st, ep)
                    pred = model.predict(rgb_b, language, initial_noise=noise.clone(), prev_chunk=prev).squeeze(0).cpu()
                    torch.save({"pred": pred, "gt": gt, "noise": noise, "episode_idx": ep, "frame_idx": st, "seed": ns, "real": real,
                                "weight": w["name"], "pelvis_mean": mu, "pelvis_std": sigma, "weight_sha256": w["sha256"],
                                "normalizer_sha256": nsha, "quat_sign_canon": canon}, f"{d}/natural__{w['name']}__{ns}__s{st}.pt")
                    k += 1
            print(f"[{w['name']}] ep{ep} done ({time.time() - t1:.0f}s, {k} predictions)", flush=True)
        open(f"{a.out}/{w['name']}/DONE", "w").write(json.dumps({"predictions": k, "seconds": time.time() - t1, "sources": [s["episode_id"] for s in sources]}))
        n_pred += k
        del model
    print(f"VLA-EVAL-OK weights={[w['name'] for w in weights]} sources={len(sources)} predictions={n_pred} seconds={time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
