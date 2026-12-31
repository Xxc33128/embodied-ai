"""R25 evaluator (one NPU card per invocation): the arms of the frozen manifest on its four sources.

Same entry and numerics as ops/r22_eval.py: per (weight, source, start, sampling seed) the image is the formal
dataset sample at the start frame, the prefix is the first 15 GT frames through the checkpoint's own normalizer
(so a canonical-representation arm sees the causal sign convention of its training, an original arm the raw GT),
the noise is the registered tensor 1_000_003*seed + 1009*start + episode_id, the prediction the 15-step
model.predict path, kept raw (not unit-normalized). One lossless file per prediction.

  --check-archived DIR   an original-representation arm on the dev source against the archived weight of its seed,
                         file by file: DIR is that weight's evaluation directory,
                         DIR/natural__h3_m_t0_sSEED__SEED__sSTART.pt (the R20 / R21 dev evaluation); writes
                         <out>/<arm>/check_summary.json only
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, "/data/halo/halo-repo/generator")

import torch

from configs.config import load_config
from data.dataset import MotionDataset
from scripts.eval_openloop import load_model

T, P = 150, 15
NORM_SHA = "b44304c2bc42fa95cead68426fe8611039bcaf42f93e0ed6b258f14c33d2bf53"
CODE = ("/data/halo/halo-repo/generator/models/motion_generator.py", "/data/halo/halo-repo/generator/data/dataset.py",
        "/data/halo/halo-repo/generator/data/traj_extract.py", "/data/halo/halo-repo/generator/data/transforms.py",
        "/data/halo/ops/r25_eval.py")


def noise_for(seed, start, episode_id):
    g = torch.Generator(device="cpu").manual_seed(1_000_003 * seed + 1009 * start + episode_id)
    return torch.randn(1, T, 36, generator=g)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normalizer_sha(norm):
    import numpy as np
    h = hashlib.sha256()
    for name in ("joint_mean", "joint_std", "pelvis_pos_mean", "pelvis_pos_std"):
        h.update(name.encode())
        h.update(np.ascontiguousarray(getattr(norm, name), dtype=np.float32).tobytes())
    return h.hexdigest()


class CachedVLM(torch.nn.Module):
    """vlm_encoder stand-in (same parameters): one forward per image, later calls get copies of it."""

    def __init__(self, enc):
        super().__init__()
        self.enc, self.cache, self.key = enc, {}, None
        self.eval()

    def forward(self, rgb, language):
        if self.key is None:
            return self.enc(rgb, language)
        if self.key not in self.cache:
            self.cache[self.key] = tuple(x.detach().clone() for x in self.enc(rgb, language))
        return tuple(x.clone() for x in self.cache[self.key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--config", default="/data/halo/ops/eq3t.yaml")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--sources", nargs="*", type=int, default=None)
    ap.add_argument("--check-archived", default=None)
    a = ap.parse_args()
    t0 = time.time()
    man = json.load(open(a.manifest))
    body = {k: v for k, v in man.items() if k != "sha256"}
    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == man["sha256"], "manifest edited"
    seeds = man["seeds"]
    sources = [s for s in man["sources"] if a.sources is None or s["episode_id"] in a.sources]
    weights = [w for w in man["weights"] if w["name"] in a.weights]
    assert sources and weights and len(weights) == len(a.weights), "unknown weight or no source"
    if a.check_archived:
        assert all(w["group"] == "original" for w in weights) and [s["episode_id"] for s in sources] == [9001], "archived check: original arms on the dev source"
    os.makedirs(a.out, exist_ok=True)
    pre = {"manifest": a.manifest, "manifest_sha256": man["sha256"], "device": a.device,
           "code_sha": {c: sha256_file(c) for c in CODE}, "config_sha": sha256_file(a.config),
           "weights": {w["name"]: sha256_file(w["path"]) for w in weights},
           "sources": {str(s["episode_id"]): s["parquet_sha256"] for s in sources}, "seeds": seeds,
           "check_archived": a.check_archived, "T": T, "P": P}
    tag = "check" if a.check_archived else "run"
    json.dump(pre, open(f"{a.out}/preflight_{tag}_{weights[0]['name']}.json", "w"), indent=1)

    cfg = load_config(a.config)
    datasets = {}
    for s in sources:
        datasets[s["episode_id"]] = MotionDataset(data_dir=s["dataset_dir"], image_size=cfg.data.image_size,
                                                  trajectory_length=T, cache_frames=True)
    for w in weights:
        digest = sha256_file(w["path"])
        sha_file = w["path"][:-len("final_model.pt")] + "final_model.sha256"
        frozen = open(sha_file).read().strip() if os.path.exists(sha_file) else str(w.get("sha256", ""))
        if digest != frozen:
            sys.exit(f"{w['name']}: checkpoint {digest} is not the frozen {frozen}")
        model = load_model(w["path"], cfg, a.device)
        if model.normalizer is None:
            sys.exit(f"{w['name']}: no normalizer in the checkpoint")
        nsha = normalizer_sha(model.normalizer)
        if nsha != NORM_SHA:
            sys.exit(f"{w['name']}: normalizer {nsha} is not the training-source one")
        canon = bool(getattr(model.normalizer, "quat_sign_canon", False))
        if canon != (w["group"] == "canonical") or canon != bool(w["quat_sign_canon"]):
            sys.exit(f"{w['name']}: the checkpoint's quaternion sign convention {canon} does not match the manifest")
        model.vlm_encoder = CachedVLM(model.vlm_encoder)
        norm = model.normalizer
        mu, sigma = torch.tensor(norm.pelvis_pos_mean).reshape(3).clone(), torch.tensor(norm.pelvis_pos_std).reshape(3).clone()
        t1, n_pred = time.time(), 0
        chk = None
        if a.check_archived:
            arc = man["archived"][str(w["training_seed"])]
            chk = {"arm": w["name"], "archived": arc["name"], "archived_sha256": arc["sha256"], "dir": a.check_archived, "files": 0,
                   "bitwise_equal": 0, "noise_equal": 0, "gt_equal": 0, "max_abs_diff_pred": 0.0, "unequal": []}
        for s in sources:
            ep, ds = s["episode_id"], datasets[s["episode_id"]]
            language = ds[s["starts"][0]]["language"]
            d = f"{a.out}/{w['name']}/{ep}"
            if not a.check_archived:
                os.makedirs(d, exist_ok=True)
            for row in s["windows"]:
                st = row["start"]
                sample = ds[st]
                rgb, gt = sample["rgb"], sample["trajectory"]
                assert int(sample["episode_idx"]) == ep and int(sample["frame_idx"]) == st
                real = min(T, s["L"] - st)
                assert real == row["real"]
                g = gt[real - 1, 29:32]
                assert abs(float(g[0]) - row["gt_fwd"]) < 5e-4 and abs(float(g[1]) - row["gt_lat"]) < 5e-4, (ep, st)
                model.vlm_encoder.key = f"{ep}_{st}"
                prev = norm.normalize(gt[:P].clone()).unsqueeze(0).to(a.device)
                rgb_b = rgb.unsqueeze(0).to(a.device)
                for ns in seeds:
                    noise = noise_for(ns, st, ep)
                    pred = model.predict(rgb_b, language, initial_noise=noise.clone(), prev_chunk=prev).squeeze(0).cpu()
                    rec = {"pred": pred, "gt": gt, "noise": noise, "episode_idx": ep, "frame_idx": st, "seed": ns,
                           "real": real, "weight": w["name"], "pelvis_mean": mu, "pelvis_std": sigma,
                           "weight_sha256": digest, "quat_sign_canon": canon}
                    if chk is not None:
                        old = torch.load(f"{chk['dir']}/natural__{chk['archived']}__{ns}__s{st}.pt", weights_only=False)
                        diff = float((old["pred"] - pred).abs().max())
                        same = torch.equal(old["pred"], pred)
                        chk["files"] += 1
                        chk["bitwise_equal"] += int(same)
                        chk["noise_equal"] += int(torch.equal(old["noise"], noise))
                        chk["gt_equal"] += int(torch.equal(old["gt"], gt))
                        chk["max_abs_diff_pred"] = max(chk["max_abs_diff_pred"], diff)
                        if not same:
                            chk["unequal"].append({"seed": ns, "start": st, "max_abs_diff": diff})
                    else:
                        torch.save(rec, f"{d}/natural__{w['name']}__{ns}__s{st}.pt")
                    n_pred += 1
            print(f"[{w['name']}] ep{ep} done ({time.time() - t1:.0f}s, {n_pred} predictions)", flush=True)
        if chk is not None:
            os.makedirs(f"{a.out}/{w['name']}", exist_ok=True)
            chk["all_bitwise_equal"] = chk["bitwise_equal"] == chk["files"] == len(sources[0]["windows"]) * len(seeds)
            chk["seconds"] = time.time() - t1
            json.dump(chk, open(f"{a.out}/{w['name']}/check_summary.json", "w"), indent=1)
            print(f"[check] {w['name']} vs {chk['archived']}: {chk['bitwise_equal']}/{chk['files']} bitwise equal, "
                  f"max |diff| {chk['max_abs_diff_pred']:.3e}", flush=True)
        else:
            open(f"{a.out}/{w['name']}/DONE", "w").write(json.dumps({"predictions": n_pred, "seconds": time.time() - t1}))
        del model
    print(f"R25-EVAL-{tag.upper()}-OK weights={[w['name'] for w in weights]} sources={len(sources)} predictions={n_pred} "
          f"seconds={time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
