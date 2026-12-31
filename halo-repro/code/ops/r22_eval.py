"""R22 evaluator: every frozen weight on every source of the frozen manifest, in one pass.

Reads only the manifest (ops/r22_manifest.py): sources with their registered windows, weights with
their SHA-256, the 24 registered sampling seeds. For each (weight, source, start, seed):
  image = the formal dataset sample at the start frame; target = its [150, 36] trajectory (physical
  units); prefix = the first 15 GT frames (normalized); noise = the registered tensor
  1_000_003*seed + 1009*start + episode_id; prediction = the normal 15-step model.predict path.
All weights share one noise tensor per (source, start, seed). One lossless file per prediction.
A pre-flight record (code, manifest and weight fingerprints) is written before any model is opened,
and a weight whose file no longer has its manifest SHA is refused.

  --check-archived DIR   verification mode on an already observed source: compare each prediction
                         with the archived tensor DIR/natural__<weight>__<seed>__s<start>.pt and
                         write nothing. Run this once on the old dev source before new sources.
  --weights, --sources   restrict the run; several shards (one card each) may write into the same
                         --out at the same time, every shard into its own weight / episode folders.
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
        "/data/halo/halo-repo/generator/data/traj_extract.py", "/data/halo/ops/r22_eval.py")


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
    ap.add_argument("--weights", nargs="*", default=None, help="weight names (default: every weight of the manifest)")
    ap.add_argument("--sources", nargs="*", type=int, default=None, help="episode ids (default: every new source)")
    ap.add_argument("--include-references", action="store_true", help="also run the manifest's reference sources")
    ap.add_argument("--check-archived", default=None, help="verification mode: directory of archived predictions")
    ap.add_argument("--check-weight", default="h3_m_t0_s42")
    a = ap.parse_args()
    t0 = time.time()
    man = json.load(open(a.manifest))
    body = {k: v for k, v in man.items() if k != "sha256"}
    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == man["sha256"], "manifest edited"
    seeds = man["seeds"]
    sources = [s for s in man["sources"] if a.sources is None or s["episode_id"] in a.sources]
    if a.include_references:
        sources += [s for s in man["reference_sources"] if a.sources is None or s["episode_id"] in a.sources]
    assert sources, "no source selected"
    weights = [w for w in man["weights"] if a.weights is None or w["name"] in a.weights]
    assert weights, "no weight selected"
    if a.check_archived:
        weights = [w for w in weights if w["name"] == a.check_weight]
    os.makedirs(a.out, exist_ok=True)
    pre = {"manifest": a.manifest, "manifest_sha256": man["sha256"], "device": a.device,
           "code_sha": {c: sha256_file(c) for c in CODE}, "config_sha": sha256_file(a.config),
           "weights": {w["name"]: w["sha256"] for w in weights},
           "sources": {str(s["episode_id"]): s["parquet_sha256"] for s in sources}, "seeds": seeds,
           "check_archived": a.check_archived, "T": T, "P": P}
    tag = "check" if a.check_archived else "run"
    slug = f"{weights[0]['name']}{'x%d' % len(weights) if len(weights) > 1 else ''}_{sources[0]['episode_id']}-{sources[-1]['episode_id']}"
    json.dump(pre, open(f"{a.out}/preflight_{tag}_{slug}.json", "w"), indent=1)      # one per invocation: shards run in parallel

    cfg = load_config(a.config)
    datasets = {}
    for s in sources:
        datasets[s["episode_id"]] = MotionDataset(data_dir=s["dataset_dir"], image_size=cfg.data.image_size,
                                                  trajectory_length=T, cache_frames=True)
    for w in weights:
        assert sha256_file(w["path"]) == w["sha256"], f"{w['name']}: checkpoint changed"
        model = load_model(w["path"], cfg, a.device)
        if model.normalizer is None:
            sys.exit(f"{w['name']}: no normalizer in the checkpoint")
        nsha = normalizer_sha(model.normalizer)
        if nsha != NORM_SHA:
            sys.exit(f"{w['name']}: normalizer {nsha} is not the training-source one")
        model.vlm_encoder = CachedVLM(model.vlm_encoder)
        norm = model.normalizer
        # the denormalize path of the normalizer is torch.tensor(<float32 array>)
        mu, sigma = torch.tensor(norm.pelvis_pos_mean).reshape(3).clone(), torch.tensor(norm.pelvis_pos_std).reshape(3).clone()
        t1, n_pred = time.time(), 0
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
                           "real": real, "weight": w["name"], "pelvis_mean": mu, "pelvis_std": sigma}
                    if a.check_archived:
                        old = torch.load(f"{a.check_archived}/natural__{w['name']}__{ns}__s{st}.pt", weights_only=False)
                        same = torch.equal(old["pred"], pred) and torch.equal(old["gt"], gt) and torch.equal(old["noise"], noise)
                        maxdiff = float((old["pred"] - pred).abs().max())
                        print(f"[check] {w['name']} ep{ep} start {st} seed {ns}: archived == new: {same} (max |diff| {maxdiff:.3e})",
                              flush=True)
                        if not same:
                            sys.exit("verification failed: the entry does not reproduce the archived prediction")
                    else:
                        torch.save(rec, f"{d}/natural__{w['name']}__{ns}__s{st}.pt")
                    n_pred += 1
            print(f"[{w['name']}] ep{ep} done ({time.time() - t1:.0f}s, {n_pred} predictions)", flush=True)
        if not a.check_archived:
            open(f"{a.out}/{w['name']}/DONE", "w").write(json.dumps({"predictions": n_pred, "seconds": time.time() - t1}))
        del model
    print(f"R22-EVAL-{tag.upper()}-OK weights={len(weights)} sources={len(sources)} predictions={n_pred} seconds={time.time() - t0:.0f}",
          flush=True)


if __name__ == "__main__":
    main()
