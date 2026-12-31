"""R16 paired mirror-augmentation views (frozen inputs, CPU-verified before any run).

Inputs (NPU-A ``/data/halo/diag/r16_mirror_fx``), produced and verified by the reviewer:
  manifest.json    one selection byte per sample of the R15 uniform order, archive
                   SHA-256 per role, provenance
  train_views.npz  214 selected keys; per key a nominal and a mirrored [150,36] target in
                   PHYSICAL units (before the train3 normalizer); 201 distinct start
                   frames with a nominal and a mirrored uint8 CHW 224x224 image
  dev_views.npz    two dev keys (ep9001 @ 116 and 145), same layout

Selection rule (pre-registered): per batch i of the R15 uniform order, the lowest bit of
the first byte of SHA256("halo-r16-mirror/42/{i}") picks the position that reads the new
cache; the other position goes through the original loader. The rule depends on the
update index only, never on a direction label.

Both arms consume the SAME 428 keys in the SAME order:
  nominal   flagged position -> (rgb_nominal, trajectory_nominal)
  mirrored  flagged position -> (rgb_mirrored, trajectory_mirrored)
Unflagged positions are the original loader sample in both arms.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ARMS = ("nominal", "mirrored")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mask_rule(n_batches: int, seed: int = 42) -> list:
    """Selected position (0 or 1) of every batch, from the pre-registered hash rule."""
    return [hashlib.sha256(f"halo-r16-mirror/{seed}/{i}".encode("ascii")).digest()[0] & 1
            for i in range(n_batches)]


def load_views(root, uniform_manifest) -> Dict[str, Any]:
    """Load and fingerprint-check the frozen inputs; re-derive the mask from its rule."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for role, rec in manifest["roles"].items():
        got = sha256_file(root / rec["file"])
        if got != rec["archive_sha256"]:
            raise AssertionError(f"{role} archive sha256 mismatch: {got} != {rec['archive_sha256']}")
    flags = bytes(manifest["mask"])
    if hashlib.sha256(flags).hexdigest() != manifest["mask_sha256"]:
        raise AssertionError("mask sha256 mismatch")
    seed = int(manifest["seed"])

    def load(name):
        with np.load(root / f"{name}_views.npz", allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    out = {"root": str(root), "manifest": manifest, "train": load("train"), "dev": load("dev")}
    tr = out["train"]

    # the underlying sample order: the frozen R15 uniform list
    um = json.loads(Path(uniform_manifest).read_text())
    order = [tuple(int(x) for x in k) for k in um["ordered_keys"]]
    blob = json.dumps([list(k) for k in order], separators=(",", ":")).encode()
    if hashlib.sha256(blob).hexdigest() != manifest["uniform_order_sha256"]:
        raise AssertionError("uniform order does not match the frozen uniform_order_sha256")
    if len(order) != len(flags) or len(order) % 2:
        raise AssertionError((len(order), len(flags)))

    # exactly one selected position per batch, and it is the one the hash rule picks
    bits = mask_rule(len(order) // 2, seed)
    from_rule = bytes(1 if b == bits[i] else 0 for i in range(len(order) // 2) for b in (0, 1))
    if from_rule != flags:
        raise AssertionError("mask differs from the pre-registered hash rule")
    if [k for k, f in zip(order, flags) if f] != [tuple(int(x) for x in k) for k in tr["sample_keys"]]:
        raise AssertionError("selected keys differ between the uniform order and the cache")
    out["order"], out["flags"] = order, list(flags)
    return out


class R16Replay(Dataset):
    """Index i -> the i-th sample of the R15 uniform order, flagged positions from the cache."""

    def __init__(self, base_subset, views: Dict[str, Any], view: str):
        if view not in ARMS:
            raise ValueError(f"view must be one of {ARMS}, got {view!r}")
        self.base = base_subset
        self.ds = base_subset.dataset
        self.views = views
        self.view = view
        self.order = views["order"]
        self.flags = views["flags"]
        tr = views["train"]
        self.local = {tuple(int(x) for x in self.ds.samples[g]): i for i, g in enumerate(base_subset.indices)}
        self.row_for = {tuple(int(x) for x in k): i for i, k in enumerate(tr["sample_keys"])}
        self.normalizer = self.ds.get_normalizer()
        if self.normalizer is None:
            raise AssertionError("train3 normalizer missing (normalize_motion must be on)")
        self.cache_hits = 0

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        key = self.order[i]
        sample = self.base[self.local[key]]
        if not self.flags[i]:
            return sample
        tr = self.views["train"]
        k = self.row_for[key]
        v = int(tr["sample_to_view"][k])
        nominal = torch.from_numpy(np.array(tr["trajectory_nominal"][k]))
        if not torch.equal(sample["trajectory"], self.normalizer.normalize(nominal)):
            raise AssertionError(f"cache nominal target != loader target at {key}")
        sample = dict(sample)
        sample["trajectory"] = self.normalizer.normalize(
            torch.from_numpy(np.array(tr[f"trajectory_{self.view}"][k])))
        sample["rgb"] = self.ds.transform(
            torch.from_numpy(np.array(tr[f"rgb_{self.view}"][v])).float() / 255.0)
        self.cache_hits += 1
        return sample


def make_r16_loader(train_loader, root, view, uniform_manifest, pin_memory=False,
                    batch_size: int = 2) -> Dict[str, Any]:
    """Replace the shuffled loader by the fixed R16 order; returns the loader and its provenance.

    ``batch_size`` only groups consecutive positions of that order (2 = the original pairs, one
    flagged position each); which positions take the cached view does not depend on it.
    """
    from .dataset import _RecordingBatchSampler

    views = load_views(root, uniform_manifest)
    replay = R16Replay(train_loader.dataset, views, view)
    n = len(replay.order)
    batches = [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
    loader = DataLoader(
        replay,
        batch_sampler=_RecordingBatchSampler(batches),
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=train_loader.collate_fn,
    )
    m = views["manifest"]
    prov = {
        "root": views["root"], "view": view,
        "views_manifest_sha256": sha256_file(Path(root) / "manifest.json"),
        "mask_sha256": m["mask_sha256"], "mask_from_hash_rule": True,
        "uniform_order_sha256": m["uniform_order_sha256"],
        "train_archive_sha256": m["roles"]["train"]["archive_sha256"],
        "selected_positions": int(sum(views["flags"])), "positions": n, "batch_size": batch_size, "batches": len(batches),
        "selected_keys": [list(k) for k, f in zip(views["order"], views["flags"]) if f],
    }
    return {"loader": loader, "replay": replay, "order": views["order"], "prov": prov}


def dev_mirrored_sample(views: Dict[str, Any], row: int, language: str) -> Dict[str, Any]:
    """The mirrored dev view as a geneval-style sample: rgb float [0,1], target in PHYSICAL units."""
    dv = views["dev"]
    ep, start, _ = (int(x) for x in dv["sample_keys"][row])
    v = int(dv["sample_to_view"][row])
    return {
        "rgb": torch.from_numpy(np.array(dv["rgb_mirrored"][v])).float() / 255.0,
        "language": language,
        "trajectory": torch.from_numpy(np.array(dv["trajectory_mirrored"][row])),
        "episode_idx": ep, "frame_idx": start,
    }
