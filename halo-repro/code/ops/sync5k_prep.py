#!/usr/bin/env python3
"""Preparation of a dataset for the synchronous training job (inside the halo-npu container; 2026-12-03,
HALO-VLA转向执行单 sections 2-3). One process, once, before any rank starts, so that sixteen ranks never race
to extract the same frames or fit a normalizer each on its own:

  docker exec -w /data/halo/diag/vla2/sync5k/code/generator halo-npu /data/halo/envs/gen-venv/bin/python \
      /data/halo/ops/sync5k_prep.py CONFIG.yaml PREP_DIR [--episodes a,b,...]

Writes PREP_DIR/pool.json (the training episodes and every window of the pool in dataset order: (episode,
start_frame, cold_k), with a SHA-256 over them) and PREP_DIR/normalizer.pt (the motion normalizer fitted on the
training pool only, with the dataset's own recipe, every 10th window of the pool in order, as every arm of the
first batch had it). The frames of every training episode are extracted here when a file is missing. With
--episodes the pool is those episodes (they must be the dataset's own otherwise): the held-out rooms never
enter the pool or the normalizer. Nothing here decides anything about the model; the ranks check what they
open against these two files (scripts/train_sync.py).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/data/halo/diag/vla2/sync5k/code/generator")
sys.path.insert(0, "/data/halo/diag/vla2/sync5k/code/generator/scripts")

from configs.config import load_config  # noqa: E402
from data.dataset import MotionDataset  # noqa: E402
from data.sync_order import keys_sha  # noqa: E402
from data.transforms import MotionNormalizer, get_vlm_image_transform  # noqa: E402

import train as single  # noqa: E402  (normalizer_sha)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    config_path, out = sys.argv[1], sys.argv[2]
    episodes_arg = None
    if len(sys.argv) > 3 and sys.argv[3] == "--episodes":
        episodes_arg = sorted(int(x) for x in sys.argv[4].split(",") if x.strip())
    config = load_config(config_path)
    t0 = time.time()
    ds = MotionDataset(data_dir=config.data.data_dir, image_size=tuple(config.data.image_size),
                       trajectory_length=config.data.trajectory_length, transform=None,
                       normalize_motion=config.data.normalize_motion, cache_frames=config.data.cache_frames,
                       cache_dir=config.data.cache_dir, streaming=False, max_episodes=0,
                       prev_chunk_frames=config.model.prev_chunk_frames, cold_start_augment=config.data.cold_start_augment,
                       fit_normalizer=False, quat_sign_canon=config.data.quat_sign_canon, frames_mmap=config.data.frames_mmap)
    all_episodes = sorted({s[0] for s in ds.samples})
    episodes = episodes_arg if episodes_arg is not None else all_episodes
    ep_set = set(episodes)
    unknown = ep_set - set(all_episodes)
    if unknown:
        sys.exit(f"{len(unknown)} of the given episodes are not in the dataset, e.g. {sorted(unknown)[:3]}")
    keys = [tuple(int(v) for v in s) for s in ds.samples if s[0] in ep_set]

    # the normalizer: the dataset's recipe (MotionDataset._fit_normalizer), on the training pool only
    fit_keys = keys[::10]
    trajs = []
    for ep_idx, start_frame, cold_k in fit_keys:
        if ep_idx not in ds._parquet_cache:
            ds._parquet_cache[ep_idx] = ds._read_parquet(ds.local_dir / "data" / f"episode_{ep_idx:06d}.parquet")
        trajs.append(ds._extract_sample_trajectory(ds._parquet_cache[ep_idx], start_frame, cold_k).numpy())
    norm = MotionNormalizer()
    norm.fit(np.stack(trajs))
    norm.quat_sign_canon = bool(config.data.quat_sign_canon)
    nsha = single.normalizer_sha(norm)
    ds.set_normalizer(norm)

    # what the loader will make of the pool: real length of every window (short tail windows and cold starts)
    lengths = {}
    for ep_idx, start_frame, cold_k in keys:
        parquet = ds._parquet_cache.get(ep_idx) or ds._read_parquet(ds.local_dir / "data" / f"episode_{ep_idx:06d}.parquet")
        ds._parquet_cache[ep_idx] = parquet
        lengths[(ep_idx, start_frame, cold_k)] = int(ds._real_len(parquet, start_frame, cold_k))
    T, P = ds.trajectory_length, ds.prev_chunk_frames
    normal_len = [v for k, v in lengths.items() if k[2] < 0]        # windows that start at a frame of the episode
    cold_len = [v for k, v in lengths.items() if k[2] >= 0]         # the cold-start windows (start at frame 0)
    frames_dir = ds.local_dir / "frames" / "observation.images.fpv_cam"
    missing = [e for e in episodes if not (frames_dir / f"episode_{e:06d}.pt").is_file()]
    os.makedirs(out, exist_ok=True)
    pool = {
        "data_dir": config.data.data_dir, "config_path": config_path, "config_sha256": sha_file(config_path),
        "episodes": episodes, "n": len(keys), "keys": [list(k) for k in keys], "keys_sha256": keys_sha(keys),
        "pool_keys_sha256_convention": "sha256 of '\\n'.join('ep/start/cold') in dataset order",
        "dataset_episodes": len(all_episodes), "training_episodes": len(episodes),
        "left_out_of_pool": sorted(set(all_episodes) - ep_set),
        "trajectory_length": T, "prev_chunk_frames": P, "cold_start_augment": bool(ds.cold_start_augment),
        # real_len = leading real frames of a window; [real_len, T) repeat the last frame (tail, weight tail_loss_weight);
        # the first P frames are inpainted and never supervised
        "windows": {"normal": len(normal_len), "cold_start": len(cold_len),
                    "normal_with_tail": sum(1 for v in normal_len if v < T), "normal_tail_positions": int(sum(max(T - v, 0) for v in normal_len)),
                    "supervised_positions_normal": int(sum(max(v - P, 0) for v in normal_len)),
                    "supervised_positions_cold_start": int(sum(max(v - P, 0) for v in cold_len)),
                    "episode_frames_min": int(min(normal_len)), "episode_frames_max": int(max(normal_len))},
        "per_episode": {str(e): sum(1 for k in keys if k[0] == e) for e in episodes},
        "sources_sha256": sha_file(os.path.join(config.data.data_dir, "SOURCES.json"))
        if os.path.isfile(os.path.join(config.data.data_dir, "SOURCES.json")) else None,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    json.dump(pool, open(f"{out}/pool.json", "w"))
    torch.save({"state": norm.state_dict(), "sha256": nsha, "quat_sign_canon": bool(config.data.quat_sign_canon),
                "fit": "every 10th window of the pool in order (MotionDataset._fit_normalizer's recipe), training pool only",
                "fit_windows": len(fit_keys)}, f"{out}/normalizer.pt")
    summary = {k: v for k, v in pool.items() if k not in ("keys", "per_episode")}
    summary.update({"normalizer_sha256": nsha, "fit_windows": len(fit_keys), "frames_missing": len(missing),
                    "seconds": round(time.time() - t0, 1)})
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
