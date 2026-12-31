"""Per-episode check of one rendered room (inside the halo-npu container): the trajectory length, the rendered frame count
(meta), the decoded frames of the final fpv_cam video, the parquet rows, the cached frame tensor, and the loader's own
last-frame sample of the episode; plus whether the placement fell back to the static spawn (a line of render.log).

  PYTHONPATH=<generator> python /data/halo/ops/vla2_check.py DATASET_DIR MOTION_ROOT GID [GID ...]

Writes DATASET_DIR/../logs/check.json and prints one line per episode. Exit status 1 when an episode is not fully
readable; a fallback is reported (FALLBACK) but is not an error.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/data/halo/halo-repo/generator")
from data.dataset import MotionDataset, read_episode_parquet  # noqa: E402
from data.traj_extract import JOINT_KEY  # noqa: E402


def main():
    ds_dir, ep_root, gids = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"), [int(g) for g in sys.argv[3:]]
    out_root = os.path.dirname(ds_dir)
    fallback = set()
    render_log = os.path.join(out_root, "logs", "render.log")
    if os.path.isfile(render_log):
        for line in open(render_log, errors="replace"):
            if "no path-free placement" in line and "episode_" in line:
                try:
                    fallback.add(int(line.split("episode_")[1].split(":")[0]))
                except (IndexError, ValueError):
                    pass
    ds = MotionDataset(data_dir=ds_dir, image_size=[224, 224], trajectory_length=150, cache_frames=True)   # extracts missing frame tensors
    pos = {tuple(int(v) for v in s): i for i, s in enumerate(ds.samples)}
    rows, bad = [], 0
    for g in gids:
        e = f"episode_{g:06d}"
        r = {"gid": g, "fallback": g in fallback}
        try:
            r["traj"] = int(np.load(f"{ep_root}/episode_{g}/g1_qpos.npy").shape[0])
            mp = os.path.join(out_root, "episodes", f"episode_{g}", "meta.json")
            meta = json.load(open(mp)) if os.path.isfile(mp) else {}
            r["meta"] = meta.get("n_frames", meta.get("num_frames"))
            cap = cv2.VideoCapture(os.path.join(ds_dir, "videos", "observation.images.fpv_cam", f"{e}.mp4"))
            r["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 2)
            n = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                n += 1
            cap.release()
            r["video"] = n
            r["parquet"] = len(read_episode_parquet(os.path.join(ds_dir, "data", f"{e}.parquet"))[JOINT_KEY])
            r["cache"] = int(torch.load(os.path.join(ds_dir, "frames", "observation.images.fpv_cam", f"{e}.pt"), map_location="cpu",
                                        weights_only=True, mmap=True).shape[0])
            s = ds[pos[(g, r["traj"] - 1, -1)]]                     # the loader's own sample at the last trajectory frame
            r["last_rgb"] = list(s["rgb"].shape)
            r["ok"] = (r["video"] == r["parquet"] == r["cache"] == r["traj"]) and (r["meta"] in (None, r["traj"])) and r["last_rgb"] == [3, 224, 224]
        except Exception as ex:                                     # a missing piece is exactly what this check is for
            r["ok"], r["error"] = False, repr(ex)[:160]
        bad += not r["ok"]
        rows.append(r)
        tag = "ok" if r["ok"] else "MISMATCH"
        if r["fallback"]:
            tag += " FALLBACK"
        print(f"{e}: {tag} traj={r.get('traj')} meta={r.get('meta')} video={r.get('video')} parquet={r.get('parquet')} cache={r.get('cache')}"
              f" fps={r.get('fps')} {r.get('error', '')}")
    json.dump(rows, open(os.path.join(out_root, "logs", "check.json"), "w"), indent=1)
    nfb = sum(r["fallback"] for r in rows)
    print(f"CHECK episodes={len(rows)} unreadable={bad} fallback={nfb}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
