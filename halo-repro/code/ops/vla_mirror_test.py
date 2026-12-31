"""CPU checks of the on-the-fly mirroring and of memory-mapped frames against what is on disk (no card needed).

Run inside the halo-npu container with the generator tree to be checked first on PYTHONPATH, e.g.
  PYTHONPATH=/data/halo/diag/vla/staging/generator python /data/halo/ops/vla_mirror_test.py OUT_JSON

1. flags: the hash rule with R16's own tag reproduces R16's mask over its 428-position order.
2. targets: for every key R16 cached, a position mirrored by MirrorAugment carries the normalized
   R16 ``trajectory_mirrored`` of that key, bitwise.
3. images: the mirrored image is the stored frame flipped; how far that is from R16's mirrored render.
4. mmap: a dataset built with frames_mmap gives the same frames and windows as one that reads them into memory.
"""
import json
import os
import sys

import numpy as np
import torch

FX = "/data/halo/diag/r16_mirror_fx"
TRAIN = [10000, 11000, 11001]


def loaders(data_dir, mmap, cache):
    from data.dataset import create_data_loaders

    loader, _ = create_data_loaders(
        data_dir=data_dir, batch_size=16, train_split=0.9, image_size=(224, 224), trajectory_length=150, num_workers=0,
        pin_memory=False, normalize_motion=True, cache_frames=cache, distributed=False, streaming_chunk_size=0,
        max_episodes=0, prev_chunk_frames=15, cold_start_augment=True, train_episodes=TRAIN, val_episodes=[],
        frames_mmap=mmap,
    )
    return loader


def main():
    out_path = sys.argv[1]
    rep = {"python": sys.version.split()[0], "torch": torch.__version__, "generator_tree": os.path.dirname(__import__("data").__file__)}
    from data.mirror_augment import JOINT_NAMES, MirrorAugment, mirror_flags
    from configs.config import load_config

    cfg = load_config("/data/halo/diag/r20/cfg/h3_m_t0_s42.yaml")
    man16 = json.load(open(FX + "/manifest.json"))
    um = json.load(open("/data/halo/diag/r15_sw/manifest_uniform.json"))
    order = [tuple(int(x) for x in k) for k in um["ordered_keys"]]
    flags = mirror_flags(len(order), 42, "halo-r16-mirror")
    rep["flags"] = {"positions": len(order), "mirrored": int(sum(flags)), "equal_to_r16_mask": flags == list(man16["mask"])}
    v = np.load(FX + "/train_views.npz", allow_pickle=False)
    keys = [tuple(int(x) for x in k) for k in v["sample_keys"]]
    assert [k for f, k in zip(flags, order) if f] == keys, "R16's selected keys are not the flagged positions"

    def mapped_frame_files():
        with open("/proc/self/maps") as f:
            return len([l for l in f if "observation.images.fpv_cam" in l and l.rstrip().endswith(".pt")])

    ram = loaders(cfg.data.data_dir, False, True)
    base = ram.dataset
    assert list(base.dataset.info["features"]["action"]["names"]) == JOINT_NAMES
    local = {tuple(int(x) for x in base.dataset.samples[i]): n for n, i in enumerate(base.indices)}
    aug = MirrorAugment(base, [1 if tuple(int(x) for x in base.dataset.samples[i]) in set(keys) else 0 for i in base.indices])
    norm = base.dataset.get_normalizer()
    exact, img_cache, n = 0, [], 0
    for row, key in enumerate(keys):
        s = aug[local[key]]
        want = norm.normalize(torch.from_numpy(np.array(v["trajectory_mirrored"][row])))
        exact += int(torch.equal(s["trajectory"], want))
        plain = base[local[key]]
        img_cache.append(float(np.abs(s["rgb"].numpy().transpose(1, 2, 0) * 255 - v["rgb_mirrored"][int(v["sample_to_view"][row])].transpose(1, 2, 0).astype(np.float32)).mean()))
        n += int(torch.equal(s["rgb"], plain["rgb"].flip(-1)))
    rep["targets"] = {"keys": len(keys), "mirrored_position_equals_normalized_r16_target": exact, "positions_consumed": aug.mirrored}
    rep["images"] = {"views": len(keys), "mirrored_is_the_flipped_frame": n, "mean_abs_to_r16_mirrored_render_uint8": round(float(np.mean(img_cache)), 3)}
    assert exact == len(keys) and n == len(keys), (exact, n)

    mapped_before = mapped_frame_files()
    mm = loaders(cfg.data.data_dir, True, True)
    same_rgb = same_traj = 0
    for i in range(0, len(base), 7):
        a, b = base[i], mm.dataset[i]
        same_rgb += int(torch.equal(a["rgb"], b["rgb"]))
        same_traj += int(torch.equal(a["trajectory"], b["trajectory"]))
        assert a["real_len"] == b["real_len"] and a["frame_idx"] == b["frame_idx"]
    checked = len(range(0, len(base), 7))
    def mapped_frame_files():
        with open("/proc/self/maps") as f:
            return len([l for l in f if "observation.images.fpv_cam" in l and l.rstrip().endswith(".pt")])

    rep["mmap"] = {"positions_checked": checked, "rgb_equal": same_rgb, "trajectory_equal": same_traj,
                   "frame_files_mapped_before": mapped_before, "frame_files_mapped_after": mapped_frame_files()}
    assert same_rgb == checked and same_traj == checked and mapped_frame_files() >= 3 and mapped_before == 0
    json.dump(rep, open(out_path, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("VLA-MIRROR-TEST-OK ->", out_path)


if __name__ == "__main__":
    main()
