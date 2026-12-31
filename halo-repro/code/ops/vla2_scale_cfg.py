"""VLA data-scale wave on the re-render, staged: configs (inside the halo-npu container).

  docker exec -w /data/halo/halo-repo/generator halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/vla2_scale_cfg.py

Each config is the R22 recipe of ops/r25_cfg.py with the same changes as ops/vla_scale_cfg.py of 2026-12-02, all
decided before any arm starts: the merged dataset directory of its data size, frames memory-mapped, the canonical
quaternion sign convention, a fixed budget of 16,200 updates (the epoch cap at 400, so the budget, not the cap, ends
every arm) and no epoch checkpoints. The sizes nest by room order (ops/vla2_staged_subsets.py: the first 3 clips,
the first 100, the first 1,000, the first 5,000). A size whose dataset does not exist yet is skipped, so this runs
again as each staged set arrives; entries of configs.json that exist already are kept.
Sixteen seeds per size:  vla_d{3,100,1000,5000}_s{42..57}   (NPU-A 42-47 and 54-55, the second host 48-53 and 56-57)
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, "/data/halo/halo-repo/generator")

from configs.config import load_config  # noqa: E402

OUT = "/data/halo/diag/vla2/farm5k/stage"
BASE = "/data/halo/diag/r20/cfg/h3_m_t0_s42.yaml"
SIZES = (3, 100, 1000, 5000)
SEEDS = tuple(range(42, 74))   # 12-03 09:50: seeds 58-65 added as well (twenty-four per size: the cards are free between the stages, and the
# standing rule is spare compute into more seeds; NPU-A 58-61, the second host 62-65). 14:10: seeds 66-73 added, the user asking for full
# cards (2026-12-03): NPU-A 66-69, the second host 70-73; thirty-two seeds per size. 12-03: seeds 48-53 added for the eight cards of the second NPU host and 54-57 for the four cards each host had
# left free by the staged launches (the standing rule: spare compute goes into more seeds); NPU-A 42-47 and 54-55, the second host 48-53 and 56-57
UPDATES = 16200


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(f"{OUT}/cfg", exist_ok=True)
    s0 = open(BASE).read()
    made = {"base": {"path": BASE, "sha256": sha(BASE)}, "updates": UPDATES}
    if os.path.isfile(f"{OUT}/cfg/configs.json"):
        made.update({k: v for k, v in json.load(open(f"{OUT}/cfg/configs.json")).items() if k not in made})
    for size in SIZES:
        ddir = f"{OUT}/data/d{size}/dataset"
        if not os.path.isfile(f"{ddir}/SOURCES.json"):
            print(f"d{size}: no dataset yet, skipped")
            continue
        for sd in SEEDS:
            n = f"vla_d{size}_s{sd}"
            path = f"{OUT}/cfg/{n}.yaml"
            if os.path.isfile(path) and n in made:
                continue
            txt = s0
            for old, new in (("seed: 42\n", f"seed: {sd}\n"),
                             ('  data_dir: "/data/halo/data/renders/train3/dataset"\n', f'  data_dir: "{ddir}"\n'),
                             ("  cold_start_augment: true\n", "  cold_start_augment: true\n  frames_mmap: true\n  quat_sign_canon: true\n"),
                             ("  max_updates: 2000\n", f"  max_updates: {UPDATES}\n"),
                             # the trainer stops at whichever comes first; 400 epochs of any size outlast the budget
                             ("  num_epochs: 60\n", "  num_epochs: 400\n"),
                             ("  snapshot_updates: [500, 1000, 1500]\n", "  snapshot_updates: [5400, 10800]\n"),
                             ("  checkpoint_every: 1\n", "  checkpoint_every: 1000000\n"),
                             ('  checkpoint_dir: "/data/halo/diag/r20/ckpt/h3_m_t0_s42"', f'  checkpoint_dir: "{OUT}/ckpt/{n}"')):
                assert txt.count(old) == 1, (n, old)
                txt = txt.replace(old, new)
            open(path, "w").write(txt)
            c = load_config(path)
            made[n] = {"data_size": size, "seed": c.seed, "data_dir": c.data.data_dir, "batch_size": c.data.batch_size,
                       "max_updates": c.training.max_updates, "updates_budget": UPDATES,
                       "samples_budget": UPDATES * c.data.batch_size, "frames_mmap": c.data.frames_mmap,
                       "quat_sign_canon": c.data.quat_sign_canon, "learning_rate": c.training.learning_rate,
                       "config_sha256": sha(path)}
    json.dump(made, open(f"{OUT}/cfg/configs.json", "w"), indent=1)
    print(len(made) - 2, "configs ->", OUT)
    for k, v in sorted(made.items()):
        if k not in ("base", "updates"):
            print(" ", k, v["data_dir"], "canon", v["quat_sign_canon"], "mmap", v["frames_mmap"], v["config_sha256"][:12])


if __name__ == "__main__":
    main()
