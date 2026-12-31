"""VLA data-scale wave: configs (inside the halo-npu container).

  python /data/halo/ops/vla_scale_cfg.py

Each config is the R22 recipe of ops/r25_cfg.py (three changes from the frozen one, all decided before any arm
starts): the merged dataset directory of its data size, frames memory-mapped, the canonical quaternion sign
convention (the eight-seed validation of 2026-12-01), a fixed budget of 16,200 updates (10 x R25, with the epoch cap
raised to 400 so that the budget, not the cap, ends every arm) and no epoch checkpoints. Sizes nest: the 100 are
inside the 1,000, those inside the 5,000 (ops/vla_scale_subsets.py).
Six seeds per size fill all eight cards with three arms each (the user's call of 2026-12-01 evening; three
arms per card is measured fine, and six seeds shrink the standard error of every per-size mean by sqrt(2)).
  vla_d{3,100,1000,5000}_s{42,43,44,45,46,47}
"""
import json
import sys

sys.path.insert(0, "/data/halo/halo-repo/generator")

from configs.config import load_config

OUT = "/data/halo/diag/vla/scale"
BASE = "/data/halo/diag/r20/cfg/h3_m_t0_s42.yaml"
SIZES = {3: "/data/halo/diag/vla/prep/smoke_train3/dataset", 100: f"{OUT}/data/d100/dataset",
         1000: f"{OUT}/data/d1000/dataset", 5000: f"{OUT}/data/d5000/dataset"}
SEEDS = (42, 43, 44, 45, 46, 47)
UPDATES = 16200


def sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    s0 = open(BASE).read()
    made = {"base": {"path": BASE, "sha256": sha(BASE)}, "updates": UPDATES}
    for size, ddir in SIZES.items():
        for sd in SEEDS:
            n = f"vla_d{size}_s{sd}"
            txt = s0
            for old, new in (("seed: 42\n", f"seed: {sd}\n"),
                             ('  data_dir: "/data/halo/data/renders/train3/dataset"\n', f'  data_dir: "{ddir}"\n'),
                             ("  cold_start_augment: true\n", "  cold_start_augment: true\n  frames_mmap: true\n  quat_sign_canon: true\n"),
                             ("  max_updates: 2000\n", f"  max_updates: {UPDATES}\n"),
                             # the trainer stops at whichever comes first: 60 epochs of the three-episode set are 2,580
                             # updates (the first launch of 2026-12-02 ended there); 400 epochs of any size outlast the budget
                             ("  num_epochs: 60\n", "  num_epochs: 400\n"),
                             ("  snapshot_updates: [500, 1000, 1500]\n", "  snapshot_updates: [5400, 10800]\n"),
                             ("  checkpoint_every: 1\n", "  checkpoint_every: 1000000\n"),
                             ('  checkpoint_dir: "/data/halo/diag/r20/ckpt/h3_m_t0_s42"', f'  checkpoint_dir: "{OUT}/ckpt/{n}"')):
                assert txt.count(old) == 1, (n, old)
                txt = txt.replace(old, new)
            open(f"{OUT}/cfg/{n}.yaml", "w").write(txt)
            c = load_config(f"{OUT}/cfg/{n}.yaml")
            made[n] = {"data_size": size, "seed": c.seed, "data_dir": c.data.data_dir, "batch_size": c.data.batch_size,
                       "max_updates": c.training.max_updates, "updates_budget": UPDATES,
                       "samples_budget": UPDATES * c.data.batch_size, "frames_mmap": c.data.frames_mmap,
                       "quat_sign_canon": c.data.quat_sign_canon, "learning_rate": c.training.learning_rate,
                       "config_sha256": sha(f"{OUT}/cfg/{n}.yaml")}
    json.dump(made, open(f"{OUT}/cfg/configs.json", "w"), indent=1)
    print(len(made) - 2, "configs ->", OUT)
    for k, v in sorted(made.items()):
        if k not in ("base", "updates"):
            print(" ", k, v["data_dir"], "canon", v["quat_sign_canon"], "mmap", v["frames_mmap"], v["config_sha256"][:12])


if __name__ == "__main__":
    main()
