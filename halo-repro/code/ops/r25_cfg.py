"""R25 (CPU): the eight generator configs, each the archived recipe of its seed with one line added.

  r25o_m_t0_s{42..45}  original representation: data.quat_sign_canon false (the default; the path is unchanged)
  r25c_m_t0_s{42..45}  canonical representation: data.quat_sign_canon true

Base: /data/halo/diag/r20/cfg/h3_m_t0_s42.yaml (the R20-e / R21 recipe: three sources, batch 16, 60 epochs = 1,620
updates, the 2,000-update LR curve). Per config: the seed line, the checkpoint directory and the one new line.
  python /data/halo/ops/r25_cfg.py            (inside the halo-npu container)
"""
import json
import sys

sys.path.insert(0, "/data/halo/halo-repo/generator")

from configs.config import load_config

OUT = "/data/halo/diag/r25/npu"
BASE = "/data/halo/diag/r20/cfg/h3_m_t0_s42.yaml"


def sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    s0 = open(BASE).read()
    made = {"base": {"path": BASE, "sha256": sha(BASE)}}
    for sd in (42, 43, 44, 45):
        for rep, flag in (("o", "false"), ("c", "true")):
            n = f"r25{rep}_m_t0_s{sd}"
            txt = s0
            for old, new in (("seed: 42\n", f"seed: {sd}\n"),
                             ('  checkpoint_dir: "/data/halo/diag/r20/ckpt/h3_m_t0_s42"', f'  checkpoint_dir: "{OUT}/ckpt/{n}"'),
                             ("  cold_start_augment: true\n", f"  cold_start_augment: true\n  quat_sign_canon: {flag}\n")):
                assert txt.count(old) == 1, (n, old)
                txt = txt.replace(old, new)
            open(f"{OUT}/cfg/{n}.yaml", "w").write(txt)
            c = load_config(f"{OUT}/cfg/{n}.yaml")
            made[n] = {"seed": c.seed, "batch_size": c.data.batch_size, "num_epochs": c.training.num_epochs,
                       "max_updates": c.training.max_updates, "updates_realized": c.training.num_epochs * 27,
                       "samples_realized": c.training.num_epochs * 428,      # 26 batches of 16 + one of 12 per pass
                       "quat_sign_canon": c.data.quat_sign_canon, "learning_rate": c.training.learning_rate,
                       "checkpoint_dir": c.training.checkpoint_dir, "config_sha256": sha(f"{OUT}/cfg/{n}.yaml")}
    assert [k for k in made if k != "base"] == [f"r25{r}_m_t0_s{s}" for s in (42, 43, 44, 45) for r in "oc"]
    json.dump(made, open(f"{OUT}/cfg/r25_configs.json", "w"), indent=1)
    for k, v in made.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
