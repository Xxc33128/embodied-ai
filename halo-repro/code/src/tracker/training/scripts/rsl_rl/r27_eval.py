#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. All Rights Reserved.
#

"""R27: replay one clip per environment from its first frame, in one Isaac Sim process.

    python training/scripts/rsl_rl/r27_eval.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless \\
        --checkpoint <model_*.pt> --motion_data_folder <dir with labsofa_*.npz> --num_envs <K> --seed <s> \\
        --out <record.json> [--phases <phases.json>] [--train_task <task whose four exit rules are logged>]

Every environment i plays clip i (modulo the clip count) from that clip's frame 0, under the Play task as it is
(lenient exit rules, no start perturbation, deterministic policy). The four exit rules of the training task are
evaluated at the same point as the judge's own terms (after the step's physics, before any reset) and logged, not
enforced. Per environment, until its first Play failure or the end of its clip:
  play_steps         steps before the first Play failure (the clip's last frame counts as reached if no failure)
  strict_steps       steps before the first training rule fires (thresholds read from the training task: anchor 3D,
                     gravity-component orientation, limbs 3D, joint speed), or the first Play failure if earlier
  reached            whether the reference got past the end of WALK, the end of TURN and the end of SIT while the
                     robot was still playing (phase boundaries from --phases, 50 Hz indices of the clip)
  seat_loaded_s      longest run of consecutive steps with a total contact force of at least --seat_n newtons on the
                     seat bodies (pelvis, pelvis contour, both hip pitch links) while each ankle carries under
                     --foot_n newtons
  reward             sum of the step rewards
The record holds the per-environment results, the clip each environment played, and a compact per-step array file.
"""
import argparse
import functools
import json
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="R27: replay one clip per environment from its first frame.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--motion_data_folder", type=str, nargs="+", default=None)
parser.add_argument("--motion_data", nargs="+", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--train_task", type=str, default=None,
                    help="task whose four exit rules are logged (default: the play task without '-Play').")
parser.add_argument("--out", type=str, required=True, help="result JSON; per-step arrays go next to it as .npz")
parser.add_argument("--phases", type=str, default=None,
                    help="JSON {clip file basename: {walk_end, turn_end, sit_end}} in 50 Hz indices of the clip.")
parser.add_argument("--seat_n", type=float, default=50.0, help="newtons on the seat bodies that count as loaded")
parser.add_argument("--foot_n", type=float, default=20.0, help="newtons on each ankle below which the foot is unloaded")
parser.add_argument("--max_steps_extra", type=int, default=10)
parser.add_argument("--no_arrays", action="store_true", help="do not write the per-step arrays")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

os.environ.setdefault("MOTION_PIN_START_FRAME", "1")        # every reset at the clip's frame 0
os.environ["MOTION_PIN_ENV_CLIP"] = "1"                       # env i plays clip i
os.environ.pop("MOTION_PIN_START_FRAME_IDX", None)
os.environ.pop("MOTION_PIN_START_PROB", None)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
cli_args.check_rsl_rl_version()

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import quat_apply_inverse, quat_error_magnitude

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import halo_tracker.tasks  # noqa: F402
from halo_tracker.tasks.manager_based.tracking.g1.mdp import (  # noqa: E402
    bad_anchor_ori, bad_anchor_pos, bad_motion_body_pos, joint_vel_out_of_limit,
)

SEAT_BODIES = ("pelvis", "pelvis_contour_link", "left_hip_pitch_link", "right_hip_pitch_link")
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
LIMBS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
TERM_NAMES = ("time_out", "motion_ends", "anchor_pos", "anchor_ori", "ee_body_pos", "joint_vel_out_of_limit",
              "anchor_pos_3d", "object_pos", "object_ori")
CAP = {"terms": {}, "state": None, "wrapped": []}


def main():
    out = args_cli.out
    if os.path.isfile(out):
        raise SystemExit(f"{out} exists already")
    task = args_cli.task
    play_cfg = env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs,
                                       use_fabric=not getattr(args_cli, "disable_fabric", False))
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(task, args_cli)
    cli_args.apply_motion_data_args(env_cfg, args_cli)
    train_task = args_cli.train_task or (task[: -len("-Play")] if task.endswith("-Play") else task)
    tterms = parse_env_cfg(train_task, device=args_cli.device, num_envs=1,
                           use_fabric=not getattr(args_cli, "disable_fabric", False)).terminations
    rules = {
        "anchor_pos_3d": (float(tterms.anchor_pos.params["threshold"]),
                          lambda env: bad_anchor_pos(env, "motion", tterms.anchor_pos.params["threshold"])),
        "anchor_ori": (float(tterms.anchor_ori.params["threshold"]),
                       lambda env: bad_anchor_ori(env, SceneEntityCfg("robot"), "motion",
                                                  tterms.anchor_ori.params["threshold"])),
        "ee_body_pos_3d": (float(tterms.ee_body_pos.params["threshold"]),
                           lambda env: bad_motion_body_pos(env, "motion", tterms.ee_body_pos.params["threshold"],
                                                          list(tterms.ee_body_pos.params["body_names"]))),
        "joint_vel": (float(tterms.joint_vel_out_of_limit.params["threshold"]),
                      lambda env: joint_vel_out_of_limit(env, tterms.joint_vel_out_of_limit.params["threshold"],
                                                        SceneEntityCfg("robot"))),
    }
    rule_names = list(rules)
    rule_fns = [fn for _, fn in rules.values()]

    # Every Play term is read through a wrapper that keeps its output for this step (functools.wraps keeps the
    # signature the termination manager validates). The anchor-position term is the sampling point: there the four
    # training rules, the root state and the contact forces are read for all envs.
    def capture(env):
        try:
            c = env.command_manager.get_term("motion")
            r = env.scene["robot"]
            g = r.data.GRAVITY_VEC_W
            tracked = list(c.cfg.body_names)
            bi = [tracked.index(b) for b in LIMBS]
            errs = torch.linalg.vector_norm(c.body_pos_relative_w[:, bi] - c.robot_body_pos_w[:, bi], dim=-1)
            cf = env.scene.sensors["contact_forces"]
            if "fidx" not in CAP:                                 # the sensor lists the bodies the asset has
                names = [str(n) for n in cf.body_names]
                CAP["fnames"] = [n for n in SEAT_BODIES + FOOT_BODIES if n in names]
                CAP["fidx"] = [names.index(n) for n in CAP["fnames"]]
            fidx = CAP["fidx"]
            org = env.scene.env_origins
            ids = c.motion.get_motion_id(c.time_steps)
            CAP["state"] = {
                "frame": (c.time_steps - c.motion.motion_start_indices[ids]).detach().clone(),
                "rule": torch.stack([fn(env) for fn in rule_fns], dim=1).detach().clone(),
                "value": torch.stack([
                    torch.linalg.vector_norm(c.anchor_pos_w - c.robot_anchor_pos_w, dim=-1),
                    (quat_apply_inverse(c.anchor_quat_w, g)[:, 2] - quat_apply_inverse(c.robot_anchor_quat_w, g)[:, 2]).abs(),
                    errs.max(dim=-1).values,
                    r.data.joint_vel.abs().max(dim=-1).values], dim=1).detach().clone(),
                "ee_err": errs.detach().clone(),
                "ori_err": quat_error_magnitude(c.anchor_quat_w, r.data.root_quat_w).detach().clone(),
                "ref_pos": (c.anchor_pos_w - org).detach().clone(),
                "robot_pos": (r.data.root_pos_w - org).detach().clone(),
                "force": cf.data.net_forces_w[:, fidx].detach().clone(),
            }
        except Exception as e:                                 # the logging must never stop the replay
            CAP["state"] = {"error": repr(e)[:300]}

    for name in TERM_NAMES:
        term = getattr(env_cfg.terminations, name, None)
        if term is None or not hasattr(term, "func"):
            continue
        orig = term.func

        @functools.wraps(orig)
        def wrapped(env, *a, _orig=orig, _name=name, **k):
            out_ = _orig(env, *a, **k)
            CAP["terms"][_name] = out_.detach().clone() if torch.is_tensor(out_) else out_
            if _name == "anchor_pos":
                capture(env)
            return out_

        term.func = wrapped
        CAP["wrapped"].append(name)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed
        import random

        random.seed(args_cli.seed)
        np.random.seed(args_cli.seed)
        torch.manual_seed(args_cli.seed)
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device
    resume_path = retrieve_file_path(args_cli.checkpoint)
    env = gym.make(task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    clips = [str(f) for f in cmd.motion.motion_files]
    K = int(uenv.num_envs)
    n_clip = len(clips)
    env_clip = [i % n_clip for i in range(K)]
    lengths = [int(b - a) for a, b in cmd.motion.motion_boundaries]
    phases = json.loads(open(args_cli.phases).read()) if args_cli.phases else {}

    def ph_of(clip):
        p = phases.get(os.path.basename(clip))
        return (int(p["walk_end"]), int(p["turn_end"]), int(p["sit_end"])) if p else (None, None, None)

    max_steps = max(lengths[env_clip[i]] for i in range(K)) + args_cli.max_steps_extra
    keys = ("frame", "rule", "value", "ee_err", "ori_err", "robot_pos", "ref_pos", "force")
    obs = env.get_observations()
    rec = {k: [] for k in keys}
    rec_rew = []
    terms_rec = []
    done = torch.zeros(K, dtype=torch.bool, device=uenv.device)
    play_names = [n for n in CAP["wrapped"] if n not in ("time_out", "motion_ends")]
    with torch.inference_mode():
        for t in range(max_steps):
            actions = policy(obs)
            obs, rew, dones, extras = env.step(actions.to(uenv.device))
            st = CAP["state"]
            if st is None or "error" in st:
                raise RuntimeError(f"state was not captured at step {t + 1}: {st}")
            for k in keys:
                rec[k].append(st[k].float())
            rec_rew.append(rew.float())
            terms_rec.append({n: CAP["terms"][n].bool().detach().clone() for n in play_names})
            failed = torch.stack([terms_rec[-1][n] for n in play_names], dim=1).any(dim=1)
            done |= failed
            if bool(done.all()):
                break
    n_steps = len(rec["frame"])
    A = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}          # [S, K, ...]
    A["rew"] = torch.stack(rec_rew).cpu().numpy()                          # [S, K]
    T = {n: torch.stack([tr[n] for tr in terms_rec]).cpu().numpy() for n in play_names}   # each [S, K]
    Tf = np.stack([T[n] for n in play_names], axis=-1)                                     # [S, K, terms]
    seat_n, foot_n = float(args_cli.seat_n), float(args_cli.foot_n)
    fnames = CAP["fnames"]
    seat_idx = [i for i, n in enumerate(fnames) if n in SEAT_BODIES]
    foot_idx = [i for i, n in enumerate(fnames) if n in FOOT_BODIES]
    results = []
    for i in range(K):
        clip = clips[env_clip[i]]
        L = lengths[env_clip[i]]
        # The motion command CHAINS the next clip (here: the same clip again) when the reference reaches its end,
        # without resetting the environment, so the episode's last step is the step before the first frame-0 return.
        seq = A["frame"][:, i].astype(int)
        chain = np.flatnonzero((seq[1:] == 0) & (seq[:-1] > 0))
        chain_at = int(chain[0]) + 1 if len(chain) else n_steps          # steps of the first pass over the clip
        f_steps = np.flatnonzero(Tf[:chain_at, i].any(axis=1))
        first_fail = int(f_steps[0]) + 1 if len(f_steps) else None       # 1-based step of the first Play failure
        if first_fail is not None:
            play_steps = min(first_fail - 1, L)                          # steps before the failing step
        else:
            play_steps = min(chain_at, L)                                # the robot played the clip through
        r_idx = np.flatnonzero(A["rule"][:, i].any(axis=1))
        first_rule = int(r_idx[0]) + 1 if len(r_idx) else None           # 1-based step of the first training rule
        strict_steps = min(first_rule - 1 if first_rule else n_steps, play_steps)
        w_end, t_end, s_end = ph_of(clip)
        frames = A["frame"][:play_steps, i].astype(int)
        last = int(frames[-1]) if len(frames) else -1
        force = A["force"][:play_steps, i]
        seat = np.linalg.norm(force[:, seat_idx], axis=-1).sum(axis=1)
        loaded = (seat >= seat_n) & (np.linalg.norm(force[:, foot_idx], axis=-1) < foot_n).all(axis=1)
        best, run = 0, 0
        for v in loaded:
            run = run + 1 if v else 0
            best = max(best, run)
        k_rule = int(np.argmax(A["rule"][first_rule - 1, i])) if first_rule else None
        results.append({
            "env": i, "clip": os.path.basename(clip), "clip_frames": L,
            "phases": {"walk_end": w_end, "turn_end": t_end, "sit_end": s_end},
            "play_steps": int(play_steps), "play_failed": first_fail is not None,
            "first_play_term": next((n for j, n in enumerate(play_names) if Tf[first_fail - 1, i, j]), None)
            if first_fail else None,
            "strict_steps": int(strict_steps), "first_rule": rule_names[k_rule] if k_rule is not None else None,
            "reached_walk_end": bool(w_end is not None and last >= w_end),
            "reached_turn_end": bool(t_end is not None and last >= t_end),
            "reached_sit_end": bool(s_end is not None and last >= s_end),
            "last_reference_frame": last if len(frames) else None,
            "seat_loaded_s": round(best / 50.0, 3), "max_seat_force_n": round(float(seat.max()), 1) if len(seat) else None,
            "reward": float(A["rew"][:play_steps, i].sum()),
            "max_value_before_strict_end": {rule_names[j]: round(float(A["value"][:max(strict_steps, 1), i, j].max()), 4)
                                            for j in range(len(rule_names))},
        })
    all_ = [r for r in results if r["env"] < n_clip]               # environments beyond the clip count repeat clips
    sit_ok = [r for r in all_ if r["reached_sit_end"]]
    summ = {
        "clips": len(all_), "play_reached_clip_end": sum(1 for r in all_ if not r["play_failed"]),
        "reached_walk_end": sum(1 for r in all_ if r["reached_walk_end"]),
        "reached_turn_end": sum(1 for r in all_ if r["reached_turn_end"]),
        "reached_sit_end": len(sit_ok),
        "sit_stable": sum(1 for r in sit_ok if r["seat_loaded_s"] >= 0.5),
        "mean_play_steps": round(float(np.mean([r["play_steps"] for r in all_])), 2) if all_ else None,
        "mean_strict_steps": round(float(np.mean([r["strict_steps"] for r in all_])), 2) if all_ else None,
        "mean_reward": round(float(np.mean([r["reward"] for r in all_])), 4) if all_ else None,
        "first_rule_counts": {n: sum(1 for r in all_ if r["first_rule"] == n) for n in rule_names},
        "first_play_term_counts": {n: sum(1 for r in all_ if r["first_play_term"] == n) for n in play_names},
        "fail_stage_counts": {
            "before_walk_end": sum(1 for r in all_ if r["play_failed"] and not r["reached_walk_end"]),
            "walk_end_to_turn_end": sum(1 for r in all_ if r["play_failed"] and r["reached_walk_end"]
                                        and not r["reached_turn_end"]),
            "turn_end_to_sit_end": sum(1 for r in all_ if r["play_failed"] and r["reached_turn_end"]
                                       and not r["reached_sit_end"]),
            "not_failed": sum(1 for r in all_ if not r["play_failed"]),
        },
        "median_seat_loaded_s_of_reached": float(np.median([r["seat_loaded_s"] for r in sit_ok])) if sit_ok else None,
    }
    res = {"checkpoint": str(args_cli.checkpoint), "task": task, "train_task": train_task, "seed": args_cli.seed,
           "num_envs": K, "steps_recorded": n_steps, "rules": {k: v[0] for k, v in rules.items()},
           "seat_bodies": [fnames[i] for i in seat_idx], "foot_bodies": [fnames[i] for i in foot_idx],
           "thresholds": {"seat_n": seat_n, "foot_n": foot_n}, "motion_store": os.environ.get("MOTION_STORE", "accelerator"),
           "summary": summ, "results": results}
    json.dump(res, open(out, "w"), indent=1)
    if not args_cli.no_arrays:
        np.savez_compressed(out + ".npz", frame=A["frame"].astype(np.int16), rule=A["rule"], value=A["value"],
                            ee_err=A["ee_err"], ori_err=A["ori_err"], robot_pos=A["robot_pos"], ref_pos=A["ref_pos"],
                            force=A["force"], rew=A["rew"], play_terms=Tf,
                            play_term_names=np.array(play_names), env_clip=np.array(env_clip))
    print("[r27-eval] " + json.dumps(summ), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
