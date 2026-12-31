#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Pairing test (2026-12-09): the tracker's replay of ONE clip with the robot's whole state written every step.

    python training/scripts/rsl_rl/pair3_states.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless \\
        --enable_cameras --motion_data <clip.npz> --checkpoint <model.pt> --out <DIR/name> --seed 7

The tracker run of r27_video.py without its own rendering: the same task, start frame, seed and policy, so the
rollout is the one the videos show (a single-environment replay is reproducible; ``root_pos_of_steps`` here is to be
compared with ``robot_pos`` of the video record). It ends where r27_video.py ends: at the first Play failure or when
the clip is over. Every quantity of a step is read after its physics and before any reset.

<out>.npz    root_pos, root_quat (wxyz), joint_pos, joint_vel [steps + 1, ...]: the robot at the reset (index 0)
            and after every recorded step; root_pos_of_steps: the positions of steps 1.. in the record's order
<out>.json   joint and body names, and per step the reference frame it was judged against, the Play terms, the four
            rules of the training task, the seat and ankle contact forces
"""

import argparse
import functools
import json
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Pairing test: the tracker's replay of one clip, the state written every step.")
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--motion_data", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="output path without extension")
parser.add_argument("--seed", type=int, default=None)
cli_args.add_rsl_rl_args(parser)          # --checkpoint comes from here
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

os.environ.setdefault("MOTION_PIN_START_FRAME", "1")        # start at the clip's frame 0
os.environ["MOTION_PIN_ENV_CLIP"] = "1"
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

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import halo_tracker.tasks  # noqa: F402
from halo_tracker.tasks.manager_based.tracking.g1.mdp import (  # noqa: E402
    bad_anchor_ori, bad_anchor_pos, bad_motion_body_pos, joint_vel_out_of_limit,
)

SEAT_BODIES = ("pelvis", "pelvis_contour_link", "left_hip_pitch_link", "right_hip_pitch_link")
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
TERM_NAMES = ("time_out", "motion_ends", "anchor_pos", "anchor_ori", "ee_body_pos", "joint_vel_out_of_limit",
              "anchor_pos_3d", "object_pos", "object_ori")
CAP = {"terms": {}, "state": None, "wrapped": []}


def main():
    out = args_cli.out
    if any(os.path.exists(out + s) for s in (".npz", ".json")):
        raise SystemExit(f"{out}.npz/.json exists already")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    task = args_cli.task
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1,
                            use_fabric=not getattr(args_cli, "disable_fabric", False))
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(task, args_cli)
    if not os.path.isfile(args_cli.motion_data):
        raise SystemExit(f"--motion_data file not found: {args_cli.motion_data}")
    env_cfg.commands.motion.motion_folder = None
    env_cfg.commands.motion.motion_file = [args_cli.motion_data]
    train_task = task[: -len("-Play")] if task.endswith("-Play") else task
    tterms = parse_env_cfg(train_task, device=args_cli.device, num_envs=1,
                           use_fabric=not getattr(args_cli, "disable_fabric", False)).terminations
    rules = {
        "anchor_pos_3d": (lambda env: bad_anchor_pos(env, "motion", tterms.anchor_pos.params["threshold"])),
        "anchor_ori": (lambda env: bad_anchor_ori(env, SceneEntityCfg("robot"), "motion",
                                                  tterms.anchor_ori.params["threshold"])),
        "ee_body_pos_3d": (lambda env: bad_motion_body_pos(env, "motion", tterms.ee_body_pos.params["threshold"],
                                                          list(tterms.ee_body_pos.params["body_names"]))),
        "joint_vel": (lambda env: joint_vel_out_of_limit(env, tterms.joint_vel_out_of_limit.params["threshold"],
                                                        SceneEntityCfg("robot"))),
    }
    rule_names = list(rules)
    rule_fns = list(rules.values())

    def capture(env):
        """Read after the step's physics, before any reset (the sampling point of r27_video.py)."""
        try:
            c = env.command_manager.get_term("motion")
            r = env.scene["robot"]
            g = r.data.GRAVITY_VEC_W
            cf = env.scene.sensors["contact_forces"]
            if "fidx" not in CAP:
                names = [str(n) for n in cf.body_names]
                CAP["fnames"] = [n for n in SEAT_BODIES + FOOT_BODIES if n in names]
                CAP["fidx"] = [names.index(n) for n in CAP["fnames"]]
            CAP["state"] = {
                "frame": int((c.time_steps[0] - c.motion.motion_start_indices[0]).item()),
                "rule": [bool(v) for v in torch.stack([fn(env) for fn in rule_fns], dim=1)[0]],
                "ref_pos": [float(v) for v in c.anchor_pos_w[0]],
                "robot_pos": [float(v) for v in r.data.root_pos_w[0]],
                "robot_quat": [float(v) for v in r.data.root_quat_w[0]],
                "joint_pos": [float(v) for v in r.data.joint_pos[0]],
                "joint_vel": [float(v) for v in r.data.joint_vel[0]],
                "force": [float(v) for v in torch.linalg.vector_norm(cf.data.net_forces_w[0, CAP["fidx"]], dim=-1)],
            }
        except Exception as e:                                 # the logging must never stop the run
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

    env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    cmd = uenv.command_manager.get_term("motion")
    clip = str(cmd.motion.motion_files[0])
    start, end = (int(v) for v in cmd.motion.motion_boundaries[0])
    length = end - start

    resume_path = retrieve_file_path(args_cli.checkpoint)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=uenv.device)

    root_pos, root_quat, joint_pos, joint_vel = [], [], [], []
    steps, play_names = [], [n for n in CAP["wrapped"] if n not in ("time_out", "motion_ends")]
    failed = clip_end = None
    with torch.inference_mode():
        obs = env.get_observations()                          # the first call resets: the robot goes to the clip's frame 0
        root_pos.append([float(v) for v in robot.data.root_pos_w[0]])
        root_quat.append([float(v) for v in robot.data.root_quat_w[0]])
        joint_pos.append([float(v) for v in robot.data.joint_pos[0]])
        joint_vel.append([float(v) for v in robot.data.joint_vel[0]])
        for _ in range(length):
            obs, rew, dones, extras = env.step(policy(obs).to(uenv.device))
            st = CAP["state"]
            if st is None or "error" in st:
                raise RuntimeError(f"state was not captured: {st}")
            ended = bool(CAP["terms"].get("motion_ends"))
            restarted = st["frame"] == 0 and len(steps) > 0
            teleported = len(steps) > 0 and np.linalg.norm(np.array(st["robot_pos"]) - np.array(steps[-1]["robot_pos"])) > 0.5
            if ended or restarted or teleported:
                clip_end = {"step": len(steps) + 1, "why": "motion_ends" if ended else ("restart" if restarted else "reset")}
                break
            play_terms = {n: bool(CAP["terms"][n][0]) for n in play_names}
            fired = [n for n, v in play_terms.items() if v]
            if fired and failed is None:
                failed = {"step": len(steps) + 1, "terms": fired}
            root_pos.append(st["robot_pos"])
            root_quat.append(st["robot_quat"])
            joint_pos.append(st["joint_pos"])
            joint_vel.append(st["joint_vel"])
            force = dict(zip(CAP["fnames"], st["force"]))       # the names were resolved at the first capture
            steps.append({
                "frame": len(steps) + 1, "judge_frame": st["frame"],
                "play_terms": play_terms, "rule": dict(zip(rule_names, st["rule"])),
                "ref_pos": st["ref_pos"], "robot_pos": st["robot_pos"], "reward": float(rew[0]) if torch.is_tensor(rew) else float(rew),
                "seat_n": float(sum(v for n, v in force.items() if n in SEAT_BODIES)),
                "ankle_n": [force[n] for n in FOOT_BODIES if n in force],
            })
            if failed is not None:
                break
    np.savez(out + ".npz", root_pos=np.array(root_pos), root_quat=np.array(root_quat), joint_pos=np.array(joint_pos),
             joint_vel=np.array(joint_vel), root_pos_of_steps=np.array(root_pos[1:]),
             joint_names=np.array([str(n) for n in robot.joint_names]), body_names=np.array([str(n) for n in robot.body_names]),
             judge_frame=np.array([s["judge_frame"] for s in steps], dtype=np.int64))
    json.dump({"clip": os.path.basename(clip), "clip_frames": length, "checkpoint": os.path.abspath(args_cli.checkpoint),
               "seed": args_cli.seed, "task": task, "steps_recorded": len(steps), "play_failed": failed, "clip_end": clip_end,
               "force_bodies": CAP.get("fnames", []), "states": len(root_pos), "steps": steps}, open(out + ".json", "w"))
    print(f"[states] done: {len(root_pos)} states for {len(steps)} steps, play_failed={failed}, clip_end={clip_end} -> {out}.npz",
          flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()      # without this the Kit application keeps the process alive after main() returns
