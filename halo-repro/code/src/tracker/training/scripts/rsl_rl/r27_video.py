#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. All Rights Reserved.
#

"""R27: record ONE clip from its first frame in one Isaac Sim process — the tracker's replay of a checkpoint, or the
reference motion itself played back kinematically on the robot — in the same scene, from the same two cameras, with a
per-step record next to the video (the quantities r27_eval.py records).

    python training/scripts/rsl_rl/r27_video.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless \\
        --enable_cameras --motion_data <clip.npz> --checkpoint <model.pt> --out <DIR/name> --phases <phases.json>
    python training/scripts/rsl_rl/r27_video.py --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless \\
        --enable_cameras --motion_data <clip.npz> --reference --out <DIR/name>

    <out>.mp4         wide view: a side view of the whole clip path (the viewer camera)
    <out>_close.mp4   close view: fixed, on the place the clip ends up (the seat) or on frame --close_frame
    <out>.json        the clip, its phases, both cameras, the reference path, and per step: the reference frame, the
                      Play terms, the four training rules of the training task, the tracking errors, the robot's root
                      position and the contact forces on the seat bodies and both ankles

The tracker run is the replay of r27_eval.py with one clip: the Play task as it is (lenient exit rules), no start
perturbation, deterministic policy, start at frame 0. Recording ends at the first Play failure (the frame shows the
robot as it failed, before the reset) or at the end of the clip. In --reference mode there is no policy: before
every step the robot's root pose, root velocity and joint state are written from the reference frame the step lands
on, so the robot shows the reference itself; the record keeps the residual after each step's 20 ms of physics.
Both cameras are computed from the clip alone, so they are the same for the two modes of a clip.
"""
import argparse
import functools
import json
import os
import subprocess

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="R27: record one clip — the tracker's replay, or the reference itself.")
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--motion_data", type=str, required=True)
parser.add_argument("--reference", action="store_true", help="play the reference motion itself, no policy")
parser.add_argument("--out", type=str, required=True, help="output path without extension")
parser.add_argument("--phases", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--camera_dist", type=float, default=None, help="wide camera distance in m (default: fits the path)")
parser.add_argument("--camera_height", type=float, default=1.4)
parser.add_argument("--camera_side", type=float, default=1.0, help="+1: the robot's left-hand side, -1: right")
parser.add_argument("--close_frame", type=int, default=None,
                    help="clip frame the close camera looks at (default: the seated end frame)")
cli_args.add_rsl_rl_args(parser)          # --checkpoint comes from here
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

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
from isaaclab.utils.math import quat_apply_inverse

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


def look_at(xformable, eye, target):
    """Place a USD camera (it looks down its -Z axis, +Y up) at eye, looking at target, the right way up.
    Written as translate + rotateXYZ (x then z): for a level camera the x angle is 90 degrees; the z angle turns it
    towards the target's horizontal direction."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    rx = float(np.degrees(np.arccos(np.clip(-f[2], -1.0, 1.0))))
    rz = float(np.degrees(np.arctan2(-f[0], f[1])))
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(tuple(float(v) for v in eye))
    xformable.AddRotateXYZOp().Set((rx, 0.0, rz))
    return rx, rz


def main():
    out = args_cli.out
    if any(os.path.exists(out + s) for s in (".mp4", "_close.mp4", ".json")):
        raise SystemExit(f"{out}.mp4/_close.mp4/.json exists already")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    task = args_cli.task
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1,
                            use_fabric=not getattr(args_cli, "disable_fabric", False))
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(task, args_cli)
    if not os.path.isfile(args_cli.motion_data):
        raise SystemExit(f"--motion_data file not found: {args_cli.motion_data}")
    env_cfg.commands.motion.motion_folder = None
    env_cfg.commands.motion.motion_file = [args_cli.motion_data]
    print(f"[INFO] Motion data file: {args_cli.motion_data}", flush=True)
    train_task = task[: -len("-Play")] if task.endswith("-Play") else task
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

    def capture(env):
        """Read after the step's physics, before any reset (the same sampling point as r27_eval.py)."""
        try:
            c = env.command_manager.get_term("motion")
            r = env.scene["robot"]
            g = r.data.GRAVITY_VEC_W
            tracked = list(c.cfg.body_names)
            bi = [tracked.index(b) for b in LIMBS]
            errs = torch.linalg.vector_norm(c.body_pos_relative_w[:, bi] - c.robot_body_pos_w[:, bi], dim=-1)
            cf = env.scene.sensors["contact_forces"]
            if "fidx" not in CAP:
                names = [str(n) for n in cf.body_names]
                CAP["fnames"] = [n for n in SEAT_BODIES + FOOT_BODIES if n in names]
                CAP["fidx"] = [names.index(n) for n in CAP["fnames"]]
            CAP["state"] = {
                "frame": int((c.time_steps[0] - c.motion.motion_start_indices[0]).item()),
                "rule": [bool(v) for v in torch.stack([fn(env) for fn in rule_fns], dim=1)[0]],
                "value": [float(v) for v in torch.stack([
                    torch.linalg.vector_norm(c.anchor_pos_w - c.robot_anchor_pos_w, dim=-1)[0],
                    (quat_apply_inverse(c.anchor_quat_w, g)[:, 2]
                     - quat_apply_inverse(c.robot_anchor_quat_w, g)[:, 2]).abs()[0],
                    errs.max(dim=-1).values[0],
                    r.data.joint_vel.abs().max(dim=-1).values[0]], dim=0)],
                "ee_err": [float(v) for v in errs[0]],
                "ori_err": float(torch.linalg.vector_norm(
                    quat_apply_inverse(c.anchor_quat_w, g) - quat_apply_inverse(r.data.root_quat_w, g), dim=-1)[0]),
                "ref_pos": [float(v) for v in c.anchor_pos_w[0]],
                "robot_pos": [float(v) for v in r.data.root_pos_w[0]],
                "robot_quat": [float(v) for v in r.data.root_quat_w[0]],
                "force": [float(v) for v in torch.linalg.vector_norm(
                    cf.data.net_forces_w[0, CAP["fidx"]], dim=-1)],
                "joint_pos": [round(float(v), 5) for v in r.data.joint_pos[0]],
            }
        except Exception as e:                                 # the logging must never stop the recording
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
    i_pelvis = list(cmd.cfg.body_names).index("pelvis")
    org = uenv.scene.env_origins[0]
    phases = {}
    if args_cli.phases and os.path.isfile(args_cli.phases):
        phases = json.loads(open(args_cli.phases).read()).get(os.path.basename(clip), {})
    s_end = int(phases.get("sit_end", length - 1))

    policy = None
    act_term = None
    if args_cli.reference:
        act_term = uenv.action_manager.get_term("joint_pos")
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)   # --checkpoint comes from cli_args.add_rsl_rl_args
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(resume_path, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=uenv.device)

    # ---- cameras, computed from the clip alone (world frame), so both modes of a clip share them
    ref_path = (cmd.motion.body_pos_w[start:end, i_pelvis].float() + org).detach().cpu().numpy()
    quats = cmd.motion.body_quat_w[start:end, i_pelvis].detach().float().cpu().numpy()      # wxyz

    def facing(k):
        q = quats[int(k)]
        return np.array([1 - 2 * (q[2] ** 2 + q[3] ** 2), 2 * (q[1] * q[2] + q[0] * q[3])])

    p0, seat = ref_path[0], ref_path[s_end]
    mid = 0.5 * (p0 + seat)
    d = seat[:2] - p0[:2]
    if np.linalg.norm(d) < 0.5:
        d = facing(0)
    n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6) * args_cli.camera_side
    extent = float(np.linalg.norm(ref_path[:, :2] - mid[:2], axis=1).max())
    dist = args_cli.camera_dist if args_cli.camera_dist else max(2.8, 1.75 * extent + 1.2)
    aim = mid[:2] + 0.3 * (seat[:2] - mid[:2])                # a little more room for the seat side
    eye = np.array([mid[0] + n[0] * dist, mid[1] + n[1] * dist, args_cli.camera_height])
    target = np.array([aim[0], aim[1], 0.5])
    ctrl = uenv.viewport_camera_controller
    ctrl.set_view_env_index(0)
    ctrl.update_view_location(eye, target)

    k_close = min(max(int(args_cli.close_frame if args_cli.close_frame is not None else s_end), 0), length - 1)
    pos = ref_path[k_close]
    fdir = facing(k_close)
    fdir /= max(np.linalg.norm(fdir), 1e-6)
    nc = np.array([-fdir[1], fdir[0]]) * args_cli.camera_side
    eye_c = np.array([pos[0] + 1.5 * fdir[0] + 1.0 * nc[0], pos[1] + 1.5 * fdir[1] + 1.0 * nc[1], 0.85])
    target_c = np.array([pos[0] + 0.1 * fdir[0], pos[1] + 0.1 * fdir[1], 0.5])
    print(f"[video] clip={os.path.basename(clip)} frames={length} phases={phases} extent={extent:.2f} m | "
          f"wide eye={np.round(eye, 2).tolist()} target={np.round(target, 2).tolist()} dist={dist:.2f} m | "
          f"close frame {k_close} eye={np.round(eye_c, 2).tolist()} target={np.round(target_c, 2).tolist()}", flush=True)

    def write_reference(idx):
        """Put the robot on the reference frame `idx` (global motion index): pose, velocity, joints."""
        pose = torch.cat([cmd.motion.body_pos_w[idx, i_pelvis] + org, cmd.motion.body_quat_w[idx, i_pelvis]]).view(1, 7)
        vel = torch.cat([cmd.motion.body_lin_vel_w[idx, i_pelvis], cmd.motion.body_ang_vel_w[idx, i_pelvis]]).view(1, 6)
        jp, jv = cmd.motion.joint_pos[idx].view(1, -1), cmd.motion.joint_vel[idx].view(1, -1)
        j = min(jp.shape[1], robot.data.joint_pos.shape[1])
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(vel)
        robot.write_joint_state_to_sim(jp[:, :j], jv[:, :j])
        return jp[:, :j]

    # ---- close camera: its own prim (same lens as the viewer camera) with a render product and an RGB annotator
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    settings = carb.settings.get_settings()
    settings.set("/rtx/ambientOcclusion/enabled", True)       # contact shading: shows whether a foot is on the floor
    cam = UsdGeom.Camera.Define(stage, "/World/R27CloseCam")
    viewer_cam = UsdGeom.Camera(stage.GetPrimAtPath(env_cfg.viewer.cam_prim_path))     # same lens as the wide view
    focal = viewer_cam.GetFocalLengthAttr().Get() if viewer_cam else None
    aperture = viewer_cam.GetHorizontalApertureAttr().Get() if viewer_cam else None
    cam.GetFocalLengthAttr().Set(float(focal or 18.14756))
    cam.GetHorizontalApertureAttr().Set(float(aperture or 20.955))
    cam.GetClippingRangeAttr().Set((0.05, 100.0))
    angles = look_at(UsdGeom.Xformable(cam.GetPrim()), eye_c, target_c)
    print(f"[video] close camera rotateXYZ (x, z) = ({angles[0]:.2f}, {angles[1]:.2f}) degrees", flush=True)
    product = rep.create.render_product("/World/R27CloseCam", tuple(env_cfg.viewer.resolution))
    annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annot.attach([product])

    # ---- video writers: raw frames into ffmpeg. The wide image comes from the env's render product on the viewer
    # camera (render() returns (H, W, 3)); the first calls come back empty while the renderer warms up.
    import imageio_ffmpeg
    probe = uenv.render()
    if probe is None:
        raise SystemExit("render() returned no image: run with --headless --enable_cameras")
    H, W = probe.shape[0], probe.shape[1]

    def writer(path):
        return subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", "50", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
             "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

    ff, fc = writer(out + ".mp4"), writer(out + "_close.mp4")

    def images():
        img = uenv.render()
        if img.ndim == 4:
            img = img[0]
        c = annot.get_data()
        c = np.zeros((H, W, 3), np.uint8) if getattr(c, "size", 0) == 0 else np.asarray(c)[:, :, :3]
        return img[:, :, :3], c

    steps = []
    play_names = [n for n in CAP["wrapped"] if n not in ("time_out", "motion_ends")]
    failed = None
    clip_end = None
    close_means = []
    try:
        with torch.inference_mode():
            obs = env.get_observations()
            for _ in range(length):
                if policy is not None:
                    actions = policy(obs)
                else:
                    # the reference frame this step lands on (never the frame at which the command restarts the clip);
                    # the PD targets are that frame's joint positions
                    jp = write_reference(start + min(len(steps) + 1, length - 2))
                    actions = (jp - act_term._offset[:, :jp.shape[1]]) / act_term._scale[:, :jp.shape[1]]
                obs, rew, dones, extras = env.step(actions.to(uenv.device))
                st = CAP["state"]
                if st is None or "error" in st:
                    raise RuntimeError(f"state was not captured: {st}")
                # End of the clip: the motion command restarts the clip and the episode ends (motion_ends) without
                # that being a failure of the tracker, and the env puts the robot back to the start. The frames
                # after that point are not part of the first pass through the clip.
                ended = bool(CAP["terms"].get("motion_ends"))
                restarted = st["frame"] == 0 and len(steps) > 0
                teleported = len(steps) > 0 and np.linalg.norm(np.array(st["robot_pos"]) - np.array(steps[-1]["robot_pos"])) > 0.5
                if ended or restarted or teleported:
                    clip_end = {"step": len(steps) + 1, "why": "motion_ends" if ended else ("restart" if restarted else "reset")}
                    break
                play_terms = {n: bool(CAP["terms"][n][0]) for n in play_names}
                img, close = images()
                close_means.append(float(close.mean()))
                fired = [n for n, v in play_terms.items() if v]
                if fired and failed is None:
                    failed = {"step": len(steps) + 1, "terms": fired}
                    # the env has already reset inside step(): show the robot as it failed instead (one 5 ms physics
                    # step from the failed state, so the render products see the restored pose)
                    robot.write_root_pose_to_sim(
                        torch.tensor(st["robot_pos"] + st["robot_quat"], device=uenv.device).view(1, 7))
                    robot.write_joint_state_to_sim(torch.tensor(st["joint_pos"], device=uenv.device).view(1, -1),
                                                   torch.zeros(1, len(st["joint_pos"]), device=uenv.device))
                    uenv.sim.step(render=True)
                    uenv.render()
                    img, close = images()
                ff.stdin.write(np.ascontiguousarray(img).tobytes())
                fc.stdin.write(np.ascontiguousarray(close).tobytes())
                steps.append({
                    "frame": len(steps) + 1,                         # the reference frame the image shows
                    "judge_frame": st["frame"],                      # the reference frame the Play terms compared with
                    "play_terms": play_terms, "rule": dict(zip(rule_names, st["rule"])),
                    "value": dict(zip(rule_names, st["value"])),
                    "ee_err": dict(zip(LIMBS, st["ee_err"])), "ori_err": st["ori_err"],
                    "ref_pos": st["ref_pos"], "robot_pos": st["robot_pos"], "force": dict(zip(CAP["fnames"], st["force"])),
                    "reward": float(rew[0]) if torch.is_tensor(rew) else float(rew),
                })
                if failed is not None:
                    break
    finally:
        ff.stdin.close()
        fc.stdin.close()
        rc = max(ff.wait(), fc.wait())
    from PIL import Image
    Image.fromarray(img).save(out + "_last_wide.png")          # for a quick look without decoding the videos
    Image.fromarray(close).save(out + "_last_close.png")
    print(f"[video] close image mean per frame: min {min(close_means):.1f} max {max(close_means):.1f}", flush=True)

    seat_idx = [i for i, n in enumerate(CAP["fnames"]) if n in SEAT_BODIES]
    foot_idx = [i for i, n in enumerate(CAP["fnames"]) if n in FOOT_BODIES]
    for s in steps:
        s["seat_n"] = float(sum(s["force"][CAP["fnames"][i]] for i in seat_idx))
        s["ankle_n"] = [s["force"][CAP["fnames"][i]] for i in foot_idx]
    first_rule = next((s for s in steps if any(s["rule"].values())), None)
    record = {
        "clip": os.path.basename(clip), "clip_frames": length, "phases": phases,
        "mode": "reference" if args_cli.reference else "tracker",
        "checkpoint": None if args_cli.reference else os.path.abspath(args_cli.checkpoint),
        "seed": args_cli.seed, "task": task, "width": W, "height": H,
        "camera": {"eye": eye.tolist(), "target": target.tolist(), "dist": dist, "extent": extent},
        "camera_close": {"frame": k_close, "eye": eye_c.tolist(), "target": target_c.tolist()},
        "ref_path": np.round(ref_path, 4).tolist(),
        "steps_recorded": len(steps), "play_failed": failed, "clip_end": clip_end,
        "first_rule": None if first_rule is None else {"step": first_rule["frame"], "rules": [k for k, v in first_rule["rule"].items() if v]},
        "strict_steps": len(steps) if first_rule is None else first_rule["frame"] - 1,
        "max_seat_n": max(s["seat_n"] for s in steps) if steps else None,
        "ffmpeg_rc": rc,
        "steps": steps,
    }
    with open(out + ".json", "w") as f:
        json.dump(record, f)
    print(f"[video] done: {len(steps)} frames {W}x{H}, play_failed={failed}, clip_end={clip_end}, "
          f"first_rule={record['first_rule']}, ffmpeg rc={rc} -> {out}.mp4, {out}_close.mp4", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()      # without this the Kit application keeps the process alive after main() returns
