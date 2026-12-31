#!/usr/bin/env python3
"""Pairing test (2026-12-09): the tracker's execution drawn in the dataset's own room.

The physics is the tracker's replay in Isaac (tracker/training/scripts/rsl_rl/pair3_states.py: the rollout the videos
show, with the robot's whole state written every step at 50 Hz). Here that state is only drawn: every row is put on
the robot in the room's MuJoCo scene — the scene file, the placement and the third-person camera of the earlier
kinematic playback (ops/vla_playback.py) — and rendered, the way datagen renders the dataset itself. Nothing here is
simulated: the robot goes where the Isaac replay put it.

Inside the halo-npu container, CPU only:
    MUJOCO_GL=osmesa python /data/halo/ops/pair3_room.py build  --states DIR --out OUT_DIR
    MUJOCO_GL=osmesa python /data/halo/ops/pair3_room.py render --out OUT_DIR --index I

build   for every window three row files of [n, 36] (pelvis xyz, pelvis quat wxyz, 29 joints; the room's frame, the
        floor at the episode's floor_z): plan (the prediction as the reference was given, frames 0..n-1), trk_pred and
        trk_gt (the robot at the reset and after every step, states 0..n-1; n = the steps of the video records). They
        are moved back from the lab sofa's frame by the inverse of datagen_to_csv.to_sofa_frame; frame 0 of all three
        is the truth's row at the window start and is checked against the placed trajectory. OUT_DIR/plan.json lists
        them with the scene file and the camera.
render  OUT_DIR/room/<id>/room.mp4 (848x480, 50 fps, the whole frame) and record.json with the pixel box that holds the
        robot in every frame, and the first frame against the same frame of the earlier playback.
zoom    OUT_DIR/zoom/<id>/room.mp4 (800x600, 50 fps): the box that holds the robot in a window's three sources, the
        same for all three, rendered natively through the wide camera's eye with a narrower field of view (the film
        shows it at 600x450). record.json has the camera setting, the robot's pixels of one row against where the
        camera puts its body centres, and the first frame against the earlier playback's picture of the same view,
        moved by the homography between the two cameras.
verify  the same comparison and the frame count over renders already made; the record is brought up to date.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

os.environ.setdefault("MUJOCO_GL", "osmesa")
REPO = "/data/halo/halo-repo"
FARM = "/data/halo/diag/vla2/farm5k"
PB_ITEMS = "/data/halo/diag/vla2/sync5k/playback/items"
NEW, SEED = "vla_d5000_s42", 11
SOURCES = ("plan", "trk_pred", "trk_gt")
# the dataset's (and the MuJoCo scene's) joint order; Isaac's records (the 50 Hz files, pair3_states.py) keep their own
CSV_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
FPS = 50
WIDE = (848, 480)                                           # the frame of the earlier playback and of datagen's own videos
OUT = (800, 600)                                            # "zoom": a room panel of the film is 4:3
MARGIN = 0.12                                               # as ops/vla_playback.crop


def wide_box(boxes):
    """[x0, y0, x1, y1] of the wide camera's frame (its 848 x 480 grown to a height of OUT, i.e. 1060 x 600) holding
    every box with a margin, 4:3 about its centre, slid inside the frame as far as it fits."""
    x0, y0, x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = (x1 - x0) * (1 + 2 * MARGIN), (y1 - y0) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(w, 4 / 3 * h), max(h, 3 / 4 * w)
    fw, fh = WIDE[0] * OUT[1] / WIDE[1], float(OUT[1])
    x0 = cx - w / 2 if w > fw else min(max(0.0, cx - w / 2), fw - w)
    y0 = cy - h / 2 if h > fh else min(max(0.0, cy - h / 2), fh - h)
    return [x0, y0, x0 + w, y0 + h]


def aim(cam, box):
    """Turn the free camera onto the centre of pixel box ``box`` with a field of view that makes the box fill OUT.
    The eye stays where it was, so this is the wide picture through a longer lens: its crop, up to the small
    projective difference of a changed aim. ThirdPerson's eye, axes and focal length are recomputed the way its
    constructor does it, so cam.box() projects with the new camera."""
    mj, wide_fwd = cam.mujoco, cam.fwd.copy()
    x0, y0, x1, y1 = box
    off = cam.right * ((x0 + x1) / 2 - WIDE[0] * OUT[1] / WIDE[1] / 2) + cam.up * (OUT[1] / 2 - (y0 + y1) / 2)
    d = cam.fwd + off / cam.K
    d = d / np.linalg.norm(d)
    lookat = cam.eye + d * cam.cam.distance
    cam.cam.lookat[:] = lookat
    cam.cam.azimuth, cam.cam.elevation = math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(d[2]))
    fovy = 2 * math.degrees(math.atan((y1 - y0) / (2 * cam.K)))
    cam.model.vis.global_.fovy = fovy
    el, az = math.radians(cam.cam.elevation), math.radians(cam.cam.azimuth)
    cam.fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    cam.up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
    cam.right = np.cross(cam.fwd, cam.up)
    cam.eye = np.array(lookat, float) - cam.fwd * cam.cam.distance
    cam.K = (OUT[1] / 2) / math.tan(math.radians(fovy) / 2)
    return {"fovy_deg": round(fovy, 4), "wide_fovy_deg": 61.3, "eye": cam.eye.round(6).tolist(), "lookat": np.array(lookat).round(6).tolist(),
            "distance": round(float(cam.cam.distance), 6), "aim_off_the_wide_axis_deg": round(math.degrees(math.acos(np.clip(np.dot(d, wide_fwd), -1, 1))), 4)}


def choose_camera(cam, every, what):
    """Aim the wide camera ``cam`` (ops/vla_playback.ThirdPerson, made with W, H = OUT) so that the robot of every row
    of every source in ``every`` is inside OUT, and return the setting, the wide-frame box it came from and how many
    times that box had to be widened. The box is grown to 4:3 and slid inside the wide frame, where the picture is the
    dataset's own with a longer lens; a robot that the wide frame itself cuts needs more than the frame."""
    # cam.box() measures from the corner of its own 800 x 600 frame, which is the middle of the wide one
    dx = (WIDE[0] * OUT[1] / WIDE[1] - OUT[0]) / 2
    box = wide_box([[b[0] + dx, b[1], b[2] + dx, b[3]] for b in (cam.box(r) for rs in every for r in rs)])
    wide = dict(fwd=cam.fwd.copy(), up=cam.up.copy(), right=cam.right.copy(), eye=cam.eye.copy(), K=cam.K)
    view, grown = None, 0
    for _ in range(8):
        view = aim(cam, box)
        allb = [cam.box(r) for rs in every for r in rs]      # every source, through the close-up camera
        if min(b[0] for b in allb) >= 8 and min(b[1] for b in allb) >= 8 and max(b[2] for b in allb) <= OUT[0] - 8 \
                and max(b[3] for b in allb) <= OUT[1] - 8:
            view["wide_axes"] = {"right": wide["right"].tolist(), "up": wide["up"].tolist(), "fwd": wide["fwd"].tolist(),
                                 "K": wide["K"]}          # the wide camera as ThirdPerson made it (pixels of a 600-high frame)
            return view, box, grown
        # Looking off the wide axis is not a plain enlargement of the wide picture (the scale changes a little across
        # the frame), so a robot near the frame's edge is not always where the box of the wide frame puts it: the box
        # is widened until every sphere of every source is well inside.
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = [cx - (x1 - x0) * 0.55, cy - (y1 - y0) * 0.55, cx + (x1 - x0) * 0.55, cy + (y1 - y0) * 0.55]
        grown += 1
        cam.fwd, cam.up, cam.right, cam.eye, cam.K = [wide[k].copy() for k in ("fwd", "up", "right", "eye")] + [wide["K"]]
    raise AssertionError(("the robot does not fit the close-up", what, box))


def qmul(a, b):
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def rot_angle(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.asarray(b, float) / np.linalg.norm(b, axis=-1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0, 1))


def sofa_to_room(rows, chair_xy, dyaw, sofa_xy, floor_z):
    """The inverse of datagen_to_csv.to_sofa_frame: the sofa's frame back to the room's, the floor put back."""
    out = np.array(rows, float, copy=True)
    c, s = math.cos(-dyaw), math.sin(-dyaw)
    rel = rows[:, :2] - sofa_xy
    out[:, 0] = chair_xy[0] + c * rel[:, 0] - s * rel[:, 1]
    out[:, 1] = chair_xy[1] + s * rel[:, 0] + c * rel[:, 1]
    out[:, 2] = rows[:, 2] + floor_z
    out[:, 3:7] = qmul([math.cos(-dyaw / 2), 0.0, 0.0, math.sin(-dyaw / 2)], rows[:, 3:7])
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def build(a):
    sys.path.insert(0, REPO + "/tracker/data/scripts")
    import datagen_to_csv as convert
    sofa_xy, sofa_yaw = convert.sofa_pose()
    man = json.load(open(a.cpu_inputs))
    os.makedirs(f"{a.out}/rows", exist_ok=True)
    items, checks = [], []
    for w in man["windows"]:
        k = w["window"]
        stem = f"w{k:02d}_ep{w['episode']}_s{w['start']}"
        pb_name = f"{w['room']}_{w['episode']}_s{w['start']}_{NEW}_{SEED}"
        pb = json.load(open(f"{PB_ITEMS}/{pb_name}/record.json"))
        n = min(int(json.load(open(f"{a.states}/st_w{k:02d}_{arm}.json"))["steps_recorded"]) for arm in ("pred", "gt"))
        pred = np.load(f"{a.npz}/labsofa_{stem}_pred.npz")
        jn = [str(x) for x in pred["joint_names"]]                      # Isaac's order
        order = [jn.index(name) for name in CSV_JOINTS]                 # Isaac's column of every dataset joint
        assert sorted(order) == list(range(29)), "the joint names are not the dataset's 29"
        srcs = {"plan": (pred["root_pos"][:n], pred["root_quat"][:n], pred["joint_pos"][:n])}
        for arm in ("pred", "gt"):
            z = np.load(f"{a.states}/st_w{k:02d}_{arm}.npz")
            assert [str(x) for x in z["joint_names"]] == jn and len(z["root_pos"]) >= n, (stem, arm)
            srcs[f"trk_{arm}"] = (z["root_pos"][:n], z["root_quat"][:n], z["joint_pos"][:n])
        ep_dir = glob.glob(f"{FARM}/{w['room']}/r0/s*/{w['room']}/episodes/episode_{w['episode']}")[0]
        q0 = np.load(f"{ep_dir}/traj.npz")["qpos"].astype(np.float64)[w["start"]]        # the truth at the window start
        chair = np.array(w["chair"]["xy"])
        for source in SOURCES:
            p, q, j = (np.asarray(v, np.float64) for v in srcs[source])
            j = j[:, order]                                             # Isaac's joint order -> the dataset's
            sofa = np.concatenate([p, q, j], axis=1)
            room = sofa_to_room(sofa, chair, w["dyaw_rad"], sofa_xy, w["floor_z"])
            back, _ = convert.to_sofa_frame(room, chair, w["chair"]["yaw"], sofa_xy, sofa_yaw)
            back[:, 2] -= w["floor_z"]                             # to_sofa_frame keeps heights; the Isaac floor is z = 0
            inv = max(float(np.abs(back[:, :3] - p).max()), float(np.abs(back[:, 7:] - j).max()), float(rot_angle(back[:, 3:7], q).max()))
            at0 = {"pos_m": float(np.abs(room[0, :3] - q0[:3]).max()), "rot_rad": float(rot_angle(room[0, 3:7], q0[3:7])),
                   "joint_rad": float(np.abs(room[0, 7:] - q0[7:]).max())}
            # the way back is the inverse up to the unit-norm error of the stored float32 quaternions (about 5e-8)
            assert inv < 1e-6, (stem, source, inv)
            # the robot's joints at the reset are the reference's clipped to Isaac's soft joint limits (the factor is
            # 0.9): the reference of w09 asks for an ankle roll just beyond the limit, so 0.05 rad is allowed there
            assert at0["pos_m"] < 1e-5 and at0["rot_rad"] < 1e-4, (stem, source, at0)
            assert at0["joint_rad"] < (1e-4 if source == "plan" else 0.05), (stem, source, at0)
            rows_path = f"{a.out}/rows/{stem}_{source}.npy"
            np.save(rows_path, room)
            checks.append(dict(window=k, source=source, round_trip_max=inv, frame0_vs_truth=at0))
            items.append({"id": f"{stem}_{source}", "window": k, "source": source, "rows": rows_path, "frames": int(n), "cls": w["class"],
                          "room": w["room"], "episode": w["episode"], "start": w["start"], "pb_item": pb_name,
                          "scene": pb["scene_file"], "eye": pb["camera"]["eye"], "target": pb["camera"]["target"]})
    json.dump({"what": "the tracker's execution moved back into the room's frame (2026-12-09)", "fps": FPS,
               "sofa": {"xy": sofa_xy.round(6).tolist(), "yaw": round(float(sofa_yaw), 6)}, "checks": checks, "items": items},
              open(f"{a.out}/plan.json", "w"), indent=1)
    print(f"built {len(items)} row files ({sum(i['frames'] for i in items)} frames) -> {a.out}/plan.json")
    for k in sorted({c["window"] for c in checks}):
        cs = [c for c in checks if c["window"] == k]
        print(f"  w{k:02d}: frames {next(i['frames'] for i in items if i['window'] == k)} | round trip max {max(c['round_trip_max'] for c in cs):.1e} | "
              f"frame 0 vs the truth at the window start: pos {max(c['frame0_vs_truth']['pos_m'] for c in cs):.1e} m, "
              f"rot {max(c['frame0_vs_truth']['rot_rad'] for c in cs):.1e} rad, joint {max(c['frame0_vs_truth']['joint_rad'] for c in cs):.1e} rad")


def render(a):
    sys.path.insert(0, "/data/halo/ops")
    import imageio.v2 as imageio
    import vla_playback as vp
    items = json.load(open(f"{a.out}/plan.json"))["items"]
    for it in (items if a.index is None else [items[a.index]]):
        t0 = time.time()
        rows = np.load(it["rows"])
        cam = vp.ThirdPerson(it["scene"], it["eye"], it["target"])
        d = f"{a.out}/{'smoke' if a.frames else 'room'}/{it['id']}"
        if a.frames:
            rows = rows[:a.frames]
        try:
            box = vp.crop([cam.box(r) for r in rows])
            os.makedirs(d, exist_ok=True)
            wr = imageio.get_writer(f"{d}/room.mp4", fps=FPS, macro_block_size=1)
            t1 = time.time()
            for r in rows:
                cam._pose(r)
                cam.renderer.update_scene(cam.data, camera=cam.cam)
                wr.append_data(cam.renderer.render())
            wr.close()
            t2 = time.time()
            # frame 0 is the window's first frame: the earlier playback drew that pose from the same camera
            pb = json.load(open(f"{PB_ITEMS}/{it['pb_item']}/record.json"))
            lead = int(pb["frames"]["lead"])
            ref = np.asarray(imageio.get_reader(f"{PB_ITEMS}/{it['pb_item']}/playback.mp4").get_data(lead))[..., :3]
            first = np.asarray(imageio.get_reader(f"{d}/room.mp4").get_data(0))[..., :3]
            diff = float(np.abs(first.astype(np.int32) - ref.astype(np.int32)).mean())
            assert diff < 6.0, f"the first frame differs from the earlier playback's frame of the same pose: {diff}"
        finally:
            cam.close()                                     # with OSMesa a context left open corrupts the next one
        mj = cam.mujoco                                          # the scene's robot joints, in qpos order, are the dataset's
        names = [mj.mj_id2name(cam.model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(cam.model.njnt) if cam.model.jnt_qposadr[i] >= 7]
        assert [n[:-6] if n.endswith("_joint") else n for n in names] == [n[:-6] for n in CSV_JOINTS], names
        assert cam.model.nq == 36, cam.model.nq
        rec = {"item": it, "frames": int(len(rows)), "fps": FPS, "crop": box, "scene_joint_order_is_the_dataset_one": True,
               "first_frame_vs_earlier_playback": {"frame": lead, "mean_abs": diff},
               "seconds": {"load": round(t1 - t0, 1), "render": round(t2 - t1, 1), "total": round(time.time() - t0, 1)}}
        json.dump(rec, open(f"{d}/record.json", "w"), indent=1)
        print(f"ROOM-OK {it['id']} frames {len(rows)} crop {box} | first frame vs the earlier playback: mean abs {diff:.2f} | {rec['seconds']}",
              flush=True)


FIRST_FRAME_CHECK = {"how": "the playback's frame moved by the homography from the wide camera to the close-up one; mean abs over the part of the close-up that lies inside it"}


def against_playback(first, ref, zoomcam, view):
    """Mean absolute difference between ``first``, a frame of the close-up, and ``ref``, the earlier playback's frame
    (848 x 480) moved by the homography from the wide camera to the close-up one: the same eye, turned; the focal
    length (``zoomcam["K"]``) and the axes (``zoomcam["right" | "up" | "fwd"]``) of the close-up, the wide camera's
    axes in ``view["wide_axes"]``. Pixels outside the playback's frame stay black and are left out, as is a margin of 8
    pixels inside its edge. Returns the difference, the same over every other pixel, the share of the frame compared
    and the moved picture."""
    # the rows of a picture run against the cameras' up axis
    wa = view["wide_axes"]
    kw = wa["K"] * WIDE[1] / OUT[1]
    Kw = np.diag([kw, -kw, 1.0]); Kw[0, 2], Kw[1, 2] = WIDE[0] / 2, WIDE[1] / 2
    Kz = np.diag([zoomcam["K"], -zoomcam["K"], 1.0]); Kz[0, 2], Kz[1, 2] = OUT[0] / 2, OUT[1] / 2
    Rz = np.stack([zoomcam["right"], zoomcam["up"], zoomcam["fwd"]])
    Rw = np.stack([wa["right"], wa["up"], wa["fwd"]])
    M = np.linalg.inv(Kz @ Rz @ Rw.T @ np.linalg.inv(Kw))     # a pixel of the close-up -> one of the playback
    coeffs = tuple((M / M[2, 2]).ravel()[:8])
    canvas = np.asarray(Image.fromarray(ref.astype(np.uint8)).transform(OUT, Image.PERSPECTIVE, coeffs, Image.BILINEAR), np.float32)
    white = Image.new("L", WIDE, 255).transform(OUT, Image.PERSPECTIVE, coeffs, Image.BILINEAR).filter(ImageFilter.MinFilter(17))
    valid = np.asarray(white, np.float32) >= 255                 # 8 pixels inside the edge of the playback's frame
    assert valid.mean() > 0.2, ("the playback's frame covers too little of the close-up", float(valid.mean()))
    diff = float(np.abs(first - canvas)[valid].mean())
    full = float(np.abs(first[::2, ::2] - canvas[::2, ::2])[valid[::2, ::2]].mean())
    return diff, full, round(float(np.asarray(white, np.float32).mean() / 255), 4), canvas


def playback_frame(it):
    """The earlier playback's frame of the window's first frame (the lead frames come first in its film)."""
    sys.path.insert(0, "/data/halo/ops")
    import imageio.v2 as imageio
    pb = json.load(open(f"{PB_ITEMS}/{it['pb_item']}/record.json"))
    lead = int(pb["frames"]["lead"])
    return lead, np.asarray(imageio.get_reader(f"{PB_ITEMS}/{it['pb_item']}/playback.mp4").get_data(lead))[..., :3].astype(np.float32)


def zoom(a):
    """One item rendered natively at OUT: what "render" would crop out of its wide frame and the film would enlarge."""
    sys.path.insert(0, "/data/halo/ops")
    import imageio.v2 as imageio
    import vla_playback as vp
    vp.W, vp.H = OUT                # ThirdPerson takes its frame size from the module; its fovy is still the wide camera's
    S = OUT[1] / WIDE[1]            # the wide frame in these pixels: 1060 x 600 (its 848 x 480 times 1.25)
    items = json.load(open(f"{a.out}/plan.json"))["items"]
    for it in (items if a.index is None else [items[a.index]]):
        t0 = time.time()
        rows = np.load(it["rows"])
        cam = vp.ThirdPerson(it["scene"], it["eye"], it["target"])
        d = f"{a.out}/{'zoom_smoke' if a.frames else 'zoom'}/{it['id']}"
        if a.frames:
            rows = rows[:a.frames]
        try:
            sib = [i for i in items if i["window"] == it["window"]]
            every = [np.load(i["rows"]) for i in sib]
            # one camera for the window's three sources (each of the three renders finds the same one): the same
            # picture in all three panels of a clip, the chair where it is in each
            view, box, grown = choose_camera(cam, every, it["id"])
            os.makedirs(d, exist_ok=True)
            # the drawn robot against the camera's projection at this setting: a segmentation pass of one row has
            # the robot's pixels inside the box of the spheres about its body centres, and fills a like part of it
            boxes = [cam.box(r) for r in rows]
            mask = cam.mask_box(rows[len(rows) // 2])
            mj = cam.mujoco
            b = boxes[len(rows) // 2]
            # 24 pixels (3 % of the frame) of a mesh past the sphere of its body's centre are tolerated
            slack = 24
            inside = b[0] - slack <= mask[0] and b[1] - slack <= mask[1] and mask[2] <= b[2] + slack and mask[3] <= b[3] + slack
            fill = (mask[2] - mask[0]) / (b[2] - b[0])
            assert inside and 0.2 < fill < 1.0, ("the robot's pixels are not where the camera puts its body spheres", mask, b)
            wr = imageio.get_writer(f"{d}/room.mp4", fps=FPS, macro_block_size=1)
            t1 = time.time()
            for r in rows:
                cam._pose(r)
                cam.renderer.update_scene(cam.data, camera=cam.cam)
                wr.append_data(cam.renderer.render())
            wr.close()
            t2 = time.time()
            wb = [v / S for v in box]                               # the box in the playback's own pixels
            lead, ref = playback_frame(it)
            first = np.asarray(imageio.get_reader(f"{d}/room.mp4").get_data(0))[..., :3].astype(np.float32)
            zoomcam = dict(K=cam.K, right=cam.right, up=cam.up, fwd=cam.fwd)
        finally:
            cam.close()
        diff, full, share, canvas = against_playback(first, ref, zoomcam, view)
        if a.frames:                                        # the try-out keeps both pictures to look at
            Image.fromarray(first.astype(np.uint8)).save(f"{d}/check_first.png")
            Image.fromarray(canvas.astype(np.uint8)).save(f"{d}/check_canvas.png")
        # the playback's frame is enlarged and compressed, which leaves a few levels; a camera wrong by a
        # degree of aim or 3 % of field of view is far above that
        assert diff < 10.0, f"the first frame differs from the earlier playback's picture of the same pose: {diff:.2f} (every other pixel {full:.2f})"
        names = [mj.mj_id2name(cam.model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(cam.model.njnt) if cam.model.jnt_qposadr[i] >= 7]
        assert [n[:-6] if n.endswith("_joint") else n for n in names] == [n[:-6] for n in CSV_JOINTS], names
        assert cam.model.nq == 36, cam.model.nq
        rec = {"item": it, "frames": int(len(rows)), "fps": FPS, "out": list(OUT), "view": view,
               "wide_box_px_848x480": [round(v, 1) for v in wb], "box_widened_times": grown, "share_of_the_frame_inside_the_wide_frame": share,
               "robot_boxes_inside_frame": True, "mask_vs_body_spheres": {"row": len(rows) // 2, "mask": mask, "spheres": b, "fill": round(fill, 4)},
               "first_frame_vs_earlier_playback": FIRST_FRAME_CHECK | {"frame": lead, "mean_abs": diff, "mean_abs_every_other_pixel": full},
               "seconds": {"load": round(t1 - t0, 1), "render": round(t2 - t1, 1), "total": round(time.time() - t0, 1)}}
        json.dump(rec, open(f"{d}/record.json", "w"), indent=1)
        print(f"ROOM-OK {it['id']} frames {len(rows)} wide box {rec['wide_box_px_848x480']} fovy {view['fovy_deg']:.1f} aim {view['aim_off_the_wide_axis_deg']:.1f} deg widened {grown} | "
              f"mask fill {fill:.2f} | first frame vs the earlier playback: {diff:.2f} (every other pixel {full:.2f}) | {rec['seconds']}", flush=True)



def verify(a):
    """The checks of "zoom" over renders already made, without rendering: each one's camera is found again from
    plan.json and must be the one in its record; frame 0 of its room.mp4 is compared with the earlier playback's
    picture of the same view (against_playback); the file must have the frames the record says. The record gets the
    wide camera's axes and this comparison's numbers (an older record carried another, looser comparison)."""
    sys.path.insert(0, "/data/halo/ops")
    import imageio.v2 as imageio
    import vla_playback as vp
    vp.W, vp.H = OUT
    items = json.load(open(f"{a.out}/plan.json"))["items"]
    for it in (items if a.index is None else [items[a.index]]):
        t0 = time.time()
        sib = [i for i in items if i["window"] == it["window"]]
        cam = vp.ThirdPerson(it["scene"], it["eye"], it["target"])
        try:
            view, box, grown = choose_camera(cam, [np.load(i["rows"]) for i in sib], it["id"])
            zoomcam = dict(K=cam.K, right=cam.right.copy(), up=cam.up.copy(), fwd=cam.fwd.copy())
        finally:
            cam.close()
        d = f"{a.out}/zoom/{it['id']}"
        rec = json.load(open(f"{d}/record.json"))
        stale = [k for k in ("fovy_deg", "eye", "lookat", "distance", "aim_off_the_wide_axis_deg") if rec["view"].get(k) != view[k]]
        assert not stale, ("the render was made through another camera", it["id"], stale)
        first = np.asarray(imageio.get_reader(f"{d}/room.mp4").get_data(0))[..., :3].astype(np.float32)
        n = sum(1 for _ in imageio.get_reader(f"{d}/room.mp4"))    # every frame of the file (a reader starts over when iterated)
        assert n == rec["frames"] == it["frames"], (it["id"], n, rec["frames"], it["frames"])
        lead, ref = playback_frame(it)
        diff, full, share, _ = against_playback(first, ref, zoomcam, view)
        wb = [v / (OUT[1] / WIDE[1]) for v in box]                   # the box in the playback's own pixels
        rec.update(view=view, share_of_the_frame_inside_the_wide_frame=share, box_widened_times=grown,
                   wide_box_px_848x480=[round(v, 1) for v in wb],
                   first_frame_vs_earlier_playback=FIRST_FRAME_CHECK | {"frame": lead, "mean_abs": diff, "mean_abs_every_other_pixel": full},
                   verified={"by": "pair3_room.py verify", "seconds": round(time.time() - t0, 1)})
        json.dump(rec, open(f"{d}/record.json.tmp", "w"), indent=1)
        os.replace(f"{d}/record.json.tmp", f"{d}/record.json")
        print(f"VERIFY-OK {it['id']} frames {n} fovy {view['fovy_deg']:.1f} widened {grown} | first frame vs the earlier playback: {diff:.2f} "
              f"(every other pixel {full:.2f}) over {share:.1%} of the frame | {time.time() - t0:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["build", "render", "zoom", "verify"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", help="build: pair3_states.py's records")
    ap.add_argument("--npz", help="build: the twenty 50 Hz motion files")
    ap.add_argument("--cpu_inputs", help="build: the input manifest of ops/pair3_inputs.py")
    ap.add_argument("--index", type=int, help="render: only this item of plan.json")
    ap.add_argument("--frames", type=int, help="render: only the first so many frames, into OUT_DIR/smoke (a try-out)")
    a = ap.parse_args()
    {"build": build, "render": render, "zoom": zoom, "verify": verify}[a.cmd](a)


if __name__ == "__main__":
    main()
