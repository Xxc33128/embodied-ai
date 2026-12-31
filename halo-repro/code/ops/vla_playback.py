#!/usr/bin/env python3
"""Kinematic playback of archived open-loop predictions (2026-12-09).

The G1 follows a predicted window inside the room, the placement and the third-person camera the clip was rendered
with. The window's 36 rows are put back into the room's frame with the pose the clip's placed trajectory holds at the
window start (the inverse of data/traj_extract.py's yaw-only gauge), the rows before the window are the clip's own, and
only the third-person view is rendered. No physics and no tracker: the robot is set to the predicted joint angles frame
by frame, which is what datagen/render/mujoco/replay.py does for the dataset itself.

Inside the halo-npu container, CPU only (the container's own python is the one the farm rendered with):
  MUJOCO_GL=osmesa python /data/halo/ops/vla_playback.py --sel SELECTION.json --out OUT_DIR [--index I] [--check 3]

SELECTION.json is ops/vla_playback_select.py's list; --index renders one item. Per item OUT_DIR/<id>/ gets playback.mp4
(the third-person view, 30 fps: the clip's frames ahead of the window, then the prediction up to its last real frame),
playback_qpos.npy (the rows rendered), gt_tpv.mp4 (the clip's own third-person video, a copy), fpv_s<st>.png (the frame
the model was shown) and record.json, whose "crop" is the pixel box (x0, y0, x1, y1; the same camera for both videos) that
holds the robot in every frame shown, playback and clip alike: 18 cm spheres about the robot's body centres, projected
with the free camera, checked against segmentation masks on --check frames. Three checks stop the render if one fails:
  context   the archived prediction's first 15 rows equal the window's (they are the given context)
  inverse   the clip's own rows rebuilt from its 36-row window equal the placed trajectory (1e-5)
  rerender  --check of the clip's frames rendered here against the same frames of gt_tpv.mp4 (mean absolute
             difference under --max-diff levels of 255; the mp4 is compressed)
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
DATAGEN = "/data/halo/halo-repo/datagen"
FARM = "/data/halo/diag/vla2/farm5k"
SCENES = "/data/halo/data/scenes/vla2"
EVAL_ROOT = "/data/halo/diag/vla2/sync5k/eval_v10"
P, FPS, W, H = 15, 30, 848, 480
_OPEN = []                                                  # cameras still holding a GL context (closed after an item, or an error)
sys.path.insert(0, DATAGEN)


# ── quaternions [w, x, y, z] in float64 (generator/data/quaternion.py works in float32) ──────────────────
def qmul(a, b):
    w1, x1, y1, z1 = (a[..., i] for i in range(4))
    w2, x2, y2, z2 = (b[..., i] for i in range(4))
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qrot(q, v):
    qv = np.zeros(v.shape[:-1] + (4,))
    qv[..., 1:] = v
    return qmul(qmul(q, qv), q * np.array([1.0, -1.0, -1.0, -1.0]))[..., 1:]


def yaw_of(q):
    w, x, y, z = (q[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(y):
    h = 0.5 * y
    z = np.zeros_like(h)
    return np.stack([np.cos(h), z, z, np.sin(h)], -1)


def to_room(win, pos0, quat0):
    """[T, 36] yaw-gauged window -> [T, 36] rows (pelvis xyz, pelvis quat wxyz made unit, 29 joints) about the anchor pose."""
    qz = yaw_quat(yaw_of(quat0))
    pos = pos0 + qrot(qz, win[:, 29:32])
    quat = qmul(qz, win[:, 32:36])
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return np.concatenate([pos, quat, win[:, :29]], -1)


class ThirdPerson:
    """The third-person camera of render/mujoco/replay.py (a free camera looking from eye at target), one model load."""

    def __init__(self, xml, eye, target):
        import mujoco

        self.mujoco = mujoco
        model = mujoco.MjModel.from_xml_path(xml)
        model.vis.global_.fovy = 61.3
        self.model, self.data = model, mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=H, width=W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        fwd = np.array(target, float) - np.array(eye, float)
        cam.distance = float(np.linalg.norm(fwd))
        fwd = fwd / cam.distance
        cam.lookat[:] = np.array(target, float)
        cam.elevation = float(np.degrees(np.arcsin(fwd[2])))
        cam.azimuth = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
        self.cam = cam
        self.seconds = 0.0
        _OPEN.append(self)
        el, az = np.radians(cam.elevation), np.radians(cam.azimuth)
        self.fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
        self.right = np.cross(self.fwd, self.up)
        self.eye = np.array(target, float) - self.fwd * cam.distance
        self.K = (H / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)
        pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        assert pelvis > 0, "no body named pelvis: the robot's bodies cannot be told from the room's"
        robot = set()
        for b in range(model.nbody):                                # the pelvis and every body under it
            a = b
            while a > 0 and a != pelvis:
                a = model.body_parentid[a]
            if a == pelvis:
                robot.add(b)
        self.bodies = np.array(sorted(robot))
        self.geoms = np.flatnonzero(np.isin(model.geom_bodyid, self.bodies))

    def _pose(self, r):
        nq = min(len(r), self.model.nq)
        self.data.qpos[:nq] = r[:nq]
        self.mujoco.mj_forward(self.model, self.data)

    def box(self, r, radius=0.18):
        """Pixel box [x0, y0, x1, y1] of spheres of ``radius`` about the robot's body centres in row ``r``."""
        self._pose(r)
        q = self.data.xpos[self.bodies] - self.eye
        x, y, z = q @ self.right, q @ self.up, q @ self.fwd
        k = self.K / z
        rp = radius * k
        return [float((x * k).min() + W / 2 - rp.max()), float((H / 2 - y * k).min() - rp.max()),
                float((x * k).max() + W / 2 + rp.max()), float((H / 2 - y * k).max() + rp.max())]

    def mask_box(self, r):
        """The robot's pixels in row ``r`` from a segmentation pass (the check of ``box``)."""
        self._pose(r)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.cam)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        ys, xs = np.nonzero(np.isin(seg[..., 0], self.geoms) & (seg[..., 1] == int(self.mujoco.mjtObj.mjOBJ_GEOM)))
        assert len(xs), "the robot has no pixel in the segmentation pass"
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    def frames(self, rows):
        t0, out = time.time(), []
        for r in rows:
            self._pose(r)
            self.renderer.update_scene(self.data, camera=self.cam)
            out.append(self.renderer.render().copy())
        self.seconds += time.time() - t0
        return out


    def close(self):
        self.renderer.close()
        if self in _OPEN:
            _OPEN.remove(self)




def crop(boxes, margin=0.12, aspect=4 / 3):
    """One box inside the frame, of ``aspect``, holding every box with a margin."""
    x0, y0, x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
    x0 -= margin * (x1 - x0); x1 += margin * (x1 - x0); y0 -= margin * (y1 - y0); y1 += margin * (y1 - y0)
    if (x1 - x0) / (y1 - y0) < aspect:
        c = (x0 + x1) / 2; x0, x1 = c - aspect * (y1 - y0) / 2, c + aspect * (y1 - y0) / 2
    else:
        c = (y0 + y1) / 2; y0, y1 = c - (x1 - x0) / aspect / 2, c + (x1 - x0) / aspect / 2
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(W), x1), min(float(H), y1)
    return [round(x0), round(y0), round(x1), round(y1)]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def one(it, out, check, max_diff):
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from render.tpv import select_infinigen_tpv

    t0 = time.time()
    room, ep, st, real = it["room"], it["ep"], it["st"], it["real"]
    hits = sorted(glob.glob(f"{FARM}/{room}/r*/s*/{room}/episodes/episode_{ep}/traj.npz"))
    assert len(hits) == 1, (room, ep, hits)
    traj = hits[0]
    ep_dir = os.path.dirname(traj)
    root = os.path.dirname(os.path.dirname(ep_dir))                 # the shard's output root (episodes/ is one below)
    Q = np.load(traj)["qpos"].astype(np.float64)
    assert Q.shape[1] == 36 and len(Q) == it["L"], (Q.shape, it["L"])
    pf = f"{EVAL_ROOT}/{it['weight']}/{ep}/natural__{it['weight']}__{it['seed']}__s{st}.pt"
    r = torch.load(pf, map_location="cpu", weights_only=True)
    assert int(r["episode_idx"]) == ep and int(r["frame_idx"]) == st and int(r["real"]) == real
    pred, gt = r["pred"].numpy().astype(np.float64), r["gt"].numpy().astype(np.float64)
    assert pred.shape == gt.shape == (150, 36)

    # check 1-2: the given context, and the inverse of the window's gauge on the clip's own rows
    # q and -q are one rotation and the stored signs are arbitrary: quaternions are compared sign-aligned
    pq = pred[:P, 32:36] * np.sign((pred[:P, 32:36] * gt[:P, 32:36]).sum(1, keepdims=True))
    ctx = {"joints": float(np.abs(pred[:P, :29] - gt[:P, :29]).max()), "pelvis_pos": float(np.abs(pred[:P, 29:32] - gt[:P, 29:32]).max()),
           "pelvis_quat": float(np.abs(pq - gt[:P, 32:36]).max())}
    context = max(ctx.values())
    pos0, quat0 = Q[st, :3], Q[st, 3:7]
    inv = to_room(gt[:real], pos0, quat0) - Q[st:st + real]
    inverse = float(np.abs(inv[:, :7]).max())
    assert context < 1e-4, f"the prediction's first {P} rows are not the window's: {ctx}"
    assert inverse < 1e-5, f"the clip's rows rebuilt from its window differ from the placed trajectory: {inverse}"
    a = max(0, st - it["lead"])
    rows = np.concatenate([Q[a:st], to_room(pred[:real], pos0, quat0)])
    assert len(rows) == st - a + real

    # the scene file the shard rendered this episode from: its episodes in the sorted order of _npy/episode_*
    npys = sorted(glob.glob(f"{root}/_npy/episode_*/g1_qpos.npy"))
    ei = npys.index(f"{root}/_npy/episode_{ep}/g1_qpos.npy")
    m = re.search(r"^\s*\[(\d+)/\d+\] episode_%d " % ep, open(f"{root}/logs/render.log", errors="replace").read(), re.M)
    assert m and int(m.group(1)) - 1 == ei, (ei, m and m.group(0))
    xml = f"{root}/_mjscene/episode_{ei:04d}_scene.xml"
    analysis = json.load(open(f"{SCENES}/{room}/scene_analysis.json"))
    eye, target = select_infinigen_tpv(analysis, Q[:, :2], float(analysis["floor_z"]))

    gt_frames = [np.asarray(f)[..., :3] for f in imageio.mimread(f"{ep_dir}/tpv.mp4", memtest=False)]
    assert len(gt_frames) == it["L"], (len(gt_frames), it["L"])
    cam = ThirdPerson(xml, eye, target)
    t_load = time.time() - t0
    lead = st - a
    cmp = []
    if check > 0:
        # the first, the last before the window and the last context row: rows the playback shares with the clip
        idx = sorted({0, max(lead - 1, 0), min(lead + P - 1, len(rows) - 1)})[:check]
        for i, f in zip(idx, cam.frames([rows[i] for i in idx])):
            d = np.abs(f.astype(np.int32) - gt_frames[a + i].astype(np.int32))
            cmp.append({"frame": a + i, "mean_abs": float(d.mean()), "p99": float(np.percentile(d, 99)), "max": int(d.max())})
        assert max(c["mean_abs"] for c in cmp) < max_diff, f"the clip's frames re-rendered here differ from its video: {cmp}"
    gt_rows = Q[a:st + real]
    boxes = [cam.box(r) for r in rows] + [cam.box(r) for r in gt_rows]
    box_check = []
    if check > 0:
        for i in idx:
            pb, mb = cam.box(rows[i]), cam.mask_box(rows[i])
            box_check.append({"frame": a + i, "projected": [round(v, 1) for v in pb], "mask": mb})
        assert all(c["projected"][0] <= c["mask"][0] + 2 and c["projected"][1] <= c["mask"][1] + 2 and
                   c["projected"][2] >= c["mask"][2] - 2 and c["projected"][3] >= c["mask"][3] - 2 for c in box_check), \
            f"the robot's projected box does not hold its pixels: {box_check}"
    box = crop(boxes)

    frames = cam.frames(rows)
    d = f"{out}/{it['id']}"
    os.makedirs(d, exist_ok=True)
    t1 = time.time()
    imageio.mimsave(f"{d}/playback.mp4", frames, fps=FPS, macro_block_size=1)
    t_enc = time.time() - t1
    cam.close()
    np.save(f"{d}/playback_qpos.npy", rows.astype(np.float32))
    shutil.copyfile(f"{ep_dir}/tpv.mp4", f"{d}/gt_tpv.mp4")
    fp = f"{root}/dataset/frames/observation.images.fpv_cam/episode_{ep:06d}.pt"
    fr = torch.load(fp, map_location="cpu", weights_only=True)
    if isinstance(fr, dict):
        fr = next(v for v in fr.values() if getattr(v, "dim", lambda: 0)() == 4)
    assert len(fr) == it["L"], (tuple(fr.shape), it["L"])
    Image.fromarray(fr[st].permute(1, 2, 0).numpy() if fr.shape[1] == 3 else fr[st].numpy()).save(f"{d}/fpv_s{st}.png")
    rec = {"item": it, "scene_file": xml, "scene_episode_index": ei, "camera": {"eye": list(map(float, eye)), "target": list(map(float, target))},
           "frames": {"lead": lead, "prediction": real, "total": len(rows), "fps": FPS}, "crop": box,
           "checks": {"context_max_abs_diff": ctx, "inverse_on_gt_max_abs_diff": inverse, "rerender_vs_video": cmp,
                      "robot_box_vs_mask": box_check},
           "sources": {"prediction": pf, "prediction_sha256": sha256(pf), "traj": traj, "traj_sha256": sha256(traj), "fpv_frames": fp},
           "seconds": {"load": round(t_load, 1), "render": round(cam.seconds, 1), "encode": round(t_enc, 1), "total": round(time.time() - t0, 1)}}
    json.dump(rec, open(f"{d}/record.json", "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", type=int, default=None, help="render only this item of the selection")
    ap.add_argument("--check", type=int, default=3, help="clip frames to re-render against the clip's video (0: none)")
    ap.add_argument("--max-diff", type=float, default=6.0, help="largest mean absolute difference accepted (levels of 255)")
    a = ap.parse_args()
    items = json.load(open(a.sel))
    items = items if a.index is None else [items[a.index]]
    os.makedirs(a.out, exist_ok=True)
    for it in items:
        try:
            rec = one(it, a.out, a.check, a.max_diff)
        finally:
            for c in list(_OPEN):                            # with OSMesa a context left open corrupts the next one
                c.close()
        c = rec["checks"]
        print(f"PLAYBACK-OK {it['id']} frames {rec['frames']['total']} (lead {rec['frames']['lead']}, prediction {rec['frames']['prediction']}) | "
              f"context max {max(c['context_max_abs_diff'].values()):.1e} inverse {c['inverse_on_gt_max_abs_diff']:.1e} re-render mean abs "
              f"{[round(x['mean_abs'], 2) for x in c['rerender_vs_video']]} crop {rec['crop']} | {rec['seconds']}", flush=True)


if __name__ == "__main__":
    main()
