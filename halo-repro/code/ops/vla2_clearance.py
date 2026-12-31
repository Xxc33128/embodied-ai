"""Clearance between the robot and the room's furniture over rendered episodes (inside the halo-npu container).

  python /data/halo/ops/vla2_clearance.py OUT_ROOT/ROOM GID [GID ...] [--scene SCENE_DIR]
                                             (SCENE_DIR defaults to /data/halo/data/scenes/vla2/<ROOM>)

The furniture is the set of axis-aligned boxes of the room's scene_analysis.json: the objects counted as obstacles,
except the skirting boards (thin strips all around the room whose box is the whole floor; 2026-12-02: every clip
measured -0.07 m against that box). Walls, floor and ceiling are structural and left out, and the episode's own chair
is not in the analysis. The boxes are added to the room's MuJoCo scene with collision disabled, the robot is put through
forward kinematics frame by frame with the saved qpos, and MuJoCo's geom distance is taken between every robot geom and
every box. Printed per episode: the smallest distance over the whole motion (negative = the robot's collision geometry
overlaps a furniture box; distances of 0.5 m mean 0.5 m or more, the query's cap), the frame it occurs at and the three
nearest pieces of furniture. Written to OUT_ROOT/ROOM/logs/clearance.json.
"""
import json
import os
import sys
import time

import mujoco
import numpy as np

HOLDER = "furniture_check"


def furniture_boxes(analysis):
    boxes = []
    for a in analysis["assets"]:
        if a.get("is_obstacle") and "skirting" not in a["cls"] and a.get("bbox_min") and a.get("bbox_max"):
            lo, hi = np.array(a["bbox_min"], float), np.array(a["bbox_max"], float)
            boxes.append(((lo + hi) / 2, np.maximum((hi - lo) / 2, 0.005), a["cls"]))
    return boxes


def build(xml, boxes):
    spec = mujoco.MjSpec.from_file(xml)
    holder = spec.worldbody.add_body(name=HOLDER, pos=[0, 0, 0])
    for c, h, _ in boxes:
        g = holder.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size, g.pos, g.contype, g.conaffinity = h, c, 0, 0
    return spec.compile()


def robot_geoms(m):
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if root < 0:   # the body carrying the free joint
        root = next(m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    geoms = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b > 0 and b != root:
            b = m.body_parentid[b]
        if b == root and m.geom_contype[g] + m.geom_conaffinity[g] > 0 and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
            geoms.append(g)
    return geoms


def clearance(m, box_geoms, rgeoms, qpos):
    """(smallest distance, its frame, per-box smallest distance)."""
    d = mujoco.MjData(m)
    per_box = {b: 1e9 for b in box_geoms}
    best = (1e9, -1)
    for t in range(len(qpos)):
        d.qpos[:] = 0
        nq = min(len(qpos[t]), m.nq)
        d.qpos[:nq] = qpos[t, :nq]
        mujoco.mj_forward(m, d)
        for r in rgeoms:
            for b in box_geoms:
                dist = mujoco.mj_geomDistance(m, d, r, b, 0.5, None)
                if dist < per_box[b]:
                    per_box[b] = dist
                if dist < best[0]:
                    best = (dist, t)
    return best[0], best[1], per_box


def main():
    args = sys.argv[1:]
    scene = args[args.index("--scene") + 1] if "--scene" in args else f"/data/halo/data/scenes/vla2/{os.path.basename(args[0].rstrip('/'))}"
    gids = [int(g) for g in args if g.isdigit()]
    root = args[0].rstrip("/")
    xml = f"{root}/_mjscene/scene_with_robot.xml"
    boxes = furniture_boxes(json.load(open(os.path.join(scene, "scene_analysis.json"))))
    m = build(xml, boxes)
    holder = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, HOLDER)
    box_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == holder]
    first, rgeoms = min(box_geoms), robot_geoms(m)
    print(f"{len(boxes)} furniture boxes, {len(rgeoms)} robot geoms; scene {xml}")
    results = {}
    for g in gids:
        f = f"{root}/episodes/episode_{g}/traj.npz"
        if not os.path.isfile(f):
            print(f"episode_{g}: no traj.npz yet")
            continue
        t0 = time.time()
        q = np.load(f)["qpos"].astype(np.float64)
        dist, t, per_box = clearance(m, box_geoms, rgeoms, q)
        nearest = sorted(per_box.items(), key=lambda kv: kv[1])[:3]
        results[g] = {"clearance_m": round(float(dist), 3), "frame": int(t),
                      "nearest": [[boxes[k - first][2], round(float(v), 3)] for k, v in nearest]}
        print(f"episode_{g}: clearance {dist:+.3f} m at frame {t} of {len(q)}; nearest {results[g]['nearest']}; {time.time() - t0:.1f} s")
    json.dump(results, open(f"{root}/logs/clearance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
