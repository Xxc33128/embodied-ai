"""C-line: fabricate a minimal Infinigen-compatible scene dir for the MuJoCo render backend.

Produces <out>/asset/scan.obj (empty box room, Z-up, [0,W]x[0,D]) and <out>/scene_analysis.json
matching render/synthetic_scene/analyze_scene.py's SceneAnalysis schema (asdict form).
Occupancy is rebuilt at render time from room + assets (empty list -> free room + wall margin).

Usage: python make_canonical_scene.py [out_dir]   (default /data/halo/data/scenes/room01)
"""
import json
import os
import sys

W, D, H = 6.0, 6.0, 2.8
OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/halo/data/scenes/room01"

os.makedirs(os.path.join(OUT, "asset"), exist_ok=True)

# ---- scan.obj: floor + 4 walls + ceiling as quad groups ----
groups = {
    "floor": ([[0, 0, 0], [W, 0, 0], [W, D, 0], [0, D, 0]], [[0, 2, 1, 3]]),
    "ceiling": ([[0, 0, H], [W, 0, H], [W, D, H], [0, D, H]], [[0, 1, 2, 3]]),
    "wall_x0": ([[0, 0, 0], [0, D, 0], [0, D, H], [0, 0, H]], [[0, 2, 3, 1]]),
    "wall_x1": ([[W, 0, 0], [W, D, 0], [W, D, H], [W, 0, H]], [[0, 1, 2, 3]]),
    "wall_y0": ([[0, 0, 0], [W, 0, 0], [W, 0, H], [0, 0, H]], [[0, 1, 3, 2]]),
    "wall_y1": ([[0, D, 0], [W, D, 0], [W, D, H], [0, D, H]], [[0, 2, 3, 1]]),
}
lines = []
vi = 1
for name, (verts, faces) in groups.items():
    lines.append(f"o room.{name}")
    for v in verts:
        lines.append(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
    for f in faces:
        a, b, c, d = (vi + k for k in f)
        lines.append(f"f {a} {b} {c} {d}")
    vi += len(verts)
with open(os.path.join(OUT, "asset", "scan.obj"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ---- scene_analysis.json ----
analysis = {
    "scene": os.path.basename(OUT.rstrip("/")),
    "scene_dir": OUT,
    "room": {"W": W, "D": D, "H": H, "floor_z": 0.0},
    "floor_z": 0.0,
    "scene_bbox_min": [0.0, 0.0, 0.0],
    "scene_bbox_max": [W, D, H],
    "assets": [],
    "occupancy": {"cell": 0.10, "note": "rebuilt at render time from room+assets (empty room)"},
    "spawn": {"pos_zup": [W / 2, D / 2, 0.0], "yaw": 0.0},
    "sofa": {},
    "tpv_views": [
        {"pos": [W / 2, -1.2, 1.7], "look_at": [W / 2, D / 2, 0.9], "score": 1.0, "kind": "manual"},
        {"pos": [-1.2, D / 2, 1.7], "look_at": [W / 2, D / 2, 0.9], "score": 0.9, "kind": "manual"},
    ],
    "notes": ["hand-made canonical empty room (C-line minimal loop)"],
}
with open(os.path.join(OUT, "scene_analysis.json"), "w") as f:
    json.dump(analysis, f, indent=1)

print(f"wrote {OUT}/asset/scan.obj ({vi-1} verts) + scene_analysis.json")
