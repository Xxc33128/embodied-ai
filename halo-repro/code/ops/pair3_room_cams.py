#!/usr/bin/env python3
"""Pairing test (2026-12-09): the close-up camera of every window of plan.json, without rendering.

    MUJOCO_GL=osmesa python /data/halo/ops/pair3_room_cams.py --out OUT_DIR

Prints a JSON line a window: the setting of pair3_room.choose_camera (what "pair3_room.py zoom" renders with) and
the settings already written in OUT_DIR/zoom/<id>/record.json. A render made with another setting is not current.
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/data/halo/ops")
import pair3_room as pr  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import vla_playback as vp
    vp.W, vp.H = pr.OUT
    items = json.load(open(f"{a.out}/plan.json"))["items"]
    for k in sorted({i["window"] for i in items}):
        sib = [i for i in items if i["window"] == k]
        cam = vp.ThirdPerson(sib[0]["scene"], sib[0]["eye"], sib[0]["target"])
        try:
            view, box, grown = pr.choose_camera(cam, [np.load(i["rows"]) for i in sib], f"window {k}")
        finally:
            cam.close()
        old = {}
        for i in sib:
            f = f"{a.out}/zoom/{i['id']}/record.json"
            r = json.load(open(f)) if os.path.exists(f) else None
            # the setting without the wide camera's axes, which only the current records carry
            keys = ("fovy_deg", "eye", "lookat", "distance", "aim_off_the_wide_axis_deg")
            first = None if r is None else r["first_frame_vs_earlier_playback"].get("mean_abs")
            old[i["source"]] = None if r is None else {"same": all(r["view"][k] == view[k] for k in keys), "current": "wide_axes" in r["view"],
                                                       "fovy": r["view"]["fovy_deg"], "widened": r.get("box_widened_times", 0), "first": first}
        print(json.dumps({"window": k, "fovy": view["fovy_deg"], "aim": view["aim_off_the_wide_axis_deg"], "widened": grown,
                          "box": [round(v / (pr.OUT[1] / pr.WIDE[1]), 1) for v in box], "renders": old}), flush=True)


if __name__ == "__main__":
    main()
