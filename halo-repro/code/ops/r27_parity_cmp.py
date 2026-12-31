"""R27: put the two parity records side by side (play.py single environment vs r27_eval.py with one environment)."""
import json
import sys

import numpy as np

o, seed = sys.argv[1], sys.argv[2]
p = json.load(open(f"{o}/play_s{seed}.json"))
e = json.load(open(f"{o}/eval_s{seed}.json"))
s = p["settled"]
r = e["results"][0]
sh = [st.get("shadow_first") for st in p.get("r23_steps", [])]
print("clip            play:", p["r23_setup"]["motion_files"], " eval:", r["clip"], r["clip_frames"], "frames")
print("steps run       play:", s["steps_run"], " eval play_steps:", r["play_steps"], "(steps before the failing step)")
print("fired           play:", s["fired_terminations"], " eval first_play_term:", r["first_play_term"])
print("reward sum      play:", round(float(s["rew_sum"]), 5), " eval:", round(r["reward"], 5))
print("first shadow    play:", p["r24"].get("shadow_first"), " eval first_rule:", r["first_rule"], "strict_steps:", r["strict_steps"])
print("last ref frame  play:", s["last_ref_frame"], " eval:", r["last_reference_frame"])
a = np.load(f"{o}/eval_s{seed}.json.npz")
st0 = p["r23_steps"][0]
print("step-1 robot    play:", st0["robot_pos"], " eval:", np.round(a["robot_pos"][0, 0], 5).tolist())
print("step-1 ref      play:", st0["ref_pos"], " eval:", np.round(a["ref_pos"][0, 0], 5).tolist())
last = min(len(p["r23_steps"]), a["robot_pos"].shape[0]) - 1
print(f"step-{last + 1} robot    play:", p["r23_steps"][last]["robot_pos"], " eval:", np.round(a["robot_pos"][last, 0], 5).tolist())
k = next((i for i, st in enumerate(p["r23_steps"]) if st.get("shadow_first")), None)
if k is not None:
    print("shadow step", k + 1, p["r23_steps"][k]["shadow_first"], " eval rule row:", a["rule"][k, 0].tolist(), np.round(a["value"][k, 0], 4).tolist())
