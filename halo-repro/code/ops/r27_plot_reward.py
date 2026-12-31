"""R27: plot the reward curves.

    python r27_plot_reward.py [curves_<GPU_A>.json curves_<GPU_B>.json] [-o out.png]

Top: training mean reward per iteration (both nodes: thin raw lines, thick 25-iteration moving average), with the
replay boundaries marked. Middle: training mean episode length. Bottom: the 40-clip dev-subset replay reward at each
boundary. Replay rewards before it3200 were recorded with the first accounting (clips that played through included
the chained second pass), so they are drawn hollow and not joined to the first-pass-only points.
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="*", default=[os.path.join(os.path.dirname(__file__), "r27_t4", "curve", f"curves_{n}.json")
                                               for n in (GPU_A, GPU_B)])
ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(__file__), "r27_t4", "curve", "reward_curve.png"))
args = ap.parse_args()

COLORS = {GPU_A: "#1f77b4", GPU_B: "#d62728"}
LABELS = {GPU_A: f"{GPU_A} (node 0, seed 42)", GPU_B: f"{GPU_B} (node 1, seed 1042)"}


def moving_mean(v, w=25):
    if len(v) < 3:
        return np.asarray(v, dtype=float)
    k = np.ones(min(w, len(v))) / min(w, len(v))
    pad = len(k) // 2
    vp = np.pad(np.asarray(v, dtype=float), (pad, len(k) - 1 - pad), mode="edge")
    return np.convolve(vp, k, mode="valid")


def series_for(data, key):
    """[(iteration, value)] over all run directories, oldest run first."""
    runs = [r["run"] for r in data["runs"]]
    pts = []
    for run in runs:
        for step, value, _ in data["series"].get(key, {}).get(run, []):
            pts.append((int(step), float(value)))
    pts.sort()
    return pts


data = {}
for path in args.inputs:
    name = GPU_A if GPU_A in os.path.basename(path) else GPU_B
    if os.path.exists(path) and os.path.getsize(path) > 0:
        data[name] = json.load(open(path))
if not data:
    sys.exit("no curve files")

tag_reward = next((t for t in sorted(next(iter(data.values()))["tags"]) if t.endswith("mean_reward")), None)
tag_len = next((t for t in sorted(next(iter(data.values()))["tags"]) if "mean_episode_length" in t), None)
fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True, gridspec_kw={"height_ratios": [3, 2, 2]})
evals = max((d["evals"] for d in data.values()), key=len)
bounds = [e["it"] for e in evals]

for ax, tag, ylabel in ((axes[0], tag_reward, "训练每轮平均 reward（回合累计）"),
                        (axes[1], tag_len, "训练每轮平均回合长度（步）")):
    for name, d in data.items():
        if not tag:
            continue
        pts = series_for(d, tag)
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, color=COLORS[name], alpha=0.18, lw=0.6)
        ax.plot(x, moving_mean(y), color=COLORS[name], lw=2.0, label=LABELS[name] if ax is axes[0] else None)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
# The logged statistic is a running mean over recently finished episodes, so every restart begins near zero and
# climbs inside the segment; the mean over the last 50 iterations of a segment is the comparable number.
seg_ends = {}
d0 = next(iter(data.values()))
for r in d0["runs"]:
    for tag in (tag_reward, tag_len):
        pts = d0["series"].get(tag, {}).get(r["run"], [])
        if len(pts) >= 10:
            seg_ends.setdefault(tag, []).append((pts[-1][0], float(np.mean([v for _, v, _ in pts[-50:]])), len(pts)))
for tag, ax in ((tag_reward, axes[0]), (tag_len, axes[1])):
    e = seg_ends.get(tag, [])
    if e:
        ax.plot([x for x, _, _ in e], [v for _, v, _ in e], "D-", color="black", ms=6, lw=1.2,
                label="段末 50 轮均值（跨段可比）")
axes[0].set_title(f"Halo R27 坐下老师：训练 reward 走势（2,152 条坐下轨迹，两块 T4 各 1,024 环境，随机权重起步）"
                  f"\n标签 {tag_reward}；细线为逐轮原值，粗线为 25 轮滑动平均，黑菱形为每段末 50 轮均值\n"
                  "每段开头逐轮原值有一个短促低点（续训后回报缓冲区从空开始、先结束的是短回合），25 轮均值只有小幅凹陷，不是性能下降", fontsize=12)
axes[0].legend(loc="upper left")
axes[1].set_xlabel("累计迭代（每轮 = 2,048 环境 × 24 步）")

ax = axes[2]
old = [e for e in evals if e["mean"] is not None and e["it"] < 3200]
new = [e for e in evals if e["mean"] is not None and e["it"] >= 3200]
if old:
    ax.plot([e["it"] for e in old], [e["mean"] for e in old], "o", mfc="none", mec="#555555", ms=9,
            label="回放平均 reward，旧口径（跟完整条的含接回后的第二遍，偏高）")
    ax.plot([e["it"] for e in old], [e["median"] for e in old], "s", mfc="none", mec="#555555", ms=7,
            label="回放中位 reward，旧口径")
if new:
    ax.plot([e["it"] for e in new], [e["mean"] for e in new], "o-", color="#2ca02c", ms=9, label="回放平均 reward，新口径（只计第一回合）")
    ax.plot([e["it"] for e in new], [e["median"] for e in new], "s-", color="#2ca02c", ms=7, label="回放中位 reward，新口径")
lost = [e for e in evals if e["mean"] is None or (e["n"] == 0)]
if lost:
    ax.plot([e["it"] for e in lost], [0] * len(lost), "x", color="#999999", ms=9,
            label="回放失败，无数据（it2700：工具部署漏行）")
ax.set_ylabel("开发子集回放 reward（40 条）")
ax.set_xlabel("累计迭代（每轮 = 2,048 环境 × 24 步）")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8.5)
for a in axes:
    for b in bounds:
        a.axvline(b, color="#bbbbbb", lw=0.6, ls=":")
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print(args.out)
print("segment-end means (last 50 iterations):")
for (xr, vr, n), (_, vl, _) in zip(seg_ends.get(tag_reward, []), seg_ends.get(tag_len, [])):
    print(f"  iters ..{xr}: reward {vr:.3f}  episode_length {vl:.1f}")
for name, d in data.items():
    print(name, "runs:", len(d["runs"]))
    for tag in (tag_reward, tag_len):
        pts = series_for(d, tag)
        if pts:
            x, y = zip(*pts)
            print(f"  {tag}: {len(pts)} points, iters {x[0]}..{x[-1]}, last value {y[-1]:.3f}")
