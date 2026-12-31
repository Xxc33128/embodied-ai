#!/usr/bin/env python3
"""Curves of the formal synchronous run of the second batch (Mac side, matplotlib; 2026-12-09).

  python3 ops/sync5k_plot_curve.py [UPDATES_CSV] [-o OUT_PNG]

UPDATES_CSV is the per-update table extracted from the run's updates.jsonl (ops/sync5k_curve/d5000_s42_updates.csv; a
copy is under sync5k/validation/curves/). One figure, four panels: the training loss an update (thin) with its 50-update
moving average and an enlargement of the second half, the learning rate, the gradient norm before clipping (clip at 1.0),
and the seconds an update took (the slowest rank). The layout changed at update 116 (8 ranks on one node's eight cards
-> 32, four a card) and 151 (-> 64 over two nodes); the run stood still for the step-600 readout. The loss jumped twice
(steps 565 and 1,663, 0.92 and 0.98 against 0.14 and 0.12 before, every rank at once) and settled each time within about
a hundred steps; nothing of the kind after step 2,000. The step-600 readout was taken 35 steps after the first peak, while
the loss was still three times its level (0.43). The run has no reward curve: the generator is trained by a flow-matching
loss, no reward is involved.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import math
def _plain(v):
    e = math.log10(v)
    return "1e%d" % round(e) if abs(e - round(e)) < 1e-9 and round(e) < -2 else "%g" % v
plain = FuncFormatter(lambda v, _: _plain(v))                  # no mathtext on the log axes: every glyph stays in the font

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sync5k_curve", "d5000_s42_updates.csv"))
ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sync5k_curve", "loss_curve.png"))
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv)))
col = lambda k: np.array([float(r[k]) for r in rows])
u = col("update") + 1                                   # the sheet counts updates from 1
loss, lr, norm, t_slow, t_fast = col("loss_mean"), col("lr"), col("grad_norm"), col("t_slow"), col("t_fast")
n = len(rows)


def ma(x, w=50):
    y = np.full_like(x, np.nan, dtype=float)
    y[w - 1:] = np.convolve(x, np.ones(w), "valid") / w
    return y


sm = ma(loss)
blue, orange, grey, green, purple = "#1f77b4", "#d62728", "#9a9a9a", "#2ca02c", "#7b3fa0"
fig, ax = plt.subplots(4, 1, figsize=(12.5, 14), sharex=True, gridspec_kw={"height_ratios": [3.2, 1, 1, 1.1]})

x0 = ax[0]
x0.plot(u, loss, color=blue, alpha=0.25, lw=0.7, label="每一步的损失")
x0.plot(u, sm, color=blue, lw=2.0, label="50 步滑动平均")
for m, ls in ((116, "--"), (151, "--"), (600, ":")):
    x0.axvline(m, color=grey, lw=0.9, ls=ls)
x0.text(640, 1.375, "虚线：第 116 步 8 → 32 个 rank，第 151 步 32 → 64 个 rank（换布局续训）；点线：第 600 步读数后重启", fontsize=9, color="#555555", va="top")
x0.set_ylabel("训练损失（流匹配损失，每步 5,120 个窗口上的均值）", fontsize=11)
x0.set_title("HALO 生成器：第二批 5,000 条、种子 42、16 卡同步训练 6,000 步（2026-12-08 10:54 — 12-09 01:52）", fontsize=13)
x0.legend(loc="upper right", fontsize=10)
x0.grid(alpha=0.3)
x0.set_ylim(0, 1.42)
x0.set_xlim(1, 6000)
x0.annotate("第 600 步的开发读数取自这里，\n在第一次尖峰的回落期里，\n当时损失 0.43（尖峰前 0.14）", xy=(600, loss[599]), xytext=(690, 0.42), fontsize=9, color=purple,
            ha="left", va="center", arrowprops=dict(arrowstyle="->", color=purple, lw=1.0))
x0.annotate("第一次尖峰：第 565 步 0.92，\n尖峰前 0.14，约 100 步后回落", xy=(565, loss[564]), xytext=(1500, 1.16), fontsize=9.5, color=orange,
            arrowprops=dict(arrowstyle="->", color=orange, lw=1.0))
x0.annotate("第二次尖峰：第 1,663 步 0.98，\n尖峰前 0.12，约 70 步后回落", xy=(1663, loss[1662]), xytext=(2150, 0.72), fontsize=9.5, color=orange,
            arrowprops=dict(arrowstyle="->", color=orange, lw=1.0))
x0.annotate(f"第 3,000 步：{sm[2999]:.4f}", xy=(3000, sm[2999]), xytext=(3050, 0.27), fontsize=10, color=blue,
            arrowprops=dict(arrowstyle="-", color=blue, lw=0.8))
x0.annotate(f"第 6,000 步：{sm[-1]:.4f}", xy=(6000, sm[-1]), xytext=(4750, 0.145), fontsize=10, color=blue,
            arrowprops=dict(arrowstyle="-", color=blue, lw=0.8))
ins = x0.inset_axes([0.655, 0.40, 0.325, 0.33])
ins.plot(u, loss, color=blue, alpha=0.25, lw=0.6)
ins.plot(u, sm, color=blue, lw=1.6)
ins.set_xlim(2400, 6000)
ins.set_ylim(0.094, 0.126)
ins.grid(alpha=0.3)
ins.set_title("放大：第 2,400–6,000 步，没有再出现尖峰", fontsize=9)
ins.tick_params(labelsize=8)

x1 = ax[1]
x1.semilogy(u, lr, color=orange, lw=1.8)
x1.yaxis.set_major_formatter(plain)
x1.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "" if str(int(v))[0] != "1" else "%g" % v))
x1.set_ylabel("学习率", fontsize=11)
x1.grid(alpha=0.3, which="both")
x1.set_ylim(8e-6, 1.6e-3)
x1.text(60, 2.2e-4, "余弦：1e-3 → 1e-5，按 6,000 个成功更新推进", fontsize=9.5, color="#555555")

x2 = ax[2]
x2.semilogy(u, norm, color=green, lw=0.8)
x2.axhline(1.0, color=orange, lw=1.0, ls="--")
x2.yaxis.set_major_formatter(plain)
x2.set_ylabel("裁剪前的梯度范数", fontsize=11)
x2.grid(alpha=0.3, which="both")
x2.set_ylim(5e-3, 8)
x2.text(5990, 1.25, "裁剪线 1.0：6,000 步里 58 步超过它，都在第 2,000 步之前", fontsize=9.5, color=orange, ha="right", va="bottom")

x3 = ax[3]
x3.semilogy(u, t_slow, color=green, lw=1.2, label="最慢的 rank")
x3.semilogy(u, t_fast, color=green, lw=0.6, alpha=0.5, label="最快的 rank")
x3.yaxis.set_major_formatter(plain)
for m, ls in ((116, ":"), (151, ":"), (600, ":")):
    x3.axvline(m, color=grey, lw=0.9, ls=ls)
x3.set_ylabel("一步的墙钟秒数", fontsize=11)
x3.set_xlabel("成功更新的步数", fontsize=11)
x3.grid(alpha=0.3, which="both")
x3.legend(loc="upper right", fontsize=9)
x3.set_ylim(3.5, 110)
x3.text(3250, 34, "第 1–116 步：8 个 rank × 40 个微批（一台的 8 张卡），约 46 秒\n"
                 "第 152–600 步：64 个 rank × 5 个微批（两台 16 张卡），约 7.0 秒\n"
                 "第 601–6,000 步：同上，平均 6.32 秒，约 810 样本/秒", fontsize=9.5, color="#555555", ha="center", va="center")
fig.text(0.99, 0.005, "数据：sync5k/runs/d5000_s42/updates.jsonl，每步一条（中止的尝试里重复记录的两步取后一条）；损失是训练集上的损失，训练里没有奖励项",
         fontsize=8.5, color="#777777", ha="right")
fig.tight_layout(rect=(0, 0.012, 1, 1))
fig.savefig(a.out, dpi=150)
print("->", a.out, "| updates plotted:", n)
k1, k2 = int(loss[100:1000].argmax()) + 101, int(loss[1000:3000].argmax()) + 1001      # the steps of the two peaks (after the start)
print("loss (50-step mean): first %.3f, at 600 %.3f, at 3000 %.4f, at 6000 %.4f | peaks: step %d %.3f (median of the 50 steps before %.3f), step %d %.3f (the same %.3f) | "
      "clipped updates: %d, the last at step %d | after step 2000 the largest loss is %.4f" % (
          loss[0], sm[599], sm[2999], sm[-1], k1, loss[k1 - 1], np.median(loss[k1 - 50:k1 - 1]), k2, loss[k2 - 1], np.median(loss[k2 - 50:k2 - 1]),
          int((norm > 1).sum()), int(np.flatnonzero(norm > 1)[-1]) + 1, loss[1999:].max()))
print("seconds an update (slowest rank, mean): 1-116 %.1f, 152-600 %.1f, 601-6000 %.2f" % (t_slow[:116].mean(), t_slow[151:600].mean(), t_slow[600:].mean()))
