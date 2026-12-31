#!/usr/bin/env python3
"""Compose the playback demo from the rendered items (Mac side; 2026-12-09).

  python3 ops/vla_playback_compose.py ITEMS_DIR OUT_DIR

ITEMS_DIR holds what ops/vla_playback.py rendered for ops/vla_playback_select.py's selection (selection.json,
metrics.json and <id>/{playback.mp4, gt_tpv.mp4, fpv_s<st>.png, record.json}). Two films, 1920x1080, 30 fps:
  demo.mp4          the new weights' prediction beside the clip
  demo_compare.mp4  the prediction, the reference weights' prediction and the clip
Every clip shows the same frames of all of them: the clip's own frames ahead of the window, then the prediction up to
its last real frame, cropped to the box the render recorded (one camera for all) and enlarged. The words on the film
are the selection's and the reporter's readouts; nothing is picked here.
"""
import argparse
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
W3, W6 = 0, 2                                             # the faces of the collection: regular, bold
NEW, REF = "vla_d5000_s42", "vla_d1000_s42"
CLS = {"L_clear": "左明显", "R_clear": "右明显", "L_near": "左贴近", "R_near": "右贴近", "backward": "后退"}
WHITE, GREY, DIM, BLUE, ORANGE, BG = (240, 244, 248), (178, 186, 196), (128, 137, 148), (59, 130, 246), (234, 88, 12), (14, 18, 24)
# the closing report of the formal run (sync5k/validation/final_v10_report.json, ledger 12-09): reference -> new weights
OVERALL = {"balanced": (0.9512, 0.9851), "fde": (0.1993, 0.1425)}
NEW_NAME, REF_NAME = "新权重（第二批 5,000 条，6,000 步）", "对照（第一批 1,000 条，16,200 步）"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=W6 if bold else W3)


def text(d, xy, s, size, fill=WHITE, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


FRAME = (848, 480)                                       # the render's frame


def aspect_box(b, aspect=4 / 3):
    """``b`` grown to ``aspect`` about its centre and kept inside the frame."""
    x0, y0, x1, y1 = b
    if (x1 - x0) / (y1 - y0) < aspect:
        c = (x0 + x1) / 2
        x0, x1 = c - aspect * (y1 - y0) / 2, c + aspect * (y1 - y0) / 2
    else:
        c = (y0 + y1) / 2
        y0, y1 = c - (x1 - x0) / aspect / 2, c + (x1 - x0) / aspect / 2
    return [round(max(0, x0)), round(max(0, y0)), round(min(FRAME[0], x1)), round(min(FRAME[1], y1))]


def read_frames(path):
    """Every frame of an mp4 as uint8 [N, H, W, 3] (ffmpeg decodes; nothing else reads video on this side)."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    st = json.loads(p.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []
    while True:
        b = dec.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
    dec.wait()
    return np.stack(out)


def panel(frames, box, size):
    """Frame(s) cropped to ``box`` and enlarged to ``size`` (w, h); a box of another shape is fitted in, centred."""
    pw, ph = size
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(frames.shape[2], x1), min(frames.shape[1], y1)
    out = []
    for f in frames:
        im = Image.fromarray(np.ascontiguousarray(f[y0:y1, x0:x1]))
        s = min(pw / im.width, ph / im.height)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        if im.size != size:
            bg = Image.new("RGB", size, (0, 0, 0))
            bg.paste(im, ((pw - im.width) // 2, (ph - im.height) // 2))
            im = bg
        out.append(im)
    return out


def writer(path):
    return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
                             "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def card(lines, seconds, out):
    """A still card (lines of (text, size, colour, bold, gap above)) for ``seconds``."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = (H - sum(l[1] + l[4] for l in lines)) // 2
    for s, size, colour, bold, gap in lines:
        y += gap
        text(d, (W // 2, y), s, size, colour, bold, anchor="ma")
        y += size
    for _ in range(round(seconds * FPS)):
        out.stdin.write(np.asarray(im, np.uint8).tobytes())
    return im


def metre(v):
    return f"{v:.2f} m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--stills", action="store_true", help="also keep one still a clip and the cards as PNG")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(f"{a.items}/selection.json"))
    met = json.load(open(f"{a.items}/metrics.json"))
    by = {}
    for it in sel:
        by.setdefault((it["room"], it["ep"], it["st"]), {})[it["weight"]] = it
    clips = []
    for key, w in by.items():
        assert NEW in w and REF in w, key
        it = dict(w[NEW])
        it["read"] = {NEW: w[NEW]["read"], REF: w[REF]["read"]}
        it["ids"] = {NEW: w[NEW]["id"], REF: w[REF]["id"]}
        clips.append(it)
                                                                      # the selection's own order: class by class
    assert len(clips) == len(met["windows"])

    demo, cmp_ = writer(f"{a.out}/demo.mp4"), writer(f"{a.out}/demo_compare.mp4")
    head = [("HALO 生成器：预测动作的运动学回放", 60, WHITE, True, 0),
            ("第二批 5,000 条数据、种子 42、16 卡同步训练 6,000 步的最终权重；十间留出房", 30, GREY, False, 22),
            ("怎么看", 30, BLUE, True, 56),
            ("每一段左边是模型预测，右边是数据集原片（真实动作）。模型在窗口起点拿到一帧第一视角图像、指令和前 0.5 秒的真实动作，", 27, WHITE, False, 14),
            ("生成之后 5 秒的关节轨迹，开头 0.5 秒是给定的；回放时机器人按这条轨迹逐帧摆放，前 1 秒是原片。", 27, WHITE, False, 8),
            ("选片", 30, BLUE, True, 30),
            ("十间留出房里每个类别两个窗口，取新模型末帧误差排在 40% 和 60% 位置的，不是挑最好的；每段字幕里有读数。", 27, WHITE, False, 14),
            ("这是开环预测的回放：没有物理，没有 Tracker，不是闭环执行。", 27, ORANGE, True, 40)]
    stills = [card(head, 6.0, demo)]
    card(head, 6.0, cmp_)
    hit = {w: sum(c["read"][w]["hit"] for c in clips) for w in (NEW, REF)}
    fde = {w: float(np.mean([c["read"][w]["fde"] for c in clips])) for w in (NEW, REF)}
    tail = [("这十段", 46, WHITE, True, 0),
            (f"新权重：方向命中 {hit[NEW]}/{len(clips)}，末帧误差均值 {fde[NEW]:.3f} m", 30, WHITE, False, 26),
            (f"对照权重：方向命中 {hit[REF]}/{len(clips)}，末帧误差均值 {fde[REF]:.3f} m", 30, WHITE, False, 10),
            ("十间留出房的整体读数（3,449 个有效窗口 × 4 个采样种子，对照 → 新权重）", 30, BLUE, True, 56),
            (f"方向均衡命中 {OVERALL['balanced'][0]:.4f} → {OVERALL['balanced'][1]:.4f}", 34, WHITE, False, 16),
            (f"真实末帧误差 {OVERALL['fde'][0]:.4f} → {OVERALL['fde'][1]:.4f} m", 34, WHITE, False, 10),
            ("回放是开环的：没有物理，没有 Tracker。", 27, ORANGE, True, 44)]

    for k, c in enumerate(clips, 1):
        rec = {w: json.load(open(f"{a.items}/{c['ids'][w]}/record.json")) for w in (NEW, REF)}
        r = rec[NEW]
        lead, real = r["frames"]["lead"], r["frames"]["prediction"]
        n = r["frames"]["total"]
        assert n == lead + real and rec[REF]["frames"] == r["frames"], (c["ids"], r["frames"], rec[REF]["frames"])
        # one crop for the clip, both weights and the truth: each render took the box holding the robot in its own
        # prediction and in the clip, so the two differ by a few pixels; the union, grown back to the panel's shape
        box = aspect_box([min(r["crop"][0], rec[REF]["crop"][0]), min(r["crop"][1], rec[REF]["crop"][1]),
                          max(r["crop"][2], rec[REF]["crop"][2]), max(r["crop"][3], rec[REF]["crop"][3])])
        pb = {w: read_frames(f"{a.items}/{c['ids'][w]}/playback.mp4") for w in (NEW, REF)}
        gt = read_frames(f"{a.items}/{c['ids'][NEW]}/gt_tpv.mp4")
        assert all(len(pb[w]) == n for w in pb) and len(gt) >= c["st"] + real, (c["ids"], n, len(gt))
        a0 = c["st"] - lead
        fpv = Image.open(f"{a.items}/{c['ids'][NEW]}/fpv_s{c['st']}.png").convert("RGB")
        geo = {"demo": dict(size=(960, 720), xs=(0, 960), ybar=800, top=848, fpv=(340, 200)),
               "compare": dict(size=(640, 480), xs=(0, 640, 1280), ybar=560, top=606, fpv=(480, 280))}
        play = {knd: {w: panel(pb[w], box, g["size"]) for w in pb} for knd, g in geo.items()}
        truth = {knd: panel(gt[a0:a0 + n], box, g["size"]) for knd, g in geo.items()}
        fwd, lat = c["gt_fwd"], c["gt_lat"]
        where = ("前 " if fwd >= 0 else "后退 ") + metre(abs(fwd)) + ("、左 " if lat >= 0 else "、右 ") + metre(abs(lat))
        span = f"类别 {CLS[c['cls']]} · 留出房 {c['room']} · 窗口起点 {c['st'] / FPS:.2f} s · 这一段 {n / FPS:.1f} s（原片 {lead / FPS:.1f} s + 预测 {real / FPS:.1f} s）"
        note = "机器人按预测的关节角逐帧摆放，没有物理，也没有 Tracker。"
        key = "时间条：灰色是原片，浅蓝是给定的 0.5 秒上下文，蓝色是模型生成。"

        def still(kind):                                   # everything of a clip but the panel images and their labels
            g = geo[kind]
            im = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(im)
            text(d, (24, 18), "HALO 生成器 · 开环预测的运动学回放", 22, DIM)
            text(d, (W - 24, 18), f"第 {k} / {len(clips)} 段", 22, GREY, anchor="ra")
            for xx in g["xs"][1:]:
                d.rectangle([xx - 2, 64, xx + 1, 64 + g["size"][1]], fill=BG)      # a gap between the panels
            yb = g["ybar"]
            x = 12
            for nfr, colour in ((lead, (92, 101, 114)), (15, (147, 197, 253)), (real - 15, (59, 130, 246))):
                wpx = round((W - 24) * nfr / n)
                d.rectangle([x, yb, x + wpx - 2, yb + 8], fill=colour)
                x += wpx
            text(d, (12, yb + 14), "原片", 20, GREY)
            text(d, (W - 12, yb + 14), "模型生成", 20, (147, 197, 253), anchor="ra")
            shot = fpv.copy()
            shot.thumbnail(g["fpv"], Image.LANCZOS)
            text(d, (24, g["top"]), "模型看到的画面（窗口起点）", 19, DIM)
            im.paste(shot, (24, g["top"] + 30))
            y, xt = g["top"], 400
            text(d, (xt, y), f"指令：{c['task']}", 34, WHITE, True)
            y += 50
            text(d, (xt, y), span, 24, GREY)
            y += 36
            text(d, (xt, y), f"真实终点（相对窗口起点）：{where}", 24, GREY)
            y += 44
            if kind == "demo":
                rd = c["read"][NEW]
                text(d, (xt, y), f"模型这一窗口：末帧误差 {metre(rd['fde'])} · 方向{'命中' if rd['hit'] else '未命中'}", 28,
                     WHITE if rd["hit"] else ORANGE, True)
            else:
                for w, colour, name in ((NEW, BLUE, NEW_NAME), (REF, ORANGE, REF_NAME)):
                    rd = c["read"][w]
                    d.rectangle([xt, y + 8, xt + 14, y + 22], fill=colour)
                    text(d, (xt + 26, y), f"{name}：末帧误差 {metre(rd['fde'])} · 方向{'命中' if rd['hit'] else '未命中'}", 24, WHITE)
                    y += 34
                y -= 10
            y += 44
            text(d, (xt, y), key, 20, DIM)
            y += 30
            text(d, (xt, y), note, 20, DIM)
            return im

        def overlay(kind):                                 # the panels' labels, drawn above the images
            g = geo[kind]
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            names = [("模型预测", BLUE), ("真实动作（数据集原片）", (90, 98, 110))] if kind == "demo" else \
                [("新权重预测", BLUE), ("对照权重预测", ORANGE), ("真实动作（数据集原片）", (90, 98, 110))]
            for (s, colour), xx in zip(names, g["xs"]):
                d = ImageDraw.Draw(ov)
                b = d.textbbox((xx + 14, 80), s, font=font(24, True), anchor="la")
                d.rectangle([xx + 14, 80, b[2] + 14, b[3] + 14], fill=colour + (255,))
                text(d, (xx + 28, 86), s, 24, WHITE, True)
            return ov
        bg, ov = {knd: still(knd) for knd in geo}, {knd: overlay(knd) for knd in geo}
        total = n + 24                                           # the last frame stays for 0.8 s
        for i in range(total):
            j = min(i, n - 1)
            f2, f3 = bg["demo"].copy(), bg["compare"].copy()
            f2.paste(play["demo"][NEW][j], (0, 64)); f2.paste(truth["demo"][j], (960, 64))
            f3.paste(play["compare"][NEW][j], (0, 64)); f3.paste(play["compare"][REF][j], (640, 64)); f3.paste(truth["compare"][j], (1280, 64))
            for f, knd in ((f2, "demo"), (f3, "compare")):
                f.paste(ov[knd], (0, 0), ov[knd])
                x = 12 + round((W - 24) * j / n)
                ImageDraw.Draw(f).polygon([(x, geo[knd]["ybar"] - 4), (x - 7, geo[knd]["ybar"] - 12), (x + 7, geo[knd]["ybar"] - 12)], fill=WHITE)
            demo.stdin.write(np.asarray(f2, np.uint8).tobytes())
            cmp_.stdin.write(np.asarray(f3, np.uint8).tobytes())
            if a.stills and i in (lead, (lead + n) // 2, n - 1):
                stills += [f2, f3]
        print(f"clip {k}: {c['cls']} {c['room']} ep {c['ep']} s{c['st']} | {total} frames | crop {box} | new fde {c['read'][NEW]['fde']:.3f} "
              f"{'hit' if c['read'][NEW]['hit'] else 'MISS'} | ref fde {c['read'][REF]['fde']:.3f} {'hit' if c['read'][REF]['hit'] else 'MISS'}", flush=True)
    stills.append(card(tail, 6.0, demo))                           # the summary comes after the clips
    card(tail, 6.0, cmp_)
    demo.stdin.close(); cmp_.stdin.close()
    assert demo.wait() == 0 and cmp_.wait() == 0, (demo.returncode, cmp_.returncode)
    if a.stills:
        os.makedirs(f"{a.out}/stills", exist_ok=True)
        for i, im in enumerate(stills):
            im.save(f"{a.out}/stills/{i:03d}.png")
    print("wrote", f"{a.out}/demo.mp4", "and", f"{a.out}/demo_compare.mp4")


if __name__ == "__main__":
    main()
