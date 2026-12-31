#!/usr/bin/env python3
"""Compose the pairing-test film (Mac side; 2026-12-09): the tracker's execution of the generator's predictions.

    python3 ops/pair3_compose.py RAW_DIR READOUT.json CPU_INPUTS.json OUT_DIR [--stills]

One clip a window of the playback demo (the same ten windows), six Isaac views of 640x360 for every step of 20 ms:
  above   the side view of the whole path: the prediction put on the robot frame by frame (no physics) | the tracker
          executing the prediction | the tracker executing the truth
  below   the seat close-up of the same three recordings
The words are the readout's numbers (ops/pair3_readout.py); nothing is chosen here.

Two things in the recordings of r27_video.py are taken out. The side view's second frame is black (the renderer
warming up) and repeats the frame before it. A recording that reached the end of the clip ends with a frame of the
robot put back on the clip's first frame (the motion command chains the clip inside that step; the numbers of the
record were taken before), and that frame is dropped: the last recorded step is shown with the frame before it.
"""
import argparse
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 50
PW, PH = 640, 360
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
W3, W6 = 0, 2                                             # the faces of the collection: regular, bold
CLS = {"L_clear": "左明显", "R_clear": "右明显", "L_near": "左贴近", "R_near": "右贴近", "backward": "后退"}
WHITE, GREY, DIM, BLUE, GREEN, ORANGE, DARK, BG = (240, 244, 248), (178, 186, 196), (128, 137, 148), (59, 130, 246), \
    (22, 163, 110), (234, 88, 12), (74, 82, 94), (14, 18, 24)
HOLD = 40                                                 # the last frame stays for 0.8 s
PANELS = (("_pred", "ref", "预测的动作（按参考逐帧摆放，没有物理）", BLUE),
          ("_pred", "trk", "Tracker 执行预测（物理仿真）", GREEN),
          ("_gt", "trk", "Tracker 执行真实动作（物理仿真）", DARK))


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=W6 if bold else W3)


def text(d, xy, s, size, fill=WHITE, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def nframes(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,width,height",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    st = json.loads(p.stdout)["streams"][0]
    assert (int(st["width"]), int(st["height"])) == (1280, 720), (path, st)
    return int(st["nb_frames"])


class Reader:
    """The usable frames of one recording, one at a time, scaled to the panel."""

    def __init__(self, path, drop_last):
        self.path, self.total, self.decoded = path, nframes(path), 0
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={PW}:{PH}:flags=area", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.drop_last, self.eof, self.black = drop_last, False, 0
        self.buf, self.off = [], 0                           # buf[k] is the decoded frame self.off + k

    def _decode(self):
        b = self.proc.stdout.read(PW * PH * 3)
        if len(b) < PW * PH * 3:
            self.eof = True
            self.proc.wait()
            assert self.decoded == self.total, (self.path, self.decoded, self.total)
            return
        f = np.frombuffer(b, np.uint8).reshape(PH, PW, 3)
        self.decoded += 1
        if f.mean() < 5:                                    # black: the renderer warming up; repeat the last good frame
            self.black += 1
            if not self.buf:
                return
            f = self.buf[-1]
        self.buf.append(f)

    def count(self):
        """Usable frames: every decoded one but the last of a recording that reached the clip's end."""
        return self.total - (1 if self.drop_last else 0)

    def frame(self, i):
        """The i-th usable frame, or the last one there is. That the final decoded frame is the dropped one is only
        known at the end of the stream, so one decoded frame more than asked for is held back until then."""
        want = i - self.off + (1 if self.drop_last else 0)
        while not self.eof and len(self.buf) <= want:
            self._decode()
        n = len(self.buf) - (1 if (self.eof and self.drop_last) else 0)      # usable frames decoded so far
        k = min(max(i - self.off, 0), max(n - 1, 0))
        keep_from = max(0, k - 2)                                            # the two frames before the one asked for stay
        del self.buf[:keep_from]
        self.off += keep_from
        return self.buf[min(k - keep_from, len(self.buf) - 1)]


def writer(path):
    return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
                             "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def card(lines, seconds, out):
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


def tag(ov, xy, s, colour, size=22):
    d = ImageDraw.Draw(ov)
    b = d.textbbox((xy[0], xy[1]), s, font=font(size, True), anchor="la")
    d.rectangle([xy[0] - 10, xy[1] - 6, b[2] + 10, b[3] + 6], fill=colour + (235,))
    text(d, xy, s, size, WHITE, True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw")
    ap.add_argument("readout")
    ap.add_argument("cpu_inputs")
    ap.add_argument("out")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = json.load(open(a.cpu_inputs))
    wins = {w["window"]: w for w in man["windows"]}
    ro = json.load(open(a.readout))["rows"]
    R = {(r["window"], r["arm"]): r for r in ro if not r.get("missing")}
    ks = sorted(R[k, "pred"]["window"] for k in wins if (k, "pred") in R and (k, "gt") in R)
    p_ = [R[k, "pred"] for k in ks]
    g_ = [R[k, "gt"] for k in ks]
    cmp_ = lambda v: f"{v:.3f} m"

    def mean(xs):
        return float(np.mean(xs))

    seated = [k for k in ks if R[k, "gt"]["seat_last"] > 0]      # the truth ends on the seat
    feet_off = sum(max(R[k, "pred"]["ankle_last"]) < 20 for k in seated)   # both ankles under 20 N at the last step
    out = writer(f"{a.out}/pair3_demo.mp4")
    head = [("HALO：生成器的预测交给 Tracker 在物理仿真里执行", 54, WHITE, True, 0),
            ("生成器：第二批 5,000 条数据、种子 42、16 卡同步训练 6,000 步的最终权重 · Tracker：R27 主线最新检查点（第 13,400 轮）", 26, GREY, False, 20),
            ("怎么看", 30, BLUE, True, 44),
            ("上排是侧面全景，下排是座位近景，三个画面是同一段时间（每 20 毫秒一步）。", 27, WHITE, False, 12),
            ("左：模型预测的动作按参考逐帧摆在机器人身上，没有物理。", 27, WHITE, False, 8),
            ("中：Tracker 在物理仿真里执行这条预测，重力、接触、力矩都起作用。右：同一个 Tracker 执行真实动作，作对照。", 27, WHITE, False, 8),
            ("场景与选片", 30, BLUE, True, 26),
            ("Tracker 的场景里只有一张实验室沙发，它和数据集里的那把扶手椅是同一个网格；每段按“椅子对到沙发”平移过去。", 27, WHITE, False, 12),
            ("十段和上一部运动学回放相同（每个类别排在 40% 和 60% 的窗口），每段从窗口起点跟到片尾。", 27, WHITE, False, 8),
            ("参考只给一次，执行中不再看图像、不再规划：这是预测的物理执行，不是完整的闭环。", 27, ORANGE, True, 30)]
    stills = [card(head, 7.0, out)]
    tail = [("这十段", 46, WHITE, True, 0),
            (f"Tracker 执行预测：跟完 {sum(r['complete'] for r in p_)}/{len(p_)}，骨盆跟踪误差均值 {cmp_(mean([r['anchor_mean'] for r in p_]))}，"
             f"落点离真实终点均值 {cmp_(mean([r['robot_vs_truth_last'] for r in p_ if r['complete']]))}", 28, WHITE, False, 26),
            (f"Tracker 执行真实动作：跟完 {sum(r['complete'] for r in g_)}/{len(g_)}，骨盆跟踪误差均值 {cmp_(mean([r['anchor_mean'] for r in g_]))}", 28, WHITE, False, 8),
            (f"真实动作以坐姿结束的 {len(seated)} 段，执行预测后片尾座面承重 {min(R[k, 'pred']['seat_last'] for k in seated):.0f}–"
             f"{max(R[k, 'pred']['seat_last'] for k in seated):.0f} N；片尾两只脚的接触力都低于 20 N 的 {feet_off} 段，其余仍有一只或两只脚踩地带着载荷", 26, WHITE, False, 26),
            ("参考只给一次：这是预测的物理执行，不是完整的闭环。", 27, ORANGE, True, 30)]

    for k in ks:
        w, p, g = wins[k], R[k, "pred"], R[k, "gt"]
        rd = {}
        for suffix, kind, _, _ in PANELS:
            name = f"{kind}_w{k:02d}_{suffix[1:]}"
            rec = json.load(open(f"{a.raw}/{name}.json"))
            drop = rec["clip_end"] is not None                 # reached the end: its last frame is the robot back on frame 0
            if drop:
                assert rec["steps_recorded"] == rec["clip_frames"] - 1, (name, rec["steps_recorded"], rec["clip_frames"])
            else:
                assert rec["steps_recorded"] == nframes(f"{a.raw}/{name}.mp4"), name
            for view in ("", "_close"):
                rd[(kind, suffix, view)] = Reader(f"{a.raw}/{name}{view}.mp4", drop)
        N = max(r.count() for r in rd.values())
        bg = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(bg)
        text(d, (24, 16), "HALO · 生成器 × Tracker：预测的物理执行", 22, DIM)
        text(d, (W - 24, 16), f"第 {k} / {len(ks)} 段", 22, GREY, anchor="ra")
        for x in (640, 1280):                               # gaps between the panels
            d.rectangle([x - 2, 62, x + 1, 788], fill=BG)
        d.rectangle([0, 423, W, 426], fill=BG)
        y = 804
        text(d, (24, y), f"指令：sit arm_chair · 类别 {CLS[p['cls']]} · 留出房 {w['room']} · 窗口起点 {w['start'] / 30:.2f} s · 这一段 {N / FPS:.2f} s", 28, WHITE, True)
        y += 46

        def line(r, what):
            how = "跟完" if r["complete"] else "失跟"
            s = f"{what}：{how} · 骨盆跟踪误差均值 {cmp_(r['anchor_mean'])}（最大 {cmp_(r['anchor_max'])}）"
            if r["complete"]:
                s += f" · 片尾座面 {r['seat_last']:.0f} N，左/右脚 {r['ankle_last'][0]:.0f}/{r['ankle_last'][1]:.0f} N"
            else:
                s += f"（第 {r['steps']} 步，{', '.join(r['play_failed']['terms']) if r['play_failed'] else '提前结束'}）"
            return s

        text(d, (24, y), line(p, "Tracker 执行预测"), 25, WHITE)
        text(d, (W - 24, y), f"落点离真实终点 {p['robot_vs_truth_last']:.2f} m", 25, WHITE, anchor="ra")
        y += 38
        text(d, (24, y), line(g, "Tracker 执行真实动作"), 25, WHITE)
        y += 38
        hit = "命中" if p["plan_direction_hit_vs_truth"] else "未命中"
        text(d, (24, y), f"对照：预测本身（运动学）的末帧误差 {p['reporter_fde']:.2f} m、方向{hit}。横向位移（左为正）：真实 {p['gt_lat']:+.2f} m，"
             f"预测 {p['plan_lat']:+.2f} m，机器人执行预测走出 {p['robot_lat']:+.2f} m", 21, DIM)
        y += 34
        text(d, (24, y), "机器人按参考逐帧摆放时不受重力、接触和力矩约束；Tracker 执行时这些都在起作用。", 21, DIM)
        yb = 1062
        d.rectangle([12, yb, W - 13, yb + 6], fill=(60, 66, 76))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for (suffix, kind, label, colour), x in zip(PANELS, (0, 640, 1280)):
            tag(ov, (x + 14, 76), label, colour)
            close = {"ref": "近景 · 预测的动作", "pred": "近景 · Tracker 执行预测", "gt": "近景 · Tracker 执行真实动作"}[
                suffix[1:] if kind == "trk" else kind]
            tag(ov, (x + 14, 440), close, colour if kind == "trk" else BLUE, 19)
        for i in range(N + HOLD):
            j = min(i, N - 1)
            im = bg.copy()
            f2 = ov.copy()
            for (suffix, kind, _, _), x in zip(PANELS, (0, 640, 1280)):
                for view, yy in (("", 64), ("_close", 428)):
                    r = rd[(kind, suffix, view)]
                    im.paste(Image.fromarray(np.ascontiguousarray(r.frame(j))), (x, yy))
                if kind == "trk" and j >= rd[(kind, suffix, "")].count():
                    tag(f2, (x + 14, 300), "失跟后定格", ORANGE)
            im.paste(f2, (0, 0), f2)
            x = 12 + round((W - 25) * j / max(N - 1, 1))
            ImageDraw.Draw(im).polygon([(x, yb - 10), (x - 7, yb - 2), (x + 7, yb - 2)], fill=WHITE)
            out.stdin.write(np.asarray(im, np.uint8).tobytes())
            if a.stills and i in (N // 3, (2 * N) // 3, N + HOLD - 1):
                stills.append(im.copy())
        for r in rd.values():
            assert r.decoded == r.total, (r.path, r.decoded, r.total)     # every frame of the recording was read
        print(f"window {k}: {N} steps | black frames replaced {[r.black for r in rd.values()]} | "
              f"pred: {'complete' if p['complete'] else 'FAILED'} anchor {p['anchor_mean']:.3f} | gt: {'complete' if g['complete'] else 'FAILED'}", flush=True)
    stills.append(card(tail, 7.0, out))
    out.stdin.close()
    assert out.wait() == 0, out.returncode
    if a.stills:
        os.makedirs(f"{a.out}/stills", exist_ok=True)
        for i, im in enumerate(stills):
            im.save(f"{a.out}/stills/{i:03d}.png")
    print("wrote", f"{a.out}/pair3_demo.mp4")


if __name__ == "__main__":
    main()
