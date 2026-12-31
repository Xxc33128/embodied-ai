#!/usr/bin/env python3
"""Compose the pairing-test film in the look of the dataset's rooms (Mac side; 2026-12-09).

    python3 ops/pair3_room_compose.py ROOM_DIR PLAN.json RAW_DIR READOUT.json CPU_INPUTS.json OUT_DIR [--stills]

ROOM_DIR holds the close-up renders of ops/pair3_room.py "zoom" (ROOM_DIR/zoom/<id>/room.mp4, 800x600, and
record.json; <id> = w<NN>_ep<ep>_s<st>_<source> with source plan | trk_pred | trk_gt), RAW_DIR the Isaac recordings of
r27_video.py. One clip a window of the playback demo, at 50 fps (20 ms a frame):
  above   the room: the scene and the view point of the kinematic playback's third-person camera, the field of view
          narrowed to the box that holds the robot in the three sources of the window (the same one in all three, so
          the chair is where it is in each): the prediction as it was given (no physics) | the tracker's execution of
          the prediction | the tracker's execution of the truth — the robot drawn at the joint angles the Isaac
          replay produced, nothing simulated in the room
  below   the Isaac recordings of the same three (the side view), where the physics was computed
  words   the readout's numbers (ops/pair3_readout.py)
The Isaac recordings lose their last frame when they reached the end of the clip (the robot put back on frame 0, see
ops/pair3_compose.py), so their frame i-1 is shown with the room's frame i.
"""
import argparse
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 50
RP = (600, 450)                                         # a room panel (the renders are 800x600)
IP = (400, 225)                                         # an Isaac panel
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
W3, W6 = 0, 2
CLS = {"L_clear": "左明显", "R_clear": "右明显", "L_near": "左贴近", "R_near": "右贴近", "backward": "后退"}
WHITE, GREY, DIM, BLUE, GREEN, ORANGE, DARK, BG = (240, 244, 248), (178, 186, 196), (128, 137, 148), (59, 130, 246), \
    (22, 163, 110), (234, 88, 12), (74, 82, 94), (14, 18, 24)
HOLD = 40
SOURCES = (("plan", "ref_w{k:02d}_pred", "预测的动作（按参考逐帧摆放，没有物理）", "Isaac · 预测", BLUE),
           ("trk_pred", "trk_w{k:02d}_pred", "Tracker 执行预测（物理执行）", "Isaac · 执行预测", GREEN),
           ("trk_gt", "trk_w{k:02d}_gt", "Tracker 执行真实动作（物理执行）", "Isaac · 执行真实动作", DARK))


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=W6 if bold else W3)


def text(d, xy, s, size, fill=WHITE, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def nframes(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    return int(json.loads(p.stdout)["streams"][0]["nb_frames"])


class Reader:
    """The usable frames of one video, one at a time, decoded at ``size``. A black frame (the renderer warming up)
    repeats the frame before it; with ``drop_last`` the final frame is left out (ops/pair3_compose.py)."""

    def __init__(self, path, size, drop_last=False):
        self.path, self.size, self.total, self.decoded = path, size, nframes(path), 0
        w, h = size
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.drop_last, self.eof, self.black = drop_last, False, 0
        self.buf, self.off = [], 0

    def _decode(self):
        n = self.size[0] * self.size[1] * 3
        b = self.proc.stdout.read(n)
        if len(b) < n:
            self.eof = True
            self.proc.wait()
            assert self.decoded == self.total, (self.path, self.decoded, self.total)
            return
        f = np.frombuffer(b, np.uint8).reshape(self.size[1], self.size[0], 3)
        self.decoded += 1
        if f.mean() < 5 and self.buf:
            self.black += 1
            f = self.buf[-1]
        self.buf.append(f)

    def count(self):
        return self.total - (1 if self.drop_last else 0)

    def frame(self, i):
        want = i - self.off + (1 if self.drop_last else 0)
        while not self.eof and len(self.buf) <= want:
            self._decode()
        n = len(self.buf) - (1 if (self.eof and self.drop_last) else 0)
        k = min(max(i - self.off, 0), max(n - 1, 0))
        keep = max(0, k - 2)
        del self.buf[:keep]
        self.off += keep
        return self.buf[min(k - keep, len(self.buf) - 1)]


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
    ap.add_argument("room")
    ap.add_argument("plan")
    ap.add_argument("raw")
    ap.add_argument("readout")
    ap.add_argument("cpu_inputs")
    ap.add_argument("out")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", help="only these windows (a try-out of the film)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = {(i["window"], i["source"]): i for i in json.load(open(a.plan))["items"]}
    man = json.load(open(a.cpu_inputs))
    wins = {w["window"]: w for w in man["windows"]}
    R = {(r["window"], r["arm"]): r for r in json.load(open(a.readout))["rows"] if not r.get("missing") and r.get("arm") in ("pred", "gt")}
    ks = sorted(k for k in wins if all((k, s) in items for s in ("plan", "trk_pred", "trk_gt")) and all((k, s) in R for s in ("pred", "gt")))
    ks = [k for k in ks if not a.only or k in a.only]
    p_ = [R[k, "pred"] for k in ks]
    g_ = [R[k, "gt"] for k in ks]
    mean = lambda xs: float(np.mean(xs))
    m3 = lambda v: f"{v:.3f} m"
    seated = [k for k in ks if R[k, "gt"]["seat_last"] > 0]
    feet_off = sum(max(R[k, "pred"]["ankle_last"]) < 20 for k in seated)

    out = writer(f"{a.out}/pair3_demo_room.mp4")
    head = [("HALO：Tracker 执行生成器的预测——数据集房间里的画面", 52, WHITE, True, 0),
            ("生成器：第二批 5,000 条数据、种子 42、6,000 步的最终权重 · Tracker：R27 主线最新检查点（第 13,400 轮）", 26, GREY, False, 20),
            ("怎么看", 30, BLUE, True, 40),
            ("上排是房间，下排是 Isaac 仿真器里的原始录像（侧视），三个画面是同一段时间（每 20 毫秒一步）。", 27, WHITE, False, 12),
            ("左：模型预测的动作按参考逐帧摆在机器人身上，没有物理。", 27, WHITE, False, 8),
            ("中：Tracker 在物理仿真里执行这条预测。右：同一个 Tracker 执行真实动作，作对照。", 27, WHITE, False, 8),
            ("房间画面是怎么来的", 30, BLUE, True, 24),
            ("机器人在 Isaac 里执行出来的每一步关节角，被放回数据集自己的房间里重画：这部片子上一部的房间和视点，镜头只取机器人经过的那一片。", 27, WHITE, False, 12),
            ("房间只用来显示：重力和接触是在 Isaac 里对实验室沙发算的，它和房间里的这把扶手椅是同一个网格。", 27, WHITE, False, 8),
            ("十段和上一部相同（每个类别排在 40% 和 60% 的窗口）；参考只给一次，执行中不再看图像、不再规划，不是完整的闭环。", 27, ORANGE, True, 26)]
    stills = [card(head, 8.0, out)]
    tail = [("这十段", 46, WHITE, True, 0),
            (f"Tracker 执行预测：跟完 {sum(r['complete'] for r in p_)}/{len(p_)}，骨盆跟踪误差均值 {m3(mean([r['anchor_mean'] for r in p_]))}，"
             f"落点离真实终点均值 {m3(mean([r['robot_vs_truth_last'] for r in p_ if r['complete']]))}", 28, WHITE, False, 26),
            (f"Tracker 执行真实动作：跟完 {sum(r['complete'] for r in g_)}/{len(g_)}，骨盆跟踪误差均值 {m3(mean([r['anchor_mean'] for r in g_]))}", 28, WHITE, False, 8),
            (f"真实动作以坐姿结束的 {len(seated)} 段，执行预测后片尾座面承重 {min(R[k, 'pred']['seat_last'] for k in seated):.0f}–"
             f"{max(R[k, 'pred']['seat_last'] for k in seated):.0f} N；片尾两只脚的接触力都低于 20 N 的 {feet_off} 段，其余仍有一只或两只脚踩地带着载荷", 26, WHITE, False, 26),
            ("参考只给一次：这是预测的物理执行，不是完整的闭环。", 27, ORANGE, True, 30)]

    for k in ks:
        w, p, g = wins[k], R[k, "pred"], R[k, "gt"]
        stem = f"w{k:02d}_ep{w['episode']}_s{w['start']}"
        room, isaac, recs = {}, {}, {}
        for source, iname, _, _, _ in SOURCES:
            recs[source] = json.load(open(f"{a.room}/zoom/{stem}_{source}/record.json"))
            room[source] = Reader(f"{a.room}/zoom/{stem}_{source}/room.mp4", RP)
            isaac[source] = Reader(f"{a.raw}/{iname.format(k=k)}.mp4", IP, drop_last=True)
        N = max(r.count() for r in room.values())
        assert min(r.count() for r in room.values()) == N and N == p["steps"], (k, [r.count() for r in room.values()], p["steps"])
        # the three renders of a window were made through one camera (each found the box of all three sources)
        views = [json.dumps(recs[s]["view"]) for s in room]
        assert len(set(views)) == 1, (k, views)
        assert all(recs[s]["out"] == [800, 600] for s in room)
        bg = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(bg)
        text(d, (24, 14), "HALO · 生成器 × Tracker：预测的物理执行 · 房间画面", 22, DIM)
        text(d, (W - 24, 14), f"第 {k} / {len(ks)} 段", 22, GREY, anchor="ra")
        text(d, (60, 520), "Isaac 仿真器里的原始录像（侧视）：物理是在这里算的", 18, DIM)
        y = 782                                           # below the Isaac panels (546 to 771)

        def line(r, what):
            s = f"{what}：{'跟完' if r['complete'] else '失跟'} · 骨盆跟踪误差均值 {m3(r['anchor_mean'])}（最大 {m3(r['anchor_max'])}）"
            if r["complete"]:
                s += f" · 片尾座面 {r['seat_last']:.0f} N，左/右脚 {r['ankle_last'][0]:.0f}/{r['ankle_last'][1]:.0f} N"
            else:
                s += f"（第 {r['steps']} 步，{', '.join(r['play_failed']['terms']) if r['play_failed'] else '提前结束'}）"
            return s

        def fits(s, size, right=None):
            """A line from the left edge does not run into the one from the right (or past the frame)."""
            assert 24 + d.textlength(s, font=font(size)) + 24 <= W - (d.textlength(right, font=font(size)) + 44 if right else 0), (k, s, right)

        head = f"指令：sit arm_chair · 类别 {CLS[p['cls']]} · 留出房 {w['room']} · 窗口起点 {w['start'] / 30:.2f} s · 这一段 {N / FPS:.2f} s"
        fits(head, 28, "第 10 段")
        text(d, (24, y), head, 28, WHITE, True)
        y += 46
        land = f"落点离真实终点 {p['robot_vs_truth_last']:.2f} m"
        fits(line(p, "Tracker 执行预测"), 25, land)
        text(d, (24, y), line(p, "Tracker 执行预测"), 25, WHITE)
        text(d, (W - 24, y), land, 25, WHITE, anchor="ra")
        y += 38
        fits(line(g, "Tracker 执行真实动作"), 25)
        text(d, (24, y), line(g, "Tracker 执行真实动作"), 25, WHITE)
        y += 38
        hit = "命中" if p["plan_direction_hit_vs_truth"] else "未命中"
        contrast = (f"对照：预测本身（运动学）的末帧误差 {p['reporter_fde']:.2f} m、方向{hit}。横向位移（左为正）：真实 {p['gt_lat']:+.2f} m，"
                    f"预测 {p['plan_lat']:+.2f} m，机器人执行预测走出 {p['robot_lat']:+.2f} m")
        fits(contrast, 21)
        text(d, (24, y), contrast, 21, DIM)
        y += 34
        note = "房间画面是把 Isaac 里的执行结果按每一步的关节角重画的；房间里没有仿真，接触是对实验室沙发算的。"
        fits(note, 21)
        text(d, (24, y), note, 21, DIM)
        yb = 1062
        d.rectangle([12, yb, W - 13, yb + 6], fill=(60, 66, 76))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for (source, _, label, ilabel, colour), x, xi in zip(SOURCES, (60, 660, 1260), (355, 765, 1175)):
            tag(ov, (x + 14, 72), label, colour, 21)
            tag(ov, (xi + 10, 546), ilabel, colour, 16)
        for i in range(N + HOLD):
            j = min(i, N - 1)
            im = bg.copy()
            for (source, _, _, _, _), x, xi in zip(SOURCES, (60, 660, 1260), (355, 765, 1175)):
                im.paste(Image.fromarray(np.ascontiguousarray(room[source].frame(j))), (x, 60))
                im.paste(Image.fromarray(np.ascontiguousarray(isaac[source].frame(max(j - 1, 0)))), (xi, 546))
            im.paste(ov, (0, 0), ov)
            x = 12 + round((W - 25) * j / max(N - 1, 1))
            ImageDraw.Draw(im).polygon([(x, yb - 10), (x - 7, yb - 2), (x + 7, yb - 2)], fill=WHITE)
            out.stdin.write(np.asarray(im, np.uint8).tobytes())
            if a.stills and i in (N // 3, (2 * N) // 3, N + HOLD - 1):
                stills.append(im.copy())
        for r in list(room.values()) + list(isaac.values()):
            assert r.decoded == r.total, (r.path, r.decoded, r.total)
        v = recs["plan"]["view"]
        print(f"window {k}: {N} frames | camera fovy {v['fovy_deg']:.1f} deg (wide 61.3), aim {v['aim_off_the_wide_axis_deg']:.1f} deg off the wide axis, "
              f"box in the wide frame {recs['plan']['wide_box_px_848x480']} | mask fill {[recs[s]['mask_vs_body_spheres']['fill'] for s in room]} | "
              f"first frame vs the earlier playback {[(round(recs[s]['first_frame_vs_earlier_playback']['mean_abs'], 1), round(recs[s]['first_frame_vs_earlier_playback']['mean_abs_every_other_pixel'], 1)) for s in room]} | "
              f"black frames replaced {[r.black for r in list(room.values()) + list(isaac.values())]}", flush=True)
    stills.append(card(tail, 7.0, out))
    out.stdin.close()
    assert out.wait() == 0, out.returncode
    if a.stills:
        os.makedirs(f"{a.out}/stills", exist_ok=True)
        for i, im in enumerate(stills):
            im.save(f"{a.out}/stills/{i:03d}.png")
    print("wrote", f"{a.out}/pair3_demo_room.mp4")


if __name__ == "__main__":
    main()
