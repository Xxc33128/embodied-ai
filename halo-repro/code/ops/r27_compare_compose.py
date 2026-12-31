#!/usr/bin/env python3
"""R27 (Mac side): compose one side-by-side comparison video from two recordings of ops/r27_video.sh — the
reference motion played back on the robot (left column) and the tracker's replay of a checkpoint (right column).

    python3 ops/r27_compare_compose.py --ref DIR/name_ref --trk DIR/name_trk --out OUT.mp4 \
        --title "ep_200010 · 407 帧（8.1 秒）" --trk-label "跟踪器：第 4700 轮（model_4699）" [--note "…"] \
        [--verdict "…"] [--hold 1.6] [--fail-hold 2.8]

--ref / --trk are the output paths without extension of the two recordings: each has .mp4 (wide view),
_close.mp4 (close view) and .json (record). The four videos are decoded frame by frame (ffmpeg) and laid out on a
1920x1080 canvas: 2 x 2 panels (top = wide, bottom = close; left = reference, right = tracker), the title, a top-down
inset of the reference path and the path the robot took, the stage bar of the clip (walk / turn / sit / hold from
phases.json) with the current frame, the tracker's seat and ankle contact forces and its status (Play terms, the
training task's four exit rules, the largest limb deviation), and the verdict held on screen at the end.
Stable sit = the pre-registered rule: seat >= 50 N with each ankle < 20 N for at least 0.5 s, and the reference
reached the seated end frame while the robot was playing. The rule's ankle condition only says whether the feet are
off the floor, not whether they are where the reference has them, so since 2026-12-09 the verdict box also gives the
tracking error (largest of the four limbs' 3-D errors, mean and 90th percentile) and the pelvis's path drift.
"""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
PW, PH = 800, 450                    # panel size on the canvas
Y0 = 60                              # top of the panel grid
FPS = 50
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
BG = (14, 18, 24)
FG = (236, 240, 246)
DIM = (150, 160, 175)
ACC = (255, 107, 74)
RED = (240, 90, 80)
GREEN = (90, 205, 130)
AMBER = (240, 180, 70)
STAGES = [("走路", (77, 155, 232)), ("转身", (232, 163, 61)), ("坐下", (85, 194, 124)), ("保持", (110, 120, 136))]
RULE_CN = {"anchor_pos_3d": "骨盆三维偏离 >0.5 m", "anchor_ori": "躯干朝向偏离过大", "ee_body_pos_3d": "手脚三维偏离 >0.3 m",
           "joint_vel": "关节速度超限"}
TERM_CN = {"anchor_pos": "骨盆高度偏离 >0.35 m", "anchor_ori": "躯干倾倒", "ee_body_pos": "手脚高度偏离 >0.40 m",
           "joint_vel_out_of_limit": "关节速度超限"}
INSET = 300
X_R = 1612                          # left edge of the right-hand column


def font(size, bold=True):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def frames(path, w, h):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 8)
    n = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield Image.frombytes("RGB", (w, h), buf)
    finally:                          # a source cut short (the tracker failed, a frame dropped) is stopped here
        proc.kill()
        proc.stdout.close()
        proc.wait()


def stable_run(seat, ankles):
    on = (seat >= 50.0) & (ankles < 20.0).all(axis=1)
    best = run = 0
    for v in on:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def wrap(draw, text, fnt, width):
    """Break text into lines that fit `width` pixels, at spaces where there are any (numbers stay whole)."""
    lines, cur = [], ""
    for tok in text.split(" "):
        piece = tok if not cur else " " + tok
        if draw.textlength(cur + piece, font=fnt) <= width:
            cur += piece
            continue
        if cur:
            lines.append(cur)
            cur, piece = "", tok
        # a single token longer than the line: break it by character
        while draw.textlength(cur + piece, font=fnt) > width and len(piece) > 1:
            cut = max(1, next((i for i in range(len(piece), 0, -1)
                               if draw.textlength(cur + piece[:i], font=fnt) <= width), 1))
            lines.append(cur + piece[:cut])
            cur, piece = "", piece[cut:]
        cur += piece
    if cur:
        lines.append(cur)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--trk", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--trk-label", required=True, dest="trk_label")
    ap.add_argument("--note", default="")
    ap.add_argument("--verdict", default=None, help="override the automatic verdict text")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds the final frame with the verdict stays on screen")
    ap.add_argument("--fail_hold", type=float, default=3.5)
    a = ap.parse_args()

    ref = json.load(open(a.ref + ".json"))
    trk = json.load(open(a.trk + ".json"))
    L = int(ref["clip_frames"])
    ph = ref["phases"]
    w_end, t_end, s_end = int(ph.get("walk_end", L)), int(ph.get("turn_end", L)), int(ph.get("sit_end", L))
    n_ref, n_trk = int(ref["steps_recorded"]), int(trk["steps_recorded"])
    # When the recording noticed the restart only at the step after it (why == "restart"), the env had already put
    # the robot back to the start inside the last recorded step: that last frame is not part of the clip.
    for rec, name in ((ref, "ref"), (trk, "trk")):
        if (rec.get("clip_end") or {}).get("why") == "restart":
            if name == "ref":
                n_ref -= 1
            else:
                n_trk -= 1
    if n_ref != n_trk:
        print(f"warning: the reference has {n_ref} frames, the tracker {n_trk}")

    steps = trk["steps"]
    seat = np.array([s["seat_n"] for s in steps]) if steps else np.zeros(0)
    ank = np.array([s["ankle_n"] for s in steps]) if steps else np.zeros((0, 2))
    first_rule = trk.get("first_rule")
    failed = trk.get("play_failed")
    reached_sit = any(s["judge_frame"] >= s_end for s in steps)
    run = stable_run(seat, ank) if len(seat) else 0
    stable = run >= 25 and reached_sit
    if a.verdict:
        verdict, vcolor = a.verdict, AMBER
    elif failed:
        terms = "、".join(TERM_CN.get(t, t) for t in failed["terms"])
        verdict, vcolor = f"没走完：第 {failed['step']} 帧跟踪器退出（{terms}），参考还剩 {L - failed['step']} 帧", RED
    elif stable:
        verdict, vcolor = f"完整坐稳（预登记口径）：座面承重且双脚卸力持续 {run / 50:.2f} 秒，全程跟完", GREEN
    elif run >= 25:
        verdict, vcolor = "跟完之前退出；退出前座面承重且双脚卸力过 0.5 秒", AMBER
    elif reached_sit:
        # The ankle condition of the pre-registered rule says whether the feet are off the floor, not whether they are
        # where the reference has them (2026-12-09: model_4699 lifts the feet 13-15 cm away from the reference's), so
        # the verdict states what happened and leaves the rule's name on the rule.
        k = len(seat)
        tail_seat = float(np.median(seat[max(0, k - 50):]))
        tail_ank = np.median(ank[max(0, k - 50):], axis=0)
        if tail_seat >= 50.0:                # no-break space between a number and its unit: wrap() splits on spaces only
            verdict, vcolor = (f"跟完整条并坐上座面，但双脚没有完全卸力（末 50 帧座面 {tail_seat:.0f}\u00a0N，"
                               f"左踝 {tail_ank[0]:.0f}\u00a0N，右踝 {tail_ank[1]:.0f}\u00a0N）：按预登记口径不算完整坐稳"), AMBER
        else:
            verdict, vcolor = f"跟完整条，但没有坐实（末 50 帧座面只有 {tail_seat:.0f}\u00a0N）", AMBER
    else:
        verdict, vcolor = "没走完：参考到坐姿末帧之前跟踪器已退出", RED

    # What the verdict box says under the verdict: how far the tracker was from the reference, and the training rules.
    detail = []
    if steps:
        mx = np.array([max(s["ee_err"].values()) for s in steps]) * 100
        drift = np.array([float(np.hypot(s["robot_pos"][0] - s["ref_pos"][0], s["robot_pos"][1] - s["ref_pos"][1]))
                          for s in steps]) * 100
        detail.append((f"跟踪偏差：四个手脚里偏得最大的那个平均 {mx.mean():.0f} 厘米，九成的步子在 "
                       f"{np.percentile(mx, 90):.0f} 厘米以内；骨盆路线平均偏 {drift.mean():.0f} 厘米", FG))
        if first_rule:
            rule = (first_rule.get("rules") or [""])[0]
            detail.append((f"训练判据：第 {first_rule['step']} 帧起触发过（{RULE_CN.get(rule, rule)}）", AMBER))
        else:
            detail.append(("训练判据：全程未触发", GREEN))

    f_title, f_lab, f_body, f_small, f_verdict = font(30), font(24), font(23, False), font(20, False), font(23)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    # ---- path inset geometry (world xy -> inset pixels)
    ref_path = np.array(ref["ref_path"])[:, :2]
    rob_path = np.array([s["robot_pos"][:2] for s in steps]) if steps else np.zeros((0, 2))
    both = np.vstack([ref_path, rob_path]) if len(rob_path) else ref_path
    lo, hi = both.min(axis=0), both.max(axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 0.5))
    sc = (INSET - 110) / span                                # fits between the legend strip and the scale strip
    cen = 0.5 * (lo + hi)

    def to_px(p):
        return (INSET / 2 + (p[0] - cen[0]) * sc, 160 - (p[1] - cen[1]) * sc)

    inset_base = Image.new("RGB", (INSET, INSET), (24, 30, 38))
    d0 = ImageDraw.Draw(inset_base)
    rp = [to_px(p) for p in ref_path]
    for i in range(0, len(rp) - 1, 6):                       # dashed reference path
        d0.line([rp[i], rp[min(i + 3, len(rp) - 1)]], fill=(225, 232, 240), width=3)
    d0.rectangle([0, 0, INSET, 60], fill=(24, 30, 38))      # legend strip above the path
    d0.text((12, 4), "俯视轨迹（上北）", font=f_small, fill=DIM)
    d0.text((12, 30), "○ 参考", font=f_small, fill=(225, 232, 240))
    d0.text((96, 30), "● 跟踪器", font=f_small, fill=ACC)
    bar = 1.0 * sc
    d0.rectangle([0, INSET - 40, INSET, INSET], fill=(24, 30, 38))
    d0.line([(14, INSET - 20), (14 + bar, INSET - 20)], fill=FG, width=3)
    d0.text((14, INSET - 40), "1 m", font=f_small, fill=DIM)

    bounds = [0, w_end, t_end, s_end, L]
    bx0, bx1, by0, by1 = 24, 1576, 984, 1018
    labels = [("参考动作 · 全景（期望的轨迹）", 0), ("跟踪器 · 全景（物理仿真）", PW),
              ("参考动作 · 近景", 0), ("跟踪器 · 近景", PW)]

    def compose(imgs, k, final):
        """One output frame from the four images (1280x720 each), the clip frame shown (1-based), the verdict if final."""
        canvas = Image.new("RGB", (W, H), BG)
        for i, im in enumerate(imgs):
            canvas.paste(im.resize((PW, PH), Image.BICUBIC), ((i % 2) * PW, Y0 + (i // 2) * PH))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, Y0 - 1], fill=(22, 27, 35))
        d.text((24, 12), a.title, font=f_title, fill=FG)
        tl = d.textlength(a.trk_label, font=f_lab)
        d.text((X_R + INSET - tl, 16), a.trk_label, font=f_lab, fill=ACC)
        d.line([PW - 1, Y0, PW - 1, Y0 + 2 * PH], fill=(70, 80, 96), width=2)
        d.line([0, Y0 + PH - 1, 2 * PW, Y0 + PH - 1], fill=(70, 80, 96), width=2)
        for lab, x0 in labels:
            y = Y0 if lab.endswith("（期望的轨迹）") or lab.endswith("（物理仿真）") else Y0 + PH
            tw = d.textlength(lab, font=f_lab)
            d.rectangle([x0 + 14, y + 12, x0 + 30 + tw, y + 48], fill=(10, 13, 18))
            d.text((x0 + 22, y + 16), lab, font=f_lab, fill=FG)
        if failed and k > failed["step"]:                 # the tracker's panels hold their last frame from here on
            lab = f"跟踪器已在第 {failed['step']} 帧退出 · 画面定格，左侧参考继续"
            tw = d.textlength(lab, font=f_lab)
            for y in (Y0 + PH - 50, Y0 + 2 * PH - 50):
                d.rectangle([PW + (PW - tw) // 2 - 16, y - 6, PW + (PW + tw) // 2 + 16, y + 36], fill=(120, 20, 16))
                d.text((PW + (PW - tw) // 2, y), lab, font=f_lab, fill=(255, 220, 214))
        # ---- right column: path inset, time, forces, status, verdict
        ins = inset_base.copy()
        di = ImageDraw.Draw(ins)
        if len(rob_path):
            m = min(k, len(rob_path))
            pp = [to_px(p) for p in rob_path[:m]]
            if m > 1:
                di.line(pp, fill=ACC, width=4)
            p = to_px(ref_path[min(k, L) - 1])
            di.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], outline=(240, 244, 250), width=3)
            q = pp[-1]
            di.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=ACC)
        canvas.paste(ins, (X_R, Y0))
        y = Y0 + INSET + 14
        t = max(0, min(k, n_trk) - 1)
        d.text((X_R, y), f"时间 {min(k, L) / 50:.2f} 秒 · 第 {min(k, L)} 帧", font=f_body, fill=FG)
        y += 34
        if len(seat):
            s5 = float(seat[max(0, t - 2):t + 3].mean())
            a5 = ank[max(0, t - 2):t + 3].mean(axis=0)
            d.text((X_R, y), "跟踪器受力", font=f_small, fill=DIM)
            y += 26
            for lab, v in (("座面承重", s5), ("左脚踝", a5[0]), ("右脚踝", a5[1])):
                d.text((X_R, y), f"{lab} {v:5.0f} N", font=f_body, fill=FG)
                y += 30
            y += 12
        if not final:                        # on the final frame the verdict box carries these three lines
            if failed and k >= failed["step"]:
                lab, col = "Play 已退出", RED
            else:
                lab, col = "Play：正常跟踪中", GREEN
            d.text((X_R, y), lab, font=f_body, fill=col)
            y += 32
            if first_rule and k >= first_rule["step"]:
                lab, col = f"训练判据在第 {first_rule['step']} 帧触发", AMBER
            else:
                lab, col = "训练判据：未触发", GREEN
            d.text((X_R, y), lab, font=f_body, fill=col)
            y += 32
            if len(seat):
                d.text((X_R, y), f"手脚最大偏差 {steps[t]['value']['ee_body_pos_3d']:.2f} m", font=f_body, fill=FG)
        # ---- bottom strip: stage bar and note
        for i, (name, col) in enumerate(STAGES):
            x0 = bx0 + (bx1 - bx0) * bounds[i] / L
            x1 = bx0 + (bx1 - bx0) * bounds[i + 1] / L
            d.rectangle([x0, by0, x1 - 3, by1], fill=col)
            if x1 - x0 > 60:
                tw = d.textlength(name, font=f_small)
                d.text(((x0 + x1 - tw) / 2, by0 + 6), name, font=f_small, fill=(16, 20, 26))
        cx = bx0 + (bx1 - bx0) * min(k, L) / L
        d.rectangle([cx - 2, by0 - 6, cx + 2, by1 + 6], fill=FG)
        ny = 1034
        if a.note:
            for line in wrap(probe, a.note, f_small, bx1 - bx0)[:2]:
                d.text((bx0, ny), line, font=f_small, fill=DIM)
                ny += 24
        if final:
            # verdict box over the right column's lower part: the verdict, then the tracking error and the rule status
            rows = [(line, f_verdict, vcolor, 32) for line in wrap(probe, verdict, f_verdict, INSET - 30)]
            for text, col in detail:
                rows += [(line, f_small, col, 28) for line in wrap(probe, text, f_small, INSET - 30)]
            box_h = 24 + sum(r[3] for r in rows)
            by = Y0 + 2 * PH - box_h - 10
            d.rounded_rectangle([X_R - 6, by, X_R + INSET + 6, by + box_h], radius=10, fill=(26, 32, 40), outline=vcolor, width=3)
            y = by + 12
            for line, fnt, col, lh in rows:
                d.text((X_R + 10, y), line, font=fnt, fill=col)
                y += lh
        return canvas

    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    total = max(n_ref, n_trk)
    srcs = [frames(a.ref + ".mp4", ref["width"], ref["height"]), frames(a.trk + ".mp4", trk["width"], trk["height"]),
            frames(a.ref + "_close.mp4", ref["width"], ref["height"]), frames(a.trk + "_close.mp4", trk["width"], trk["height"])]
    counts = [n_ref, n_trk, n_ref, n_trk]              # top-left, top-right, bottom-left, bottom-right
    last_imgs = [None] * 4
    k = 0
    hold = int((a.fail_hold if failed else a.hold) * FPS)
    try:
        while k < total:
            imgs = []
            for i, s in enumerate(srcs):
                im = next(s, None) if k < counts[i] else None
                if im is not None:
                    last_imgs[i] = im
                imgs.append(last_imgs[i] if last_imgs[i] is not None else Image.new("RGB", (ref["width"], ref["height"]), (0, 0, 0)))
            k += 1
            enc.stdin.write(compose(imgs, k, False).tobytes())
        final = compose(imgs, k - 1, True)
        for _ in range(hold):
            enc.stdin.write(final.tobytes())
    finally:
        enc.stdin.close()
        rc = enc.wait()
    final.save(a.out[:-4] + "_last.png")
    print(f"{a.out}: {k} frames + {hold} held ({(k + hold) / FPS:.1f} s) | verdict: {verdict} | ffmpeg rc={rc}")


if __name__ == "__main__":
    main()
