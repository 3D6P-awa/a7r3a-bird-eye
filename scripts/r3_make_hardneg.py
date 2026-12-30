#!/usr/bin/env python3
"""Build offline text/UI/screen hard negatives (real camera-UI crops + synthetic screens).

Outputs CSV rows compatible with R3TrainDataset `textui` source:
  image,x0,y0,side,source,kind,split
All files are written inside the R3 workspace; camera/R2/R1 inputs stay read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
DATASET = R3 / "dataset"
SYNTH = DATASET / "textui_synth"
REAL = DATASET / "textui_real"
FIG = R3 / "work" / "figures"
WINDIR = Path(r"C:\Windows\Fonts")
COLS = ["image", "x0", "y0", "side", "source", "kind", "split"]

EN_WORDS = (
    "bird eye detector training camera preview score threshold validation candidate model "
    "session report metrics latency focus window result input output camera offline check "
    "artifact filter backend tensor weights memory buffer frame image error warning info "
    "terminal powershell python scripts dataset config summary baseline export verify "
    "failed passed running queued ready epoch batch gradient attention feature stage "
    "system settings search explorer document project folder network storage display"
).split()
ZH_WORDS = (
    "鸟眼 检测 相机 预览 分数 阈值 候选 模型 验证 训练 报告 指标 延迟 对焦 窗口 结果 "
    "输入 输出 离线 检查 权重 内存 缓存 帧 图像 错误 警告 信息 终端 脚本 数据集 配置 "
    "摘要 基线 导出 校验 失败 通过 队列 就绪 系统 设置 搜索 文件 文件夹 项目 网络 "
    "拍摄 鸟类 眼睛 识别 稳定 追踪 焦点 区域 质量 更新 保存 取消 确认 关闭 打开"
).split()


def font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        p = WINDIR / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def random_phrase(rng: np.random.Generator, n_words: int, max_chars: int) -> str:
    parts = []
    total = 0
    for _ in range(n_words):
        pool = ZH_WORDS if rng.random() < 0.35 else EN_WORDS
        w = pool[int(rng.integers(len(pool)))]
        sep = "" if any(ord(ch) > 127 for ch in w) and rng.random() < 0.7 else " "
        if total + len(w) + len(sep) > max_chars:
            break
        parts.append(w + sep)
        total += len(w) + len(sep)
    return "".join(parts).strip()


def draw_text_block(draw: ImageDraw.ImageDraw, rng, box, fonts, *, line_h=None,
                    fill_range=(150, 240), col_range=(2, 6), max_chars=80):
    x0, y0, x1, y1 = [int(v) for v in box]
    y = y0
    width = max(8, x1 - x0)
    while y < y1:
        f = fonts[int(rng.integers(0, len(fonts)))]
        lh = line_h or max(10, int(f.size * 1.35))
        if y + lh > y1 + 2:
            break
        maxc = max(6, min(max_chars, int(width / max(4.0, f.size * 0.55))))
        if rng.random() < 0.14:
            # indent bullet / tree glyph
            txt = ("• " if rng.random() < 0.5 else "> ") + random_phrase(rng, 8, max(4, maxc - 2))
            x = x0 + int(rng.integers(0, 14))
        elif rng.random() < 0.10:
            txt = " ".join(f"{int(rng.integers(1000, 9999))}" for _ in range(int(rng.integers(2, 5))))
            x = x0 + int(rng.integers(0, 10))
        else:
            txt = random_phrase(rng, 14, maxc)
            x = x0 + int(rng.integers(0, max(1, width // 14)))
        fill = int(rng.integers(fill_range[0], fill_range[1] + 1))
        draw.text((x, y), txt, font=f, fill=fill)
        y += lh + int(rng.integers(1, 4))
        if rng.random() < 0.08:
            y += int(rng.integers(4, 14))


def gen_terminal(rng, W=640, H=480) -> Image.Image:
    bg = int(rng.integers(6, 28))
    im = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(im)
    f_sm = font(["consola.ttf", "segoeui.ttf", "simsun.ttc"], int(rng.integers(11, 15)))
    f_md = font(["consola.ttf", "segoeui.ttf"], int(rng.integers(15, 20)))
    barh = int(rng.integers(24, 34))
    d.rectangle([0, 0, W, barh], fill=bg + int(rng.integers(8, 25)))
    d.text((10, 5), rng.choice(["Windows PowerShell", "Terminal - python", "命令提示符", "SSH session"]), font=f_sm,
           fill=int(rng.integers(170, 245)))
    d.rectangle([W - 92, 5, W - 12, barh - 5], outline=int(rng.integers(90, 180)), width=1)
    d.line([(0, barh), (W, barh)], fill=int(rng.integers(50, 110)), width=1)
    split = int(W * rng.uniform(0.62, 0.78)) if rng.random() < 0.35 else W
    if split < W:
        d.line([(split, barh), (split, H)], fill=int(rng.integers(50, 120)), width=2)
    draw_text_block(d, rng, (8, barh + 6, split - 8, H - 8), [f_sm, f_sm, f_md],
                    line_h=int(f_sm.size * 1.35), fill_range=(135, 248), max_chars=100)
    if split < W:
        draw_text_block(d, rng, (split + 8, barh + 6, W - 8, H - 8), [f_sm],
                        line_h=int(f_sm.size * 1.3), fill_range=(110, 235), max_chars=40)
    # scrollbar / selection / cursor
    d.rectangle([W - 8, barh + 10, W - 4, int(H * rng.uniform(0.35, 0.8))], fill=int(rng.integers(70, 140)))
    for _ in range(int(rng.integers(1, 4))):
        y = int(rng.integers(barh + 10, H - 25))
        x = int(rng.integers(10, max(11, split - 80)))
        d.rectangle([x, y, x + int(rng.integers(40, 160)), y + int(rng.integers(10, 18))],
                    fill=int(rng.integers(100, 180)))
    return im


def gen_browser(rng, W=640, H=480) -> Image.Image:
    bg = int(rng.integers(218, 248))
    im = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(im)
    f_sm = font(["segoeui.ttf", "arial.ttf"], int(rng.integers(10, 14)))
    f_md = font(["segoeui.ttf", "arial.ttf", "msyh.ttc"], int(rng.integers(14, 19)))
    d.rectangle([0, 0, W, int(rng.integers(24, 32))], fill=int(rng.integers(185, 225)))
    x = 10
    for _ in range(int(rng.integers(2, 5))):
        tw = int(rng.integers(70, 130))
        d.rounded_rectangle([x, 5, x + tw, 23], radius=3, fill=bg, outline=150)
        d.text((x + 8, 7), random_phrase(rng, 3, 12), font=f_sm, fill=70)
        x += tw + 4
    d.rectangle([0, 30, W, 62], fill=bg)
    d.rounded_rectangle([int(W * 0.16), 36, int(W * 0.72), 56], radius=9, fill=int(rng.integers(200, 238)), outline=170)
    d.text((int(W * 0.18), 39), "搜索 / Search: " + random_phrase(rng, 5, 34), font=f_sm, fill=80)
    for i in range(int(rng.integers(3, 6))):
        cxx = int(W * 0.05 + i * W * 0.11)
        d.rectangle([cxx, 36, cxx + 18, 54], outline=110, fill=int(rng.integers(120, 210)))
    # nav tabs
    nav = ["全部", "图片", "视频", "学术", "地图", "航班", "工具"]
    xx = int(W * 0.03)
    for i, t in enumerate(nav):
        d.text((xx, 72), t, font=f_md, fill=int(rng.integers(50, 120)))
        xx += int(rng.integers(58, 88))
        if xx > W - 40:
            break
    d.line([(0, 98), (W, 98)], fill=int(rng.integers(150, 200)))
    # left sidebar
    if rng.random() < 0.55:
        sw = int(W * rng.uniform(0.16, 0.23))
        d.rectangle([0, 100, sw, H], fill=int(rng.integers(232, 248)))
        draw_text_block(d, rng, (10, 108, sw - 8, H - 10), [f_sm], fill_range=(35, 125), max_chars=20)
        bx0 = sw + 10
    else:
        bx0 = 14
    # cards
    ncards = int(rng.integers(2, 5))
    gap = 10
    cw = max(64, int((W - bx0 - 14 - gap * (ncards - 1)) / ncards))
    cy = int(rng.integers(110, 145))
    for i in range(ncards):
        cx = bx0 + i * (cw + gap)
        ch = int(rng.integers(H - cy - 90, H - cy - 30))
        d.rounded_rectangle([cx, cy, cx + cw, cy + int(ch * 0.62)], radius=6,
                            fill=int(rng.integers(170, 232)), outline=int(rng.integers(120, 190)))
        # placeholder abstract geometric UI content, never eye-like
        for k in range(int(rng.integers(2, 6))):
            px = int(rng.integers(cx + 6, max(cx + 7, cx + cw - 24)))
            py = int(rng.integers(cy + 6, max(cy + 7, cy + int(ch * 0.55))))
            d.rectangle([px, py, min(cx + cw - 4, px + int(rng.integers(12, cw // 2))),
                         min(cy + int(ch * 0.62) - 4, py + int(rng.integers(8, 22)))],
                        fill=int(rng.integers(105, 190)))
        ty = cy + int(ch * 0.64)
        draw_text_block(d, rng, (cx, ty, cx + cw, min(H - 8, cy + ch)), [f_sm, f_md],
                        fill_range=(30, 110), max_chars=max(8, cw // 7))
    d.rectangle([0, H - 24, W, H], fill=int(rng.integers(228, 245)))
    d.text((12, H - 21), random_phrase(rng, 8, 85), font=f_sm, fill=95)
    return im


def gen_desktop(rng, W=640, H=480) -> Image.Image:
    bg = int(rng.integers(34, 95))
    im = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(im)
    f_sm = font(["segoeui.ttf", "arial.ttf", "simsun.ttc"], int(rng.integers(10, 14)))
    f_md = font(["segoeui.ttf", "msyh.ttc"], int(rng.integers(13, 18)))
    # subtle desktop bands
    for y in range(0, H, 18):
        d.line([(0, y), (W, y)], fill=bg + 6, width=1)
    # desktop icons
    for ix in range(2):
        for iy in range(int(rng.integers(3, 6))):
            x = 12 + ix * 52 + int(rng.integers(0, 6))
            y = 12 + iy * 64
            d.rounded_rectangle([x, y, x + int(rng.integers(22, 32)), y + int(rng.integers(20, 30))],
                                radius=3, fill=int(rng.integers(90, 180)), outline=170)
            d.text((x, y + 32), random_phrase(rng, 2, 12), font=f_sm, fill=225)
    # application window
    wx = int(rng.integers(95, 135)); wy = int(rng.integers(22, 52))
    ww = int(W * rng.uniform(0.56, 0.70)); wh = int(H * rng.uniform(0.62, 0.76))
    d.rectangle([wx, wy, wx + ww, wy + wh], fill=int(rng.integers(205, 245)), outline=int(rng.integers(40, 110)), width=2)
    d.rectangle([wx, wy, wx + ww, wy + 28], fill=int(rng.integers(35, 85)))
    d.text((wx + 8, wy + 6), random_phrase(rng, 4, 24), font=f_md, fill=235)
    for k, ww_btn in enumerate((24, 24, 24)):
        bx = wx + ww - 30 - k * 28
        d.rectangle([bx, wy + 5, bx + 18, wy + 22], outline=180)
    # columns / rows
    colx = wx + 8
    d.text((colx, wy + 36), "名称 / Name", font=f_sm, fill=45)
    d.text((colx + int(ww * 0.46), wy + 36), "日期 / Date", font=f_sm, fill=45)
    d.text((colx + int(ww * 0.72), wy + 36), "类型", font=f_sm, fill=45)
    d.line([(wx + 4, wy + 56), (wx + ww - 4, wy + 56)], fill=120)
    rows = int((wh - 64) / 22)
    for r in range(max(2, rows)):
        ry = wy + 62 + r * 22
        if r % 2 == 0:
            d.rectangle([wx + 4, ry - 2, wx + ww - 4, ry + 18], fill=int(rng.integers(220, 242)))
        d.rectangle([colx, ry + 2, colx + 12, ry + 14], outline=70, fill=int(rng.integers(120, 210)))
        d.text((colx + 18, ry + 1), random_phrase(rng, 3, int(ww * 0.38 / 7)), font=f_sm, fill=40)
        d.text((colx + int(ww * 0.46), ry + 1), f"2026-12-{int(rng.integers(10, 30))} {int(rng.integers(10, 24)):02d}:{int(rng.integers(0, 60)):02d}",
               font=f_sm, fill=75)
        d.text((colx + int(ww * 0.72), ry + 1), random_phrase(rng, 2, 10), font=f_sm, fill=75)
    # taskbar
    th = int(rng.integers(26, 36))
    d.rectangle([0, H - th, W, H], fill=int(rng.integers(22, 55)))
    tx = 10
    for _ in range(int(rng.integers(5, 10))):
        s = int(rng.integers(14, 22))
        d.rectangle([tx, H - th + 6, tx + s, H - th + 6 + s], outline=190, fill=int(rng.integers(50, 150)))
        tx += s + int(rng.integers(10, 20))
    d.text((W - 95, H - th + 7), f"{int(rng.integers(20, 24))}:{int(rng.integers(10, 59))}", font=f_sm, fill=225)
    return im


def gen_document(rng, W=640, H=480) -> Image.Image:
    bg = int(rng.integers(232, 250))
    im = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(im)
    f_sm = font(["simsun.ttc", "msyh.ttc", "times.ttf", "arial.ttf"], int(rng.integers(10, 14)))
    f_md = font(["msyh.ttc", "simhei.ttf"], int(rng.integers(17, 25)))
    # page / sidebar
    left = int(W * (0.02 if rng.random() < 0.5 else 0.20))
    right = W - int(W * rng.uniform(0.03, 0.12))
    d.rectangle([0, 0, W, H], fill=int(rng.integers(210, 235)))
    d.rectangle([left, int(H * 0.02), right, H - int(H * 0.02)], fill=bg, outline=170)
    d.text((left + 18, int(H * 0.04)), random_phrase(rng, 5, 26), font=f_md, fill=35)
    top = int(H * 0.13)
    # paragraphs on left half
    if rng.random() < 0.55:
        pw = int((right - left) * 0.48)
        draw_text_block(d, rng, (left + 16, top, left + 16 + pw, H - 60), [f_sm],
                        fill_range=(35, 105), max_chars=64)
        # table on right
        tx0 = left + 30 + pw; ty0 = top + 12; tw = right - tx0 - 16; th = int(H * 0.42)
        nc, nr = int(rng.integers(3, 6)), int(rng.integers(4, 8))
        for c in range(nc + 1):
            d.line([(tx0 + c * tw // nc, ty0), (tx0 + c * tw // nc, ty0 + th)], fill=95)
        for r in range(nr + 1):
            d.line([(tx0, ty0 + r * th // nr), (tx0 + tw, ty0 + r * th // nr)], fill=95)
        d.rectangle([tx0, ty0, tx0 + tw, ty0 + th // nr], fill=int(rng.integers(165, 210)))
        for r in range(nr):
            for c in range(nc):
                d.text((tx0 + c * tw // nc + 4, ty0 + r * th // nr + 4),
                       random_phrase(rng, 2, max(4, tw // nc // 7)), font=f_sm, fill=45)
        draw_text_block(d, rng, (tx0, ty0 + th + 18, right - 12, H - 50), [f_sm],
                        fill_range=(35, 100), max_chars=46)
    else:
        draw_text_block(d, rng, (left + 16, top, right - 16, H - 70), [f_sm, f_sm, f_sm],
                        fill_range=(30, 105), max_chars=72)
        # highlighted callout box
        bx0 = left + int((right - left) * rng.uniform(0.10, 0.35))
        by0 = int(H * rng.uniform(0.45, 0.62))
        d.rectangle([bx0, by0, bx0 + int((right - left) * 0.5), by0 + 46], outline=50, width=2,
                    fill=int(rng.integers(205, 236)))
        d.text((bx0 + 8, by0 + 10), random_phrase(rng, 6, 36), font=f_sm, fill=30)
    d.text((right - 45, H - 40), f"{int(rng.integers(1, 9))} / {int(rng.integers(9, 30))}", font=f_sm, fill=90)
    return im


def gen_chat(rng, W=640, H=480) -> Image.Image:
    bg = int(rng.integers(18, 42))
    im = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(im)
    f_sm = font(["msyh.ttc", "segoeui.ttf", "simsun.ttc"], int(rng.integers(10, 14)))
    f_md = font(["msyh.ttc", "segoeui.ttf"], int(rng.integers(13, 17)))
    sw = int(W * rng.uniform(0.22, 0.32))
    d.rectangle([0, 0, sw, H], fill=int(rng.integers(24, 55)))
    d.rectangle([sw, 0, W, 44], fill=int(rng.integers(28, 62)))
    d.text((sw + 12, 12), random_phrase(rng, 4, 28), font=f_md, fill=220)
    d.line([(sw, 44), (W, 44)], fill=90)
    for i in range(int(rng.integers(5, 9))):
        y = 14 + i * 54
        if y + 42 > H:
            break
        d.rounded_rectangle([10, y, 40, y + 30], radius=6, fill=int(rng.integers(80, 160)), outline=180)
        d.text((48, y), random_phrase(rng, 3, int((sw - 60) / 7)), font=f_sm, fill=215)
        d.text((48, y + 17), random_phrase(rng, 6, int((sw - 60) / 6)), font=f_sm, fill=120)
    # messages
    y = 62
    for i in range(int(rng.integers(5, 10))):
        if y > H - 80:
            break
        mine = rng.random() < 0.45
        bw = int((W - sw) * rng.uniform(0.35, 0.68))
        bh = int(rng.integers(28, 58))
        x0 = W - 18 - bw if mine else sw + 18
        d.rounded_rectangle([x0, y, x0 + bw, y + bh], radius=8,
                            fill=int(rng.integers(58, 105) if mine else rng.integers(42, 80)), outline=95)
        d.text((x0 + 8, y + 6), random_phrase(rng, 8, int(bw / 7)), font=f_sm, fill=230)
        y += bh + int(rng.integers(8, 18))
    d.rounded_rectangle([sw + 18, H - 52, W - 20, H - 16], radius=8, fill=int(rng.integers(35, 65)), outline=110)
    d.text((sw + 28, H - 45), random_phrase(rng, 7, 60), font=f_sm, fill=180)
    return im


def gen_modal(rng, W=640, H=480) -> Image.Image:
    im = gen_terminal(rng, W, H)
    d = ImageDraw.Draw(im)
    f_md = font(["msyh.ttc", "segoeui.ttf"], int(rng.integers(16, 22)))
    f_sm = font(["msyh.ttc", "segoeui.ttf", "simsun.ttc"], int(rng.integers(11, 15)))
    mw = int(W * rng.uniform(0.48, 0.68)); mh = int(H * rng.uniform(0.36, 0.52))
    mx = int((W - mw) / 2) + int(rng.integers(-30, 30)); my = int((H - mh) / 2) + int(rng.integers(-20, 20))
    d.rectangle([mx + 6, my + 6, mx + mw + 6, my + mh + 6], fill=15)
    d.rectangle([mx, my, mx + mw, my + mh], fill=int(rng.integers(205, 242)), outline=60, width=2)
    d.rectangle([mx, my, mx + mw, my + 38], fill=int(rng.integers(46, 90)))
    d.text((mx + 12, my + 9), random_phrase(rng, 4, 24), font=f_md, fill=235)
    draw_text_block(d, rng, (mx + 16, my + 50, mx + mw - 16, my + mh - 54), [f_sm],
                    fill_range=(35, 110), max_chars=54)
    bw = int(mw * 0.24)
    for i in range(2):
        bx = mx + mw - 16 - (i + 1) * (bw + 8) + 8
        by = my + mh - 42
        d.rounded_rectangle([bx, by, bx + bw, by + 28], radius=4, fill=int(rng.integers(65, 120)), outline=40)
        d.text((bx + 10, by + 6), random_phrase(rng, 1, 8), font=f_sm, fill=235)
    return im


GEN_FUNCS = [gen_terminal, gen_browser, gen_desktop, gen_document, gen_chat, gen_modal]


def finalize_screen(im: Image.Image, rng, path: Path) -> None:
    if rng.random() < 0.14:
        im = ImageOps.invert(im.convert("L"))
    arr = np.asarray(im.convert("L"), dtype=np.float32)
    if rng.random() < 0.75:
        sigma = float(rng.uniform(0.25, 0.9))
        arr = cv2.GaussianBlur(arr, (3, 3), sigma)
    if rng.random() < 0.55:
        arr = arr + rng.normal(0.0, float(rng.uniform(0.5, 4.0)), arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    q = int(rng.integers(70, 91))
    cv2.imwrite(str(path), arr, [cv2.IMWRITE_JPEG_QUALITY, q])


def rows_from_frame(rng, image: Path, W: int, H: int, n: int, sides: list[int],
                    source: str, kind: str, split: str) -> list[dict]:
    rows = []
    for _ in range(n):
        side = int(min(int(rng.choice(sides)), min(W, H)))
        if side < 16:
            continue
        left = int(rng.integers(0, max(1, W - side + 1)))
        top = int(rng.integers(0, max(1, H - side + 1)))
        rows.append({"image": str(image), "x0": left, "y0": top, "side": side,
                     "source": source, "kind": kind, "split": split})
    return rows


def grid_rows(image: Path, W: int, H: int, regions: list[tuple[int, int, int, int]],
              sides: list[int], source: str, kind: str, split: str, step: int = 32,
              max_rows: int = 0) -> list[dict]:
    rows = []
    for rx0, ry0, rx1, ry1 in regions:
        rx0 = int(np.clip(rx0, 0, W)); rx1 = int(np.clip(rx1, rx0 + 1, W))
        ry0 = int(np.clip(ry0, 0, H)); ry1 = int(np.clip(ry1, ry0 + 1, H))
        for side in sides:
            if side > W or side > H:
                continue
            xmax = min(rx1, W) - side
            ymax = min(ry1, H) - side
            # Let the crop slightly exceed a thin region while staying in-frame.
            xs = sorted(set([min(max(rx0, 0), W - side)] + list(range(rx0, max(rx0 + 1, xmax + 1), step))))
            ys = sorted(set([min(max(ry0, 0), H - side)] + list(range(ry0, max(ry0 + 1, ymax + 1), step))))
            for y in ys:
                if y < 0 or y + side > H:
                    continue
                for x in xs:
                    if x < 0 or x + side > W:
                        continue
                    rows.append({"image": str(image), "x0": int(x), "y0": int(y), "side": int(side),
                                 "source": source, "kind": kind, "split": split})
                    if max_rows and len(rows) >= max_rows:
                        return rows
    return rows


def build_real_rows() -> tuple[list[dict], list[dict]]:
    aux = {f["name"]: f["path"] for f in json.loads((R2 / "dataset" / "camera_aux_frames.json").read_text(encoding="utf-8"))}
    train_rows: list[dict] = []
    stress_rows: list[dict] = []
    # live184253: terminal right pane + browser header/captions
    p = Path(aux["live184253_b0_640x360_Y"]); W, H = 640, 360
    stress_rows += grid_rows(p, W, H, [(478, 0, 578, 296)], [64, 80, 96, 112], "camera_aux", "real_terminal", "stress", 32)
    stress_rows += grid_rows(p, W, H, [(0, 0, 460, 96)], [64, 80, 96], "camera_aux", "real_browser_header", "stress", 64)
    stress_rows += grid_rows(p, W, H, [(0, 292, 460, 360)], [64], "camera_aux", "real_browser_caption", "stress", 64)
    # fast184635: terminal right pane + browser header/captions
    p = Path(aux["fast184635_b0_320x180_Y"]); W, H = 320, 180
    stress_rows += grid_rows(p, W, H, [(244, 0, 256, 116)], [64], "camera_aux", "real_terminal", "stress", 32)
    stress_rows += grid_rows(p, W, H, [(0, 0, 236, 64)], [64], "camera_aux", "real_browser_header", "stress", 64)
    stress_rows += grid_rows(p, W, H, [(0, 116, 236, 180)], [64], "camera_aux", "real_browser_caption", "stress", 64)
    # R3devA_sync_b0: desktop window list, icons, taskbar
    p = Path(aux["R3devA_sync_b0_320x213_Y"]); W, H = 320, 213
    stress_rows += grid_rows(p, W, H, [(66, 0, 252, 62)], [64], "camera_aux", "real_desktop_list", "stress", 32)
    stress_rows += grid_rows(p, W, H, [(0, 0, 76, 150)], [64], "camera_aux", "real_desktop_icons", "stress", 48)
    stress_rows += grid_rows(p, W, H, [(0, 149, 256, 213)], [64], "camera_aux", "real_taskbar", "stress", 64)
    # cat window margins/scrollbar (screen/window texture, no animal center)
    p = Path(aux["R3devA_sync3_b1_640x426_Y"]); W, H = 640, 426
    stress_rows += grid_rows(p, W, H, [(96, 48, 560, 88), (96, 344, 560, 384)], [64, 96],
                             "camera_aux", "real_window_margin", "stress", 96)
    # diag Y1 text-screen materialized into R3 (derived read-only from npy)
    dy = Path(ROOT / "backbone_work" / "a7r3a_v5" / "20261229_212158_diag_good" / "Y1.npy")
    if dy.exists():
        arr = np.load(dy)
        arr = np.clip(arr.astype(np.float32), 0, 255).astype(np.uint8)
        REAL.mkdir(parents=True, exist_ok=True)
        out = REAL / "diag_212158_y1.png"
        cv2.imwrite(str(out), arr)
        h, w = arr.shape[:2]
        stress_rows += grid_rows(out, w, h, [(0, 0, w, h)], [64, 80], "camera_diag",
                                 "real_diag_text", "stress", 32)
    # Split real stress rows deterministically into train subset (60%) and stress-only.
    # Real rows are all camera-domain-derived; keep a separate stress file for reporting.
    rng = np.random.default_rng(77123)
    idx = rng.permutation(len(stress_rows))
    n_train = int(round(len(stress_rows) * 0.6))
    train_set = set(int(i) for i in idx[:n_train])
    for i, r in enumerate(stress_rows):
        if i in train_set:
            rr = dict(r); rr["split"] = "train"; train_rows.append(rr)
    # Deduplicate by (image,x0,y0,side)
    def dedupe(rs):
        seen = set(); out = []
        for r in rs:
            k = (r["image"], r["x0"], r["y0"], r["side"])
            if k not in seen:
                seen.add(k); out.append(r)
        return out
    return dedupe(train_rows), dedupe(stress_rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader(); w.writerows(rows)


def make_contact_sheet(rows: list[dict], out_path: Path, title: str, n: int = 24, cols: int = 6) -> None:
    rng = np.random.default_rng(4242)
    if len(rows) > n:
        idx = sorted(rng.choice(len(rows), size=n, replace=False))
        rows = [rows[int(i)] for i in idx]
    tiles = []
    for r in rows[:n]:
        im = cv2.imread(r["image"], cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        x0, y0, side = int(r["x0"]), int(r["y0"]), int(r["side"])
        crop = im[y0:y0 + side, x0:x0 + side]
        if crop.size == 0:
            continue
        tile = cv2.resize(crop, (150, 150), interpolation=cv2.INTER_NEAREST)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        bar = np.zeros((26, 150, 3), dtype=np.uint8)
        cv2.putText(bar, f"{r['kind'][:22]} {side}", (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
    if not tiles:
        return
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows_n * 176, cols * 150, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        rr, cc = divmod(i, cols)
        sheet[rr * 176:(rr + 1) * 176, cc * 150:(cc + 1) * 150] = t
    cv2.putText(sheet, title, (4, sheet.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), sheet)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()
    for d in (DATASET, SYNTH / "train", SYNTH / "val", REAL, FIG):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    synth_train: list[dict] = []
    synth_val: list[dict] = []
    # Disjoint seed ranges and slightly different crop-size mix for held-out screens.
    for split, n_frames, seed0, n_crops, sides in (
        ("train", 64, 100000, 18, [64, 72, 80, 88, 96, 104, 112, 120]),
        ("val", 28, 900000, 22, [64, 72, 80, 88, 96, 104, 112, 120, 128]),
    ):
        for i in range(n_frames):
            r_local = np.random.default_rng(seed0 + i * 7919)
            W, H = (640, 480) if i % 4 != 3 else (960, 640)
            fn = GEN_FUNCS[int(r_local.integers(len(GEN_FUNCS)))]
            im = fn(r_local, W, H)
            kind = fn.__name__.replace("gen_", "synth_") + ("_hi" if W > 640 else "")
            path = SYNTH / split / f"{split}_{i:03d}_{kind}.jpg"
            finalize_screen(im, r_local, path)
            rows = rows_from_frame(r_local, path, W, H, n_crops, sides, "synthetic", kind, split)
            (synth_train if split == "train" else synth_val).extend(rows)
    real_train, real_stress = build_real_rows()
    train_rows = synth_train + real_train
    val_rows = synth_val
    write_csv(DATASET / "textui_train.csv", train_rows)
    write_csv(DATASET / "textui_val.csv", val_rows)
    write_csv(DATASET / "textui_real_stress.csv", real_stress)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": args.seed,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "real_stress_rows": len(real_stress),
        "breakdown": {
            "synthetic_train_rows": len(synth_train),
            "real_train_rows": len(real_train),
            "synthetic_val_rows": len(synth_val),
            "real_stress_rows": len(real_stress),
            "synthetic_train_frames": 64,
            "synthetic_val_frames": 28,
        },
        "kinds_train": {k: sum(r["kind"] == k for r in train_rows) for k in sorted({r["kind"] for r in train_rows})},
        "kinds_val": {k: sum(r["kind"] == k for r in val_rows) for k in sorted({r["kind"] for r in val_rows})},
        "files": {
            "train_csv": str(DATASET / "textui_train.csv"),
            "val_csv": str(DATASET / "textui_val.csv"),
            "real_stress_csv": str(DATASET / "textui_real_stress.csv"),
        },
        "eval_note": "textui_val.csv uses disjoint synthetic screens not used in training. textui_real_stress.csv is camera-derived and may overlap training; report separately.",
    }
    (DATASET / "textui_negatives_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_contact_sheet(train_rows, FIG / "r3_textui_train_examples.png", "textui train examples", n=24)
    make_contact_sheet(val_rows, FIG / "r3_textui_val_examples.png", "textui heldout val examples", n=24)
    make_contact_sheet(real_stress, FIG / "r3_textui_real_examples.png", "camera-derived text/UI stress crops", n=24)
    print(json.dumps({k: summary[k] for k in ("train_rows", "val_rows", "real_stress_rows", "breakdown")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
