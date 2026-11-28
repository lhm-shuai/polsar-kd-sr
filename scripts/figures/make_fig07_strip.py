# -*- coding: utf-8 -*-
"""Compose the four Fig. 7 panels into the page-wide 1x4 strip used in the paper.

Run `python scripts/figures/make_fig07.py` first; this script reads the four
panels from `results/figures/` and writes `results/figures/Fig07_strip.png`
(with (a)-(d) labels below the panels).
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "results", "figures")

files = [
    "Fig7a_硬标签_vs_功率和.png",
    "Fig7b_软标签_vs_功率和.png",
    "Fig7c_教师输出密度.png",
    "Fig7d_软硬标签搜索ROC.png",
]
labels = ["(a)", "(b)", "(c)", "(d)"]

imgs = [Image.open(os.path.join(FIG, f)).convert("RGB") for f in files]
H = 1400
imgs = [im.resize((int(im.width * H / im.height), H), Image.LANCZOS) for im in imgs]
gap, lab_h = 40, 120
W = sum(im.width for im in imgs) + gap * 3
canvas = Image.new("RGB", (W, H + lab_h), "white")
font = ImageFont.truetype(r"C:/Windows/Fonts/timesbd.ttf", 80)
draw = ImageDraw.Draw(canvas)
x = 0
for im, lab in zip(imgs, labels):
    canvas.paste(im, (x, 0))
    tw = draw.textlength(lab, font=font)
    draw.text((x + (im.width - tw) / 2, H + 10), lab, font=font, fill="black")
    x += im.width + gap

out = os.path.join(FIG, "Fig07_strip.png")
canvas.save(out)
print("saved", out, canvas.size)
