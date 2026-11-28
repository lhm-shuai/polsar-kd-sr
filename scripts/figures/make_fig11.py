# -*- coding: utf-8 -*-
"""Single-panel PR figures (one per dataset), Cai-style wider frame.

This is the 1.35:1 set used for Fig. 11: the legend sits inside the
lower-left corner with a black frame, and the red curve is labelled
"SPD-Net (ours)".

Data: results/figure_data/pr_curves/{PSDD,ISPD}_*.npz
Out : results/figures/Fig11_pr_{PSDD,ISPD}.{png,pdf,svg}
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CUR = os.path.join(ROOT, "results", "figure_data", "pr_curves")
OUTD = os.path.join(ROOT, "results", "figures")
os.makedirs(OUTD, exist_ok=True)

rcParams["font.family"] = ["Times New Roman"]
rcParams["mathtext.fontset"] = "stix"

ORDER = ["Faster R-CNN", "Grid R-CNN", "RetinaNet", "RTMDet", "SSD",
         "YOLOv5", "YOLOv8", "YOLOv10", "YOLOv11", "YOLOv12", "YOLOv26",
         "Deformable-DETR"]
COLORS = ["#B15928", "#4477AA", "#228833", "#AA3377", "#66CCEE", "#EE7733",
          "#999933", "#663399", "#44AA99", "#777777", "#332288", "#000000"]
DASH = ["--", (0, (4, 1.6)), "-.", (0, (1.5, 1.5)), (0, (5, 1, 1, 1)), (0, (3, 1))]
OURS = "#B2182B"


def smooth_curve(recall, precision, n=240, win=9):
    """Monotone precision envelope resampled on a uniform recall grid, then
    lightly smoothed for display (the tabulated AP is computed separately and
    is unaffected)."""
    r = np.asarray(recall, float); p = np.asarray(precision, float)
    o = np.argsort(r); r, p = r[o], p[o]
    p = np.maximum.accumulate(p[::-1])[::-1]          # envelope
    ur, idx = np.unique(r, return_index=True)
    grid = np.linspace(max(ur[0], 0.0), ur[-1], n)   # 不外推到数据范围之外
    v = np.interp(grid, ur, p[idx])
    if win and win > 1:
        k = np.ones(win) / win
        v = np.convolve(np.pad(v, (win // 2, win // 2), mode="edge"), k, mode="valid")
    return grid, v


def draw(ds, label, tag):
    fig = plt.figure(figsize=(3.45, 2.75))
    ax = fig.add_axes((0.12, 0.16, 0.86, 0.80))   # 绘图区约 1.35:1
    ax.set_axisbelow(True)
    for i, name in enumerate(ORDER):
        f = os.path.join(CUR, "%s_%s.npz" % (ds, name))
        if not os.path.exists(f):
            continue
        d = np.load(f)
        g, v = smooth_curve(d["recall"], d["precision"])
        ax.plot(g, v, color=COLORS[i], ls=DASH[i % len(DASH)], lw=1.0, label=name)
    d = np.load(os.path.join(CUR, "%s_Ours.npz" % ds))
    g, v = smooth_curve(d["recall"], d["precision"])
    ax.plot(g, v, color=OURS, ls="-", lw=2.0, zorder=6, label="SPD-Net (ours)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(direction="in", top=True, right=True, length=3.0, width=0.8,
                   labelsize=8.2, pad=2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)
    ax.set_xlabel("Recall", fontsize=9.5, labelpad=2)
    ax.set_ylabel("Precision", fontsize=9.5, labelpad=2)
    handles, labels = ax.get_legend_handles_labels()
    order = list(range(len(labels) - 1)) + [len(labels) - 1]
    # 蔡志豪式图例：无边框、单列、贴左侧
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower left", fontsize=6.7, ncol=1, frameon=True, edgecolor="black", framealpha=1.0, fancybox=False,
              handlelength=1.7, labelspacing=0.24, handletextpad=0.4,
              borderpad=0.38, borderaxespad=0.4)
    ax.text(0.5, -0.20, "(%s)" % tag, transform=ax.transAxes, ha="center",
            va="top", fontsize=9.5, fontweight="bold")
    for ext in (".png", ".pdf", ".svg"):
        p = os.path.join(OUTD, "Fig11_pr_%s%s" % (label, ext))
        fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.02)
        print("saved", p)
    plt.close(fig)


for ds, lab, tag in (("PSDD", "PSDD", "a"), ("ISPD", "ISPD", "b")):
    draw(ds, lab, tag)
