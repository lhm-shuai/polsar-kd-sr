# -*- coding: utf-8 -*-
"""Fig. 7 -- four standalone square panels (one file per panel).

    python draw_fig7_singles.py
Output: 07_论文图件/图31_Fig7单图/Fig7a..d_*.png
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NPZ = os.path.join(ROOT, "results", "figure_data", "train_soft_labels.npz")
ABL = os.path.join(ROOT, "results", "figure_data", "ablation")
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.linewidth": 1.15,
})

OURS, CTRL, GREY = "#67001f", "#4477aa", "#4d4d4d"


def style(ax, lab=8.8, tick=7.8):
    ax.grid(True, which="major", color="#d9d9d9", lw=0.6, ls="-")
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", top=True, right=True, length=3.2,
                   width=1.05, labelsize=tick)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
    for s in ax.spines.values():
        s.set_linewidth(1.15)
    ax.xaxis.label.set_size(lab)
    ax.yaxis.label.set_size(lab)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")


def load_roc(name):
    rows = list(csv.DictReader(open(os.path.join(ABL, name, "roc.csv"),
                                    encoding="utf-8")))
    f = np.array([float(r["fpr"]) for r in rows])
    t = np.array([float(r["tpr"]) for r in rows])
    o = np.argsort(f)
    return f[o], t[o]


def save(ax, path):
    ax.figure.savefig(path, dpi=500, facecolor="white")
    ax.figure.savefig(path.replace(".png", ".pdf"), facecolor="white")
    plt.close(ax.figure)
    print("saved", path)


def main():
    z = np.load(NPZ)
    s = np.asarray(z["Pm"], dtype=np.float64).ravel() + \
        np.asarray(z["Pv"], dtype=np.float64).ravel()
    hard = np.asarray(z["hard"]).ravel()
    soft = np.asarray(z["soft"]).ravel()
    u = np.log10(1.0 + np.clip(s, 0, None))
    rng = np.random.RandomState(0)
    n = min(u.size, 9000)
    idx = rng.choice(u.size, n, replace=False)

    # (a) hard labels ------------------------------------------------------
    f1 = plt.figure(figsize=(3.2, 3.2))
    ax = f1.add_axes([0.18, 0.16, 0.75, 0.76])
    style(ax)
    ax.scatter(u[idx], hard[idx] + rng.normal(0, 0.007, n), s=3.0, c=GREY,
               alpha=0.4, linewidths=0)
    ax.set_xlim(-0.22, 4.22)
    ax.set_ylim(-0.10, 1.10)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["1", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$P_m+P_v$  (log scale)", labelpad=2.5)
    ax.set_ylabel("Hard label", labelpad=2.5)
    save(ax, os.path.join(OUT, "Fig7a_硬标签_vs_功率和.png"))

    # (b) soft labels ------------------------------------------------------
    f1 = plt.figure(figsize=(3.75, 3.2))
    ax = f1.add_axes([0.16, 0.16, 0.66, 0.76])
    style(ax)
    o = np.argsort(soft[idx])
    sc = ax.scatter(u[idx][o], soft[idx][o], s=3.0, c=soft[idx][o],
                    cmap="RdYlBu_r", vmin=0, vmax=1, alpha=0.65, linewidths=0)
    ax.set_xlim(-0.22, 4.22)
    ax.set_ylim(-0.06, 1.06)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["1", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$P_m+P_v$  (log scale)", labelpad=2.5)
    ax.set_ylabel("Soft label", labelpad=2.5)
    cax = f1.add_axes([0.875, 0.20, 0.035, 0.68])
    cb = f1.colorbar(sc, cax=cax)
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=7.0, length=1.8, width=0.6, pad=2.0)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    cb.outline.set_linewidth(0.6)
    save(ax, os.path.join(OUT, "Fig7b_软标签_vs_功率和.png"))

    # (c) teacher-output density ------------------------------------------
    f1 = plt.figure(figsize=(3.2, 3.2))
    ax = f1.add_axes([0.18, 0.16, 0.75, 0.76])
    style(ax)
    bins = np.linspace(0, 1, 41)
    ax.hist(soft[hard == 0], bins=bins, density=True, color="#7ea6c8",
            edgecolor="#4a7ba6", linewidth=0.55, alpha=0.95, label="background")
    ax.hist(soft[hard == 1], bins=bins, density=True, color="#d98b8b",
            edgecolor="#a33a3a", linewidth=0.55, alpha=0.95, label="ship")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 36)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Teacher output", labelpad=2.5)
    ax.set_ylabel("Density", labelpad=2.5)
    leg = ax.legend(loc="upper right", fontsize=7.6, frameon=True,
                    facecolor="white", edgecolor="black", framealpha=1.0,
                    handlelength=0.9, borderpad=0.35, labelspacing=0.22,
                    ncol=2, columnspacing=0.7, handletextpad=0.35)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    save(ax, os.path.join(OUT, "Fig7c_教师输出密度.png"))

    # (d) ROC of the search ------------------------------------------------
    f1 = plt.figure(figsize=(3.2, 3.2))
    ax = f1.add_axes([0.18, 0.16, 0.75, 0.76])
    style(ax)
    fd, td = load_roc("direct")
    fk, tk = load_roc("kd_full")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, ls=(0, (1, 1.6)))
    ax.plot(fd, td, color=CTRL, lw=1.2, ls=(0, (3.4, 1.4)),
            label="Direct-SR  98.1%")
    ax.plot(fk, tk, color=OURS, lw=1.8, label="KD-SR  98.7%")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("False positive rate", labelpad=2.5)
    ax.set_ylabel("True positive rate", labelpad=2.5)
    leg = ax.legend(loc="lower right", fontsize=7.4, frameon=True,
                    facecolor="white", edgecolor="black", framealpha=1.0,
                    handlelength=1.5, borderpad=0.35, labelspacing=0.28)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    save(ax, os.path.join(OUT, "Fig7d_软硬标签搜索ROC.png"))


if __name__ == "__main__":
    main()
