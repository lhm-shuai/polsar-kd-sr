# -*- coding: utf-8 -*-
"""Fig. 15 -- IPSD ROC of the fourteen representations, Cai-style wider frame.

Data: 05_结果与中间数据/out/roc_ipsd_14_c3_pnf.json
Output: 07_论文图件/Fig15_ipsd_roc_wide.png
"""
import io, sys, os, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "results", "figure_data", "roc_ipsd_14_c3_pnf.json")
OUT = os.path.join(ROOT, "results", "figures", "Fig15_ipsd_roc_wide.png")

rcParams["font.family"] = ["Times New Roman"]
rcParams["mathtext.fontset"] = "stix"
rcParams["font.weight"] = "bold"
rcParams["axes.labelweight"] = "bold"

d = json.load(open(SRC, encoding="utf-8"))
fpr = np.asarray(d["fpr"])
curves, auc = d["curves"], d["auc"]


def bold_axes(ax):
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")


ORDER = sorted(auc, key=lambda k: -auc[k])
# only Pmv is a red solid line; the rest are distinguishable medium-tone dashed lines
STYLE = {
    "Pmv (ours)": ("#C00000", "-", 2.2),
    "PMS": ("#6A3D9A", (0, (4, 2)), 0.9),
    "SPAN": ("#1F78B4", (0, (4, 2)), 0.9),
    "PNF": ("#33A02C", (0, (4, 2)), 0.9),
    "Pm": ("#00A6A6", (0, (4, 2)), 0.9),
    "|SHH|2": ("#5B7DB1", (0, (4, 2)), 0.9),
    "|SVV|2": ("#FF7F00", (0, (4, 2)), 0.9),
    "Pv": ("#C7A008", (0, (4, 2)), 0.9),
    "MPWF": ("#8C564B", (0, (4, 2)), 0.9),
    "Ph": ("#B07AA1", (0, (4, 2)), 0.9),
    "Pauli diff.": ("#7F9A00", (0, (4, 2)), 0.9),
    "Pd": ("#A0522D", (0, (4, 2)), 0.9),
    "|SHV|2": ("#7F7F7F", (0, (4, 2)), 0.9),
    "Ps": ("#A6365A", (0, (4, 2)), 0.9),
}
LABEL = {
    "Pmv (ours)": r"$P_{mv}$ (ours)",
    "PMS": "PMS",
    "SPAN": "SPAN",
    "PNF": "PNF",
    "Pm": r"$P_{m}$",
    "|SHH|2": r"$|S_{HH}|^2$",
    "|SVV|2": r"$|S_{VV}|^2$",
    "Pv": r"$P_{v}$",
    "MPWF": "MPWF",
    "Ph": r"$P_{h}$",
    "Pauli diff.": r"$|S_{HH}-S_{VV}|^2$",
    "Pd": r"$P_{d}$",
    "|SHV|2": r"$|S_{HV}|^2$",
    "Ps": r"$P_{s}$",
}

fig = plt.figure(figsize=(3.45, 2.75))
ax = fig.add_axes((0.135, 0.16, 0.845, 0.80))
ax.set_axisbelow(True)
ax.plot([0, 1], [0, 1], color="#AAAAAA", lw=0.7, ls=(0, (1, 2)))
h = []
for m in ORDER:
    c, ls, lw = STYLE[m]
    lab = LABEL[m]
    z = 10 if m == "Pmv (ours)" else 3
    ln, = ax.plot(fpr, curves[m], color=c, lw=lw, ls=ls, label=lab,
                  zorder=z, dash_capstyle="round")
    h.append(ln)

ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.tick_params(direction="in", top=True, right=True, length=2.4, width=0.8,
               labelsize=7.0, pad=2)
bold_axes(ax)
for sp in ax.spines.values():
    sp.set_linewidth(0.9)
ax.set_xlabel("False positive rate", fontsize=8.2, fontweight="bold", labelpad=2)
ax.set_ylabel("True positive rate", fontsize=8.2, fontweight="bold", labelpad=2)

leg = ax.legend(handles=h, loc="lower right", fontsize=6.2, ncol=2, frameon=True,
                framealpha=1.0, edgecolor="black", fancybox=False,
                handlelength=1.6, borderpad=0.4, labelspacing=0.3,
                columnspacing=0.9, handletextpad=0.4)
leg.get_frame().set_linewidth(0.8)
for t in leg.get_texts():
    t.set_fontweight("bold")

fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
from PIL import Image
print("saved", OUT, Image.open(OUT).size)
