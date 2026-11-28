# Figure and table map — JSTARS 2026 manuscript

The manuscript has **15 figures** and **six content tables** (I–VI). This page
maps each item to the script/data in this repository, or to the file in the
local reproduction package. The manuscript itself is not redistributed while it
is under review.

## Figures

| Fig. | Content | Source |
|---|---|---|
| 1 | Overall pipeline (three stages) | `07_论文图件/图01_所提方法整体流程.png` (reproduction package) |
| 2 | Polarimetric scattering of ships | `07_论文图件/图32_用户SVG图/散射.png` |
| 3 | Teacher network | `07_论文图件/图32_用户SVG图/教师.png` |
| 4 | Symbolic-regression principle | `07_论文图件/图32_用户SVG图/符号回归.png` |
| 5 | SPD-Net architecture | `07_论文图件/图20_SPD结构_期刊风/` |
| 6 | SPM module | `07_论文图件/图32_用户SVG图/SPM.png` |
| 7 | Soft-label generation, four panels (page-wide 1×4 in the paper) | **`scripts/figures/make_fig07.py`** → panels; **`make_fig07_strip.py`** → `Fig07_strip.png`; vector `Fig07_vector_1x4.pdf` |
| 8 | Hard/soft labels on GF-3 | `07_论文图件/Fig15_hard_to_soft_label.png` (panels a–c) |
| 9 | Pseudocolor of fourteen representations | `07_论文图件/图08_十四表征_草稿E.png` |
| 10 | Accuracy–complexity Pareto front | `07_论文图件/Fig09_pareto_front.png` |
| 11 | PR curves of 13 detectors | **`scripts/figures/make_fig11.py`** → `results/figures/Fig11_pr_*.png` |
| 12 | Detection results, 5 detectors × 6 scenes | `07_论文图件/图18_检测可视化/det_table/` |
| 13 | SCM ship contours | `07_论文图件/图33_轮廓输出/smooth/fig_contour_full.png` |
| 14 | Pareto fronts under operator sets | `07_论文图件/Fig13_operator_sets.png` |
| 15 | IPSD ROC of fourteen representations | **`scripts/figures/make_fig15.py`** → `results/figures/Fig15_ipsd_roc_wide.png` |

Fig. 7, Fig. 11 and Fig. 15 are reproducible from this repository. Their input
files are under `results/figure_data/`:

```
results/figure_data/
├── train_soft_labels.npz              # Fig. 7
├── ablation/{direct,kd_full}/roc.csv  # Fig. 7(d)
├── pr_curves/{PSDD,ISPD}_*.npz        # Fig. 11 (13 detectors per dataset)
└── roc_ipsd_14_c3_pnf.json            # Fig. 15
```

## Tables

| Table | Content | Source |
|---|---|---|
| I | Experimental parameters | `results/paper_tables/jstars_2026/Table_I.csv` |
| II | TCR of the fourteen representations | `Table_II.csv`; `scripts/09_tcr.py` |
| III | PSDD detector comparison + efficiency | `Table_III.csv`; `detector_revalidation.csv`, `mmdet_revalidation.csv` |
| IV | IPSD detector comparison + efficiency | `Table_IV.csv` |
| V | Pixel-level AUC (%) on IPSD | `Table_V.csv`; `results/figure_data/roc_ipsd_14_c3_pnf.json` |
| VI | Ablation (descriptor / SPM / DSL) | `Table_VI.csv` |

## Reproducing Fig. 7 / 11 / 15

```bash
python scripts/figures/make_fig07.py
python scripts/figures/make_fig07_strip.py
python scripts/figures/make_fig11.py
python scripts/figures/make_fig15.py
```

All four scripts read only `results/figure_data/` and write to
`results/figures/`; no dataset download is needed.

## Note on numbering

Scripts written before 2026-11 retain the earlier figure/table numbers in their
comments (e.g., `02_search.py` mentions Fig. 7 for the Pareto front, which is
Fig. 10 in the current manuscript). Use this page, not the inline comments, for
the current numbering.
