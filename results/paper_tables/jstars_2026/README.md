# JSTARS 2026 manuscript — table sources

These CSV files are the values printed in the current manuscript
(`论文_修改版_20261129`), which has **six** content tables (I–VI). The older
files in the parent directory keep the earlier seven-table numbering and are
kept for traceability.

| File | Paper item | Source / notes |
|---|---|---|
| `Table_I.csv` | Table I — experimental parameters | training configs and run logs |
| `Table_II.csv` | Table II — target-to-clutter ratio (TCR) of the fourteen representations | `results/paper_tables/table_ipsd_balanced.json`, `scripts/09_tcr.py` |
| `Table_III.csv` | Table III — PSDD detector comparison (P/R/mAP50/F1/Params/FLOPs/FPS) | `detector_revalidation.csv`, `mmdet_revalidation.csv`, `results/size_speed_*.json` |
| `Table_IV.csv` | Table IV — IPSD detector comparison (same columns) | same runs as Table III |
| `Table_V.csv` | Table V — pixel-level AUC (%) of the fourteen representations on IPSD | `results/figure_data/roc_ipsd_14_c3_pnf.json` |
| `Table_VI.csv` | Table VI — ablation of descriptor / SPM / DSL | `detector_revalidation.csv` ablation rows |

Notes:

- AUC values are reported in **percent** (e.g., 98.6), matching the manuscript.
- Detector tables report `FPS (b1)` at batch size 1.
- PSDD and IPSD are not redistributed; see the root README for access.
