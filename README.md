# Feedback-Learning-Based Polarimetric Scattering Representation for PolSAR Ship Detection

Code, figure scripts and result tables for the paper by Haomiao Liu, Sinong Quan,
and Zhihao Cai.

> **Status.** The manuscript is under review at *IEEE JSTARS*. The manuscript
> files are therefore not redistributed in this repository; the code, figure
> scripts and table sources are provided for reproducibility.

The pipeline has three stages. A small multilayer-perceptron teacher is trained
on pixel-level hard labels and outputs a continuous ship-membership map. An
evolutionary symbolic-regression search (NSGA-II, through PySR) fits that map
under an explicit accuracy–complexity trade-off. The selected low-complexity
descriptor is

```
Pmv = exp(-c / (Pm + Pv)),    c = 0.20430441
```

a six-node closed form. Its value is a bounded, auditable, unit-interval
membership score that replaces the `Pm` channel of a detector. The
complexity-29 descriptor, reported as `Psmv`, is included as the high-complexity
counterpart.

The descriptor is injected into a single-stage detector through a
scattering-pattern module (SPM) and a descriptor-supervision loss (DSL); the
resulting detector is **SPD-Net**. A scattering contour module (SCM) then
returns the ship contour inside each box. The paper compares SPD-Net with
**12 detectors** (13 including SPD-Net): Faster R-CNN, Grid R-CNN, RetinaNet,
SSD, RTMDet, YOLOv5, YOLOv8, YOLOv10, YOLOv11, YOLOv12, YOLO26 and
Deformable-DETR. It also reports pixel-level discrimination of fourteen
representations, target-to-clutter ratio (TCR), zero-training transfer to IPSD,
and the soft-label, operator-set and SPM/DSL ablations.

The current manuscript has **15 figures** and **six content tables (I–VI)**.
The authoritative figure/table map is
[`docs/FIGURE_TABLE_MAP.md`](docs/FIGURE_TABLE_MAP.md).

## Repository layout

| Path | Paper block | Contents |
|---|---|---|
| `matlab/decompose_components.m` | Sec. III-A | Yamaguchi four-component decomposition, one `.npy` per scene |
| `matlab/make_hard_labels.m` | Sec. III-A | BT.601 luminance rule, one pixel mask per scene |
| `src/data.py` | Sec. III-A | pixel sampling and the scene-level split |
| `src/teacher.py` | Sec. II-A | 3-64-64-1 teacher, 4,481 parameters |
| `src/sr.py` | Sec. II-B | PySR search and Pareto selection |
| `src/evaluate.py` | Sec. III-C | pixel metrics, ROC, raw-sum baseline, CFAR reference |
| `src/detector.py` | Sec. III-D | sliced YOLO dataset and single-class training |
| `src/assist.py` | Sec. II-C | in-box descriptor decision / contour refinement |
| `results/mined_descriptor.txt` | Sec. II-B | the complexity-6 and complexity-29 descriptors |
| `results/paper_tables/jstars_2026/` | Tables I–VI | **current** manuscript tables |
| `results/paper_tables/` | earlier draft | legacy seven-table numbering, kept for traceability |
| `results/figure_data/` | Figs. 7, 11, 15 | inputs for the three figure scripts |
| `results/figures/` | Figs. 7, 11, 15 | regenerated panels |
| `scripts/figures/` | Figs. 7, 11, 15 | figure scripts |
| `docs/FIGURE_TABLE_MAP.md` | all figures/tables | current numbering → script/data |

## Scripts and paper items

| Script | Produces |
|---|---|
| `scripts/01_teacher.py` | teacher metrics and soft labels |
| `scripts/02_search.py` | Pareto front and candidate descriptors; operator-set ablation |
| `scripts/03_seeds.py` | multi-seed stability |
| `scripts/04_evaluate.py` | pixel-level comparison on PSDD |
| `scripts/05_detector.py` | YOLO datasets and training |
| `scripts/06_assist.py` | in-box descriptor decision / SCM-style refinement |
| `scripts/07_operators.py` | tile-level implementation of the conventional operators |
| `scripts/08_transfer.py` | IPSD columns, with one scalar calibration |
| `scripts/09_tcr.py` | target-to-clutter ratios |
| `scripts/10_sizes.py` | parameter, FLOP and FPS inventory |
| `scripts/figures/make_fig07.py` | Fig. 7, four soft-label panels |
| `scripts/figures/make_fig07_strip.py` | Fig. 7, page-wide 1×4 strip |
| `scripts/figures/make_fig11.py` | Fig. 11, PR curves of 13 detectors |
| `scripts/figures/make_fig15.py` | Fig. 15, IPSD ROC of fourteen representations |

The `ipsd_*` scripts re-derive the cross-dataset numbers under the documented
erosion, label-screening and operating-point protocols and write their own JSON.
The paper reports the 1:2 balanced IPSD columns as zero-training transfer: the
descriptor constant is tied to the power scale, so one scalar calibration is
applied to `Pm + Pv` and the expression is unchanged.

## Install

```bash
conda create -n kdsr python=3.9
conda activate kdsr
pip install -r requirements.txt
```

PySR needs Julia; the first run installs it automatically. The reported runs
used PySR 1.5.9 on Julia 1.11.9 with `torch` 2.8+cu128. The detector stage uses
Ultralytics (AGPL-3.0; see *Licences*).

## Data

The datasets are not redistributed here.

- **PSDD** is the benchmark of Gao et al., *PSDD: A benchmark PolSAR dataset for
  CNN performance evaluation of ship detection*, IEEE AESM, 2026. It contains
  23 scenes, 1,357 patches and 2,577 ship boxes from GF-3, AIRSAR and
  Radarsat-2.
- **IPSD** is the third-party set released with MaOutCNN. It contains 934 images
  of 256×256 pixels and is used only for the cross-dataset check.

Every path a script reads or writes comes from `configs/default.yaml`. Point the
`paths:` block at your copy:

```
data/mat/                 coherency matrices, one .mat per scene
data/Annotations/         VOC XML, one per scene
data/四成分/               Stage I(a) output: one .npy per scene, [Pm, Pv, Ps]
data/分割舰船位置矩阵/       Stage I(b) output: one 8-bit mask per scene
data/yolo/<combination>/  tile datasets written by 05_detector.py build
data/masks/               tile-level ground-truth masks
data/IPSD/                IPSD transfer set
work/                     pipeline output
```

The auxiliary `ipsd_*` scripts read `PSDD_ROOT` and `IPSD_ROOT`, defaulting to
`data/PSDDv1.0` and `data/IPSD`.

## Reproducing the paper

**Stage I: decomposition and labels (MATLAB).** Run
`matlab/decompose_components.m`, then `matlab/make_hard_labels.m`. The labelling
rule is

```
R, G, B = uint8(round(255 * clip(Pm, Pv, Ps, 0, 1)))
L       = 0.299 R + 0.587 G + 0.114 B
ship   <=>  L >= 40,  inside an annotation box only
```

The threshold 40 is shared by all three sensors and all 23 scenes. The channel
order is `[Pm, Pv, Ps] = [R, G, B]`; the luminance weights depend on it.

**Stage II: teacher and search.**

```bash
python scripts/01_teacher.py
python scripts/02_search.py                                    # main result
python scripts/02_search.py --target hard --tag direct_sr      # Direct-SR ablation
python scripts/02_search.py --features Pm,Pv --tag dual        # feature-subset ablation
python scripts/02_search.py --operators arithmetic --tag ops_a
python scripts/02_search.py --operators with_exp   --tag ops_b
python scripts/02_search.py --operators full       --tag ops_c
python scripts/03_seeds.py
```

**Pixel-level evaluation.**

```bash
python scripts/04_evaluate.py --cfar-images data/四成分
```

The output includes `Pm + Pv` next to `Pmv`, so the effect of the monotone
mapping can be checked directly.

**Detectors.** The YOLO family is trained from COCO-pretrained weights with
640×640 input, batch 8, AdamW, 200 epochs for real-time detectors (12 epochs for
the MMDetection baselines). The learning rates are 0.002 (initial) and
0.00002 (final). MMDetection metrics are in
`results/paper_tables/mmdet_revalidation.csv`.

```bash
python scripts/05_detector.py build --channels Pm,Pv,Ps  --out data/yolo_PmPvPs
python scripts/05_detector.py build --channels Pmv,Pv,Ps --out data/yolo_PmvPvPs
python scripts/05_detector.py train --data-yaml configs/detector_data.yaml \
    --model yolov8n.yaml --name yolov8n_PmvPvPs
```

**SCM / in-box refinement.**

```bash
python scripts/06_assist.py --weights runs/detect/pmv/weights/best.pt --split test
```

The module applies a calibrated threshold to the descriptor inside a candidate
box, grows ship seeds, removes components below the area floor, fills holes and
tightens the box to the retained pixels.

## Result tables

Current manuscript (six tables):

| File | Paper item |
|---|---|
| `results/paper_tables/jstars_2026/Table_I.csv` | Table I — experimental parameters |
| `Table_II.csv` | Table II — TCR of fourteen representations |
| `Table_III.csv` | Table III — PSDD detectors (P/R/mAP50/F1/Params/FLOPs/FPS) |
| `Table_IV.csv` | Table IV — IPSD detectors (same columns) |
| `Table_V.csv` | Table V — pixel-level AUC (%) on IPSD |
| `Table_VI.csv` | Table VI — descriptor/SPM/DSL ablation |

The legacy files in `results/paper_tables/` keep the earlier seven-table
numbering; their mapping is documented in `results/paper_tables/README.md`.

## Reproducing Figs. 7, 11 and 15

```bash
python scripts/figures/make_fig07.py
python scripts/figures/make_fig11.py
python scripts/figures/make_fig15.py
```

They read only `results/figure_data/` and write to `results/figures/`; no
dataset download is needed.

## Licences and data availability

- Code: MIT (see `LICENSE`).
- Ultralytics: AGPL-3.0, used as an installed dependency and not vendored.
- PSDD and IPSD: third-party datasets, not redistributed; follow their release
  terms.

## Citation

If you use this code, cite the paper. A machine-readable entry is in
`CITATION.cff`; journal volume and page numbers will be added after publication.
