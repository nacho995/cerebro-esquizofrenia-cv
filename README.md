# Schizophrenia vs. control from brain MRI — a deconfounded deep-learning study

A computer-vision study that classifies **schizophrenia (SCHZ) vs. healthy
control (HC)** from structural T1 brain MRI, and — more importantly — shows how
much of that classification is *real imaging signal* versus *confounds*
(scanner, sex, age).

> **What this is, honestly.** This is a research/educational classifier with
> interpretability. It is **not** a diagnostic tool, and it does not uncover the
> *causes* of schizophrenia — the findings are correlational. The point of the
> project is methodological rigor: most "95% accuracy" MRI papers quietly learn
> the scanner, not the disease. This repo builds that trap on purpose, measures
> it, removes it, and reports the honest number that survives.

## The result in one table

| Step | What it measures | AUC (subject-level, val) |
|---|---|---|
| 1. Naive baseline (raw cohort) | Transfer-learned ResNet18 on T1 slices | ~0.76 |
| 2. Confounds-only (raw cohort) | Logistic regression on **age + sex + scanner, no image** | **~0.77** |
| 3. Confounds-only (matched cohort) | Same, after balancing scanner × sex | **~0.50** (chance) |
| 4. CNN (matched cohort) | Same ResNet18, confounds neutralized | **0.82 ± 0.04** (5-fold CV) |

Read it top to bottom: the naive baseline (0.76) looks good until you notice a
model that *never sees a pixel* does just as well (0.77) — so the baseline was
reading the **scanner and sex**, not the brain. After matching the cohort so
those confounds carry no information (they drop to chance, 0.50), the CNN still
scores **0.82** with low variance across folds. That 0.82 is the honest claim:
imaging signal that survives deconfounding.

## Dataset

[OpenNeuro **ds000030**](https://openneuro.org/datasets/ds000030) (UCLA
Consortium for Neuropsychiatric Phenomics), structural `T1w` scans, stored in
BIDS format. After keeping subjects with a usable T1:

- **175 subjects** — 50 SCHZ / 125 CONTROL (≈2.5:1 imbalance).
- Confounds quantified up front: SCHZ subjects are older, more often male, and
  **scanner correlates with diagnosis** (scanner `35343`: 102 HC / 25 SCHZ;
  scanner `35426`: 23 HC / 25 SCHZ). That scanner imbalance is the confound that
  sinks a naive model.

The raw NIfTI volumes (~2 GB) are **not** in this repo — download them from
OpenNeuro (see *Reproduce* below).

## Method

- **2D-slice transfer learning.** 16 central axial slices per subject; each slice
  is min-max scaled, resized to 224×224, repeated to 3 channels and
  ImageNet-normalized. A **frozen ResNet18** backbone (feature extraction) with a
  fresh 2-class head — the right choice for a small dataset.
- **Subject-level everything.** Splits are made over *subjects*, so slices of one
  brain never leak across train/val/test. Metrics aggregate the 16 per-slice SCHZ
  probabilities into one score per person.
- **Deconfounding by matching.** A 1:1 match within each (scanner × sex) cell
  yields an 80-subject cohort (40/40) where scanner and sex are balanced between
  groups. On that cohort the confounds-only model collapses to chance — proof the
  trap is removed — so any CNN skill above chance is imaging-based.
- **Interpretability.** Grad-CAM over the deconfounded model, aggregated across
  SCHZ subjects, plus a quantitative check of *where* the heat sits.

## Interpretability — is it anatomy or an edge artifact?

![Grad-CAM population map](outputs/gradcam/gradcam_population_schz.png)

The population Grad-CAM map's center of mass is **deep/central** (≈0.23 on a
0 = deep → 1 = skull-edge scale), not pinned to the skull — which argues against
the model cheating on the head contour. The pattern is distributed (a central
core plus cortical-rim involvement) with a mild right-hemisphere lean, broadly
consistent with the ventricular/frontotemporal changes reported in the
literature. Caveat: Grad-CAM here is coarse (7×7 upsampled) on an ImageNet
backbone, so it indicates *direction* (deep vs. edge, left vs. right), not
specific structures.

## Honest limitations

- **Small N** (80 matched subjects) — 0.82 is encouraging but not a clinical claim.
- **One dataset / scanner family** — generalization to other sites is untested.
- Frozen ImageNet backbone + 2D central slices leave signal on the table; 3D CNNs
  or fine-tuning are natural next steps.
- Interpretability is coarse and qualitative.

## Repo layout

```
cerebro-esquizofrenia-cv/
├── subjects.ipynb              end-to-end notebook: EDA + confound audit,
│                               subject-level split, baseline, matched cohort,
│                               deconfounded model, Grad-CAM
├── scripts/
│   ├── braindata.py            shared slice dataset + preprocessing
│   ├── confound_baseline.py    confounds-only logistic regression (steps 2 & 3)
│   ├── cross_validate.py       5-fold subject-level CV on the matched cohort (step 4)
│   └── gradcam.py              population Grad-CAM map + location stats
├── data/participants.tsv       BIDS labels (public); raw T1s are gitignored
└── outputs/gradcam/            the population heatmap figure
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision nibabel nilearn scikit-learn pandas matplotlib jupyter

# 1. Download the T1 scans from OpenNeuro ds000030 into data/raw/ as
#    data/raw/sub-XXXXX_T1w.nii.gz  (participants.tsv lists the subjects).

# 2. Run the notebook top to bottom — it writes data/splits.csv,
#    data/matched_cohort.csv and the model .pth files.
jupyter notebook subjects.ipynb

# 3. The headline analyses (read the CSVs the notebook produced):
python scripts/confound_baseline.py    # steps 2 & 3: confounds explain the baseline, gone after matching
python scripts/cross_validate.py        # step 4: 0.82 ± 0.04 deconfounded
python scripts/gradcam.py               # interpretability figure + location stats
```

Trained on Apple Silicon (MPS); the code falls back to CUDA or CPU.
