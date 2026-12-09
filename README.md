# SMOTE-Enhanced Multi-View Deep CNN for Mammogram Classification

Code for the M.Tech thesis *"SMOTE-Enhanced Multi-View Deep Convolutional Neural
Network for Mammogram Classification"* (Lakshmi Srinivas, Amrita Vishwa
Vidyapeetham, Dec 2025). It was rebuilt from the thesis report and the Phase-1
presentation after the original code was lost.

**In ML terms:** multi-view image classification on incomplete, class-imbalanced data. A 2.24M-parameter four-branch CNN with late feature fusion is trained on a public imaging benchmark (CBIS-DDSM, 1,566 cases) where most samples miss some views; missing views are synthesized with a SMOTE-based method (convex interpolation between same-class donors), growing complete four-view samples from 105 to 1,223. Final test results: 84.02% accuracy, 92.86% recall, 85.25% F1, 93.24% ROC-AUC.

**Keywords:** convolutional neural networks, multi-view learning, late fusion, missing-data imputation, SMOTE, class imbalance, data augmentation, image preprocessing (CLAHE), ablation study, PyTorch, scikit-learn.

Pipeline (thesis Fig. 4.1):

```
CBIS-DDSM DICOMs ─► PNG + CLAHE, 224×224 ─► patient-level cases (≤4 views)
   ─► SMOTE view completion (Alg. 1 & 2) ─► hybrid class balancing
   ─► stratified 70/15/15 split ─► MV-DCNN (4 branches → 1024-D fusion → FC head)
   ─► test metrics, figures
```

## Project layout

```
configs/config.yaml        every hyperparameter (thesis Ch. 4–5, Appendix A–C)
configs/smoke_test.yaml    short run on fake data
mvdcnn/
  preprocess.py            DICOM → PNG, CLAHE, resize; builds cases.csv      (Table 5.2)
  view_completion.py       SMOTE-based view completion                      (Sec 4.1.1, Alg 1–2, App. B)
  balance.py               undersampling + case-level SMOTE oversampling     (Sec 4.3)
  split.py                 stratified patient-level 70/15/15 split
  dataset.py               4-view dataset + Albumentations augmentation      (Table 6)
  model.py                 MV-DCNN, 2.24M parameters                         (Sec 4.1, Table 4.1, Fig 4.2–4.3)
  train.py                 Adam, BCEWithLogits, ReduceLROnPlateau, early stop (Sec 4.4, Tables 2–5)
  metrics.py               accuracy, precision, recall, specificity, F1, AUC (Sec 4.5)
  evaluate.py              test-set evaluation (+ real-views-only subset)
  plots.py                 Figs 5.1–5.5, confusion matrix, ROC
run_pipeline.py            runs all stages / tiers
scripts/make_dummy_cbis.py tiny fake CBIS-DDSM for testing the code
```

## Setup

```powershell
python -m venv .py_venv
.py_venv\Scripts\activate
pip install -r requirements.txt      # install the CUDA build of torch first for GPU
```

## 1. Check the code runs (no real data needed, ~2 min)

```powershell
python scripts/make_dummy_cbis.py --out data/dummy --patients 160
python run_pipeline.py --config configs/smoke_test.yaml --tiers baseline tier1 tier2
```

The fake images only exercise the code; their metrics mean nothing.

## 2. Get CBIS-DDSM

1. From TCIA (CBIS-DDSM collection), download the `.tcia` manifest and fetch the
   images with the **NBIA Data Retriever** into `data/raw/CBIS-DDSM/`
   (folders like `Mass-Training_P_00001_LEFT_CC/...`).
2. Put the four description files in `data/raw/`:
   `mass_case_description_train_set.csv`, `mass_case_description_test_set.csv`,
   `calc_case_description_train_set.csv`, `calc_case_description_test_set.csv`.

Only full-mammogram folders are used; ROI/crop folders (`..._CC_1`) are ignored.

## 3. Run

```powershell
# full pipeline, final model (Tier-2)
python run_pipeline.py

# compare the three tiers (Sec 6.4)
python run_pipeline.py --stages train --tiers baseline tier1 tier2

# single stages / overrides
python -m mvdcnn.preprocess
python -m mvdcnn.view_completion
python -m mvdcnn.balance
python run_pipeline.py --stages train --set train.epochs=40 train.pos_weight=1.5
```

Outputs:

| Path | Contents |
|---|---|
| `data/processed/cases.csv` | one row per patient, 4 view paths, label, case type |
| `data/processed/cases_completed.csv` | after SMOTE view completion (`*_synth` flags) |
| `data/processed/synthesis_log.csv` | donors, α, SSIM, correlation for every synthetic view |
| `data/processed/cases_balanced.csv` | after class balancing |
| `data/splits/<tier>/{train,val,test}.csv` | the exact split used |
| `results/<tier>/best_model.pt` | best checkpoint (by validation AUC) |
| `results/<tier>/history.csv` | per-epoch loss / accuracy / AUC / LR |
| `results/<tier>/test_metrics.json` | Table 5.5 metrics and confusion matrix |
| `results/<tier>/figures/` | Fig 5.2, Fig 5.5, confusion matrix, ROC |
| `results/figures/` | Fig 5.1, 5.3, 5.4 |
| `results/summary.csv` | test metrics for every tier that was run |

## Experimental tiers (Sec 6.4)

| Tier | View completion | Class balancing | Data |
|---|:-:|:-:|---|
| `baseline` | – | – | 105 complete four-view cases only |
| `tier1` | ✓ | – | 1,223 cases (662 B / 561 M) |
| `tier2` | ✓ | ✓ | 1,122 cases (561 B / 561 M), **final model** |

## Numbers from the thesis to check against

Dataset (slides 8–9, Fig 5.3–5.4):

| | Cases |
|---|---|
| Labelled patients | 1,566 (842 B + 724 M) |
| Complete 4-view | 105 (88 B + 17 M) |
| 1 / 2 / 3 views missing | 33 / 1,085 / 343 (3-missing discarded) |
| SMOTE-completed | 1,118 → total 1,223 (662 B + 561 M) |
| After balancing | 1,122 (561 B + 561 M), ~54% real / 46% synthetic views |
| Split | train 784 (392B+392M), val 169 (84B+85M), test 169 (85B+84M) |

Tier-2 test results (Table 5.5): Accuracy 84.02%, Precision 78.79%,
Recall 92.86%, Specificity 75.29%, F1 85.25%, AUC 93.24%
(confusion matrix TN 64, FP 21, FN 6, TP 78).

The preprocessing, view-completion and balancing stages print these counts, so
you can compare them with the thesis directly. Exact metric values will differ
somewhat because of random seeds and the assumed settings listed below.

## Reconstruction notes

Taken directly from the report and slides:
- Architecture: 4 separate branches, Conv3×3 + BN + ReLU with 32/64/128/256
  filters (224→112→56→28→14), GAP → 256-D, concatenation → 1024 → 512 → 256 →
  128 → 1. This gives 2.24M parameters (Table 11: ~2.2M).
- Optimiser, scheduler, early stopping, batch settings and augmentation (Appendix A).
- Algorithms 1 and 2, Beta(2,2) blending, Table 8 donor weights, and the 0.6/0.4
  fixed blend (`blend_mode: fixed`).
- Split: **70/15/15**. Section 5.2 of the report says 64/18/18, but the slides,
  Fig 5.2 and the confusion matrix (85 + 84 = 169 test cases) all match 70/15/15.
- Labels: a patient is malignant if any finding is `MALIGNANT`.
  `BENIGN_WITHOUT_CALLBACK` counts as benign (`preprocess.callback_as_benign`).

Not stated in the thesis, so these are chosen defaults (marked "assumed" in
`config.yaml`; change them there):
- CLAHE settings for preprocessing (clip 2.0, 8×8 tiles).
- Quality-validation thresholds for synthetic views (SSIM ≥ 0.25 against the
  closest donor, correlation ≥ 0.5 against the blend, std ≥ 0.02, foreground
  5–95%).
- Perturbation sizes (±5°, ±3% shift, ±5% intensity) and noise σ = 0.01.
- Anatomical similarity for donor ranking: correlation of 64×64 thumbnails
  of the views both patients have, plus a breast-density match bonus.
- Dropout rates (0.2 after each branch, 0.5 in the head).

Known limitation (also worth stating in a paper): view completion runs
before the split, so a test patient's synthetic view can be built from donors
that are in the training set. Labels never leak, because donors always share the
target's label. Still, `evaluate.py` also reports metrics on the
**real-views-only** test subset (`test_real_views_only` in `test_metrics.json`)
to show that performance does not come from the synthesis itself.
"# SMOTE-MVDCNN" 
