# MedHSI-Flow

A standardized pipeline for continuous infiltration analysis in medical hyperspectral imaging

English | [Chinese](readme.md)

> [!IMPORTANT]
> This project is intended solely for research and methodological validation. It is not a medical device, clinical diagnostic tool, or source of medical advice. The repository does not publish raw `.hdr/.spe` images or ROI masks. 

---

## Overview

MedHSI-Flow is a research workflow that converts raw medical hyperspectral images into continuous-score heatmaps. It integrates ENVI `.hdr/.spe` data, interactive ROI annotation, random-forest band selection, patch-level deep learning, exploratory threshold selection, and visualization. The current implementation distinguishes ground-glass and solid lung tissue components. Adaptation to another medical hyperspectral task requires retraining and independent validation.

The central idea is **Mixup-guided continuous infiltration learning**. The model uses Mixup to construct intermediate samples between two tissue classes and trains a regression head to output a model score in `[0, 1]`; a projection head supports supervised contrastive learning. This score is a research output defined by the labels and model and must not be interpreted directly as a clinically validated infiltration fraction. Inference aggregates overlapping patch scores into a spatial heatmap. Pathology-based calibration uses the individual ROI patch scores and selects a score threshold by patient-level ROC AUC for IA versus AIS/MIA.

```mermaid
flowchart TD
    A[ENVI hyperspectral data<br/>.hdr + .spe] --> B[get_data.py<br/>Three rectangular annotations]
    B --> C[outputs<br/>roi_pixels_all_bands.csv]
    C --> D[data_utils.py<br/>Per-case normal-tissue normalization]
    D --> E[roi_band_selection.py<br/>Random-forest band importance]
    E --> F[Selected band indices]

    A --> G[get_mask.py<br/>Interactive lasso ROI]
    G --> H[dataset/mask/0 and 1<br/>*_roi_mask.npy]
    F --> I[spe_process.py<br/>Band extraction, z-score, patches]
    A --> I
    H --> I
    I --> J[dataset/processed/0 and 1<br/>16 x 16 x 5 patches]
    J --> K[train.py<br/>Patient-level 5-fold training]
    K --> L[outputs<br/>Fold checkpoints + resnet_best_model.pth]

    L --> R[threshold_calibration.py<br/>Pathology groups]
    R --> S[Patch threshold and patient fraction cutoff]
    L --> N[inference.py<br/>Batch inference]
    L --> O[end_to_end_work.py<br/>Interactive end-to-end inference]
    N --> Q[Macro image + ROI heatmap<br/>PNG and PDF]
    O --> Q
```

| Stage                       | Main method                                    | Input                              | Output                                           |
| --------------------------- | ---------------------------------------------- | ---------------------------------- | ------------------------------------------------ |
| Band selection              | Normal-reference normalization + Random Forest | Pixel-labeled CSV                  | Band-importance table and spectrum plot          |
| ROI preparation             | Interactive lasso                              | `.hdr/.spe`                        | Binary `_roi_mask.npy`                           |
| Patch generation            | Selected bands + z-score + sliding window      | Raw HSI and masks                  | `16×16×5` patches                                |
| Model training              | ResNet18 + Mixup + SupCon                      | Patches organized into 0/1 classes | Five fold checkpoints and one overall checkpoint |
| Pathology-based calibration | Select threshold by patient ROC AUC            | Model, ROI data, pathology roster  | AUC by threshold and patient fraction cutoff     |
| Inference                   | Overlapping-patch aggregation                  | Model, `.hdr/.spe`, and mask       | Continuous heatmap and threshold ratio           |

---

## Key Algorithms

### 1. RF-based importance band selection

1. Run `get_data.py` and annotate three rectangular regions: normal tissue (`label=2`), solid component (`label=1`), and ground-glass component (`label=0`).
2. The script writes `outputs/roi_pixels_all_bands.csv` locally. Each row represents one pixel and contains `filename`, `label`, coordinates, and `band_0 ... band_299`. This pixel-level table is large and may contain research data, so `.gitignore` excludes it from the public repository.
3. `data_utils.normalize_by_file_and_label2()` divides every pixel spectrum by the mean normal-tissue spectrum from the same file, reducing case-to-case intensity variation.
4. `roi_band_selection.py` performs a filename-grouped train/test split, coarse filtering, and random-forest importance estimation. It writes:
   - `outputs/wavelength_feature_importance.csv`
   - `outputs/wavelength_feature_importance_spectrum.png`

```bash
python src/get_data.py
python src/roi_band_selection.py
```

The current training and inference configuration uses zero-based band indices `[21, 20, 97, 98, 96]`. After selecting new bands, update `TARGET_BAND_INDICES` in `src/spe_process.py`, `src/inference.py`, and `src/end_to_end_work.py`, and keep the number of bands consistent with `input_channels=5` in `src/models.py`. If `outputs/wavelength_feature_importance.csv` already exists, `src/roi_band_selection.py` reuses it instead of retraining; move the old result before requesting a fresh run.

### 2. Train

Training-data preparation has three stages:

1. Place each `.hdr/.spe` pair in `dataset/raw_data/0` or `dataset/raw_data/1` according to its case-level label.
2. Run `get_mask.py` and draw a lasso ROI for every image. Masks are written to `dataset/mask/0` or `dataset/mask/1`.
3. Run `spe_process.py`. It reads five target bands, applies whole-image z-score normalization, extracts `16×16` windows with stride 8.

```bash
python src/get_mask.py
python src/spe_process.py
python src/train.py
```

`train.py` uses a modified ResNet18. Its prediction head produces a continuous model score, while its projection head supports supervised contrastive learning. The first 30 epochs use Mixup, followed by 20 stabilization epochs with original samples. Files are grouped by the leading eight-digit patient ID and split with class-wise five-fold cross-validation to reduce patient leakage. Training filenames must therefore begin with a stable, de-identified patient ID. 



### 3. Pathology-based threshold calibration

Run the following command from the project root. The calibration script uses `inference.infer_heatmap_batched()` to generate a score map and calculates the fraction of pixels within each sample’s ROI that exceed each candidate threshold.

```bash
python src/threshold_calibration.py
```

1. Scan patch-score thresholds `T` from 0.05 to 0.95 in steps of 0.05. For each sample, calculate the fraction of ROI pixels scoring strictly above `T`. Average those fractions across each patient's samples, giving every sample equal weight.
2. Compute the ROC AUC of the patient fractions with IA as positive and AIS/MIA as negative. Report all thresholds with the highest patient AUC and use the smallest of these to plot the patient ROC curve.
3. Select the patient fraction cutoff that maximizes Youden’s index on that curve. Classify a patient as IA when their mean fraction reaches or exceeds this cutoff.

Each row of `outputs/threshold_calibration/threshold_analysis_results.csv` contains one candidate `pixel_threshold` (patch-score threshold), its `patient_auc`, `sample_auc`, and `best` flag. The terminal reports the best thresholds, the patient fraction cutoff, and its sensitivity and specificity.

### 4. Heatmap visualization

```bash
python src/inference.py
```

`src/inference.py` performs fixed-folder batch inference. Each `.hdr/.spe` pair in `inference_case/` must have a matching `_roi_mask.npy`. It saves a full-field contour image and a cropped continuous ROI heatmap in `outputs/` in both PNG and PDF formats.

`end_to_end_work.py` provides a GUI workflow for selecting input, output, and model paths, drawing a lasso, and producing heatmaps directly:

```bash
python src/end_to_end_work.py
```

---

## Installation

### Step 1 -- Check your Python version

Use **Python 3.13.5** where possible. The pinned dependency set was verified with Python 3.13.5; other Python versions may work but have not been systematically tested for this project.

```bash
python --version
# On some systems:
python3 --version
```

### Step 2 -- Clone and create a virtual environment

```bash
git clone https://github.com/crtang49-art/MedHSI.git
cd MedHSI
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

### Step 3 -- Install dependencies

Official Python installers from python.org normally include pip. After activating the virtual environment, verify and upgrade its pip, then install the dependencies:

```bash
python -m pip --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If pip is unavailable, first try `python -m ensurepip --upgrade`.

For GPU acceleration, select compatible `torch` and `torchvision` builds for your CUDA version and operating system from the official PyTorch installation page. The two package versions must be compatible. Interactive lasso tools require a desktop graphical environment with Tk; `get_mask.py` and the GUI end-to-end script cannot run directly on a headless server.

---

## Data Layout

Organize training data by case-level class. Every `.hdr` file must have a same-name `.spe` file in the same folder. Each filename must begin with a stable, de-identified patient ID, and multiple images from one patient must use the same ID.

```text
dataset/
├── raw_data/
│   ├── 0/
│   │   ├── <patient_id>_<case>.hdr
│   │   └── <patient_id>_<case>.spe
│   └── 1/
│       ├── <patient_id>_<case>.hdr
│       └── <patient_id>_<case>.spe
├── mask/
│   ├── 0/
│   │   └── <patient_id>_<case>_roi_mask.npy
│   └── 1/
│       └── <patient_id>_<case>_roi_mask.npy
└── processed/
    ├── 0/
    │   └── <patient_id>_<case>_y<row>_x<col>.npy
    └── 1/
        └── <patient_id>_<case>_y<row>_x<col>.npy
```

Fixed-folder inference data:

```text
inference_case/
├── <case>.hdr
├── <case>.spe
└── <case>_roi_mask.npy
```

Pathology-based calibration reads the single `.xlsx` workbook in `threshold_calibration/` by default. Its first sheet contains one row per sample with columns `sample`, `patient_id`, and `group` (or `原文件名`, `病案号`, and `分组`). Use the filename stem for `sample`. Include both `AIS/MIA` and `IA` and assign each patient to one group.

```text
threshold_calibration/
├── <roster>.xlsx
└── raw_data/
    ├── <sample>.hdr
    ├── <sample>.spe
    └── <sample>_roi_mask.npy
```

---

## Project Structure

```text
.
├── src/
│   ├── data_utils.py              # Per-case normal-reference normalization
│   ├── get_data.py                # Interactive rectangular ROI collection
│   ├── roi_band_selection.py      # Random-forest band selection
│   ├── get_mask.py                # Interactive lasso mask generation
│   ├── spe_process.py             # Selected-band patch preprocessing
│   ├── models.py                  # ResNet18-based continuous-score model
│   ├── train.py                   # Patient-grouped five-fold patch training
│   ├── threshold_calibration.py   # Patch threshold by patient ROC AUC
│   ├── inference.py               # Fixed-folder batch inference
│   └── end_to_end_work.py         # GUI end-to-end inference
├── requirements.txt               # Pinned Python dependencies
├── outputs/                       # Published model/figures; pixel CSV is ignored
├── threshold_calibration/         # Pathology roster and ROI calibration data
├── dataset/
└── inference_case/
```

Code and results should be used solely for scientific research validation; any clinical application requires independent verification and appropriate regulatory approval.
