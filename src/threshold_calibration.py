import torch
from models import HSIVisualizationModel
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import inference


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = PROJECT_ROOT / "threshold_calibration"
DATA_FOLDER = CALIBRATION_DIR / "raw_data"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "threshold_calibration" / "threshold_analysis_results.csv"
THRESHOLDS = np.arange(5, 100, 5) / 100

# English field names and their headers in the original Chinese workbooks.
ORIGINAL_HEADERS = {
    "sample": "原文件名",
    "patient_id": "病案号",
    "group": "分组",
}


def read_cases(table):
    if table.is_dir():
        books = [p for p in table.glob("*.xlsx") if not p.name.startswith("~$")]
        if len(books) != 1:
            raise ValueError(f"Found {len(books)} Excel workbooks in {table}. Specify the roster file.")
        table = books[0]

    headers = set(ORIGINAL_HEADERS) | set(ORIGINAL_HEADERS.values())
    roster = pd.read_excel(table, usecols=lambda name: name in headers, dtype=str, keep_default_na=False)
    cases = pd.DataFrame({
        field: roster[original if original in roster.columns else field].str.strip()
        for field, original in ORIGINAL_HEADERS.items()
    })
    cases["patient_id"] = cases["patient_id"].str.removesuffix(".0")
    if cases.eq("").any().any() or cases["sample"].duplicated().any():
        raise ValueError("Fill in all three roster fields and use a unique filename for each sample.")
    groups_per_patient = cases.groupby("patient_id")["group"].nunique()
    if set(cases["group"]) != {"AIS/MIA", "IA"} or groups_per_patient.gt(1).any():
        raise ValueError("Include both AIS/MIA and IA in the roster and assign each patient to one group.")
    return cases


def pixel_fractions(cases, data_dir, model):
    fractions = []
    for i, sample in enumerate(cases["sample"], 1):
        mask_path = str(data_dir / f"{sample}_roi_mask.npy")
        heatmap = inference.infer_heatmap_batched(
            str(data_dir / f"{sample}.hdr"), str(data_dir / f"{sample}.spe"),
            mask_path, model, stride=1,
        )
        if heatmap is None:
            raise ValueError(f"Could not score pixels for {sample}. Check the spectral files and ROI mask.")
        scores = heatmap[np.load(mask_path).squeeze().astype(bool)]
        if not np.isfinite(scores).all():
            raise ValueError(f"Pixel scores for {sample} contain non-finite values.")
        fractions.append((scores[:, None] > THRESHOLDS).mean(axis=0))
        print(f"[{i}/{len(cases)}] Scored {len(scores)} ROI pixels", flush=True)
    samples = cases.join(pd.DataFrame(fractions, index=cases.index, columns=THRESHOLDS))
    patients = samples.groupby(["patient_id", "group"], as_index=False)[list(THRESHOLDS)].mean()
    return samples, patients


def auc_by_threshold(fractions):
    positive = fractions["group"].eq("IA")
    return [roc_auc_score(positive, fractions[t]) for t in THRESHOLDS]


def calibrate(samples, patients):
    auc = pd.DataFrame({
        "pixel_threshold": THRESHOLDS,
        "patient_auc": auc_by_threshold(patients),
        "sample_auc": auc_by_threshold(samples),
    })
    auc["best"] = np.isclose(auc.patient_auc, auc.patient_auc.max(), rtol=0, atol=1e-12)
    best_t = auc.loc[auc.best, "pixel_threshold"].min()

    # At the selected pixel threshold, the ROC cutoffs apply to patient fractions.
    fpr, tpr, cutoffs = roc_curve(patients["group"].eq("IA"), patients[best_t], drop_intermediate=False)
    roc = pd.DataFrame({
        "pixel_threshold": best_t, "patient_fraction_cutoff": cutoffs,
        "fpr": fpr, "tpr": tpr, "youden_j": tpr - fpr,
    })
    # Skip the ROC origin to choose a Youden cutoff from observed patient fractions.
    roc["selected_cutoff"] = roc.index == roc.youden_j.iloc[1:].idxmax()
    return auc, roc


def show_figure(auc, roc):
    _, (scan, curve) = plt.subplots(1, 2, figsize=(8, 3.7), layout="constrained")
    best = auc.loc[auc.best]
    scan.plot(auc.pixel_threshold, auc.patient_auc, ".-")
    scan.scatter(best.pixel_threshold, best.patient_auc, color="C1", label="Maximum AUC", zorder=3)
    scan.set(xlabel="Pixel-score threshold", ylabel="Patient ROC AUC")
    scan.legend()

    curve.plot([0, 1], [0, 1], "--", color="0.7")
    label = f"T = {roc.pixel_threshold.iloc[0]:.2f}, AUC = {auc.patient_auc.max():.3f}"
    curve.plot(roc.fpr, roc.tpr, label=label)
    point = roc.loc[roc.selected_cutoff]
    curve.scatter(point.fpr, point.tpr, color="C1", label="Youden cutoff", zorder=3)
    curve.set(xlabel="False-positive rate", ylabel="True-positive rate", aspect="equal")
    curve.legend(loc="lower right")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Select a pixel-score threshold by patient-level ROC AUC.")
    parser.add_argument("table", nargs="?", type=Path, default=CALIBRATION_DIR, help="Excel roster or its folder")
    parser.add_argument("--data-dir", type=Path, default=DATA_FOLDER, help="Folder containing spectral files and ROI masks")
    parser.add_argument("--weights", type=Path, default=Path(inference.PATCH_MODEL_PATH), help="Model weights file")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH.parent, help="Output folder for the per-threshold AUC CSV")
    args = parser.parse_args()

    cases = read_cases(args.table)
    model = HSIVisualizationModel().to(inference.DEVICE)
    state_dict = torch.load(args.weights, map_location=inference.DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    samples, patients = pixel_fractions(cases, args.data_dir, model)
    auc, roc = calibrate(samples, patients)

    output_path = args.out / OUTPUT_PATH.name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    auc.to_csv(output_path, index=False, encoding="utf-8-sig")

    best = ", ".join(f"{t:.2f}" for t in auc.loc[auc.best, "pixel_threshold"])
    point = roc.loc[roc.selected_cutoff].iloc[0]
    print(f"Analyzed {len(samples)} samples from {len(patients)} patients.")
    print(f"Best pixel-score T = {best} (patient ROC AUC = {auc.patient_auc.max():.4f})")
    print(f"At T = {point.pixel_threshold:.2f}, predict IA for patient fractions >= {point.patient_fraction_cutoff}. "
          f"Sensitivity = {point.tpr:.2%}, specificity = {1 - point.fpr:.2%}.")
    print(f"Wrote per-threshold AUCs to {output_path.resolve()}", flush=True)
    show_figure(auc, roc)


if __name__ == "__main__":
    main()
