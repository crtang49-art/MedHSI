import os
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib as mpl

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
INPUT_CSV_CANDIDATES = [
    OUTPUT_DIR / "roi_pixels_all_bands.csv",
    PROJECT_ROOT / "roi_pixels_all_bands.csv",
]
OUTPUT_IMPORTANCE_CSV = OUTPUT_DIR / "wavelength_feature_importance.csv"
OUTPUT_FIGURE_PATH = OUTPUT_DIR / "wavelength_feature_importance_spectrum.png"

# ==========================================
# 1. Fixed band-to-wavelength mapping
# The wavelength list is defined directly in this script, so no HDR file is required.
# ==========================================
wavelengths = np.array([
    389.5, 391.71, 393.91, 396.12, 398.32, 400.52, 402.72, 404.92, 407.11, 409.31, 411.5,
    413.69, 415.88, 418.06, 420.25, 422.43, 424.61, 426.79, 428.97, 431.14, 433.32, 435.49,
    437.66, 439.83, 441.99, 444.16, 446.32, 448.49, 450.65, 452.81, 454.96, 457.12, 459.27,
    461.42, 463.57, 465.72, 467.87, 470.02, 472.16, 474.3, 476.45, 478.59, 480.72, 482.86,
    485, 487.13, 489.26, 491.39, 493.52, 495.65, 497.78, 499.9, 502.02, 504.15, 506.27,
    508.39, 510.5, 512.62, 514.74, 516.85, 518.96, 521.07, 523.18, 525.29, 527.4, 529.5,
    531.61, 533.71, 535.81, 537.91, 540.01, 542.11, 544.21, 546.3, 548.4, 550.49, 552.58,
    554.67, 556.76, 558.85, 560.94, 563.03, 565.11, 567.19, 569.28, 571.36, 573.44, 575.52,
    577.6, 579.67, 581.75, 583.82, 585.9, 587.97, 590.04, 592.11, 594.18, 596.25, 598.32,
    600.38, 602.45, 604.51, 606.58, 608.64, 610.7, 612.76, 614.82, 616.88, 618.94, 621,
    623.05, 625.11, 627.16, 629.22, 631.27, 633.32, 635.37, 637.42, 639.47, 641.52, 643.57,
    645.62, 647.66, 649.71, 651.75, 653.8, 655.84, 657.88, 659.92, 661.96, 664, 666.04,
    668.08, 670.12, 672.16, 674.19, 676.23, 678.26, 680.3, 682.33, 684.37, 686.4, 688.43,
    690.46, 692.5, 694.53, 696.56, 698.59, 700.61, 702.64, 704.67, 706.7, 708.72, 710.75,
    712.78, 714.8, 716.83, 718.85, 720.87, 722.9, 724.92, 726.94, 728.97, 730.99, 733.01,
    735.03, 737.05, 739.07, 741.09, 743.11, 745.13, 747.15, 749.17, 751.18, 753.2, 755.22,
    757.24, 759.25, 761.27, 763.29, 765.3, 767.32, 769.33, 771.35, 773.36, 775.38, 777.39,
    779.41, 781.42, 783.44, 785.45, 787.47, 789.48, 791.49, 793.51, 795.52, 797.53, 799.55,
    801.56, 803.57, 805.59, 807.6, 809.61, 811.62, 813.64, 815.65, 817.66, 819.67, 821.69,
    823.7, 825.71, 827.73, 829.74, 831.75, 833.76, 835.78, 837.79, 839.8, 841.82, 843.83,
    845.84, 847.86, 849.87, 851.88, 853.9, 855.91, 857.93, 859.94, 861.96, 863.97, 865.99,
    868, 870.02, 872.03, 874.05, 876.07, 878.08, 880.1, 882.12, 884.13, 886.15, 888.17,
    890.19, 892.21, 894.22, 896.24, 898.26, 900.28, 902.3, 904.32, 906.34, 908.37, 910.39,
    912.41, 914.43, 916.46, 918.48, 920.5, 922.53, 924.55, 926.58, 928.61, 930.63, 932.66,
    934.69, 936.71, 938.74, 940.77, 942.8, 944.83, 946.86, 948.89, 950.93, 952.96, 954.99,
    957.03, 959.06, 961.09, 963.13, 965.17, 967.2, 969.24, 971.28, 973.32, 975.36, 977.4,
    979.44, 981.48, 983.52, 985.57, 987.61, 989.66, 991.7, 993.75, 995.8, 997.84, 999.89,
    1001.94, 1003.99, 1006.05
])


mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica"]
mpl.rcParams["font.size"] = 9
mpl.rcParams["axes.titlesize"] = 10
mpl.rcParams["axes.labelsize"] = 9
mpl.rcParams["xtick.labelsize"] = 8
mpl.rcParams["ytick.labelsize"] = 8
mpl.rcParams["legend.fontsize"] = 11
mpl.rcParams["axes.linewidth"] = 0.8
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["savefig.dpi"] = 600


def plot_importance(fi_df, out_path, threshold=0.001):
    full_fi_display = np.zeros(len(wavelengths))
    band_indices = fi_df["band_index"].astype(int).values
    valid_mask = (band_indices >= 0) & (band_indices < len(wavelengths))

    if not np.all(valid_mask):
        invalid_count = len(band_indices) - np.count_nonzero(valid_mask)
        print(f"[Warning] Skip {invalid_count} invalid band_index rows while plotting.")

    band_indices = band_indices[valid_mask]
    importance_values = fi_df.loc[valid_mask, "importance"].astype(float).values
    full_fi_display[band_indices] = importance_values

    fig, ax = plt.subplots(figsize=(3.5, 2.3))  
    ax.plot(wavelengths, full_fi_display, color="#0D4BC0", linewidth=0.8, label="Importance")
    ax.fill_between(wavelengths, full_fi_display, alpha=0.2, color="#0D4BC0")

    ax.axhline(y=threshold, color="#D62728", linestyle="--", linewidth=0.7, label=f"Thr={threshold}")

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Feature Importance")
    #ax.set_title("Wavelength Selection (Refined RF)", pad=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=False)


    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close()


def resolve_input_csv():
    for path in INPUT_CSV_CANDIDATES:
        if path.exists():
            return path
    candidates = ", ".join(str(path) for path in INPUT_CSV_CANDIDATES)
    raise FileNotFoundError(f"Input ROI CSV was not found. Checked: {candidates}")


def find_existing_importance_csv():
    return OUTPUT_IMPORTANCE_CSV if OUTPUT_IMPORTANCE_CSV.exists() else None


def plot_existing_importance(importance_path, threshold):
    importance_path = Path(importance_path)
    plot_path = str(OUTPUT_FIGURE_PATH)

    print(f"Found existing importance result, skip RF training: {importance_path}")
    fi_df = pd.read_csv(importance_path)
    required_cols = {"band_index", "wavelength", "importance"}
    missing_cols = required_cols - set(fi_df.columns)
    if missing_cols:
        raise ValueError(f"Importance CSV missing columns: {sorted(missing_cols)}")
    fi_df = fi_df.sort_values("importance", ascending=False)
    plot_importance(fi_df, plot_path, threshold=threshold)
    print(f"\n[Done] Figure saved to: {plot_path}")
    print(f"Top 5 important bands:\n{fi_df.head(5).to_string(index=False)}")


def main():

    threshold = 0.001
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_importance_path = find_existing_importance_csv()
    if existing_importance_path is not None:
        plot_existing_importance(existing_importance_path, threshold=threshold)
        return

    in_path = resolve_input_csv()
    importance_path = OUTPUT_IMPORTANCE_CSV
    plot_path = OUTPUT_FIGURE_PATH

    if os.path.exists(importance_path):
        plot_existing_importance(importance_path, threshold=threshold)
        return

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    from data_utils import normalize_by_file_and_label2

    print(f"Reading ROI data from: {in_path}")
    print("Running normalization...")
    df_raw = pd.read_csv(in_path)

    df_norm = normalize_by_file_and_label2(
        df_raw,
        id_col="filename",
        label_col="label",
        normal_label=2,
        feature_prefix="band_"
    )


    df_bin = df_norm[df_norm["label"].isin([0, 1])].copy()
    print(f"Normalization complete. Binary-classification sample count: {len(df_bin)}")

    feature_cols = [c for c in df_bin.columns if c.startswith("band_")]
    X = df_bin[feature_cols].values
    y = df_bin["label"].astype(int).values

    # ------------------------------------------
    # GroupShuffleSplit
    # ------------------------------------------
    if "filename" in df_bin.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=df_bin["filename"].values))
        print("Splitting train/test sets by filename to prevent pixel leakage.")
    else:
        from sklearn.model_selection import train_test_split
        train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # ------------------------------------------
    # Threshold Filtering
    # ------------------------------------------
    print("\n[Stage 1] Running coarse band filtering...")
    rf_initial = RandomForestClassifier(n_estimators=100,oob_score=True, random_state=42, n_jobs=-1, class_weight="balanced")
    rf_initial.fit(X_train, y_train)

    oob_error_init = 1 - rf_initial.oob_score_
    print(f">>> Initial model OOB error: {oob_error_init:.4f}")

    importances = rf_initial.feature_importances_
    important_indices = np.where(importances >= threshold)[0]

    if len(important_indices) == 0:
        print("Warning: the threshold is too high and no features were selected. Keeping the top 50 features instead.")
        important_indices = np.argsort(importances)[-50:]

    X_train_reduced = X_train[:, important_indices]
    X_test_reduced = X_test[:, important_indices]
    print(f"Filtering complete: {len(feature_cols)} -> {len(important_indices)} important bands.")

    # ------------------------------------------
    # Final Model
    # ------------------------------------------
    print("[Stage 2] Training the final model with selected features...")
    rf_final = RandomForestClassifier(n_estimators=500, oob_score=True, random_state=42, n_jobs=-1,
                                      class_weight="balanced")
    rf_final.fit(X_train_reduced, y_train)

    oob_error_final = 1 - rf_final.oob_score_
    print(f">>> Final model OOB error: {oob_error_final:.4f}")

    # ------------------------------------------
    # Result and report
    # ------------------------------------------
    y_pred = rf_final.predict(X_test_reduced)
    y_prob = rf_final.predict_proba(X_test_reduced)[:, 1]

    print("\n=== Test Set Evaluation Report ===")
    print(classification_report(y_test, y_pred, target_names=["GGO(0)", "Solid(1)"], digits=4))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    fi_df = pd.DataFrame({
        "band_index": important_indices,
        "wavelength": wavelengths[important_indices],
        "importance": rf_final.feature_importances_
    }).sort_values("importance", ascending=False)

    fi_df.to_csv(importance_path, index=False)

   
    plot_importance(fi_df, plot_path, threshold=threshold)

    print(f"\n[Done] Results saved to: {OUTPUT_DIR}")
    print(f"Importance table saved to: {importance_path}")
    print(f"Figure saved to: {plot_path}")
    print(f"Top 5 important bands:\n{fi_df.head(5).to_string(index=False)}")


if __name__ == "__main__":
    main()
