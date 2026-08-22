import os
import numpy as np
import pandas as pd
import spectral.io.envi as envi
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr
from models import HSIVisualizationModel

# ================= Configuration and paths =================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "resnet_best_model.pth")
EXCEL_PATH = os.path.join(PROJECT_ROOT, "cutoff_CT", "cutoff_CT.xlsx")
DATA_FOLDER = os.path.join(PROJECT_ROOT, "cutoff_CT", "raw_data")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "threshold_analysis_results.csv")

TARGET_BAND_INDICES = [21, 20, 97, 98, 96]
PATCH_SIZE = 16
HALF_SIZE = PATCH_SIZE // 2
BATCH_SIZE = 1024

THRESHOLDS = np.concatenate(
    [np.linspace(0.05, 0.95, 19), np.array([0.96, 0.97, 0.98, 0.99])]
)


def scatter_patch_scores_mean_centered(
    heatmap: np.ndarray,
    count_map: np.ndarray,
    r_center: int,
    c_center: int,
    score: float,
    patch_size: int,
) -> None:
    """
    Keep this consistent with `classification/inference(heatmap).py`:
    - Use (r_center, c_center) as the patch center.
    - Broadcast the scalar score to the patch-covered area around the center.
    - Accumulate overlapping regions and average them with count_map.
    """
    h, w = heatmap.shape
    half = patch_size // 2

    r1 = max(0, r_center - half)
    r2 = min(h, r_center + half)
    c1 = max(0, c_center - half)
    c2 = min(w, c_center + half)

    if r1 < r2 and c1 < c2:
        heatmap[r1:r2, c1:c2] += float(score)
        count_map[r1:r2, c1:c2] += 1.0


def get_prediction_map(
    hdr_path: str,
    spe_path: str,
    mask_path: str,
    model: torch.nn.Module,
    stride: int = 1,
):
    """
    Return the pixel-level heatmap (H, W) and mask (H, W).

    Keep the logic aligned with `classification/inference(heatmap).py`:
    - Sample coordinates inside the ROI mask, optionally using stride.
    - Use reflect padding and extract a 16x16 patch centered at (r, c).
    - The model outputs a scalar score.
    - Broadcast each score to the patch-covered area and average overlaps.
    """
    try:
        img_obj = envi.open(hdr_path, spe_path)
        img = img_obj.read_bands(TARGET_BAND_INDICES)  # (H, W, C)
    except Exception as e:
        print(f"Failed to read image data: {e}")
        return None

    mean_val, std_val = float(np.mean(img)), float(np.std(img))
    img = (img - mean_val) / (std_val + 1e-8)
    img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()  # (C, H, W)

    try:
        mask = np.load(mask_path)
    except Exception as e:
        print(f"Failed to read mask: {e}")
        return None

    if mask.ndim == 3:
        mask = mask.squeeze()
    mask = mask.astype(bool)

    _, h, w = img_tensor.shape
    if mask.shape != (h, w):
        print(f"Mask shape {mask.shape} does not match image shape {(h, w)}; skipping.")
        return None

    heatmap = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    # Keep this consistent with the heatmap script: reflect padding lets edge pixels serve as patch centers.
    padded_img = F.pad(
        img_tensor,
        (HALF_SIZE, HALF_SIZE, HALF_SIZE, HALF_SIZE),
        mode="reflect",
    )

    rows, cols = np.where(mask)
    coords = np.stack([rows, cols], axis=1).astype(np.int64)
    if coords.size == 0:
        return None
    if stride > 1:
        coords = coords[::stride]

    dataset = TensorDataset(torch.from_numpy(coords))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model.eval()
    with torch.no_grad():
        for (b_coords,) in loader:
            b_coords_np = b_coords.numpy()
            patches = []

            # Keep this consistent with the heatmap script: after padding, (r, c) is the patch top-left corner.
            for r, c in b_coords_np:
                r_i, c_i = int(r), int(c)
                patch = padded_img[:, r_i : r_i + PATCH_SIZE, c_i : c_i + PATCH_SIZE]
                patches.append(patch)

            batch_tensor = torch.stack(patches, dim=0).to(DEVICE)
            output = model(batch_tensor)
            scores = output[0] if isinstance(output, tuple) else output
            scores = scores.detach().cpu().numpy().reshape(-1)

            for (r, c), s in zip(b_coords_np, scores):
                scatter_patch_scores_mean_centered(
                    heatmap=heatmap,
                    count_map=count_map,
                    r_center=int(r),
                    c_center=int(c),
                    score=float(s),
                    patch_size=PATCH_SIZE,
                )

    heatmap = heatmap / np.maximum(count_map, 1e-8)
    heatmap[count_map == 0] = 0.0
    # Keep threshold calibration consistent with inference.py and end_to_end_work.py.
    heatmap = gaussian_filter(heatmap, sigma=1.2)
    heatmap[~mask] = 0.0

    return heatmap, mask


def _find_column(df: pd.DataFrame, aliases, required: bool = True):
    normalized = {str(col).strip().lower(): col for col in df.columns}
    for alias in aliases:
        col = normalized.get(alias.lower())
        if col is not None:
            return col
    if required:
        raise ValueError(f"Excel is missing required column(s): {aliases}; current columns: {list(df.columns)}")
    return None


def _clean_table_value(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _case_key(value) -> str:
    text = _clean_table_value(value)
    if not text:
        return ""
    return os.path.splitext(os.path.basename(text))[0].strip().lower()


def load_case_table(excel_path: str) -> pd.DataFrame:
    raw_df = pd.read_excel(excel_path)

    filename_col = _find_column(raw_df, ["filename"])
    ct_col = _find_column(raw_df, ["CT_value", "ct_value"])

    df = pd.DataFrame()
    df["filename"] = raw_df[filename_col].map(_clean_table_value)
    df["CT_value"] = pd.to_numeric(raw_df[ct_col], errors="coerce")
    df["filename_key"] = df["filename"].map(_case_key)

    df = df[(df["filename_key"] != "")].dropna(subset=["CT_value"]).reset_index(drop=True)
    return df


def match_case_row(df: pd.DataFrame, base_name: str):
    base_key = _case_key(base_name)
    if not base_key:
        return None

    exact_match = df[df["filename_key"] == base_key]
    if not exact_match.empty:
        return exact_match.iloc[0]

    fuzzy_match = df[
        df["filename_key"].map(lambda key: bool(key) and (key in base_key or base_key in key))
    ]
    if fuzzy_match.empty:
        return None

    fuzzy_match = fuzzy_match.sort_values(
        by="filename_key",
        key=lambda series: series.str.len(),
        ascending=False,
    )
    return fuzzy_match.iloc[0]


if __name__ == "__main__":
    print("Loading Excel Records ...")
    df = load_case_table(EXCEL_PATH)

    print(f"Loading model: {MODEL_PATH}")
    model = HSIVisualizationModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    results = []
    hdr_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".hdr")]

    for hdr_name in tqdm(hdr_files, desc="Processing cases"):
        base_name = os.path.splitext(hdr_name)[0]

        matched_row = match_case_row(df, base_name)
        if matched_row is None:
            continue

        ct_val = float(matched_row["CT_value"])
        case_filename = str(matched_row["filename"])

        hdr_path = os.path.join(DATA_FOLDER, hdr_name)
        spe_path = hdr_path.replace(".hdr", ".spe")

        mask_path = os.path.join(DATA_FOLDER, f"{base_name}_roi_mask.npy")
        if not os.path.exists(mask_path):
            mask_path = os.path.join(DATA_FOLDER, "mask.npy")

        if not os.path.exists(spe_path) or not os.path.exists(mask_path):
            continue

        res = get_prediction_map(hdr_path, spe_path, mask_path, model, stride=1)
        if res is None:
            continue

        pred_map, mask_arr = res

        valid_preds = pred_map[mask_arr]
        total_pixels = int(valid_preds.size)
        if total_pixels == 0:
            continue

        entry = {"filename": case_filename, "CT_value": ct_val}
        for t in THRESHOLDS:
            solid_ratio = float(np.sum(valid_preds > t)) / float(total_pixels)
            entry[f"T_{t:.2f}"] = solid_ratio

        results.append(entry)

    res_df = pd.DataFrame(results)
    print("\n--- Threshold Correlation Analysis Report ---")

    correlation_list = []
    if not res_df.empty:
        for t in THRESHOLDS:
            col_name = f"T_{t:.2f}"
            if col_name not in res_df.columns:
                continue

            r_val, _ = pearsonr(res_df["CT_value"], res_df[col_name])
            correlation_list.append((t, float(r_val)))

            mean_low = res_df[res_df["CT_value"] < -300][col_name].mean()
            mean_high = res_df[res_df["CT_value"] > 0][col_name].mean()
            print(
                f"Threshold {t:.2f}: correlation={r_val:.4f} | < -300 mean ratio={mean_low:.2%}, > 0 mean ratio={mean_high:.2%}"
            )

        if correlation_list:
            best_t, max_r = max(correlation_list, key=lambda x: x[1])
            print(f"\n[Conclusion] Best correlation threshold: T = {best_t:.2f}, correlation R = {max_r:.4f}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    res_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Detailed statistics saved to: {OUTPUT_PATH}")
