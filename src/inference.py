import os
import re
import numpy as np
import spectral
import spectral.io.envi as envi
import torch
import matplotlib
import matplotlib.pyplot as plt
import torch.nn.functional as F
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from models import HSIVisualizationModel


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 10

# ================= Configuration =================
TARGET_BAND_INDICES = [21, 20, 97, 98, 96]
PATCH_SIZE = 16
HALF_SIZE = PATCH_SIZE // 2  
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1024

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)
PATCH_MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "resnet_best_model.pth")
DATA_FOLDER = os.path.join(PROJECT_ROOT, "inference_case")
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "outputs")

DISPLAY_T = 0.75 
# Run the "cutoff_CT.py" script and determine the threshold based on the actual situation.
HEATMAP_CMAP = "jet"
HEATMAP_VMIN = 0.0
HEATMAP_VMAX = 1.0

MASK_CONTOUR_COLOR = "yellow"
MASK_CONTOUR_LINEWIDTH = 1.5


def normalize_band(band: np.ndarray) -> np.ndarray:
    band = band.astype(np.float32)
    mn, mx = float(np.nanmin(band)), float(np.nanmax(band))
    return (band - mn) / (mx - mn + 1e-8)


def get_default_bands(hdr_path: str):
    with open(hdr_path, "r", encoding="utf-8") as f:
        content = f.read().lower()
    match = re.search(r"default bands\s*=\s*\{([^}]+)\}", content)
    if match:
        bands = [int(x.strip()) for x in match.group(1).split(",")]
        if len(bands) >= 3:
            return bands[:3]
    return [21, 71, 111]


def try_open_image(hdr_path: str, spe_path: str):
    try:
        return spectral.open_image(hdr_path)
    except Exception:
        return envi.open(hdr_path, spe_path)


def build_rgb_from_hsi(hdr_path: str, spe_path: str) -> np.ndarray | None:
    try:
        img_obj = try_open_image(hdr_path, spe_path)
        cube = img_obj.load()
        cube = np.asarray(cube)
    except Exception as e:
        print(f"Error loading cube for RGB: {e}")
        return None

    default_bands = get_default_bands(hdr_path)
    b0, b1, b2 = default_bands[0] - 1, default_bands[1] - 1, default_bands[2] - 1
    if cube.ndim != 3 or max(b0, b1, b2) >= cube.shape[2]:
        return None

    rgb = np.dstack([
        normalize_band(cube[:, :, b0]),
        normalize_band(cube[:, :, b1]),
        normalize_band(cube[:, :, b2]),
    ])
    return np.clip(rgb, 0.0, 1.0)


def overlay_mask_contour_on_rgb(ax, mask_bool: np.ndarray):
    if mask_bool is None or mask_bool.size == 0 or np.count_nonzero(mask_bool) == 0:
        return
    mask_f = mask_bool.astype(np.float32)
    ax.contour(mask_f, levels=[0.5], colors=MASK_CONTOUR_COLOR, linewidths=MASK_CONTOUR_LINEWIDTH)


def scatter_patch_scores_mean_centered(
        heatmap: np.ndarray,
        count_map: np.ndarray,
        r_center: int,
        c_center: int,
        score: float,
        patch_size: int,
) -> None:
   
    h, w = heatmap.shape
    half = patch_size // 2

    r1, r2 = max(0, r_center - half), min(h, r_center + half)
    c1, c2 = max(0, c_center - half), min(w, c_center + half)

    if r1 < r2 and c1 < c2:
        heatmap[r1:r2, c1:c2] += float(score)
        count_map[r1:r2, c1:c2] += 1.0


def infer_heatmap_batched(hdr_path: str, spe_path: str, mask_path: str, model, stride: int = 1):

    try:
        img_obj = try_open_image(hdr_path, spe_path)
        img = img_obj.read_bands(TARGET_BAND_INDICES)
    except Exception as e:
        print(f"Error loading image data: {e}")
        return None

    # Z-Score normalization
    mean_val, std_val = float(np.mean(img)), float(np.std(img))
    img = (img - mean_val) / (std_val + 1e-8)
    img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()

    try:
        mask = np.load(mask_path)
        if mask.ndim == 3: mask = mask.squeeze()
        mask = mask.astype(bool)
    except Exception as e:
        print(f"Error loading mask: {e}")
        return None

    _, h, w = img_tensor.shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    # reflect padding
    padded_img = F.pad(img_tensor, (HALF_SIZE, HALF_SIZE, HALF_SIZE, HALF_SIZE), mode="reflect")

    rows, cols = np.where(mask)
    if rows.size == 0: return None

    # Sample at the given step size
    coords = np.stack([rows, cols], axis=1).astype(np.int64)
    if stride > 1:
        coords = coords[::stride]

    dataset = TensorDataset(torch.from_numpy(coords))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model.eval()
    with torch.no_grad():
        for (b_coords,) in tqdm(loader, desc=f"Infer (stride={stride})", leave=False):
            b_coords_np = b_coords.numpy()
            patches = []
            for r, c in b_coords_np:
                patch = padded_img[:, r: r + PATCH_SIZE, c: c + PATCH_SIZE]
                patches.append(patch)

            batch_tensor = torch.stack(patches, dim=0).to(DEVICE)
            output = model(batch_tensor, training=False)
            scores = output[0] if isinstance(output, (tuple, list)) else output
            scores = scores.detach().cpu().numpy().reshape(-1)

            for (r, c), s in zip(b_coords_np, scores):
                scatter_patch_scores_mean_centered(
                    heatmap=heatmap, count_map=count_map,
                    r_center=int(r), c_center=int(c),
                    score=float(s), patch_size=PATCH_SIZE
                )

    heatmap = heatmap / np.maximum(count_map, 1e-8)
    heatmap[count_map == 0] = 0.0

    heatmap = gaussian_filter(heatmap, sigma=1.2)

    heatmap[~mask] = 0.0
    return heatmap


def compute_ratio_over_threshold(heatmap: np.ndarray, mask: np.ndarray, T: float) -> float:
    mask_bool = mask.astype(bool)
    denom = int(np.count_nonzero(mask_bool))
    if denom == 0: return float("nan")
    numer = int(np.count_nonzero((heatmap > T) & mask_bool))
    return numer / denom


def roi_bbox_from_mask(mask_bool: np.ndarray):
    yy, xx = np.where(mask_bool)
    if yy.size == 0:
        return None
    return int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1


def expand_bbox(r1: int, r2: int, c1: int, c2: int, h: int, w: int, pad: float = 0.25):
    bh, bw = (r2 - r1), (c2 - c1)
    pr = int(round(bh * pad))
    pc = int(round(bw * pad))
    rr1 = max(0, r1 - pr)
    rr2 = min(h, r2 + pr)
    cc1 = max(0, c1 - pc)
    cc2 = min(w, c2 + pc)
    return rr1, rr2, cc1, cc2


def get_adaptive_grid_step(pixel_span: int, target_ticks: int = 6) -> int:
    if pixel_span <= 0:
        return 10
    raw_step = pixel_span / target_ticks
    mag = 10 ** np.floor(np.log10(raw_step))
    val = raw_step / mag

    if val > 5:
        nice_step = 10 * mag
    elif val > 2:
        nice_step = 5 * mag
    elif val > 1:
        nice_step = 2 * mag
    else:
        nice_step = 1 * mag

    return max(10, int(nice_step))


def format_academic_axes(ax, step):
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.tick_params(axis="both", direction="in", length=5, width=1.0, colors="black", top=True, right=True,
                   labelsize=10)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("black")


def save_publication_figures(
        rgb: np.ndarray,
        mask_bool: np.ndarray,
        heatmap: np.ndarray,
        base_out_path: str,
        T: float = 0.75,
        grid_step: int = 50,
):
    h_full, w_full, _ = rgb.shape
    bbox = roi_bbox_from_mask(mask_bool)
    if bbox is None:
        return

    r1, r2, c1, c2 = bbox
    r1, r2, c1, c2 = expand_bbox(r1, r2, c1, c2, h_full, w_full, pad=0.25)

    macro_aspect = w_full / h_full
    micro_h, micro_w = r2 - r1, c2 - c1
    micro_aspect = micro_w / micro_h
    micro_adaptive_step = get_adaptive_grid_step(max(micro_w, micro_h), target_ticks=6)

    ratio = compute_ratio_over_threshold(heatmap=heatmap, mask=mask_bool, T=float(T))
    ratio_str = "N/A" if np.isnan(ratio) else f"{ratio:.2%}"

    base_height = 5.0

    fig_macro, ax_macro = plt.subplots(figsize=(base_height * macro_aspect, base_height), constrained_layout=True)
    ax_macro.imshow(rgb)
    ax_macro.contour(mask_bool.astype(np.float32), levels=[0.5], colors=MASK_CONTOUR_COLOR,
                     linewidths=MASK_CONTOUR_LINEWIDTH)
    format_academic_axes(ax_macro, grid_step)

    macro_out = f"{base_out_path}_Macro"
    fig_macro.savefig(f"{macro_out}.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig_macro.savefig(f"{macro_out}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_macro)

    fig_micro, ax_micro = plt.subplots(figsize=(base_height * micro_aspect, base_height), constrained_layout=True)
    ax_micro.set_facecolor("white")

    hm_crop = heatmap[r1:r2, c1:c2].copy()
    mask_crop = mask_bool[r1:r2, c1:c2]
    hm_crop[~mask_crop] = np.nan

    im = ax_micro.imshow(
        hm_crop,
        cmap=HEATMAP_CMAP,
        vmin=HEATMAP_VMIN,
        vmax=HEATMAP_VMAX,
        interpolation="nearest",
        extent=(c1, c2, r2, r1),
    )

    format_academic_axes(ax_micro, micro_adaptive_step)
    ax_micro.grid(True, color="gray", linestyle="--", alpha=0.4, linewidth=0.6)

    divider = make_axes_locatable(ax_micro)
    cax = divider.append_axes("right", size="4%", pad=0.15)

    cbar = fig_micro.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=10, direction="in")
    cbar.outline.set_linewidth(1.0)

    ax_micro.text(
        0.95, 0.05,
        f"Solid ratio = {ratio_str}",
        transform=ax_micro.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="white",
        bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", boxstyle="round,pad=0.4"),
        zorder=20,
    )

    micro_out = f"{base_out_path}_Micro"
    fig_micro.savefig(f"{micro_out}.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig_micro.savefig(f"{micro_out}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_micro)


if __name__ == "__main__":
    if not os.path.exists(PATCH_MODEL_PATH):
        raise FileNotFoundError(f"Model does not exist: {PATCH_MODEL_PATH}")

    print(f"Loading model to {DEVICE}...")
    model = HSIVisualizationModel().to(DEVICE)
    model.load_state_dict(torch.load(PATCH_MODEL_PATH, map_location=DEVICE, weights_only=False))

    data_folder = DATA_FOLDER
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    hdr_files = sorted([f for f in os.listdir(data_folder) if f.endswith(".hdr")])

    for hdr_file in hdr_files:
        base_name = os.path.splitext(hdr_file)[0]
        hdr_path = os.path.join(data_folder, hdr_file)
        spe_path = hdr_path.replace(".hdr", ".spe")
        mask_path = os.path.join(data_folder, f"{base_name}_roi_mask.npy")

        if not os.path.exists(spe_path) or not os.path.exists(mask_path):
            continue

        print(f"Processing: {base_name}")
        mask_arr = np.load(mask_path)
        if mask_arr.ndim == 3: mask_arr = mask_arr.squeeze()
        mask_bool_full = mask_arr.astype(bool)

        rgb_full = build_rgb_from_hsi(hdr_path, spe_path)
        if rgb_full is None: continue
        heatmap_full = infer_heatmap_batched(hdr_path, spe_path, mask_path, model, stride=1)
        if heatmap_full is None: continue

        base_out_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_refined_heatmap_T{DISPLAY_T}")
        save_publication_figures(
            rgb=rgb_full,
            mask_bool=mask_bool_full,
            heatmap=heatmap_full,
            base_out_path=base_out_path,
            T=DISPLAY_T,
            grid_step=50,
        )
        print(f"  -> Saved to: {base_out_path}_Macro/Micro .png/.pdf")
