import os
import re
import glob
import numpy as np
import spectral
import spectral.io.envi as envi
import torch
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import LassoSelector
from matplotlib.path import Path
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import tkinter as tk
from tkinter import filedialog, messagebox
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import gaussian_filter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from models import HSIVisualizationModel

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]  
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 10 

# -------- configurable defaults --------
TARGET_BAND_INDICES = [21, 20, 97, 98, 96]
PATCH_SIZE = 16
HALF_SIZE = PATCH_SIZE // 2
BATCH_SIZE = 1024
DEFAULT_STRIDE = 1
DEFAULT_T = 0.75

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "resnet_best_model.pth")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def _tk_init():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return root


def _pick_dir(title: str, initialdir: str | None = None) -> str | None:
    root = _tk_init()
    try:
        path = filedialog.askdirectory(
            title=title,
            initialdir=initialdir or os.path.expanduser("~"),
        )
        return path if path else None
    finally:
        root.destroy()


def _pick_file(title: str, filetypes, initialdir: str | None = None) -> str | None:
    root = _tk_init()
    try:
        path = filedialog.askopenfilename(
            title=title,
            filetypes=filetypes,
            initialdir=initialdir or os.path.expanduser("~"),
        )
        return path if path else None
    finally:
        root.destroy()


def _info(msg: str, title: str = "Info"):
    root = _tk_init()
    try:
        messagebox.showinfo(title, msg)
    finally:
        root.destroy()


def _error(msg: str, title: str = "Error"):
    root = _tk_init()
    try:
        messagebox.showerror(title, msg)
    finally:
        root.destroy()


def normalize_band(band: np.ndarray) -> np.ndarray:
    band = band.astype(np.float32)
    mn, mx = float(np.nanmin(band)), float(np.nanmax(band))
    return (band - mn) / (mx - mn + 1e-8)


def get_default_bands(hdr_path: str):
    try:
        with open(hdr_path, "r", encoding="utf-8") as f:
            content = f.read().lower()
        m = re.search(r"default bands\s*=\s*\{([^}]+)\}", content)
        if m:
            bands = [int(x.strip()) for x in m.group(1).split(",")]
            if len(bands) >= 3:
                return bands[:3]
    except Exception:
        pass
    return [21, 71, 111]  # Fallback default bands; adjust if the HDR metadata is unavailable.


def try_open_image(hdr_path: str, spe_path: str):
    try:
        return spectral.open_image(hdr_path)
    except Exception:
        return envi.open(hdr_path, spe_path)


def build_rgb_from_hsi(hdr_path: str, spe_path: str) -> np.ndarray:
    img_obj = try_open_image(hdr_path, spe_path)
    cube = np.asarray(img_obj.load())
    bands_1based = get_default_bands(hdr_path)
    b0, b1, b2 = [b - 1 for b in bands_1based]
    if cube.ndim != 3 or max(b0, b1, b2) >= cube.shape[2]:
        raise ValueError("Unable to build RGB from default bands.")

    rgb = np.dstack(
        [
            normalize_band(cube[:, :, b0]),
            normalize_band(cube[:, :, b1]),
            normalize_band(cube[:, :, b2]),
        ]
    )
    return np.clip(rgb, 0.0, 1.0)


def lasso_select_mask(rgb: np.ndarray):
    h, w, _ = rgb.shape
    fig, ax = plt.subplots()
    ax.imshow(rgb)
    ax.set_title("Draw ROI (Lasso): Left-click & drag; Enter to confirm; Esc to cancel")
    plt.axis("on")

    state = {"verts": None, "cancel": False}
    mask = np.zeros((h, w), dtype=bool)

    def onselect(verts):
        state["verts"] = verts
        if verts is None or len(verts) < 3:
            mask[:] = False
        else:
            path = Path(verts)
            yy, xx = np.mgrid[0:h, 0:w]
            pts = np.c_[xx.ravel(), yy.ravel()]
            mask[:] = path.contains_points(pts).reshape(h, w)
        fig.canvas.draw_idle()

    def onkey(event):
        if event.key in ("escape", "esc"):
            state["cancel"] = True
            plt.close(fig)
        elif event.key in ("enter", "return"):
            plt.close(fig)

    _selector = LassoSelector(ax, onselect)
    fig.canvas.mpl_connect("key_press_event", onkey)
    plt.show()

    if state["cancel"] or state["verts"] is None or np.count_nonzero(mask) == 0:
        return None, None
    return mask, state["verts"]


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
    r1 = max(0, r_center - half)
    r2 = min(h, r_center + half)
    c1 = max(0, c_center - half)
    c2 = min(w, c_center + half)
    if r1 < r2 and c1 < c2:
        heatmap[r1:r2, c1:c2] += float(score)
        count_map[r1:r2, c1:c2] += 1.0


def infer_scores_from_mask(
        hdr_path: str,
        spe_path: str,
        mask_bool: np.ndarray,
        model: torch.nn.Module,
        device: torch.device,
        stride: int = 1,
):
    img_obj = envi.open(hdr_path, spe_path)
    img = img_obj.read_bands(TARGET_BAND_INDICES)

    mean_val, std_val = float(np.mean(img)), float(np.std(img))
    img = (img - mean_val) / (std_val + 1e-8)

    img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
    _, h, w = img_tensor.shape

    heatmap = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    padded_img = F.pad(
        img_tensor,
        (HALF_SIZE, HALF_SIZE, HALF_SIZE, HALF_SIZE),
        mode="reflect",
    )

    rows, cols = np.where(mask_bool)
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
                r_i, c_i = int(r), int(c)
                patch = padded_img[:, r_i: r_i + PATCH_SIZE, c_i: c_i + PATCH_SIZE]
                patches.append(patch)

            batch_tensor = torch.stack(patches, dim=0).to(device)
            output = model(batch_tensor, training=False)
            scores = output[0] if isinstance(output, (tuple, list)) else output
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
    heatmap = gaussian_filter(heatmap, sigma=1.2)
    heatmap[~mask_bool] = 0.0
    return heatmap


def _bbox_from_mask(mask_bool: np.ndarray):
    yy, xx = np.where(mask_bool)
    if yy.size == 0:
        return None
    return int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1


def _expand_bbox(r1: int, r2: int, c1: int, c2: int, h: int, w: int, pad: float = 0.25):
    bh, bw = (r2 - r1), (c2 - c1)
    pr = int(round(bh * pad))
    pc = int(round(bw * pad))
    rr1 = max(0, r1 - pr)
    rr2 = min(h, r2 + pr)
    cc1 = max(0, c1 - pc)
    cc2 = min(w, c2 + pc)
    return rr1, rr2, cc1, cc2


def compute_ratio_over_threshold(heatmap: np.ndarray, mask_bool: np.ndarray, T: float) -> float:
    m = mask_bool.astype(bool)
    denom = int(np.count_nonzero(m))
    if denom == 0:
        return float("nan")
    numer = int(np.count_nonzero((heatmap > float(T)) & m))
    return numer / denom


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
    ax.tick_params(axis='both', direction='in', length=5, width=1.0, colors='black', top=True, right=True, labelsize=10)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color('black')


def _pair_hdr_spe_in_dir(folder: str):
    all_files = os.listdir(folder)
    hdrs = [f for f in all_files if f.lower().endswith('.hdr')]

    pairs = []
    for hdr_name in hdrs:
        base_name = os.path.splitext(hdr_name)[0]
        potential_spe = [f for f in all_files
                         if os.path.splitext(f)[0] == base_name
                         and f.lower().endswith('.spe')]

        if potential_spe:
            spe_path = os.path.join(folder, potential_spe[0])
            hdr_path = os.path.join(folder, hdr_name)
            pairs.append((hdr_path, spe_path))

    return pairs


def save_publication_figures(
        rgb: np.ndarray,
        mask_bool: np.ndarray,
        heatmap: np.ndarray,
        base_out_path: str,
        T: float = 0.75,
        grid_step: int = 50,
):
    h_full, w_full, _ = rgb.shape
    bbox = _bbox_from_mask(mask_bool)
    if bbox is None:
        return

    r1, r2, c1, c2 = bbox
    r1, r2, c1, c2 = _expand_bbox(r1, r2, c1, c2, h_full, w_full, pad=0.25)
    macro_aspect = w_full / h_full
    micro_h, micro_w = r2 - r1, c2 - c1
    micro_aspect = micro_w / micro_h

    micro_span = max(micro_w, micro_h)
    micro_adaptive_step = get_adaptive_grid_step(micro_span, target_ticks=6)

    ratio = compute_ratio_over_threshold(heatmap=heatmap, mask_bool=mask_bool, T=float(T))
    ratio_str = "N/A" if np.isnan(ratio) else f"{ratio:.2%}"

    base_height = 5.0

   
    fig_macro, ax_macro = plt.subplots(figsize=(base_height * macro_aspect, base_height), constrained_layout=True)
    ax_macro.imshow(rgb)
    ax_macro.contour(mask_bool.astype(np.float32), levels=[0.5], colors="yellow", linewidths=1.5)

    format_academic_axes(ax_macro, grid_step)

    macro_out = f"{base_out_path}_Macro"
    fig_macro.savefig(f"{macro_out}.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig_macro.savefig(f"{macro_out}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_macro)

    fig_micro, ax_micro = plt.subplots(figsize=(base_height * micro_aspect, base_height), constrained_layout=True)
    ax_micro.set_facecolor('white')

    hm_crop = heatmap[r1:r2, c1:c2].copy()
    mask_crop = mask_bool[r1:r2, c1:c2]

    hm_crop[~mask_crop] = np.nan

    im = ax_micro.imshow(
        hm_crop,
        cmap="jet",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        extent=(c1, c2, r2, r1),
    )

   
    format_academic_axes(ax_micro, micro_adaptive_step)
    ax_micro.grid(True, color='gray', linestyle='--', alpha=0.4, linewidth=0.6)


    divider = make_axes_locatable(ax_micro)
    cax = divider.append_axes("right", size="4%", pad=0.15)

    cbar = fig_micro.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=10, direction='in') 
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


def main():
    os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)

    in_dir = _pick_dir(title="Select the folder containing .hdr and .spe files")
    if not in_dir:
        return

    pairs = _pair_hdr_spe_in_dir(in_dir)
    if not pairs:
        _error("No matching same-name .hdr + .spe file pairs were found in the selected folder.")
        return

    out_dir = _pick_dir(
        title="Select the output folder",
        initialdir=DEFAULT_OUTPUT_DIR,
    )
    if not out_dir:
        return

    model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else None
    if model_path is None:
        _info("Please select the model weight file (.pth).")
        model_path = _pick_file(
            title="Select model weights (.pth)",
            filetypes=[("PyTorch weights", "*.pth"), ("All files", "*.*")],
        )
    else:
        use_default = True
        root = _tk_init()
        try:
            use_default = messagebox.askyesno(
                "Model weights",
                f"Default model detected:\n{model_path}\n\nUse this model?\nChoose No to select another file manually.",
            )
        finally:
            root.destroy()
        if not use_default:
            model_path = _pick_file(
                title="Select model weights (.pth)",
                filetypes=[("PyTorch weights", "*.pth"), ("All files", "*.*")],
                initialdir=os.path.dirname(model_path),
            )

    if not model_path or not os.path.exists(model_path):
        _error("No valid model weight file was selected.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(model_path, map_location=device, weights_only=False)
    model = HSIVisualizationModel().to(device)
    model.load_state_dict(state)
    print(f"Loading model on {device}: {model_path}")

    for hdr_path, spe_path in pairs:
        base = os.path.splitext(os.path.basename(hdr_path))[0]
        print(f"\nCase: {base}")

        rgb = build_rgb_from_hsi(hdr_path, spe_path)

        print("Please draw lasso...")
        mask_bool, _ = lasso_select_mask(rgb)
        if mask_bool is None:
            print("Skip (cancelled or empty mask).")
            continue

        print("Running inference...")
        heatmap = infer_scores_from_mask(
            hdr_path=hdr_path,
            spe_path=spe_path,
            mask_bool=mask_bool,
            model=model,
            device=device,
            stride=int(DEFAULT_STRIDE),
        )

        base_out_path = os.path.join(out_dir, base)
        print(f"Saving outputs to: {out_dir}")
        save_publication_figures(
            rgb=rgb,
            mask_bool=mask_bool,
            heatmap=heatmap,
            base_out_path=base_out_path,
            T=float(DEFAULT_T),
            grid_step=50,
        )

    _info(f"Done.\nOutput folder:\n{out_dir}")


if __name__ == "__main__":
    main()
