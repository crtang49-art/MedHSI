from pathlib import Path
import re

import matplotlib
import numpy as np
from matplotlib.path import Path as MatplotlibPath
from matplotlib.widgets import LassoSelector
from spectral import io

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_ROOT = PROJECT_ROOT / "dataset" / "raw_data"
OUTPUT_ROOT = PROJECT_ROOT / "dataset" / "mask"
LABELS = ("0", "1")


def normalize_band(band):
    """Scale one image band to the range [0, 1] for display."""
    band = band.astype(float)
    return (band - band.min()) / (band.max() - band.min() + 1e-8)


def get_default_bands(hdr_path):
    """Read ENVI default RGB bands or return a fallback band selection."""
    with hdr_path.open("r", encoding="utf-8") as file:
        content = file.read().lower()

    match = re.search(r"default bands\s*=\s*\{([^}]+)\}", content)
    if match:
        bands = [int(value.strip()) for value in match.group(1).split(",")]
        if len(bands) >= 3:
            return bands[:3]
    return [21, 71, 111]


def create_rgb(cube, hdr_path):
    """Create an RGB preview from a hyperspectral cube."""
    bands = get_default_bands(hdr_path)
    zero_based_bands = [band - 1 for band in bands]
    band_count = cube.shape[2]
    if any(index < 0 or index >= band_count for index in zero_based_bands):
        raise ValueError(
            f"Display bands {bands} are outside the valid range 1-{band_count}: "
            f"{hdr_path}"
        )

    return np.dstack(
        [normalize_band(cube[:, :, index]) for index in zero_based_bands]
    )


def draw_lasso_mask(rgb, image_name):
    """Interactively draw and confirm one lasso mask."""
    height, width, _ = rgb.shape
    figure, axes = plt.subplots()
    axes.imshow(rgb)
    axes.set_title(
        f"{image_name}\n"
        "Draw a lasso with the left mouse button. "
        "Press Enter to save, R to reset, or Esc to skip."
    )

    vertices = {"points": []}
    mask = np.zeros((height, width), dtype=bool)
    skipped = {"value": False}

    def on_select(points):
        vertices["points"] = points
        if len(points) <= 2:
            mask[:] = False
            return

        path = MatplotlibPath(points)
        rows, columns = np.mgrid[0:height, 0:width]
        pixel_centers = np.column_stack((columns.ravel(), rows.ravel()))
        mask[:] = path.contains_points(pixel_centers).reshape(height, width)
        figure.canvas.draw_idle()

    def on_key(event):
        if event.key in ("escape", "esc"):
            skipped["value"] = True
            plt.close(figure)
        elif event.key in ("enter", "return"):
            plt.close(figure)
        elif event.key == "r":
            vertices["points"] = []
            mask[:] = False
            figure.canvas.draw_idle()

    selector = LassoSelector(axes, on_select)
    figure.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    selector.disconnect_events()

    if skipped["value"] or len(vertices["points"]) <= 2:
        return None
    return mask


def process_file(hdr_path, output_dir):
    """Open one ENVI image, collect its lasso mask, and save it."""
    spe_path = hdr_path.with_suffix(".spe")
    if not spe_path.exists():
        print(f"Skipped (missing .spe file): {hdr_path}")
        return None

    image = io.envi.open(str(hdr_path), str(spe_path))
    cube = np.asarray(image.load())
    rgb = create_rgb(cube, hdr_path)
    mask = draw_lasso_mask(rgb, hdr_path.name)

    if mask is None:
        print(f"Skipped by user: {hdr_path}")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{hdr_path.stem}_roi_mask.npy"
    np.save(output_path, mask.astype(np.uint8))
    print(f"Saved mask: {output_path}")
    return output_path


def main():
    """Process all .hdr files in the label folders 0 and 1."""
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"Input directory does not exist: {INPUT_ROOT}")

    total_files = 0
    saved_files = 0

    for label in LABELS:
        input_dir = INPUT_ROOT / label
        output_dir = OUTPUT_ROOT / label
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_dir.exists():
            print(f"Label directory does not exist; skipping: {input_dir}")
            continue

        hdr_files = sorted(input_dir.rglob("*.hdr"))
        print(f"Label {label}: found {len(hdr_files)} .hdr file(s).")

        for hdr_path in hdr_files:
            total_files += 1
            if process_file(hdr_path, output_dir) is not None:
                saved_files += 1

    print(
        f"Finished. Processed {total_files} file(s) and saved "
        f"{saved_files} mask(s)."
    )


if __name__ == "__main__":
    main()
