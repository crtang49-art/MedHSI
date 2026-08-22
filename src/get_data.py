import os
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from spectral import io
from matplotlib.widgets import RectangleSelector

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw_data")
OUTPUT_CSV_PATH = os.path.join(PROJECT_ROOT, "outputs", "roi_pixels_all_bands.csv")


def choose_root_folder():
    """Return the fixed raw-data folder under the current project directory."""
    return RAW_DATA_DIR


def find_hdr_files(root_folder):
    """Recursively find all .hdr files under root_folder."""
    hdr_files = []
    for dirpath, _, filenames in os.walk(root_folder):
        for fname in filenames:
            if fname.lower().endswith(".hdr"):
                hdr_files.append(os.path.join(dirpath, fname))
    return hdr_files


def get_default_bands(hdr_path):
    """
    Parse the `default bands = {}` field from an .hdr file.
    Return a Python list such as [111, 71, 21] using 1-based indices.
    Return None if the field is missing or malformed.
    """
    try:
        with open(hdr_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read().lower()
    except Exception as e:
        print(f"Failed to read HDR file: {hdr_path}. Error: {e}")
        return None

    match = re.search(r"default bands\s*=\s*\{([^}]+)\}", content)
    if not match:
        return None

    try:
        bands = [int(x.strip()) for x in match.group(1).split(',') if x.strip()]
        return bands[:3] if len(bands) >= 3 else None
    except Exception as e:
        print(f"Failed to parse default bands from HDR file: {hdr_path}. Error: {e}")
        return None


def normalize_band(band):
    """Apply min-max normalization to [0, 1] for pseudo-color display only."""
    band = band.astype(float)
    return (band - band.min()) / (band.max() - band.min() + 1e-8)


def rect_ginput(rgb, title):
    """
    Select a rectangle interactively with RectangleSelector.
    Return (x1, y1, x2, y2), or None if skipped.
    """
    H, W, _ = rgb.shape
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    ax.set_title(f"{title}\nLeft-drag to draw a rectangle; Enter to confirm; Esc to skip")
    plt.axis("on")

    rect_box = {'x1': None, 'y1': None, 'x2': None, 'y2': None}
    skip = {'val': False}

    def onselect(eclick, erelease):
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        if None in (x1, x2, y1, y2):
            return

        x1, x2 = sorted([int(x1), int(x2)])
        y1, y2 = sorted([int(y1), int(y2)])

        x1 = max(0, min(W - 1, x1))
        x2 = max(0, min(W - 1, x2))
        y1 = max(0, min(H - 1, y1))
        y2 = max(0, min(H -  1, y2))

        rect_box['x1'], rect_box['y1'], rect_box['x2'], rect_box['y2'] = x1, y1, x2, y2
        print(f"Current rectangle: x={x1}-{x2}, y={y1}-{y2}")

    def onkey(event):
        if event.key in ('escape', 'esc'):
            skip['val'] = True
            plt.close(fig)
        elif event.key in ('enter', 'return'):
            plt.close(fig)

    RectangleSelector(
        ax, onselect,
        useblit=True,
        button=[1],
        minspanx=5, minspany=5,
        spancoords='pixels',
        interactive=True
    )

    fig.canvas.mpl_connect('key_press_event', onkey)
    plt.show()

    if skip['val'] or rect_box['x1'] is None:
        return None

    x1, y1, x2, y2 = rect_box['x1'], rect_box['y1'], rect_box['x2'], rect_box['y2']
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return x1, y1, x2, y2


def main():
    root_folder = choose_root_folder()
    if not os.path.isdir(root_folder):
        print(f"Raw data folder does not exist: {root_folder}")
        return

    hdr_files = find_hdr_files(root_folder)
    if not hdr_files:
        print("No .hdr files were found in the raw data folder.")
        return

    print(f"Found {len(hdr_files)} .hdr file(s).")
    all_records = []

    for hdr_path in hdr_files:
        print(f"\nProcessing file: {hdr_path}")

        base, _ = os.path.splitext(hdr_path)
        spe_path = base + ".spe"

        if not os.path.exists(spe_path):
            print(f"Matching .spe file not found: {spe_path}. Skipping.")
            continue

        try:
            img = io.envi.open(hdr_path, spe_path)
        except Exception as e:
            print(f"Failed to read {hdr_path}. Skipping. Error: {e}")
            continue

        cube = np.asarray(img.load())
        H, W, B = cube.shape
        print(f"Image shape: H={H}, W={W}, B={B} bands")

        default_bands = get_default_bands(hdr_path)
        if default_bands is None:
            default_bands = [B, B // 2, 1]

        b0 = max(0, min(B - 1, default_bands[0] - 1))
        b1 = max(0, min(B - 1, default_bands[1] - 1))
        b2 = max(0, min(B - 1, default_bands[2] - 1))

        rgb = np.dstack([
            normalize_band(cube[:, :, b0]),
            normalize_band(cube[:, :, b1]),
            normalize_band(cube[:, :, b2])
        ])

        filename_only = os.path.basename(hdr_path)
        rects = []

        rect_normal = rect_ginput(rgb, f"{filename_only} - Select normal lung region (label=2)")
        if rect_normal is not None:
            x1, y1, x2, y2 = rect_normal
            rects.append({"r0": int(np.floor(y1)), "r1": int(np.ceil(y2)),
                          "c0": int(np.floor(x1)), "c1": int(np.ceil(x2)), "label": 2})

        rect_center = rect_ginput(rgb, f"{filename_only} - Select solid component region (label=1)")
        if rect_center is not None:
            x1, y1, x2, y2 = rect_center
            rects.append({"r0": int(np.floor(y1)), "r1": int(np.ceil(y2)),
                          "c0": int(np.floor(x1)), "c1": int(np.ceil(x2)), "label": 1})

        rect_edge = rect_ginput(rgb, f"{filename_only} - Select ground-glass component region (label=0)")
        if rect_edge is not None:
            x1, y1, x2, y2 = rect_edge
            rects.append({"r0": int(np.floor(y1)), "r1": int(np.ceil(y2)),
                          "c0": int(np.floor(x1)), "c1": int(np.ceil(x2)), "label": 0})

        if not rects:
            print("No valid ROI was selected for this image. Skipping.")
            continue

        label_map = -1 * np.ones((H, W), dtype=np.int16)
        for rect in rects:
            r0, r1 = max(0, rect["r0"]), min(H, rect["r1"])
            c0, c1 = max(0, rect["c0"]), min(W, rect["c1"])
            if r1 <= r0 or c1 <= c0:
                continue
            label_map[r0:r1, c0:c1] = rect["label"]

        rows, cols = np.where(label_map != -1)
        for r, c in zip(rows, cols):
            label = int(label_map[r, c])
            spectrum = cube[r, c, :]

            record = {
                "filename": filename_only,
                "label": label,
                "row": int(r),
                "col": int(c),
            }
            for b in range(B):
                record[f"band_{b}"] = float(spectrum[b])
            all_records.append(record)

        print(f"Extracted {len(rects)} rectangular ROI(s) from this image. Total pixel count: {len(all_records)}")

    if not all_records:
        print("No pixels were annotated. Exiting.")
        return

    df = pd.DataFrame(all_records)
    out_path = OUTPUT_CSV_PATH
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved CSV: {out_path}")
    print(f"Total pixels: {len(df)}, band count: {len([c for c in df.columns if c.startswith('band_')])}")


if __name__ == "__main__":
    main()
