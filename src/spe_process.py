from pathlib import Path

import numpy as np
import spectral.io.envi as envi


# ================= Configuration =================
TARGET_BAND_INDICES = [21, 20, 97, 98, 96]
PATCH_SIZE = 16
STRIDE = 8
MASK_THRESHOLD = 0.7

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_ROOT = PROJECT_ROOT / "dataset" / "raw_data"
MASK_ROOT = PROJECT_ROOT / "dataset" / "mask"
DEST_ROOT = PROJECT_ROOT / "dataset" / "processed"
LABELS = ("0", "1")


def zscore_normalize(image):
    """Apply global z-score normalization to one hyperspectral image."""
    image = image.astype(np.float32)
    mean_value = np.mean(image)
    std_value = np.std(image)
    if std_value == 0:
        std_value = 1.0
    return (image - mean_value) / (std_value + 1e-8)


def find_mask_path(spe_path, label):
    """Find an image mask inside the corresponding mask label folder."""
    base_name = spe_path.stem
    mask_dir = MASK_ROOT / label
    if not mask_dir.exists():
        return None

    exact_candidates = (
        mask_dir / f"{base_name}_roi_mask.npy",
        mask_dir / f"{base_name}.npy",
    )
    for candidate in exact_candidates:
        if candidate.exists():
            return candidate

    # Recursive fallback supports optional subfolders under each label.
    for candidate in sorted(mask_dir.rglob("*.npy")):
        candidate_base = candidate.stem.removesuffix("_roi_mask")
        if candidate_base == base_name:
            return candidate
    return None


def process_file_to_patches(spe_path, hdr_path, label):
    """Extract valid image patches and save them in processed/<label>."""
    mask_path = find_mask_path(spe_path, label)
    if mask_path is None:
        print(
            f"  [!] Skipped {spe_path.name}: no matching mask was found in "
            f"{MASK_ROOT / label}"
        )
        return 0

    try:
        image_object = envi.open(str(hdr_path), str(spe_path))
        image = image_object.read_bands(TARGET_BAND_INDICES)
        image = zscore_normalize(image)

        mask = np.load(mask_path).squeeze().astype(bool)
        height, width, _ = image.shape
        if mask.shape != (height, width):
            raise ValueError(
                f"Image/mask shape mismatch: image={(height, width)}, "
                f"mask={mask.shape}, mask_path={mask_path}"
            )

        save_dir = DEST_ROOT / label
        save_dir.mkdir(parents=True, exist_ok=True)
        count = 0

        for y in range(0, height - PATCH_SIZE + 1, STRIDE):
            for x in range(0, width - PATCH_SIZE + 1, STRIDE):
                patch_mask = mask[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                if np.mean(patch_mask) <= MASK_THRESHOLD:
                    continue

                patch = image[y : y + PATCH_SIZE, x : x + PATCH_SIZE, :]
                if np.max(patch) == 0 and np.min(patch) == 0:
                    continue

                patch_name = f"{spe_path.stem}_y{y}_x{x}.npy"
                np.save(save_dir / patch_name, patch)
                count += 1

        return count
    except Exception as error:
        print(f"  [!] Processing {spe_path.name} failed: {error}")
        return 0


def run_pipeline():
    """Process raw images and masks from matching label folders."""
    if not RAW_DATA_ROOT.exists():
        print(f"[!] Raw-data directory not found: {RAW_DATA_ROOT}")
        return

    for label in LABELS:
        raw_dir = RAW_DATA_ROOT / label
        mask_dir = MASK_ROOT / label
        save_dir = DEST_ROOT / label
        save_dir.mkdir(parents=True, exist_ok=True)

        if not raw_dir.exists():
            print(f"[!] Raw-data label directory not found: {raw_dir}")
            continue
        if not mask_dir.exists():
            print(f"[!] Mask label directory not found: {mask_dir}")
            continue

        spe_files = sorted(raw_dir.rglob("*.spe"))
        print(f"\n>>> Label {label}: found {len(spe_files)} .spe file(s).")

        for spe_path in spe_files:
            hdr_path = spe_path.with_suffix(".hdr")
            if not hdr_path.exists():
                print(f"  [!] Skipped {spe_path.name}: matching .hdr file not found")
                continue

            saved_count = process_file_to_patches(spe_path, hdr_path, label)
            print(
                f"  -> {spe_path.name}: saved {saved_count} valid patch(es) "
                f"(mask ratio > {MASK_THRESHOLD})"
            )

    print(f"\nTask completed. Results saved to: {DEST_ROOT}")


if __name__ == "__main__":
    run_pipeline()
