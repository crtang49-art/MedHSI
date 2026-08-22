import numpy as np
import pandas as pd


def normalize_by_file_and_label2(
    df: pd.DataFrame,
    id_col: str = "filename",
    label_col: str = "label",
    normal_label: int = 2,
    feature_prefix: str = "band_",
) -> pd.DataFrame:
    """
    Normalize a pixel-level table on a per-case basis using label=2 (normal lung) as the reference:

    For each filename:
      1. Extract pixels with label == 2 in that file and compute the column-wise mean across all band_* columns;
      2. Divide all band_* values in the same file by those means to obtain the new 300-dimensional features;
      3. Return a new DataFrame (non-band_* columns remain unchanged, and band_* columns are overwritten with normalized values).

    If a filename has no pixels with label == 2, skip that file and print a message.
    """

    df = df.copy()

    # Find all spectral feature columns: band_0, band_1, ..., band_299
    feature_cols = [c for c in df.columns if c.startswith(feature_prefix)]
    if not feature_cols:
        raise ValueError(f"No feature columns starting with '{feature_prefix}' were found. Please check the column names.")

    out_parts = []

    # Group by filename
    for fname, g in df.groupby(id_col):
        g = g.copy()

        # 1. Find the normal-lung pixels with label == 2 in this file
        mask_normal = (g[label_col] == normal_label)
        normal_pixels = g.loc[mask_normal, feature_cols]

        if normal_pixels.empty:
            print(f"[Warning] File {fname} has no pixels with label={normal_label}; skipping this file.")
            continue

        # 2. Compute the mean normal-lung spectrum for this case (column-wise mean -> 1 x 300)
        normal_mean = normal_pixels.mean(axis=0)
        denom = normal_mean.replace(0, np.finfo(float).eps)

        # 3. Divide all pixels in this file by the means to obtain the new features
        g.loc[:, feature_cols] = g[feature_cols].div(denom, axis=1)

        out_parts.append(g)

    if not out_parts:
        raise RuntimeError("No files contain pixels with label=2, so normalization cannot be completed.")

    df_out = pd.concat(out_parts, ignore_index=True)
    return df_out


