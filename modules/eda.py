from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_utils import list_wells, prediction_mask, read_horizontal, read_typewell
from .features import build_features, feature_columns
from .preprocessing import missing_value_table


def well_overview(data_dir: str | Path, max_wells_per_split: int | None = None) -> pd.DataFrame:
    """Return one summary row per well for train/test."""
    rows: list[dict[str, object]] = []
    for split in ["train", "test"]:
        wells = list_wells(data_dir, split)
        if max_wells_per_split is not None:
            wells = wells[:max_wells_per_split]
        for well in wells:
            horizontal = read_horizontal(data_dir, split, well)
            row = {
                "split": split,
                "well": well,
                "rows": len(horizontal),
                "prediction_rows": int(prediction_mask(horizontal).sum()),
                "gr_missing": int(horizontal["GR"].isna().sum()) if "GR" in horizontal.columns else np.nan,
                "gr_missing_pct": float(horizontal["GR"].isna().mean() * 100) if "GR" in horizontal.columns else np.nan,
                "tvt_input_missing": int(horizontal["TVT_input"].isna().sum()) if "TVT_input" in horizontal.columns else np.nan,
                "has_target": "TVT" in horizontal.columns,
            }
            if "TVT" in horizontal.columns:
                row["tvt_min"] = float(pd.to_numeric(horizontal["TVT"], errors="coerce").min())
                row["tvt_max"] = float(pd.to_numeric(horizontal["TVT"], errors="coerce").max())
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_overview(overview: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [c for c in overview.select_dtypes(include=[np.number]).columns if c != "has_target"]
    return overview.groupby("split")[numeric_cols].agg(["count", "min", "median", "max", "mean", "sum"])


def column_missingness_for_sample(data_dir: str | Path, split: str, well: str) -> pd.DataFrame:
    horizontal = read_horizontal(data_dir, split, well)
    typewell = read_typewell(data_dir, split, well)
    h_missing = missing_value_table(horizontal).reset_index().rename(columns={"index": "column"})
    h_missing.insert(0, "table", "horizontal")
    t_missing = missing_value_table(typewell).reset_index().rename(columns={"index": "column"})
    t_missing.insert(0, "table", "typewell")
    return pd.concat([h_missing, t_missing], ignore_index=True)


def plot_sample_well(horizontal: pd.DataFrame, title: str = "Sample well") -> None:
    """Plot GR, known/prediction target mask, and TVT when available."""
    md = pd.to_numeric(horizontal["MD"], errors="coerce") if "MD" in horizontal.columns else pd.Series(range(len(horizontal)))

    plt.figure(figsize=(10, 4))
    if "GR" in horizontal.columns:
        plt.plot(md, pd.to_numeric(horizontal["GR"], errors="coerce"), label="GR")
    if "TVT_input" in horizontal.columns:
        plt.scatter(md, pd.to_numeric(horizontal["TVT_input"], errors="coerce"), s=8, label="Known TVT_input")
    if "TVT" in horizontal.columns:
        plt.plot(md, pd.to_numeric(horizontal["TVT"], errors="coerce"), label="Target TVT")
    plt.xlabel("Measured Depth (MD)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_target_distribution(data_dir: str | Path, wells: list[str]) -> None:
    targets: list[pd.Series] = []
    for well in wells:
        horizontal = read_horizontal(data_dir, "train", well)
        if "TVT" in horizontal.columns:
            targets.append(pd.to_numeric(horizontal["TVT"], errors="coerce"))
    if not targets:
        print("No target column found.")
        return
    y = pd.concat(targets, ignore_index=True).dropna()
    plt.figure(figsize=(8, 4))
    plt.hist(y, bins=50)
    plt.xlabel("TVT")
    plt.ylabel("Rows")
    plt.title("Target TVT distribution")
    plt.grid(True, alpha=0.3)
    plt.show()


def feature_target_correlation(data_dir: str | Path, wells: list[str], max_features: int = 20) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for well in wells:
        horizontal = read_horizontal(data_dir, "train", well)
        if "TVT" not in horizontal.columns:
            continue
        typewell = read_typewell(data_dir, "train", well)
        feats = build_features(horizontal, typewell)
        columns = feature_columns(feats)
        tmp = feats[columns].copy()
        tmp["TVT"] = pd.to_numeric(horizontal["TVT"], errors="coerce")
        frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=["feature", "corr_with_tvt"])
    df = pd.concat(frames, ignore_index=True)
    corr = df.corr(numeric_only=True)["TVT"].drop("TVT", errors="ignore").dropna()
    result = corr.abs().sort_values(ascending=False).head(max_features).to_frame("abs_corr_with_tvt")
    result["corr_with_tvt"] = corr.loc[result.index]
    return result.reset_index().rename(columns={"index": "feature"})


def plot_feature_correlation_table(corr_table: pd.DataFrame) -> None:
    if corr_table.empty:
        print("Correlation table is empty.")
        return
    values = corr_table["corr_with_tvt"].to_numpy()
    labels = corr_table["feature"].to_list()
    plt.figure(figsize=(8, max(4, 0.3 * len(labels))))
    plt.barh(labels, values)
    plt.xlabel("Correlation with TVT")
    plt.title("Top feature correlations")
    plt.gca().invert_yaxis()
    plt.grid(True, axis="x", alpha=0.3)
    plt.show()
