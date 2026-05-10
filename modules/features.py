from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import clean_horizontal, clean_typewell, impute_log_curve, robust_zscore

NUMERIC_INPUTS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]


def _safe_series(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(default, index=df.index, dtype="float64")


def _quantile(s: pd.Series, q: float) -> float:
    value = pd.to_numeric(s, errors="coerce").quantile(q)
    return float(value) if pd.notna(value) else np.nan


def typewell_summary(typewell_df: pd.DataFrame | None) -> dict[str, float]:
    """Summary statistics from the reference/typewell file."""
    if typewell_df is None or typewell_df.empty:
        return {
            "typewell_n_rows": 0.0,
            "typewell_tvt_min": np.nan,
            "typewell_tvt_max": np.nan,
            "typewell_tvt_range": np.nan,
            "typewell_gr_mean": np.nan,
            "typewell_gr_std": np.nan,
            "typewell_gr_p10": np.nan,
            "typewell_gr_p25": np.nan,
            "typewell_gr_p50": np.nan,
            "typewell_gr_p75": np.nan,
            "typewell_gr_p90": np.nan,
        }

    tw = clean_typewell(typewell_df)
    tvt = _safe_series(tw, "TVT")
    gr = _safe_series(tw, "GR")
    tvt_min = float(tvt.min()) if tvt.notna().any() else np.nan
    tvt_max = float(tvt.max()) if tvt.notna().any() else np.nan
    return {
        "typewell_n_rows": float(len(tw)),
        "typewell_tvt_min": tvt_min,
        "typewell_tvt_max": tvt_max,
        "typewell_tvt_range": float(tvt_max - tvt_min) if np.isfinite(tvt_max - tvt_min) else np.nan,
        "typewell_gr_mean": float(gr.mean()) if gr.notna().any() else np.nan,
        "typewell_gr_std": float(gr.std()) if gr.notna().any() else np.nan,
        "typewell_gr_p10": _quantile(gr, 0.10),
        "typewell_gr_p25": _quantile(gr, 0.25),
        "typewell_gr_p50": _quantile(gr, 0.50),
        "typewell_gr_p75": _quantile(gr, 0.75),
        "typewell_gr_p90": _quantile(gr, 0.90),
    }


def target_zone_from_typewell(
    typewell_df: pd.DataFrame | None,
    lower_q: float = 0.25,
    upper_q: float = 0.75,
) -> tuple[float, float]:
    """Estimate a favorable TVT zone from the typewell TVT distribution."""
    if typewell_df is None or typewell_df.empty or "TVT" not in typewell_df.columns:
        return (np.nan, np.nan)
    tvt = pd.to_numeric(typewell_df["TVT"], errors="coerce")
    return (float(tvt.quantile(lower_q)), float(tvt.quantile(upper_q)))


def build_features(
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame | None = None,
    use_future_tvt_input: bool = False,
) -> pd.DataFrame:
    """Create row-level features available in train and test.

    By default this is forward-only with respect to TVT_input anchors. Set
    use_future_tvt_input=True only if your interpretation allows offline use of
    all known TVT_input anchors in a well.
    """
    horizontal = clean_horizontal(horizontal_df)
    out = pd.DataFrame(index=horizontal.index)

    for column in NUMERIC_INPUTS:
        out[column] = _safe_series(horizontal, column)

    # Relative trajectory features.
    first = out.iloc[0]
    out["md_rel"] = out["MD"] - first["MD"]
    out["x_rel"] = out["X"] - first["X"]
    out["y_rel"] = out["Y"] - first["Y"]
    out["z_rel"] = out["Z"] - first["Z"]
    out["xy_distance"] = np.hypot(out["x_rel"], out["y_rel"])
    out["xyz_distance"] = np.sqrt(out["x_rel"] ** 2 + out["y_rel"] ** 2 + out["z_rel"] ** 2)

    d_md = out["MD"].diff().replace(0, np.nan)
    out["md_step"] = d_md
    out["dx_dmd"] = out["X"].diff().div(d_md).replace([np.inf, -np.inf], np.nan)
    out["dy_dmd"] = out["Y"].diff().div(d_md).replace([np.inf, -np.inf], np.nan)
    out["dz_dmd"] = out["Z"].diff().div(d_md).replace([np.inf, -np.inf], np.nan)
    out["trajectory_slope"] = out["dz_dmd"]
    out["trajectory_curvature"] = out["trajectory_slope"].diff()
    out["inclination_proxy"] = np.arctan2(np.hypot(out["dx_dmd"], out["dy_dmd"]), out["dz_dmd"].abs())
    out["azimuth_proxy"] = np.arctan2(out["dy_dmd"], out["dx_dmd"])
    out["azimuth_sin"] = np.sin(out["azimuth_proxy"])
    out["azimuth_cos"] = np.cos(out["azimuth_proxy"])

    # GR preprocessing and local log-shape features.
    gr = out["GR"]
    gr_filled = impute_log_curve(gr)
    out["gr_missing"] = gr.isna().astype(float)
    out["gr_filled"] = gr_filled
    out["gr_z_robust"] = robust_zscore(gr_filled)
    for window in [5, 15, 25, 75]:
        out[f"gr_roll_mean_{window}"] = gr_filled.rolling(window, min_periods=1).mean()
        out[f"gr_roll_std_{window}"] = gr_filled.rolling(window, min_periods=2).std()
    out["gr_gradient"] = gr_filled.diff()
    out["gr_abs_gradient"] = out["gr_gradient"].abs()
    out["gr_acceleration"] = out["gr_gradient"].diff()

    # TVT input anchors. Forward-only by default for a realistic drilling setup.
    tvt_input = out["TVT_input"]
    tvt_known = tvt_input.notna()
    out["tvt_known"] = tvt_known.astype(float)
    prev_anchor = tvt_input.ffill()
    prev_anchor_index = pd.Series(np.where(tvt_known, np.arange(len(out)), np.nan), index=out.index).ffill()
    out["has_previous_tvt_anchor"] = prev_anchor.notna().astype(float)
    out["tvt_anchor_prev"] = prev_anchor
    out["rows_since_tvt_anchor"] = np.arange(len(out)) - prev_anchor_index
    out["rows_since_tvt_anchor"] = out["rows_since_tvt_anchor"].fillna(len(out))
    out["md_since_tvt_anchor"] = out["MD"] - out["MD"].where(tvt_known).ffill()
    out["md_since_tvt_anchor"] = out["md_since_tvt_anchor"].fillna(out["md_rel"])

    if use_future_tvt_input:
        next_anchor = tvt_input.bfill()
        next_anchor_index = pd.Series(np.where(tvt_known, np.arange(len(out)), np.nan), index=out.index).bfill()
        out["tvt_anchor_next"] = next_anchor
        out["rows_until_tvt_anchor"] = next_anchor_index - np.arange(len(out))
        out["rows_until_tvt_anchor"] = out["rows_until_tvt_anchor"].fillna(len(out))
        out["tvt_anchor_nearest"] = out["tvt_anchor_prev"].where(
            out["rows_since_tvt_anchor"] <= out["rows_until_tvt_anchor"], out["tvt_anchor_next"]
        )
    else:
        out["tvt_anchor_nearest"] = out["tvt_anchor_prev"]

    for key, value in typewell_summary(typewell_df).items():
        out[key] = value

    typewell_std = out["typewell_gr_std"].replace(0, np.nan)
    out["gr_vs_typewell_mean"] = out["gr_filled"] - out["typewell_gr_mean"]
    out["gr_vs_typewell_z"] = out["gr_vs_typewell_mean"].div(typewell_std).replace([np.inf, -np.inf], np.nan)
    out["gr_above_typewell_p75"] = (out["gr_filled"] > out["typewell_gr_p75"]).astype(float)
    out["gr_below_typewell_p25"] = (out["gr_filled"] < out["typewell_gr_p25"]).astype(float)
    out["tvt_anchor_vs_typewell_min"] = out["tvt_anchor_nearest"] - out["typewell_tvt_min"]
    out["tvt_anchor_vs_typewell_max"] = out["tvt_anchor_nearest"] - out["typewell_tvt_max"]

    # Make explicit missing indicators for important anchor-derived features.
    for col in ["tvt_anchor_prev", "tvt_anchor_nearest", "md_since_tvt_anchor"]:
        out[f"{col}_missing"] = out[col].isna().astype(float)

    return out


def feature_columns(feature_df: pd.DataFrame) -> list[str]:
    """Numeric feature columns excluding identifiers and raw target when present."""
    drop_like = {"TVT"}
    columns = []
    for col in feature_df.select_dtypes(include=[np.number]).columns:
        if col not in drop_like:
            columns.append(col)
    return columns


def align_feature_columns(feature_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add missing columns and return them in training order."""
    out = feature_df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]
