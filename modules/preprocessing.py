from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT_input", "TVT"]


def coerce_numeric_columns(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Convert expected numeric columns and replace inf with NaN."""
    out = df.copy()
    cols = columns if columns is not None else NUMERIC_COLUMNS
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def missing_value_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages by column."""
    total = len(df)
    table = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_pct": df.isna().mean() * 100 if total else 0.0,
            "dtype": df.dtypes.astype(str),
        }
    )
    return table.sort_values("missing_pct", ascending=False)


def impute_log_curve(series: pd.Series) -> pd.Series:
    """Interpolate a one-dimensional log curve without changing row count."""
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    filled = s.interpolate(method="linear", limit_direction="both").ffill().bfill()
    if filled.isna().all():
        return pd.Series(0.0, index=series.index)
    return filled.fillna(filled.median())


def robust_zscore(series: pd.Series) -> pd.Series:
    """Robust z-score based on median absolute deviation."""
    s = pd.to_numeric(series, errors="coerce")
    median = s.median()
    mad = (s - median).abs().median()
    if not np.isfinite(mad) or mad == 0:
        std = s.std()
        if not np.isfinite(std) or std == 0:
            return pd.Series(0.0, index=s.index)
        return (s - median) / std
    return 0.6745 * (s - median) / mad


def clip_outliers_iqr(series: pd.Series, factor: float = 3.0) -> pd.Series:
    """Winsorize extreme values using an IQR rule."""
    s = pd.to_numeric(series, errors="coerce")
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return s
    return s.clip(q1 - factor * iqr, q3 + factor * iqr)


def clean_horizontal(df: pd.DataFrame, clip_gr: bool = True) -> pd.DataFrame:
    """Clean horizontal well data while preserving original row order and row count."""
    out = coerce_numeric_columns(df)
    if "row_index" not in out.columns:
        out["row_index"] = np.arange(len(out), dtype=int)
    if "GR" in out.columns:
        out["GR_raw"] = out["GR"]
        if clip_gr:
            out["GR"] = clip_outliers_iqr(out["GR"], factor=4.0)
    return out


def clean_typewell(df: pd.DataFrame) -> pd.DataFrame:
    """Clean typewell/reference well data."""
    out = coerce_numeric_columns(df, columns=["TVT", "GR", "MD", "X", "Y", "Z"])
    if "GR" in out.columns:
        out["GR_raw"] = out["GR"]
        out["GR"] = clip_outliers_iqr(out["GR"], factor=4.0)
    return out


def target_bins(y: pd.Series, n_bins: int = 3) -> pd.Series:
    """Create stable ordinal bins for Naive Bayes risk classification."""
    values = pd.to_numeric(y, errors="coerce")
    labels = [f"tvt_bin_{i}" for i in range(n_bins)]
    try:
        return pd.qcut(values.rank(method="first"), q=n_bins, labels=labels).astype(str)
    except ValueError:
        return pd.Series("tvt_bin_0", index=y.index)
