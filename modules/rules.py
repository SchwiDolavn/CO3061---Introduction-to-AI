from __future__ import annotations

import numpy as np
import pandas as pd


def uncertainty_score(features: pd.DataFrame) -> pd.Series:
    """Rule-based uncertainty score in [0, 1]."""
    gr_missing = features.get("gr_missing", pd.Series(1.0, index=features.index)).fillna(1.0)
    rows = features.get("rows_since_tvt_anchor", pd.Series(0.0, index=features.index)).fillna(0.0)
    rows_scaled = rows / max(float(rows.max()), 1.0)
    gr_z = features.get("gr_vs_typewell_z", pd.Series(0.0, index=features.index)).abs().fillna(0.0)
    high_gradient = features.get("gr_abs_gradient", pd.Series(0.0, index=features.index)).abs().fillna(0.0)
    high_gradient_scaled = high_gradient / max(float(high_gradient.quantile(0.95)), 1.0)
    score = 0.35 * gr_missing + 0.30 * rows_scaled + 0.20 * np.clip(gr_z / 3.0, 0, 1) + 0.15 * np.clip(high_gradient_scaled, 0, 1)
    return pd.Series(np.clip(score, 0, 1), index=features.index)


def risk_level(score: float) -> str:
    if score >= 0.66:
        return "HIGH"
    if score >= 0.33:
        return "MEDIUM"
    return "LOW"


def geological_rule(row: pd.Series) -> str:
    """IF-THEN geological knowledge used for explainability."""
    if float(row.get("gr_missing", 0.0)) >= 1.0:
        return "IF GR is missing THEN measurement confidence is lower"
    if float(row.get("rows_since_tvt_anchor", 0.0)) > 1000:
        return "IF far from known TVT_input anchor THEN uncertainty increases"
    if float(row.get("gr_above_typewell_p75", 0.0)) >= 1.0:
        return "IF GR is above typewell P75 THEN possible shale/clay-rich interval"
    if float(row.get("gr_below_typewell_p25", 0.0)) >= 1.0:
        return "IF GR is below typewell P25 THEN possible cleaner sand interval"
    if abs(float(row.get("gr_vs_typewell_z", 0.0))) > 2.0:
        return "IF GR differs strongly from typewell mean THEN local geology may be changing"
    return "IF logs and anchors are stable THEN continue normal interpretation"


def steering_decision(pred_tvt: float, target_low: float, target_high: float, uncertainty: float = 0.0) -> str:
    """Convert prediction and target zone into a simple drilling decision."""
    if not np.isfinite(pred_tvt) or not np.isfinite(target_low) or not np.isfinite(target_high):
        return "INSPECT: insufficient target-zone information"
    if uncertainty >= 0.75:
        return "SLOW_DOWN_AND_CHECK: high model uncertainty"
    if pred_tvt < target_low:
        return "STEER_DOWN: predicted TVT is above/shallower than target zone"
    if pred_tvt > target_high:
        return "STEER_UP: predicted TVT is below/deeper than target zone"
    return "HOLD: predicted TVT is inside target zone"


def apply_knowledge_rules(
    features: pd.DataFrame,
    pred_tvt: pd.Series | np.ndarray | None = None,
    target_low: float | None = None,
    target_high: float | None = None,
) -> pd.DataFrame:
    """Return rule, uncertainty, risk level, and steering recommendation."""
    out = pd.DataFrame(index=features.index)
    out["uncertainty"] = uncertainty_score(features)
    out["risk_level"] = out["uncertainty"].map(risk_level)
    out["rule_explanation"] = features.apply(geological_rule, axis=1)
    if pred_tvt is not None and target_low is not None and target_high is not None:
        pred = pd.Series(pred_tvt, index=features.index)
        out["pred_tvt"] = pred
        out["steering_decision"] = [
            steering_decision(p, float(target_low), float(target_high), u)
            for p, u in zip(pred.to_numpy(), out["uncertainty"].to_numpy())
        ]
    return out
