from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from .data_utils import (
    list_wells,
    make_submission_ids,
    prediction_mask,
    read_horizontal,
    read_typewell,
    sample_training_wells,
)
from .features import align_feature_columns, build_features, feature_columns
from .preprocessing import target_bins


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_regressor(name: str = "decision_tree", random_state: int = 42) -> Pipeline:
    """Create a regression pipeline. Decision Tree is kept for course compliance."""
    name = name.lower()
    if name == "decision_tree":
        estimator = DecisionTreeRegressor(
            max_depth=14,
            min_samples_leaf=40,
            random_state=random_state,
        )
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=120,
            max_depth=None,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=random_state,
        )
    elif name == "extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=None,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state,
        )
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown regressor: {name}")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    )


def load_training_matrix(
    data_dir: str | Path,
    wells: list[str],
    use_future_tvt_input: bool = False,
) -> tuple[pd.DataFrame, pd.Series, list[str], pd.Series]:
    """Build X/y matrices from a list of training wells."""
    frames: list[pd.DataFrame] = []
    targets: list[pd.Series] = []
    well_ids: list[pd.Series] = []

    for well in wells:
        horizontal = read_horizontal(data_dir, "train", well)
        if "TVT" not in horizontal.columns:
            continue
        typewell = read_typewell(data_dir, "train", well)
        feats_all = build_features(horizontal, typewell, use_future_tvt_input=use_future_tvt_input)
        target = pd.to_numeric(horizontal["TVT"], errors="coerce")
        mask = target.notna()
        feats = feats_all.loc[mask].copy()
        frames.append(feats)
        targets.append(target.loc[mask])
        well_ids.append(pd.Series(well, index=feats.index))

    if not frames:
        raise ValueError("No training rows found. Check dataset/train and TVT column.")

    x = pd.concat(frames, ignore_index=True)
    y = pd.concat(targets, ignore_index=True)
    groups = pd.concat(well_ids, ignore_index=True)
    columns = feature_columns(x)
    return x[columns], y, columns, groups


def train_validation_split(
    wells: list[str],
    validation_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[list[str], list[str]]:
    """Split by well, not by row, to reduce leakage across the same well."""
    if len(wells) < 2:
        return wells, wells
    rng = np.random.default_rng(random_state)
    wells_array = np.array(wells)
    rng.shuffle(wells_array)
    n_valid = max(1, int(round(len(wells_array) * validation_fraction)))
    valid = sorted(wells_array[:n_valid].tolist())
    train = sorted(wells_array[n_valid:].tolist())
    if not train:
        train = valid
    return train, valid


def compare_regressors(
    data_dir: str | Path,
    model_names: list[str] | None = None,
    max_wells: int | None = 80,
    validation_fraction: float = 0.2,
    random_state: int = 42,
    use_future_tvt_input: bool = False,
) -> tuple[pd.DataFrame, dict[str, Pipeline], list[str]]:
    """Train/evaluate several regressors on a well-based holdout split."""
    if model_names is None:
        model_names = ["decision_tree", "extra_trees", "random_forest"]
    wells = sample_training_wells(data_dir, max_wells=max_wells, random_state=random_state)
    train_wells, valid_wells = train_validation_split(wells, validation_fraction, random_state=random_state)

    x_train, y_train, columns, _ = load_training_matrix(data_dir, train_wells, use_future_tvt_input=use_future_tvt_input)
    x_valid, y_valid, _, _ = load_training_matrix(data_dir, valid_wells, use_future_tvt_input=use_future_tvt_input)
    x_valid = align_feature_columns(x_valid, columns)

    rows: list[dict[str, float | str]] = []
    fitted: dict[str, Pipeline] = {}
    for name in model_names:
        model = make_regressor(name, random_state=random_state)
        model.fit(x_train[columns], y_train)
        pred_valid = model.predict(x_valid[columns])
        pred_train = model.predict(x_train[columns])
        rows.append(
            {
                "model": name,
                "train_rmse": rmse(y_train, pred_train),
                "valid_rmse": rmse(y_valid, pred_valid),
                "train_wells": len(train_wells),
                "valid_wells": len(valid_wells),
                "train_rows": len(x_train),
                "valid_rows": len(x_valid),
            }
        )
        fitted[name] = model

    return pd.DataFrame(rows).sort_values("valid_rmse"), fitted, columns


def train_final_regressor(
    data_dir: str | Path,
    model_name: str = "extra_trees",
    max_wells: int | None = None,
    random_state: int = 42,
    use_future_tvt_input: bool = False,
) -> tuple[Pipeline, list[str]]:
    wells = sample_training_wells(data_dir, max_wells=max_wells, random_state=random_state)
    x_train, y_train, columns, _ = load_training_matrix(data_dir, wells, use_future_tvt_input=use_future_tvt_input)
    model = make_regressor(model_name, random_state=random_state)
    model.fit(x_train[columns], y_train)
    return model, columns


def make_bayes_classifier() -> Pipeline:
    """Naive Bayes classifier for the uncertainty/risk component."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GaussianNB()),
        ]
    )


def train_bayes_risk_classifier(
    data_dir: str | Path,
    wells: list[str],
    feature_cols: list[str] | None = None,
    validation_fraction: float = 0.2,
    random_state: int = 42,
    use_future_tvt_input: bool = False,
) -> tuple[Pipeline, pd.DataFrame, list[str], np.ndarray]:
    """Train Gaussian Naive Bayes to classify TVT into shallow/mid/deep risk bins."""
    train_wells, valid_wells = train_validation_split(wells, validation_fraction, random_state=random_state)
    x_train, y_train, columns, _ = load_training_matrix(data_dir, train_wells, use_future_tvt_input=use_future_tvt_input)
    x_valid, y_valid, _, _ = load_training_matrix(data_dir, valid_wells, use_future_tvt_input=use_future_tvt_input)
    if feature_cols is not None:
        columns = [c for c in feature_cols if c in x_train.columns]
    x_valid = align_feature_columns(x_valid, columns)

    y_train_class = target_bins(y_train, n_bins=3)
    y_valid_class = target_bins(y_valid, n_bins=3)
    model = make_bayes_classifier()
    model.fit(x_train[columns], y_train_class)
    pred = model.predict(x_valid[columns])
    labels = sorted(pd.unique(pd.concat([y_train_class, y_valid_class], ignore_index=True)))
    metrics = pd.DataFrame(
        [
            {
                "bayes_valid_accuracy": accuracy_score(y_valid_class, pred),
                "train_wells": len(train_wells),
                "valid_wells": len(valid_wells),
                "train_rows": len(x_train),
                "valid_rows": len(x_valid),
            }
        ]
    )
    cm = confusion_matrix(y_valid_class, pred, labels=labels)
    return model, metrics, labels, cm


def predict_split(
    model: Pipeline,
    feature_cols: list[str],
    data_dir: str | Path,
    split: str = "test",
    use_future_tvt_input: bool = False,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    for well in list_wells(data_dir, split):
        horizontal = read_horizontal(data_dir, split, well)
        typewell = read_typewell(data_dir, split, well)
        mask = prediction_mask(horizontal)
        feats = build_features(horizontal, typewell, use_future_tvt_input=use_future_tvt_input)
        x = align_feature_columns(feats, feature_cols)
        pred = model.predict(x)
        well_submission = pd.DataFrame(
            {
                "id": make_submission_ids(horizontal.loc[mask]),
                "tvt": pred[mask.to_numpy()],
            }
        )
        rows.append(well_submission)

    if not rows:
        return pd.DataFrame(columns=["id", "tvt"])
    return pd.concat(rows, ignore_index=True)


def write_submission(submission: pd.DataFrame, output_path: str | Path = "submission.csv") -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission[["id", "tvt"]].to_csv(output, index=False)
    return output


def feature_importance_table(model: Pipeline, feature_cols: list[str], top_n: int = 30) -> pd.DataFrame:
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    importance = getattr(estimator, "feature_importances_")
    table = pd.DataFrame({"feature": feature_cols, "importance": importance})
    return table.sort_values("importance", ascending=False).head(top_n)
