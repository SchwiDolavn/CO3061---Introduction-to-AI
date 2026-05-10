from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COMPETITION_SLUG = "rogii-wellbore-geology-prediction"
HORIZONTAL_SUFFIX = "__horizontal_well.csv"
TYPEWELL_SUFFIX = "__typewell.csv"


def project_root() -> Path:
    """Return the repository root when this module is imported from notebooks."""
    return Path(__file__).resolve().parents[1]


def dataset_dir(root: str | Path | None = None) -> Path:
    root_path = Path(root) if root is not None else project_root()
    return root_path / "dataset"


def normalize_dataset_dir(data_dir: str | Path) -> Path:
    """Return the directory that contains train/ and test/.

    Kaggle archives sometimes unpack directly into dataset/, and sometimes into
    dataset/<competition-name>/. This helper makes the rest of the code robust.
    """
    data_path = Path(data_dir)
    if (data_path / "train").exists() and (data_path / "test").exists():
        return data_path
    if data_path.exists():
        for child in data_path.iterdir():
            if child.is_dir() and (child / "train").exists() and (child / "test").exists():
                return child
    return data_path


def split_dir(data_dir: str | Path, split: str) -> Path:
    path = normalize_dataset_dir(data_dir) / split
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split directory: {path}. Expected dataset/train and dataset/test."
        )
    return path


def list_wells(data_dir: str | Path, split: str = "train") -> list[str]:
    """List well hashes for a split based on horizontal well files."""
    path = split_dir(data_dir, split)
    return sorted(file.name.split("__")[0] for file in path.glob(f"*{HORIZONTAL_SUFFIX}"))


def horizontal_path(data_dir: str | Path, split: str, well: str) -> Path:
    return split_dir(data_dir, split) / f"{well}{HORIZONTAL_SUFFIX}"


def typewell_path(data_dir: str | Path, split: str, well: str) -> Path:
    return split_dir(data_dir, split) / f"{well}{TYPEWELL_SUFFIX}"


def read_horizontal(data_dir: str | Path, split: str, well: str) -> pd.DataFrame:
    df = pd.read_csv(horizontal_path(data_dir, split, well))
    df = df.copy()
    df["well"] = well
    if "row_index" not in df.columns:
        df["row_index"] = np.arange(len(df), dtype=int)
    return df


def read_typewell(data_dir: str | Path, split: str, well: str) -> pd.DataFrame:
    path = typewell_path(data_dir, split, well)
    if not path.exists():
        return pd.DataFrame({"well": []})
    df = pd.read_csv(path)
    df = df.copy()
    df["well"] = well
    return df


def prediction_mask(horizontal_df: pd.DataFrame) -> pd.Series:
    """Rows to predict are the rows where TVT_input is hidden.

    If TVT_input is absent, every row is treated as a prediction row.
    """
    if "TVT_input" not in horizontal_df.columns:
        return pd.Series(True, index=horizontal_df.index)
    return horizontal_df["TVT_input"].isna()


def make_submission_ids(horizontal_df: pd.DataFrame) -> pd.Series:
    if "well" not in horizontal_df.columns:
        raise ValueError("horizontal_df must include a 'well' column")
    row_index = horizontal_df["row_index"] if "row_index" in horizontal_df.columns else horizontal_df.index
    return horizontal_df["well"].astype(str) + "_" + row_index.astype(str)


def sample_training_wells(
    data_dir: str | Path,
    max_wells: int | None = 80,
    random_state: int = 42,
) -> list[str]:
    wells = list_wells(data_dir, "train")
    if max_wells is None or max_wells >= len(wells):
        return wells
    return pd.Series(wells).sample(max_wells, random_state=random_state).sort_values().tolist()


def has_competition_dataset(data_dir: str | Path) -> bool:
    try:
        return len(list_wells(data_dir, "train")) > 0 and len(list_wells(data_dir, "test")) > 0
    except FileNotFoundError:
        return False


def validate_dataset(data_dir: str | Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split in ["train", "test"]:
        try:
            path = split_dir(data_dir, split)
            horizontal = list(path.glob(f"*{HORIZONTAL_SUFFIX}"))
            typewell = list(path.glob(f"*{TYPEWELL_SUFFIX}"))
            rows.append(
                {
                    "split": split,
                    "exists": True,
                    "horizontal_files": len(horizontal),
                    "typewell_files": len(typewell),
                    "first_well": horizontal[0].name.split("__")[0] if horizontal else None,
                    "path": str(path),
                }
            )
        except FileNotFoundError as exc:
            rows.append(
                {
                    "split": split,
                    "exists": False,
                    "horizontal_files": 0,
                    "typewell_files": 0,
                    "first_well": None,
                    "path": str(normalize_dataset_dir(data_dir) / split),
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def try_download_kaggle_competition(
    data_dir: str | Path,
    competition_slug: str = COMPETITION_SLUG,
    force: bool = False,
) -> bool:
    """Try to download and unzip the competition data using Kaggle CLI.

    Returns True if a valid dataset is available afterward. It does not mount any
    personal cloud drive. Kaggle credentials must already be configured through
    environment variables or ~/.kaggle/kaggle.json.
    """
    data_path = Path(data_dir)
    if has_competition_dataset(data_path) and not force:
        return True

    data_path.mkdir(parents=True, exist_ok=True)

    has_env_credentials = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_file_credentials = (Path.home() / ".kaggle" / "kaggle.json").exists()
    if not (has_env_credentials or has_file_credentials):
        print("Kaggle credentials not found; skipping automatic Kaggle download.")
        return has_competition_dataset(data_path)

    try:
        import kaggle  # noqa: F401
    except Exception:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kaggle"], timeout=120)
        except Exception:
            return has_competition_dataset(data_path)

    zip_path = data_path / f"{competition_slug}.zip"
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "competitions",
        "download",
        "-c",
        competition_slug,
        "-p",
        str(data_path),
    ]
    if force:
        command.append("--force")
    try:
        subprocess.check_call(command, timeout=300)
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(data_path)
    except Exception:
        return has_competition_dataset(data_path)

    return has_competition_dataset(data_path)


def create_synthetic_dataset(
    data_dir: str | Path,
    n_train_wells: int = 8,
    n_test_wells: int = 2,
    n_rows: int = 700,
    random_state: int = 42,
) -> Path:
    """Create a small synthetic dataset with the same file layout.

    This is for testing the notebook end-to-end when Kaggle data is unavailable.
    Do not use synthetic results in the final report.
    """
    rng = np.random.default_rng(random_state)
    data_path = Path(data_dir)
    if data_path.exists():
        shutil.rmtree(data_path)
    (data_path / "train").mkdir(parents=True, exist_ok=True)
    (data_path / "test").mkdir(parents=True, exist_ok=True)

    submission_rows: list[pd.DataFrame] = []

    def make_well(split: str, well_id: str, phase: float, drift: float) -> None:
        md = np.linspace(0, 5000, n_rows)
        x = np.cumsum(rng.normal(4.0, 0.35, n_rows))
        y = np.cumsum(rng.normal(0.8, 0.25, n_rows))
        z = -0.08 * md + 18 * np.sin(md / 900 + phase) + rng.normal(0, 1.5, n_rows)
        tvt = 950 + 0.055 * md + 30 * np.sin(md / 650 + phase) + drift + rng.normal(0, 4.0, n_rows)
        gr = 75 + 18 * np.sin(tvt / 80 + phase) + 0.015 * md + rng.normal(0, 5.0, n_rows)
        missing_gr = rng.random(n_rows) < 0.04
        gr[missing_gr] = np.nan
        tvt_input = tvt.copy()
        hidden = (np.arange(n_rows) % 7 != 0) | (rng.random(n_rows) < 0.10)
        tvt_input[hidden] = np.nan
        horizontal = pd.DataFrame(
            {
                "MD": md,
                "X": x,
                "Y": y,
                "Z": z,
                "GR": gr,
                "TVT_input": tvt_input,
            }
        )
        if split == "train":
            horizontal["TVT"] = tvt
        horizontal.to_csv(data_path / split / f"{well_id}{HORIZONTAL_SUFFIX}", index=False)

        type_tvt = np.linspace(np.nanmin(tvt) - 30, np.nanmax(tvt) + 30, 350)
        type_gr = 72 + 20 * np.sin(type_tvt / 85 + phase) + rng.normal(0, 4.5, len(type_tvt))
        geology = np.where(type_gr > np.quantile(type_gr, 0.7), "shale", "sand")
        typewell = pd.DataFrame({"TVT": type_tvt, "GR": type_gr, "Geology": geology})
        typewell.to_csv(data_path / split / f"{well_id}{TYPEWELL_SUFFIX}", index=False)

        if split == "test":
            mask = pd.isna(tvt_input)
            ids = pd.Series(well_id + "_" + pd.Series(np.arange(n_rows)).astype(str))
            submission_rows.append(pd.DataFrame({"id": ids[mask].to_numpy(), "tvt": 0.0}))

    for i in range(n_train_wells):
        make_well("train", f"synthetic_train_{i:02d}", phase=float(i) / 3, drift=float(i * 3))
    for i in range(n_test_wells):
        make_well("test", f"synthetic_test_{i:02d}", phase=float(i) / 2 + 1.5, drift=float(i * 4))

    if submission_rows:
        pd.concat(submission_rows, ignore_index=True).to_csv(data_path / "sample_submission.csv", index=False)
    return data_path
