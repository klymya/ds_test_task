"""Paths, input checks and features that ``train`` and ``predict`` share.

The EDA (``eda.ipynb``) found that ``target = x6**2 + x7`` exactly. So the model
needs only two features: the square of column ``6`` and column ``7``. Both
scripts use this module, so training and inference always use the same features.
"""

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS: tuple[str, ...] = ("6", "7")
FEATURE_COLUMNS: tuple[str, ...] = ("x6_squared", "x7")
TARGET = "target"
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
MODEL_PATH = PACKAGE_DIR / "model.joblib"
PREDICTIONS_PATH = PACKAGE_DIR / "predictions.csv"


def load_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Args:
        path: Location of the CSV file.

    Returns:
        The data in the file.

    Raises:
        FileNotFoundError: If ``path`` is not a file. The message tells the user
            where to put the task data.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {path}. The data is not in git. Copy train.csv and "
            "hidden_test.csv from the task materials into the folder "
            f"task2_tabular_regression/data/ ({DATA_DIR}). See the README."
        )
    return pd.read_csv(path)


def validate_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Make sure that ``df`` has the ``required`` columns, with finite numbers.

    Args:
        df: Data to check. Other columns are ignored.
        required: Names of the columns to check.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        ValueError: If ``df`` has no rows, or a required column is missing, is
            not numeric, or has NaN or infinite values.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")
    if len(df) == 0:
        raise ValueError("no rows")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    for col in required:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"column '{col}' is not numeric")
        bad = int((~np.isfinite(df[col].to_numpy(dtype=float))).sum())
        if bad:
            raise ValueError(f"column '{col}' has {bad} NaN or infinite values")


def check_ranges(df: pd.DataFrame) -> None:
    """Warn if some rows are outside the range where the formula was verified.

    The EDA verified ``target = x6**2 + x7`` only for ``x6**2`` a whole number
    from 0 to 99 and ``x7`` from 0 to 1. The model still predicts other rows,
    but those predictions extrapolate the formula.

    Args:
        df: Raw data. Call ``build_features`` first: this function does not
            check the columns again.

    Warns:
        UserWarning: If one or more rows are out of range. The message gives the
            number of rows. The warning points at the code that called
            ``predict``.
    """
    x6_sq = df["6"].to_numpy(dtype=float) ** 2
    bad_x6 = (x6_sq > 99 + 1e-6) | (np.abs(x6_sq - np.round(x6_sq)) > 1e-6)
    x7 = df["7"].to_numpy(dtype=float)
    bad_x7 = (x7 < 0) | (x7 > 1)
    n_bad = int((bad_x6 | bad_x7).sum())
    if n_bad:
        warnings.warn(
            f"{n_bad} of {len(df)} rows are outside the verified range "
            "(x6**2 a whole number in 0..99, x7 in [0, 1]); "
            "predictions there extrapolate the formula",
            UserWarning,
            stacklevel=3,
        )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Make the two model features, ``x6_squared`` and ``x7``.

    ``x6_squared`` is column ``6`` squared, and ``x7`` is column ``7`` with no
    change. The EDA explains this choice (notebook sections 6 and 7). The input
    does not change.

    Args:
        df: Raw data with at least the columns in ``RAW_COLUMNS``.

    Returns:
        A new DataFrame with the columns in ``FEATURE_COLUMNS`` and the same
        index as ``df``.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        ValueError: If a raw column is missing, is not numeric or is not finite.
    """
    validate_columns(df, RAW_COLUMNS)
    return pd.DataFrame(
        {"x6_squared": df["6"].astype(float) ** 2, "x7": df["7"].astype(float)},
        index=df.index,
    )
