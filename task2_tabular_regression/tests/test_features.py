import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from task2_tabular_regression.features import (
    FEATURE_COLUMNS,
    build_features,
    check_ranges,
    load_csv,
)


def test_build_features_values() -> None:
    df = pd.DataFrame({"6": [-3.0, 2.0], "7": [0.5, 0.25]}, index=[10, 20])
    out = build_features(df)
    assert tuple(out.columns) == FEATURE_COLUMNS
    assert out["x6_squared"].tolist() == [9.0, 4.0]
    assert out["x7"].tolist() == [0.5, 0.25]
    assert out.index.tolist() == [10, 20]


def test_build_features_does_not_mutate(synthetic_df: pd.DataFrame) -> None:
    before = synthetic_df.copy()
    out = build_features(synthetic_df)
    pd.testing.assert_frame_equal(synthetic_df, before)
    assert list(out.columns) == list(FEATURE_COLUMNS)


def _with(col: str, values: list[Any]) -> pd.DataFrame:
    df = pd.DataFrame({"6": [1.0, 2.0], "7": [0.1, 0.2]})
    df[col] = values
    return df


@pytest.mark.parametrize(
    ("df", "error", "match"),
    [
        (pd.DataFrame({"7": [0.1]}), ValueError, r"missing columns: \['6'\]"),
        (_with("6", ["a", "b"]), ValueError, "'6'.*not numeric"),
        (_with("7", [np.nan, 0.2]), ValueError, "'7'.*1 NaN"),
        (_with("6", [np.inf, 1.0]), ValueError, "'6'.*1 NaN or infinite"),
        (pd.DataFrame({"6": [], "7": []}), ValueError, "no rows"),
        ([1, 2, 3], TypeError, "list"),
    ],
)
def test_build_features_errors(df: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        build_features(df)  # type: ignore[arg-type]


def test_load_csv(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    pd.DataFrame({"6": [1.0], "7": [2.0]}).to_csv(path, index=False)
    assert load_csv(path).shape == (1, 2)


def test_load_csv_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="task2_tabular_regression/data"):
        load_csv(tmp_path / "nope.csv")


@pytest.mark.parametrize(
    "row",
    [{"6": 11.0, "7": 0.5}, {"6": 2.0, "7": 1.5}, {"6": 1.5, "7": 0.5}],
)
def test_check_ranges_warns(row: dict[str, float]) -> None:
    df = pd.DataFrame([{"6": 3.0, "7": 0.1}, row])
    with pytest.warns(UserWarning, match="1 of 2 rows"):
        check_ranges(df)


def test_check_ranges_in_range(synthetic_df: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_ranges(synthetic_df)


def test_load_csv_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CSV not found"):
        load_csv(tmp_path)
