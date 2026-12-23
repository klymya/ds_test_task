from pathlib import Path

import joblib
import pandas as pd
import pytest

from task2_tabular_regression import train
from task2_tabular_regression.features import build_features


def test_train_model_recovers_formula(synthetic_df: pd.DataFrame) -> None:
    model = train.train_model(synthetic_df)
    assert model.coef_ == pytest.approx([1.0, 1.0], abs=1e-6)
    assert model.intercept_ == pytest.approx(0.0, abs=1e-6)


def test_cross_validate_rmse(synthetic_df: pd.DataFrame) -> None:
    scores = train.cross_validate_rmse(
        build_features(synthetic_df), synthetic_df["target"]
    )
    assert len(scores) == 5
    assert all(s < 1e-6 for s in scores)


def test_main(
    synthetic_df: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv, out = tmp_path / "train.csv", tmp_path / "m" / "model.joblib"
    synthetic_df.to_csv(csv, index=False)
    train.main(["--data", str(csv), "--model-out", str(out)])
    stdout = capsys.readouterr().out
    assert "CV RMSE" in stdout
    assert "x6_squared=1.000000" in stdout
    assert joblib.load(out).coef_.shape == (2,)


def test_missing_target(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="target"):
        train.train_model(synthetic_df.drop(columns="target"))


@pytest.mark.parametrize("bad", ["text", float("nan")])
def test_bad_target(synthetic_df: pd.DataFrame, bad: object) -> None:
    values = synthetic_df["target"].astype(object).tolist()
    values[0] = bad
    synthetic_df["target"] = values
    with pytest.raises(ValueError, match="target"):
        train.train_model(synthetic_df)


def test_main_missing_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        train.main(["--data", str(tmp_path / "none.csv")])
    assert exc.value.code == 1
    assert "task2_tabular_regression/data" in capsys.readouterr().err
