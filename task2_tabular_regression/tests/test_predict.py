from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from task2_tabular_regression import predict, train
from task2_tabular_regression.features import MODEL_PATH, PREDICTIONS_PATH


def test_predict(synthetic_df: pd.DataFrame) -> None:
    model = train.train_model(synthetic_df)
    shuffled = synthetic_df.sample(frac=1, random_state=1)
    pred = predict.predict(model, shuffled)
    assert pred.name == "target"
    assert pred.index.equals(shuffled.index)
    expected = shuffled["6"] ** 2 + shuffled["7"]
    assert np.allclose(pred, expected, atol=1e-6)


def test_main(synthetic_df: pd.DataFrame, tmp_path: Path) -> None:
    csv, model_path, out = (
        tmp_path / "t.csv",
        tmp_path / "m.joblib",
        tmp_path / "o" / "p.csv",
    )
    synthetic_df.to_csv(csv, index=False)
    train.main(["--data", str(csv), "--model-out", str(model_path)])
    predict.main(["--data", str(csv), "--model", str(model_path), "--out", str(out)])
    res = pd.read_csv(out)
    assert list(res.columns) == ["id", "target"]
    assert res["id"].tolist() == list(range(len(synthetic_df)))
    assert np.allclose(res["target"], synthetic_df["6"] ** 2 + synthetic_df["7"])


def test_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train"):
        predict.load_model(tmp_path / "none.joblib")


def test_committed_model_predicts(synthetic_df: pd.DataFrame) -> None:
    model = predict.load_model(MODEL_PATH)
    pred = predict.predict(model, synthetic_df)
    rmse = float(np.sqrt(np.mean((pred - synthetic_df["target"]) ** 2)))
    assert rmse < 1e-6


def test_committed_predictions() -> None:
    res = pd.read_csv(PREDICTIONS_PATH)
    assert list(res.columns) == ["id", "target"]
    assert res["id"].tolist() == list(range(10_000))
    assert np.isfinite(res["target"]).all()
    assert res["target"].between(0, 100).all()


def test_main_missing_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        predict.main(["--data", str(tmp_path / "none.csv")])
    assert exc.value.code == 1
    assert "error:" in capsys.readouterr().err


def test_predict_warns_out_of_range(synthetic_df: pd.DataFrame) -> None:
    model = train.train_model(synthetic_df)
    bad = synthetic_df.head(3).copy()
    bad["6"] = 11.0
    with pytest.warns(UserWarning, match="3 of 3 rows"):
        predict.predict(model, bad)


def test_load_model_wrong_object(tmp_path: Path) -> None:
    path = tmp_path / "wrong.joblib"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(TypeError, match="LinearRegression"):
        predict.load_model(path)


def test_load_model_wrong_features(tmp_path: Path) -> None:
    path = tmp_path / "other.joblib"
    joblib.dump(LinearRegression().fit(pd.DataFrame({"a": [0.0, 1.0]}), [0, 1]), path)
    with pytest.raises(TypeError, match="x6_squared"):
        predict.load_model(path)
