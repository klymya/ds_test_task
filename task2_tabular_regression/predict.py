"""Predict ``target`` for new data with the model that ``train`` saved.

The script writes a CSV with the columns ``id`` and ``target``. ``id`` is the
0-based row position in the input file. Run it from the repo root::

    uv run python -m task2_tabular_regression.predict
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from task2_tabular_regression.features import (
    DATA_DIR,
    FEATURE_COLUMNS,
    MODEL_PATH,
    PREDICTIONS_PATH,
    TARGET,
    build_features,
    check_ranges,
    load_csv,
)


def load_model(path: Path) -> LinearRegression:
    """Load the model that ``train`` saved.

    Args:
        path: Location of the model file.

    Returns:
        The fitted model.

    Raises:
        FileNotFoundError: If ``path`` is not a file.
        TypeError: If the file does not contain a linear regression that was
            fitted on ``FEATURE_COLUMNS``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}. Run train first: "
            "uv run python -m task2_tabular_regression.train"
        )
    model = joblib.load(path)
    if (
        not isinstance(model, LinearRegression)
        or tuple(getattr(model, "feature_names_in_", ())) != FEATURE_COLUMNS
    ):
        raise TypeError(
            f"{path} is not a LinearRegression fitted on {list(FEATURE_COLUMNS)}. "
            "Run train again: uv run python -m task2_tabular_regression.train"
        )
    return model


def predict(model: LinearRegression, df: pd.DataFrame) -> pd.Series:
    """Predict the target for each row of ``df``.

    Args:
        model: Fitted model.
        df: Raw data with at least the columns in ``RAW_COLUMNS``.

    Returns:
        A Series named ``target``, with the same index and order as ``df``.

    Warns:
        UserWarning: If some rows are outside the range where the formula was
            verified.
    """
    features = build_features(df)
    check_ranges(df)
    return pd.Series(model.predict(features), index=df.index, name=TARGET)


def main(argv: Sequence[str] | None = None) -> None:
    """Load the data and the model, predict and write the CSV.

    Args:
        argv: Command-line arguments. If ``None``, use ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "hidden_test.csv",
        help="CSV with the raw columns to predict (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="model file that train saved (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PREDICTIONS_PATH,
        help="where to write the predictions CSV (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        df = load_csv(args.data)
        preds = predict(load_model(args.model), df)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    out = pd.DataFrame({"id": range(len(preds)), TARGET: preds.to_numpy()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} predictions to {args.out}")


if __name__ == "__main__":
    main()
