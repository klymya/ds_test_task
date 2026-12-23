"""Train the Task 2 model: a linear regression on ``x6**2`` and ``x7``.

The script measures the 5-fold CV RMSE, fits the model on all rows and saves
it. Run it from the repo root::

    uv run python -m task2_tabular_regression.train
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

from task2_tabular_regression.features import (
    DATA_DIR,
    FEATURE_COLUMNS,
    MODEL_PATH,
    TARGET,
    build_features,
    load_csv,
    validate_columns,
)


def fit_model(x: pd.DataFrame, y: pd.Series) -> LinearRegression:
    """Fit the model on features that ``build_features`` made.

    This is the only place that defines the model, so cross-validation and the
    final fit always use the same model.

    Args:
        x: Features.
        y: Target values, in the same order as ``x``.

    Returns:
        The fitted model.
    """
    return LinearRegression().fit(x, y)


def cross_validate_rmse(
    x: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = 42
) -> list[float]:
    """Measure the RMSE of the model with shuffled K-fold cross-validation.

    The default folds are the same as the folds in the notebook.

    Args:
        x: Features.
        y: Target values, in the same order as ``x``.
        n_splits: Number of folds.
        seed: Seed for the shuffle.

    Returns:
        The RMSE of each fold.
    """
    scores: list[float] = []
    for train_idx, val_idx in KFold(n_splits, shuffle=True, random_state=seed).split(x):
        model = fit_model(x.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(x.iloc[val_idx])
        scores.append(float(root_mean_squared_error(y.iloc[val_idx], pred)))
    return scores


def train_model(df: pd.DataFrame) -> LinearRegression:
    """Check the raw data, make the features and fit the model on all rows.

    Args:
        df: Training data with the raw columns and ``target``.

    Returns:
        The fitted model.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        ValueError: If ``target`` or a raw column is missing or not valid.
    """
    validate_columns(df, [TARGET])
    return fit_model(build_features(df), df[TARGET])


def main(argv: Sequence[str] | None = None) -> None:
    """Measure the CV RMSE, fit the model on all rows and save it.

    Args:
        argv: Command-line arguments. If ``None``, use ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "train.csv",
        help="training CSV with the raw columns and 'target' (default: %(default)s)",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=MODEL_PATH,
        help="where to save the fitted model (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        df = load_csv(args.data)
        validate_columns(df, [TARGET])
        x, y = build_features(df), df[TARGET]
        scores = cross_validate_rmse(x, y)
        model = fit_model(x, y)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(
        f"CV RMSE: {np.mean(scores):.2e} ± {np.std(scores):.2e} ({len(scores)} folds)"
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    coefs = ", ".join(
        f"{n}={c:.6f}" for n, c in zip(FEATURE_COLUMNS, model.coef_, strict=True)
    )
    print(f"coef: {coefs}, intercept={model.intercept_:.2e}")
    print(f"model saved to {args.model_out}")


if __name__ == "__main__":
    main()
