# Task 2: regression on tabular data

Predict `target` from 53 anonymised features. The metric is RMSE. `train.csv` has 90 000 rows with the target. `hidden_test.csv` has 10 000 rows without the target.

In this README, `x6` is the column named `6`, `x7` is the column named `7`, and so on.

## Result

**`target = x6² + x7` exactly.** The final model is a linear regression on two features, `x6²` and `x7`. It learns the coefficients 1 and 1 and the intercept 0 by itself. Its 5-fold CV RMSE is about **1.4e-13**. A model that always predicts the mean gets **28.9**. The predictions are in [predictions.csv](predictions.csv).

## Approach

The work follows the CRISP-DM process:

| Phase | Where | What we do |
| --- | --- | --- |
| Business understanding | This README, notebook introduction | Define the task, the metric (RMSE) and the baseline (the mean) |
| Data understanding | Notebook sections 1–9 | Check the data quality, find the features that affect the target, and find the shape of each effect |
| Data preparation | Notebook sections 6, 7, 9; `features.py` | Make the feature `x6²`, keep `x7`, remove 51 features. No cleaning is necessary |
| Modelling | Notebook sections 10–12 | Select the model type, compare it with other models, and test regularization and feature scaling |
| Evaluation | Notebook sections 11–13 | Measure the CV RMSE, check the residuals and the test predictions |
| Deployment | `train.py`, `predict.py` | Train the final model and write `predictions.csv` |

The notebook selects the model. It compares six models on the same folds. The scripts make the deliverables. They train the selected model, save it and write the predictions. The notebook and the scripts use the same features. `features.py` has the production version of the features. The notebook repeats the two-line formula, so it does not need to import the package.

## Key findings

The full analysis, with plots, is in [eda.ipynb](eda.ipynb). The notebook is executed and includes its outputs.

- **Correlation finds almost nothing.** No feature has a correlation above 0.013 with the target, and `x6` has 0. A linear model on all 53 features is no better than the mean. The top feature is `x7` (0.012). Its effect is real but small, because its range (0 to 1) is very small next to the range of the target (0 to 100).
- **Mutual information finds `x6`.** Its MI is 4.6, and the next feature has 0.01. Permutation importance of a boosting model agrees.
- **The target is a parabola in `x6`.** `x6` is +√k or −√k for a whole number k from 0 to 99. The parabola is symmetric, so its correlation with the target is 0. Against `x6²` the relation is a straight line (correlation 0.99995).
- **The residual after `x6²` is `x7`** (correlation 0.999998). `x7` looked weak at first, because its effect (0 to 1) is small next to the effect of `x6²` (0 to 99).
- **A check without a model confirms the formula.** On all 90 000 rows, the whole-number part of the target is `x6²`, and the fractional part is `x7`.
- **`x8` is the sign of `x6`**, so it adds no information. The other 50 features are noise: boosting gets the same RMSE with them and without them.
- **The train and test sets have the same distribution.** No feature shows a significant shift, and `x6²` and `x7` have the same ranges in both sets.

## Model design

Gradient boosting is the usual default for tabular data. It is not the best choice here.

| Model | What it can learn | Result |
| --- | --- | --- |
| Linear regression on the raw features | A straight line in each feature | Fails. The best straight line through a symmetric parabola is flat, so RMSE is 28.9, the same as the mean |
| Gradient boosting | Any shape, built from many small steps | Works, but cannot be exact. RMSE 0.021 |
| **Linear regression on `x6²` and `x7`** | `a · x6² + b · x7 + c` | Exact. RMSE about 1e-13 |

Gradient boosting has two limits on this data:

1. **It needs many trees.** Each tree adds a small set of steps. The RMSE is 0.021 with 100 trees (the default), 0.0095 with 500 trees and 0.0043 with 2000 trees.
2. **It has a lower limit.** It divides `x7` into 255 bins and gives one value to each bin. So even a perfect boosting model has an error of about 1/(255·√12) = 0.0011.

The linear model on `x6²` and `x7` has the same form as the formula, so it has neither limit. It learns 3 numbers, needs no tuning, and is easy to read. The EDA found the structure of the data, so a model that uses the structure is better than a general model.

### Regularization

The final model has no regularization, and notebook section 12 shows why. We compared Ridge, Ridge on standardized features and Lasso, each with three values of α. Every penalty made the CV RMSE worse.

| Model | CV RMSE | coef `x6²` | coef `x7` |
| --- | --- | --- | --- |
| **No regularization (final)** | **1.4e-13** | 1.000000 | 1.000000 |
| Ridge, α = 0.1 | 4.8e-06 | 1.000000 | 0.999987 |
| Ridge, standardized, α = 0.1 | 4.0e-05 | 0.999999 | 0.999999 |
| Lasso, α = 0.1 | 2.9e-01 | 0.999901 | 0.000000 |

- **Why no regularization.** The main hypothesis is that an exact formula with no noise makes the data. Regularization decreases overfitting. But a model with 3 parameters, 90 000 rows and no noise cannot overfit. The correct coefficients are exactly 1 and 1, so a pull toward 0 only adds error.
- **If regularization becomes necessary**, use Ridge on standardized features. Select α with cross-validation (`RidgeCV`). Regularization can become necessary, for example, with noisy real data or with many more features. Ridge keeps both features, but Lasso removes `x7` at α = 0.1. With standardization, Ridge shrinks both coefficients by the same amount. Without it, Ridge shrinks `x7` more, only because the range of `x7` is small.

### Feature scaling

The final model uses the raw features, with no scaling. Notebook section 12 compares it with standardization and with min-max scaling:

| Model | CV RMSE | Learned coefficients |
| --- | --- | --- |
| **No scaling (final)** | **1.4e-13** | 1, 1 |
| Standardization | 5.1e-13 | 28.895, 0.2887 |
| Min-max scaling | 4.7e-13 | 99, 1 |

- **Scaling does not change the predictions.** All three versions give the same predictions to floating-point precision (differences of about 1e-12). Linear regression without a penalty does not depend on the scale of the features. If you scale a feature, the model only scales its coefficient.
- **Why no scaling.** The coefficients (1 and 1) are the formula itself, so they are easy to read. There is no scaler to save and to keep the same in `train.py` and `predict.py`. The fit is numerically stable without scaling. The condition number of the raw features is only 229.
- **When scaling is necessary.** Ridge and Lasso need scaled features, because their penalty depends on the scale of the coefficients. For this reason, the alternative above is Ridge on standardized features.

## Validation

**Method.** We use 5-fold cross-validation on `train.csv` (`KFold(5, shuffle=True, random_state=42)`). We report the RMSE as the mean ± the standard deviation over the folds. The notebook and `train.py` use the same folds. The baseline is a model that always predicts the mean.

| Model | Features | CV RMSE (mean ± std) |
| --- | --- | --- |
| Mean predictor (baseline) | none | 2.89e+01 ± 7.5e-02 |
| Linear regression | all 53 raw | 2.89e+01 ± 7.4e-02 |
| Gradient boosting | all 53 raw | 2.08e-02 ± 1.3e-03 |
| Gradient boosting | `x6`, `x7` | 2.08e-02 ± 1.3e-03 |
| Linear regression (cross-check) | degree-2 terms of `x6`, `x7` | 4.0e-14 ± 2.4e-14 |
| **Linear regression (final)** | `x6²`, `x7` | **1.4e-13 ± 6.0e-14** |

- **Cross-check.** The polynomial model gets all degree-2 terms of `x6` and `x7`. It gives the weight 1 to `x6²` and `x7`, and the weight 0 to `x6`, `x6·x7` and `x7²`. Thus the data selects the formula, not our assumption.
- **Learning curve** (notebook section 11). We use a fixed validation set of 20 000 rows. With only 10 training rows, the linear model on `x6²` and `x7` is exact to floating-point precision (1e-14 to 2e-13). Boosting on `x6` and `x7` uses 70 000 rows, but its RMSE stays at 0.020.
- **Precision.** The two linear models are both at floating-point precision. The difference between them is rounding noise.

## How to run

### 1. Put the data in place

The data files are not in git. The folder `data/` is in git, but it is empty. Copy `train.csv` and `hidden_test.csv` from the task materials (the folder `DS Engineer_Test Task/`) into `task2_tabular_regression/data/`:

```text
task2_tabular_regression/
└── data/
    ├── train.csv
    └── hidden_test.csv
```

```bash
mkdir -p task2_tabular_regression/data
cp "<path to task materials>/train.csv" "<path to task materials>/hidden_test.csv" task2_tabular_regression/data/
```

If a file is missing, `train`, `predict` and the notebook stop with a `FileNotFoundError`. The message gives the missing file and the folder where you must put it.

### 2. Run the steps

Run these commands from the repository root:

```bash
uv sync
uv run python -m task2_tabular_regression.train      # CV report, fit, write model.joblib
uv run python -m task2_tabular_regression.predict    # write predictions.csv
uv run jupyter nbconvert --to notebook --execute --inplace task2_tabular_regression/eda.ipynb   # run the notebook
uv run jupyter lab task2_tabular_regression/eda.ipynb                                               # or open it in the browser
uv run pytest task2_tabular_regression -q            # the tests do not need the data
```

Both scripts accept `--help`. `train` accepts `--data` and `--model-out`. `predict` accepts `--data`, `--model` and `--out`. If an input file is missing or not valid, the scripts write one line that starts with `error:`. Then they stop with exit code 1. `predict` also checks the model file. The file must contain a linear regression that was fitted on the two features. `predictions.csv` has the columns `id,target`. `id` is the 0-based row position in `hidden_test.csv`.

## Files

| File | Purpose |
| --- | --- |
| `eda.ipynb` | EDA notebook, executed, with outputs |
| `features.py` | Shared by train and predict: paths, CSV loading, input validation, range check and the two features |
| `train.py` | CLI: measure the CV RMSE, fit on all rows, save the model. `fit_model` is the only place that defines the model |
| `predict.py` | CLI: load and check the model, predict, warn about rows out of range, write the CSV |
| `model.joblib` | The fitted model (less than 1 KB), so `predict` works without training |
| `predictions.csv` | Predictions for `hidden_test.csv` |
| `tests/` | pytest tests on synthetic data |
| `data/` | Empty in git (only `.gitkeep`). Put `train.csv` and `hidden_test.csv` here. Git ignores them |

## Data flow

```mermaid
flowchart LR
    A[data/train.csv] --> B[features.build_features]
    B --> C[train.py<br/>5-fold CV report<br/>fit LinearRegression]
    C --> D[(model.joblib)]
    E[data/hidden_test.csv] --> F[features.build_features]
    D --> G[predict.py]
    F --> G
    G --> H[predictions.csv]
    N[eda.ipynb] -. findings choose .-> B
```

## Environment

There is no `requirements.txt` in git. `pyproject.toml` and `uv.lock` pin every version, including the transitive packages. To make a `requirements.txt` with one uv command, see the root README.

## Limitations

- We cannot measure the test RMSE, because `hidden_test.csv` has no labels. The only possible check is the ranges: the test ranges of `x6` and `x7` are the same as in train.
- `predict` gives a warning (not an error) in two conditions: `x6²` is not a whole number from 0 to 99, or `x7` is not between 0 and 1. For such rows, the predictions extrapolate the formula.
- The data looks synthetic. A different process possibly made the hidden test set. In that condition, we did not verify the formula for it.
- To run the notebook, you need the data in `data/`. Without the data, you can read the outputs in git.
