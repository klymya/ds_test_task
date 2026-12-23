# DS Engineer Test Task

This repository has the solutions to the three parts of the DS Engineer test task. Each task has its own folder and its own README.

| Task | Folder | Topic |
|------|--------|-------|
| 1 | `task1_counting_islands/` | Classical algorithms: count islands in an MxN matrix |
| 2 | `task2_tabular_regression/` | Tabular regression (RMSE) with EDA, `train.py`, `predict.py` |
| 3 | `task3_mnist_classifier/` | OOP: `DigitClassifier` over CNN / Random Forest / random models |

## Setup

The project needs **Python 3.12+**. The file `.python-version` pins Python 3.12. If Python 3.12 is not on your computer, uv downloads it.

[uv](https://docs.astral.sh/uv/) manages the dependencies, and `pyproject.toml` declares them. There is no `requirements.txt`. The environment file is `pyproject.toml` together with `uv.lock`. The lock file holds the pinned versions.

- `pyproject.toml` is the single source of truth. It holds the project metadata, the runtime `dependencies`, the `dev` dependency group (ruff, mypy, pytest, pre-commit) and all tool settings (ruff, mypy, pytest).
- uv makes `uv.lock`. This file pins the exact version of each package, also the transitive packages. The file is in git, so all users get the same environment.

```bash
# install uv (if necessary)
curl -LsSf https://astral.sh/uv/install.sh | sh

# make .venv and install the exact locked versions (runtime + dev)
uv sync

# run a command in the environment
uv run pytest
```

### Do you need a `requirements.txt`?

Use uv. The uv commands in this README are the recommended way. If you cannot use uv, make a `requirements.txt` from `uv.lock` with one command. The file has the same pinned versions:

```bash
# runtime packages only
uv export --no-dev --no-hashes --no-emit-project -o requirements.txt

# runtime + dev packages (pytest, ruff, mypy, jupyterlab, ...)
uv export --no-hashes --no-emit-project -o requirements.txt

# install it with pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The option `--extra-index-url` is necessary only on Linux and Windows. On these systems, the file pins the CPU build of PyTorch (`torch==2.16.0+cpu`). The PyTorch index has this build. The file is not in git. Make it again after each change to `uv.lock`.

### Jupyter notebook (Task 2)

The `dev` group has all the packages for the notebook: `ipykernel` (kernel), `nbconvert` (run from the terminal) and `jupyterlab` (browser interface). The libraries that the notebook imports (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`) are runtime dependencies. `uv sync` installs all of them.

```bash
uv run jupyter lab task2_tabular_regression/eda.ipynb    # open in the browser
uv run jupyter nbconvert --to notebook --execute --inplace task2_tabular_regression/eda.ipynb   # run in the terminal
```

Before you run the notebook, put the data in `task2_tabular_regression/data/` (see the Task 2 README).

To add or change a dependency:

```bash
uv add pandas          # runtime dependency (updates pyproject.toml and uv.lock)
uv add --dev pytest    # dev-only dependency
uv lock                # resolve the lock file again after you edit pyproject.toml
```

## How to run each task

**Task 1:** counting islands. See [task1_counting_islands/README.md](task1_counting_islands/README.md).

```bash
uv run python -m task1_counting_islands task1_counting_islands/examples/case2.txt   # prints 3
uv run pytest task1_counting_islands -q
```

**Task 2:** tabular regression. See [task2_tabular_regression/README.md](task2_tabular_regression/README.md). The result is `target = x6² + x7`. The CV RMSE is about 1e-13. The mean baseline gets 28.9.

The data is not in git. Before you run `train` or `predict`, copy `train.csv` and `hidden_test.csv` from the task materials into `task2_tabular_regression/data/`. If a file is missing, the scripts stop with an error that gives this folder.

```bash
uv run python -m task2_tabular_regression.train
uv run python -m task2_tabular_regression.predict
uv run pytest task2_tabular_regression -q
```

**Task 3:** MNIST digit classifier. See [task3_mnist_classifier/README.md](task3_mnist_classifier/README.md).

```bash
uv run python -c "import numpy as np; from task3_mnist_classifier import DigitClassifier; print(DigitClassifier('cnn').predict(np.zeros((28, 28, 1), dtype=np.uint8)))"
uv run pytest task3_mnist_classifier -q
```

## Code quality

| Tool | Purpose | Command |
|------|---------|---------|
| [ruff](https://docs.astral.sh/ruff/) | formatter, import sorter and linter (replaces black, isort, flake8) | `uv run ruff format .` / `uv run ruff check --fix .` |
| [mypy](https://mypy.readthedocs.io/) | static type check (strict mode) | `uv run mypy .` |
| [pre-commit](https://pre-commit.com/) | runs the tools above before each commit | `uv run pre-commit install` |

After you clone the repository, install the git hook one time:

```bash
uv run pre-commit install
uv run pre-commit run --all-files   # optional: check the full repository now
```

All tool settings are in `pyproject.toml`. The file `.pre-commit-config.yaml` defines the hooks.
