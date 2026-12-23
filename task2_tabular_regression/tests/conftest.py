import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """500 rows shaped like the task data, with target = x6**2 + x7."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        rng.uniform(0, 15, size=(n, 53)), columns=[str(i) for i in range(53)]
    )
    k = rng.integers(0, 100, size=n)
    df["6"] = np.sqrt(k) * rng.choice([-1.0, 1.0], size=n)
    df["7"] = rng.uniform(0, 1, size=n)
    df["target"] = df["6"] ** 2 + df["7"]
    return df
