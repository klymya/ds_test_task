"""Random Forest digit model backed by committed scikit-learn weights."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from task3_mnist_classifier.interface import DigitClassificationInterface

DEFAULT_RF_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "rf.joblib"


class RandomForestModel(DigitClassificationInterface):
    """Random Forest classifier working on a flat vector of 784 pixels."""

    def __init__(self, weights_path: Path = DEFAULT_RF_WEIGHTS) -> None:
        """Load the fitted forest.

        Args:
            weights_path: Path to a ``joblib`` file with a fitted
                ``RandomForestClassifier``.

        Raises:
            FileNotFoundError: If the weights file does not exist.
        """
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"RF weights not found at {weights_path}. "
                "Run: uv run python -m task3_mnist_classifier.train_weights"
            )
        self._model: RandomForestClassifier = joblib.load(weights_path)

    def predict(self, x: np.ndarray) -> int:
        """Predict a digit.

        Args:
            x: Image scaled to [0, 1] as a 1-D array of shape ``(784,)``.

        Returns:
            The predicted digit, an integer from 0 to 9.

        Raises:
            TypeError: If ``x`` is not a numpy array.
            ValueError: If ``x`` does not have shape ``(784,)``.
        """
        if not isinstance(x, np.ndarray):
            raise TypeError(f"x must be a numpy.ndarray, got {type(x).__name__}")
        if x.shape != (784,):
            raise ValueError(f"x must have shape (784,), got {x.shape}")
        return int(self._model.predict(x.reshape(1, -1))[0])
