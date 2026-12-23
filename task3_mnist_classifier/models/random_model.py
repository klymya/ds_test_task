"""Baseline model that returns a random digit."""

import numpy as np

from task3_mnist_classifier.interface import DigitClassificationInterface


class RandomModel(DigitClassificationInterface):
    """Return a random digit for a 10x10 center crop.

    The pixel values are ignored on purpose: this is the random baseline
    solution described in the task.
    """

    def __init__(self, seed: int | None = None) -> None:
        """Create the model.

        Args:
            seed: Optional seed that makes the predictions reproducible.
        """
        self._rng = np.random.default_rng(seed)

    def predict(self, x: np.ndarray) -> int:
        """Return a random digit.

        Args:
            x: Center crop of the image, shape ``(10, 10)``.

        Returns:
            A random integer from 0 to 9.

        Raises:
            TypeError: If ``x`` is not a numpy array.
            ValueError: If ``x`` does not have shape ``(10, 10)``.
        """
        if not isinstance(x, np.ndarray):
            raise TypeError(f"x must be a numpy.ndarray, got {type(x).__name__}")
        if x.shape != (10, 10):
            raise ValueError(f"x must have shape (10, 10), got {x.shape}")
        return int(self._rng.integers(0, 10))
