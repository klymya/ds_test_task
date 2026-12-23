"""``DigitClassifier``: one facade over the cnn, rf and rand models."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from task3_mnist_classifier.interface import DigitClassificationInterface
from task3_mnist_classifier.models import CNNModel, RandomForestModel, RandomModel

IMAGE_SHAPE = (28, 28, 1)
CROP_SIZE = 10


def scale_pixels(image: np.ndarray) -> np.ndarray:
    """Scale 0-255 pixel values to float32 in [0, 1].

    This is the single place that defines preprocessing; both inference and
    ``train_weights.py`` use it.

    Args:
        image: Array of raw pixel intensities.

    Returns:
        ``float32`` array of the same shape with values in [0, 1].
    """
    return image.astype(np.float32) / 255.0


def to_cnn_input(image: np.ndarray) -> torch.Tensor:
    """Convert an image to the CNN input.

    Args:
        image: Scaled image of shape ``(28, 28, 1)``.

    Returns:
        Tensor of shape ``(28, 28, 1)``.
    """
    return torch.from_numpy(image)


def to_rf_input(image: np.ndarray) -> np.ndarray:
    """Convert an image to the Random Forest input.

    Args:
        image: Scaled image of shape ``(28, 28, 1)``.

    Returns:
        Flat array of shape ``(784,)``.
    """
    return image.reshape(784)


def center_crop(image: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Take the central square of an image.

    Args:
        image: Scaled image of shape ``(28, 28, 1)``.
        size: Side of the square crop.

    Returns:
        Array of shape ``(size, size)``.
    """
    offset = (IMAGE_SHAPE[0] - size) // 2
    return image[offset : offset + size, offset : offset + size, 0]


_REGISTRY: dict[
    str,
    tuple[Callable[[], DigitClassificationInterface], Callable[[np.ndarray], Any]],
] = {
    "cnn": (CNNModel, to_cnn_input),
    "rf": (RandomForestModel, to_rf_input),
    "rand": (RandomModel, center_crop),
}


def _validate_image(image: object) -> None:
    """Check that ``image`` is a valid 28x28x1 image with values in [0, 255].

    Args:
        image: Object to check.

    Raises:
        TypeError: If it is not a numpy array or its dtype is not numeric.
        ValueError: If the shape is wrong or values are non-finite or
            outside [0, 255].
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"image must have shape {IMAGE_SHAPE}, got {image.shape}")
    if not (
        np.issubdtype(image.dtype, np.integer)
        or np.issubdtype(image.dtype, np.floating)
    ):
        raise TypeError(f"image dtype must be integer or float, got {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("image contains NaN or infinite values")
    low, high = image.min(), image.max()
    if low < 0 or high > 255:
        raise ValueError(f"pixel values must be in [0, 255], got min={low}, max={high}")


class DigitClassifier:
    """Predict a digit from a 28x28x1 image with the chosen algorithm."""

    def __init__(self, algorithm: str) -> None:
        """Create the classifier.

        Args:
            algorithm: ``"cnn"``, ``"rf"`` or ``"rand"`` (case-sensitive).

        Raises:
            TypeError: If ``algorithm`` is not a string.
            ValueError: If ``algorithm`` is unknown.
        """
        if not isinstance(algorithm, str):
            raise TypeError(f"algorithm must be a str, got {type(algorithm).__name__}")
        if algorithm not in _REGISTRY:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose one of: {', '.join(_REGISTRY)}"
            )
        factory, self._convert = _REGISTRY[algorithm]
        self.algorithm = algorithm
        self._model = factory()

    def predict(self, image: np.ndarray) -> int:
        """Predict the digit shown on an image.

        Args:
            image: Array of shape ``(28, 28, 1)`` with raw pixel values 0-255
                and any integer or float dtype. Do not pre-normalise it to
                [0, 1]: such an image is valid but looks almost black, so
                the prediction will be wrong. The array is not modified.

        Returns:
            The predicted digit, a Python ``int`` from 0 to 9.

        Raises:
            TypeError: If ``image`` is not a numpy array or has a bad dtype.
            ValueError: If shape or pixel values are invalid.
        """
        _validate_image(image)
        scaled = scale_pixels(image)
        return int(self._model.predict(self._convert(scaled)))

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Training is not supported.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Training is not part of DigitClassifier; "
            "see train_weights.py for how the weights were produced."
        )
