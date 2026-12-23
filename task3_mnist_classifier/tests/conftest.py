"""Shared fixtures for Task 3 tests."""

from pathlib import Path

import numpy as np
import pytest

from task3_mnist_classifier import DigitClassifier

SAMPLES = Path(__file__).resolve().parent / "data" / "mnist_samples.npz"
ALGORITHMS = ["cnn", "rf", "rand"]


@pytest.fixture(scope="session")
def samples() -> tuple[np.ndarray, np.ndarray]:
    """Return the bundled real MNIST test images and labels."""
    data = np.load(SAMPLES)
    return data["images"], data["labels"]


@pytest.fixture(scope="module", params=ALGORITHMS)
def classifier(request: pytest.FixtureRequest) -> DigitClassifier:
    """Build each classifier once per module."""
    return DigitClassifier(request.param)
