"""Tests for DigitClassifier: uniform contract, accuracy, converters, validation."""

from typing import Any

import numpy as np
import pytest

from task3_mnist_classifier import DigitClassifier
from task3_mnist_classifier.classifier import (
    center_crop,
    scale_pixels,
    to_cnn_input,
    to_rf_input,
)
from task3_mnist_classifier.models import RandomModel

Samples = tuple[np.ndarray, np.ndarray]


def test_returns_python_int_for_any_input_dtype(
    classifier: DigitClassifier, samples: Samples
) -> None:
    image = samples[0][0]
    results = [classifier.predict(v) for v in (image, image.astype(np.float64))]
    assert all(type(r) is int and 0 <= r <= 9 for r in results)
    if classifier.algorithm != "rand":  # rand is random by design
        assert results[0] == results[1]


def test_predict_does_not_mutate_input(
    classifier: DigitClassifier, samples: Samples
) -> None:
    image = samples[0][0].copy()
    classifier.predict(image)
    np.testing.assert_array_equal(image, samples[0][0])


def test_train_not_implemented(classifier: DigitClassifier) -> None:
    with pytest.raises(NotImplementedError):
        classifier.train()


def test_blank_image(classifier: DigitClassifier) -> None:
    assert 0 <= classifier.predict(np.zeros((28, 28, 1), dtype=np.uint8)) <= 9


@pytest.mark.parametrize(("algorithm", "threshold"), [("cnn", 0.95), ("rf", 0.90)])
def test_real_accuracy(algorithm: str, threshold: float, samples: Samples) -> None:
    clf = DigitClassifier(algorithm)
    images, labels = samples
    preds = [clf.predict(img) for img in images]
    assert np.mean(np.array(preds) == labels) >= threshold


@pytest.mark.parametrize("algorithm", ["cnn", "rf"])
def test_cnn_rf_are_deterministic(algorithm: str, samples: Samples) -> None:
    clf = DigitClassifier(algorithm)
    images = samples[0][:20]
    assert [clf.predict(i) for i in images] == [clf.predict(i) for i in images]


def test_rand_receives_center_crop(
    monkeypatch: pytest.MonkeyPatch, samples: Samples
) -> None:
    shapes: list[tuple[int, ...]] = []

    def spy(self: RandomModel, x: np.ndarray) -> int:
        shapes.append(x.shape)
        return 3

    monkeypatch.setattr(RandomModel, "predict", spy)
    assert DigitClassifier("rand").predict(samples[0][0]) == 3
    assert shapes == [(10, 10)]


def test_scale_pixels() -> None:
    scaled = scale_pixels(np.array([0, 255], dtype=np.uint8))
    assert scaled.dtype == np.float32
    np.testing.assert_array_equal(scaled, [0.0, 1.0])


def test_converters() -> None:
    image = np.arange(784, dtype=np.float32).reshape(28, 28, 1)
    assert tuple(to_cnn_input(image).shape) == (28, 28, 1)
    np.testing.assert_array_equal(to_rf_input(image), image.reshape(-1))
    crop = center_crop(image)
    assert crop.shape == (10, 10)
    np.testing.assert_array_equal(crop, image[9:19, 9:19, 0])
    corner = np.zeros((28, 28, 1))
    corner[0, 0, 0] = 1
    assert center_crop(corner).sum() == 0


@pytest.mark.parametrize("name", ["xyz", "CNN"])
def test_unknown_algorithm(name: str) -> None:
    with pytest.raises(ValueError, match="Choose one of: cnn, rf, rand"):
        DigitClassifier(name)


@pytest.mark.parametrize("name", [1, None])
def test_algorithm_type(name: Any) -> None:
    with pytest.raises(TypeError, match="algorithm"):
        DigitClassifier(name)


def _nan_image() -> np.ndarray:
    image = np.zeros((28, 28, 1), dtype=np.float32)
    image[0, 0, 0] = np.nan
    return image


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        ([[0]], TypeError, "must be a numpy.ndarray, got list"),
        (np.zeros((28, 28)), ValueError, r"shape \(28, 28, 1\), got \(28, 28\)"),
        (np.zeros((1, 28, 28)), ValueError, "shape"),
        (np.zeros((28, 28, 3)), ValueError, "shape"),
        (np.zeros(784), ValueError, "shape"),
        (np.zeros((28, 28, 1), dtype=bool), TypeError, "dtype.*got bool"),
        (np.zeros((28, 28, 1), dtype=object), TypeError, "dtype"),
        (np.zeros((28, 28, 1), dtype=complex), TypeError, "dtype"),
        (_nan_image(), ValueError, "NaN or infinite"),
        (np.full((28, 28, 1), np.inf), ValueError, "NaN or infinite"),
        (np.full((28, 28, 1), -1.0), ValueError, r"\[0, 255\], got min=-1.0"),
        (np.full((28, 28, 1), 256), ValueError, r"\[0, 255\], got .*max=256"),
    ],
)
def test_image_validation(
    classifier: DigitClassifier, image: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        classifier.predict(image)
