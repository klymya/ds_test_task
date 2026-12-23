"""Tests for the interface and the concrete model classes."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from task3_mnist_classifier import DigitClassificationInterface
from task3_mnist_classifier.models import CNNModel, RandomForestModel, RandomModel


def test_interface_is_abstract() -> None:
    with pytest.raises(TypeError):
        DigitClassificationInterface()  # type: ignore[abstract]


@pytest.mark.parametrize("cls", [CNNModel, RandomForestModel, RandomModel])
def test_models_implement_interface(cls: type) -> None:
    assert issubclass(cls, DigitClassificationInterface)


def test_new_model_only_needs_predict() -> None:
    class Always7(DigitClassificationInterface):
        def predict(self, x: Any) -> int:
            return 7

    model = Always7()
    assert model.predict(None) == 7
    with pytest.raises(NotImplementedError):
        model.train()


def test_random_model_is_reproducible() -> None:
    crop = np.zeros((10, 10))
    a, b = RandomModel(seed=0), RandomModel(seed=0)
    assert [a.predict(crop) for _ in range(20)] == [b.predict(crop) for _ in range(20)]


def test_random_model_outputs_vary_within_range() -> None:
    model = RandomModel(seed=1)
    values = {model.predict(np.zeros((10, 10))) for _ in range(200)}
    assert len(values) > 1
    assert values <= set(range(10))


@pytest.mark.parametrize(
    ("factory", "bad_input", "error"),
    [
        (CNNModel, np.zeros((28, 28, 1)), TypeError),
        (CNNModel, torch.zeros(1, 28, 28), ValueError),
        (RandomForestModel, np.zeros((28, 28)), ValueError),
        (RandomForestModel, [0] * 784, TypeError),
        (RandomModel, np.zeros((28, 28, 1)), ValueError),
        (RandomModel, [[0]], TypeError),
    ],
)
def test_model_input_validation(
    factory: Any, bad_input: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        factory().predict(bad_input)


@pytest.mark.parametrize(
    ("cls", "name"), [(CNNModel, "nope.pt"), (RandomForestModel, "nope.joblib")]
)
def test_missing_weights(cls: Any, name: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_weights"):
        cls(tmp_path / name)
