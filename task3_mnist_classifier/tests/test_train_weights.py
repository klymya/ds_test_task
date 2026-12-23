"""Smoke tests for the training helpers (no network, no MNIST download)."""

import numpy as np
import pytest
import torch

from task3_mnist_classifier import train_weights


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (64, 28, 28), dtype=np.uint8), rng.integers(0, 10, 64)


def test_train_cnn_returns_net_with_logits(
    data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_weights, "EPOCHS", 1)
    net = train_weights.train_cnn(*data)
    assert net(torch.zeros(3, 1, 28, 28)).shape == (3, 10)


def test_train_rf_predicts_digits(data: tuple[np.ndarray, np.ndarray]) -> None:
    forest = train_weights.train_rf(*data)
    preds = forest.predict(np.zeros((5, 784), dtype=np.float32))
    assert set(preds) <= set(range(10))
