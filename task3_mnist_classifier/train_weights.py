"""One-off offline script: train the CNN and RF, save weights and test samples.

Run with ``uv run python -m task3_mnist_classifier.train_weights``. It needs
network access to download MNIST; the tests and ``DigitClassifier`` never do.
"""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from task3_mnist_classifier.classifier import DigitClassifier, scale_pixels
from task3_mnist_classifier.models.cnn import SmallCNN

ROOT = Path(__file__).resolve().parent
CNN_PATH = ROOT / "weights" / "cnn.pt"
RF_PATH = ROOT / "weights" / "rf.joblib"
SAMPLES_PATH = ROOT / "tests" / "data" / "mnist_samples.npz"
N_TRAIN = 60_000
N_SAMPLES = 100
EPOCHS = 3
BATCH_SIZE = 128
MAX_RF_BYTES = 10 * 1024 * 1024


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download MNIST and split it in the standard 60k/10k way.

    Returns:
        ``x_train, y_train, x_test, y_test``; images are ``uint8`` with shape
        ``(N, 28, 28)`` and labels are ``int64``.
    """
    # parser="liac-arff" avoids a pandas dependency
    x, y = fetch_openml(
        "mnist_784", version=1, as_frame=False, parser="liac-arff", return_X_y=True
    )
    x = x.reshape(-1, 28, 28).astype(np.uint8)
    y = y.astype(np.int64)
    return x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:]


def train_cnn(x_train: np.ndarray, y_train: np.ndarray) -> SmallCNN:
    """Train the CNN with Adam and cross-entropy.

    Args:
        x_train: Training images, ``uint8`` of shape ``(N, 28, 28)``.
        y_train: Training labels.

    Returns:
        The trained network in eval mode.
    """
    torch.manual_seed(0)
    net = SmallCNN()
    x = torch.from_numpy(scale_pixels(x_train)).unsqueeze(1)
    y = torch.from_numpy(y_train)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            loss_fn(net(x[idx]), y[idx]).backward()
            optimizer.step()
    return net.eval()


def train_rf(x_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Fit the Random Forest on flattened, scaled images.

    Args:
        x_train: Training images, ``uint8`` of shape ``(N, 28, 28)``.
        y_train: Training labels.

    Returns:
        The fitted forest.
    """
    forest = RandomForestClassifier(
        n_estimators=50, max_depth=15, n_jobs=-1, random_state=0
    )
    forest.fit(scale_pixels(x_train.reshape(len(x_train), 784)), y_train)
    return forest


def accuracy(algorithm: str, images: np.ndarray, labels: np.ndarray) -> float:
    """Measure the accuracy of the saved weights through ``DigitClassifier``.

    Args:
        algorithm: ``"cnn"`` or ``"rf"``.
        images: ``uint8`` images of shape ``(N, 28, 28)``.
        labels: True labels.

    Returns:
        Fraction of correctly classified images.
    """
    clf = DigitClassifier(algorithm)
    hits = [
        clf.predict(img[..., None]) == y for img, y in zip(images, labels, strict=True)
    ]
    return float(np.mean(hits))


def main() -> None:
    """Train both models, save weights and samples, print test accuracy."""
    x_train, y_train, x_test, y_test = load_mnist()

    torch.save(train_cnn(x_train, y_train).state_dict(), CNN_PATH)
    joblib.dump(train_rf(x_train, y_train), RF_PATH, compress=3)
    if RF_PATH.stat().st_size > MAX_RF_BYTES:
        raise RuntimeError("rf.joblib exceeds 10 MB; reduce depth or trees.")

    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SAMPLES_PATH,
        images=x_test[:N_SAMPLES, :, :, None],
        labels=y_test[:N_SAMPLES],
    )

    # Evaluate the files that were just written, through the real inference path
    print(f"CNN test accuracy (10k): {accuracy('cnn', x_test, y_test):.4f}")
    print(f"RF  test accuracy (10k): {accuracy('rf', x_test, y_test):.4f}")
    print(f"rf.joblib size: {RF_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
