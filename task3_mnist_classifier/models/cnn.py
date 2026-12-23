"""Convolutional neural network digit model (PyTorch, CPU)."""

from pathlib import Path

import torch
from torch import nn

from task3_mnist_classifier.interface import DigitClassificationInterface

DEFAULT_CNN_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "cnn.pt"


class SmallCNN(nn.Module):
    """Two conv blocks followed by a two-layer classifier head."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Batch of images, shape ``(B, 1, 28, 28)``.

        Returns:
            Logits of shape ``(B, 10)``.
        """
        out: torch.Tensor = self.head(self.features(x))
        return out


class CNNModel(DigitClassificationInterface):
    """CNN classifier working on a ``(28, 28, 1)`` tensor."""

    def __init__(self, weights_path: Path = DEFAULT_CNN_WEIGHTS) -> None:
        """Load the trained network.

        Args:
            weights_path: Path to a ``state_dict`` saved with ``torch.save``.

        Raises:
            FileNotFoundError: If the weights file does not exist.
        """
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"CNN weights not found at {weights_path}. "
                "Run: uv run python -m task3_mnist_classifier.train_weights"
            )
        self._net = SmallCNN()
        # weights_only=True: never unpickle arbitrary objects
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self._net.load_state_dict(state)
        self._net.eval()

    def predict(self, x: torch.Tensor) -> int:
        """Predict a digit.

        Args:
            x: Image scaled to [0, 1], tensor of shape ``(28, 28, 1)``.

        Returns:
            The predicted digit, an integer from 0 to 9.

        Raises:
            TypeError: If ``x`` is not a ``torch.Tensor``.
            ValueError: If ``x`` does not have shape ``(28, 28, 1)``.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if tuple(x.shape) != (28, 28, 1):
            raise ValueError(f"x must have shape (28, 28, 1), got {tuple(x.shape)}")
        # HWC -> CHW and add a batch dim: (28, 28, 1) -> (1, 1, 28, 28)
        batch = x.permute(2, 0, 1).unsqueeze(0).float()
        with torch.no_grad():
            logits = self._net(batch)
        return int(logits.argmax(dim=1).item())
