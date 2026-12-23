"""Interface that every digit classification model must implement."""

from abc import ABC, abstractmethod
from typing import Any


class DigitClassificationInterface(ABC):
    """Contract every digit classification model must follow."""

    @abstractmethod
    def predict(self, x: Any) -> int:
        """Return the predicted digit for one model-specific input.

        Args:
            x: One image in the native input format of the model.

        Returns:
            The predicted digit, an integer from 0 to 9.
        """

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Train the model. Out of scope for this project.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("Training is not implemented for this model.")
