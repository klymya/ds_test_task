"""Concrete digit classification models."""

from task3_mnist_classifier.models.cnn import CNNModel
from task3_mnist_classifier.models.random_forest import RandomForestModel
from task3_mnist_classifier.models.random_model import RandomModel

__all__ = ["CNNModel", "RandomForestModel", "RandomModel"]
