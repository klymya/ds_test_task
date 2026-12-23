# Task 3: MNIST digit classifier (OOP)

`DigitClassifier(algorithm)` predicts a digit from a 28x28x1 image. It uses one of three models. The input and the output are the same for all algorithms:

- Input: an `np.ndarray` with the shape `(28, 28, 1)` and values from 0 to 255.
- Output: a Python `int` from 0 to 9.

| Algorithm | Model | Native input |
|-----------|-------|--------------|
| `cnn` | small PyTorch CNN | `torch.Tensor` 28x28x1 |
| `rf` | scikit-learn Random Forest | `np.ndarray` of length 784 |
| `rand` | random digit (baseline solution) | `np.ndarray` 10x10, center crop |

## Architecture

```mermaid
classDiagram
    direction TB

    class DigitClassificationInterface {
        <<abstract>>
        +predict(x: Any) int*
        +train(*args, **kwargs) None
    }

    class CNNModel {
        -_net: SmallCNN
        +__init__(weights_path: Path)
        +predict(x: torch.Tensor[28x28x1]) int
    }

    class RandomForestModel {
        -_model: RandomForestClassifier
        +__init__(weights_path: Path)
        +predict(x: np.ndarray[784]) int
    }

    class RandomModel {
        -_rng: np.random.Generator
        +__init__(seed: int | None)
        +predict(x: np.ndarray[10x10]) int
    }

    class SmallCNN {
        <<nn.Module>>
        +forward(x: Tensor[Bx1x28x28]) Tensor[Bx10]
    }

    class DigitClassifier {
        +algorithm: str
        -_model: DigitClassificationInterface
        -_convert: Callable
        +__init__(algorithm: "cnn" | "rf" | "rand")
        +predict(image: np.ndarray[28x28x1]) int
        +train(*args, **kwargs) None
    }

    DigitClassificationInterface <|.. CNNModel : implements
    DigitClassificationInterface <|.. RandomForestModel : implements
    DigitClassificationInterface <|.. RandomModel : implements
    CNNModel *-- SmallCNN : wraps
    DigitClassifier o-- DigitClassificationInterface : uses one (chosen by name)
```

```mermaid
flowchart LR
    A["image<br/>np.ndarray 28x28x1<br/>values 0-255"] --> B["DigitClassifier.predict<br/>validate + scale /255"]
    B -->|cnn| C["to_cnn_input<br/>torch.Tensor 28x28x1"] --> F[CNNModel.predict]
    B -->|rf| D["to_rf_input<br/>np.ndarray 784"] --> G[RandomForestModel.predict]
    B -->|rand| E["center_crop<br/>np.ndarray 10x10"] --> H[RandomModel.predict]
    F --> I["int 0-9"]
    G --> I
    H --> I
```

- `DigitClassificationInterface` is the contract for all models. It has an abstract `predict` and a `train` that raises `NotImplementedError`.
- `CNNModel` wraps `SmallCNN` and loads `weights/cnn.pt`.
- `RandomForestModel` loads the fitted forest from `weights/rf.joblib`.
- `RandomModel` returns a random digit. It ignores the pixels on purpose. You can set a seed.
- `DigitClassifier` does these steps: it validates the image, scales it to [0, 1], converts it to the input of the selected model and returns an `int`. It does not train.

**To add a model:**

1. Make a class that implements `DigitClassificationInterface`.
2. Add one line to `_REGISTRY` in `classifier.py`. The line gives the class and its input converter.

## Models

> **Note:** the CNN and the Random Forest are small models. The task asks for a clean OOP structure and a `predict` that works. It does not ask for high model quality. Thus the models are quick to train, and we did not tune them. `RandomModel` is the baseline solution.

**CNN (`SmallCNN`, PyTorch).** The input is `(B, 1, 28, 28)`. The output is 10 logits. The network has 56,714 parameters.

| Layer | Output shape |
|-------|--------------|
| Conv2d(1, 16, 3) + ReLU | 16x26x26 |
| MaxPool2d(2) | 16x13x13 |
| Conv2d(16, 32, 3) + ReLU | 32x11x11 |
| MaxPool2d(2) | 32x5x5 |
| Flatten + Linear(800, 64) + ReLU | 64 |
| Linear(64, 10) | 10 |

Training: 3 epochs, Adam (lr 1e-3), batch size 128, cross-entropy loss, seed 0. `CNNModel` changes the `(28, 28, 1)` tensor to `(1, 1, 28, 28)`. It returns the index of the largest logit.

**Random Forest (scikit-learn `RandomForestClassifier`).** 50 trees, `max_depth=15`, `random_state=0`. We fitted it on the 784 flat pixels, scaled to [0, 1]. There is no feature engineering. The prediction is the majority vote of the trees.

**Random model.** It ignores its 10x10 center crop and returns a random digit. You can set a seed. It is the baseline solution that the task describes.

## Usage

```python
import numpy as np
from task3_mnist_classifier import DigitClassifier

image = np.zeros((28, 28, 1), dtype=np.uint8)  # pixel values 0-255
DigitClassifier("cnn").predict(image)  # -> int in 0..9
```

**Give raw pixel values from 0 to 255. Do not normalise the image to [0, 1] before you call `predict`.** For example, torchvision's `ToTensor()` does this normalisation. The classifier accepts such an image, but the image looks almost black to the model. Then the accuracy decreases very much: CNN about 14% and RF about 41% on the bundled samples.

## Weights

The script `train_weights.py` trained the two models one time, offline. This script is outside `DigitClassifier`, as the task requires. The weights are in git (`weights/cnn.pt` 230 KB, `weights/rf.joblib` 9.9 MB). Thus prediction and tests do not download data.

To train again or to check the weights, run the command below. It needs a network connection, because it downloads MNIST. It measures the accuracy of the saved files through `DigitClassifier`.

```bash
uv run python -m task3_mnist_classifier.train_weights
```

Accuracy on the 10k MNIST test set:

| Model | Accuracy |
|-------|----------|
| CNN (3 epochs, Adam) | 98.31% |
| Random Forest (50 trees, depth 15) | 96.34% |
| Random | about 10% (expected) |

## Tests

```bash
uv run pytest task3_mnist_classifier -q   # this task only
uv run pytest -q                         # whole repo, from the root
```

The tests check these items:

- the same `int` output for all algorithms;
- the accuracy of CNN and RF on 100 bundled real MNIST images;
- the random model with a seed;
- the input converters and the center crop;
- the interface;
- each input validation error;
- missing weights;
- a smoke test of the training functions.

The tests do not use the network. Thus they do not test `load_mnist` and `main`, because these functions download data.

## Limitations and next steps

- The CNN is small. We trained it for only 3 epochs, with no augmentation.
- The classifier expects MNIST-style pixels from 0 to 255: a white digit on a black background. Real photos need preprocessing.
- Algorithm names are case-sensitive: use `"cnn"`, not `"CNN"`.
- The RF weights are a scikit-learn pickle. Thus they need scikit-learn 1.10.0 exactly (pinned in `pyproject.toml`) and Python 3.12+.
