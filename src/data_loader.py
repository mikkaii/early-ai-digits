import numpy as np
from sklearn.datasets import load_digits, fetch_openml
from sklearn.model_selection import train_test_split


def load_digit_dataset(name="digits", test_size=0.2, random_state=42):
    """
    Loads either:
    - 'digits': UCI/Sklearn 8x8 handwritten digits (1,797 samples, fast & offline)
    - 'mnist' : Full 28x28 MNIST handwritten digits (subset or full)
    Returns normalized images in [0, 1] with shape (N, H, W) and integer labels (N,).
    """
    if name.lower() == "digits":
        raw = load_digits()
        images = raw.images.astype(np.float64) / 16.0
        labels = raw.target.astype(int)
    elif name.lower() == "mnist":
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        images = mnist.data.reshape(-1, 28, 28).astype(np.float64) / 255.0
        labels = mnist.target.astype(int)
    else:
        raise ValueError("Dataset must be 'digits' or 'mnist'.")

    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    return x_train, x_test, y_train, y_test