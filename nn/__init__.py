"""Neural network from scratch -- NumPy-only MLP with manual backprop."""

from .data import DATASETS, make_blobs, make_moons, make_xor, train_test_split
from .model import MLP, relu, softmax

__all__ = [
    "DATASETS", "MLP", "make_blobs", "make_moons", "make_xor",
    "relu", "softmax", "train_test_split",
]
__version__ = "1.0.0"
