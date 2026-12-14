"""Synthetic datasets generated with NumPy only (no downloads, no sklearn).

Synthetic data is a deliberate choice: the project must run anywhere with
just NumPy installed, and these shapes are impossible for a purely linear
model yet learnable by an MLP -- which is exactly the point being proved.
"""

from __future__ import annotations

import numpy as np


def make_moons(n_samples: int = 2000, noise: float = 0.18, seed: int = 42):
    """Two interleaving half-circles (the classic 'two moons' problem).

    A straight line cannot separate the classes; a hidden layer can.
    Returns X of shape (n, 2) and y in {0, 1}.
    """
    rng = np.random.default_rng(seed)
    n_outer = n_samples // 2
    n_inner = n_samples - n_outer
    theta_outer = rng.uniform(0, np.pi, n_outer)
    theta_inner = rng.uniform(0, np.pi, n_inner)
    outer = np.column_stack([np.cos(theta_outer), np.sin(theta_outer)])
    inner = np.column_stack([1.0 - np.cos(theta_inner), 0.5 - np.sin(theta_inner)])
    X = np.vstack([outer, inner])
    y = np.concatenate([np.zeros(n_outer, dtype=int), np.ones(n_inner, dtype=int)])
    X += rng.normal(0.0, noise, size=X.shape)
    order = rng.permutation(len(X))
    return X[order], y[order]


def make_blobs(n_samples: int = 1500, seed: int = 42):
    """Three Gaussian clusters in 2-D (a 3-class problem)."""
    rng = np.random.default_rng(seed)
    centres = np.array([[-2.0, -2.0], [2.0, -1.0], [0.0, 2.5]])
    counts = [n_samples // 3] * 3
    counts[-1] += n_samples - sum(counts)
    parts, labels = [], []
    for label, (centre, count) in enumerate(zip(centres, counts)):
        parts.append(rng.normal(centre, 0.9, size=(count, 2)))
        labels.append(np.full(count, label, dtype=int))
    X = np.vstack(parts)
    y = np.concatenate(labels)
    order = rng.permutation(len(X))
    return X[order], y[order]


def make_xor(n_samples: int = 1000, noise: float = 0.15, seed: int = 42):
    """XOR: label = 1 when the signs of x and y agree. The textbook example
    of a problem a single perceptron cannot solve but an MLP can."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    y = ((X[:, 0] > 0) == (X[:, 1] > 0)).astype(int)
    X = X + rng.normal(0.0, noise, size=X.shape)
    return X, y


DATASETS = {"moons": make_moons, "blobs": make_blobs, "xor": make_xor}


def train_test_split(X, y, test_fraction: float = 0.2, seed: int = 42):
    """Shuffled split. (Implemented by hand -- no sklearn needed.)"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = int(round(len(X) * test_fraction))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
