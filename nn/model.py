"""A multi-layer perceptron (MLP) written from scratch with NumPy only.

No TensorFlow, no PyTorch, no autograd: the forward pass, the manual
backpropagation of gradients, and the Adam optimiser are all implemented
explicitly here so every step can be inspected and explained.

Architecture (default):  input -> [Linear -> ReLU] x N -> Linear -> Softmax
Loss:                    cross-entropy between softmax output and one-hot label
Optimiser:               Adam (adaptive moment estimation), mini-batch training
Initialisation:          He initialisation for ReLU layers
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax. Subtracting the row max first is a numerical
    stability trick: exp() of large logits would overflow to inf, but
    softmax(z) == softmax(z - c) for any constant c."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class MLP:
    """Fully-connected classifier for tabular / 2-D point data.

    Parameters
    ----------
    layer_sizes : e.g. [2, 32, 32, 2] = 2 inputs, two hidden layers of
        32 ReLU units, 2 output classes.
    learning_rate, l2 : Adam step size and L2 weight-decay strength.
    seed : makes weight initialisation and batch shuffling reproducible.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        learning_rate: float = 0.01,
        l2: float = 1e-4,
        seed: int = 42,
    ):
        if len(layer_sizes) < 2:
            raise ValueError("need at least an input and an output layer")
        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.l2 = l2
        rng = np.random.default_rng(seed)
        self.rng = rng
        # He initialisation: weights ~ N(0, sqrt(2 / fan_in)).  This keeps
        # activation variance roughly constant through ReLU layers, which
        # avoids vanishing/exploding signals at the start of training.
        self.weights: list[np.ndarray] = [
            rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:])
        ]
        self.biases: list[np.ndarray] = [
            np.zeros(fan_out) for fan_out in layer_sizes[1:]
        ]
        # Adam state: first moment (mean) and second moment (variance)
        # estimates per parameter, plus a step counter for bias correction.
        self._m_w = [np.zeros_like(w) for w in self.weights]
        self._v_w = [np.zeros_like(w) for w in self.weights]
        self._m_b = [np.zeros_like(b) for b in self.biases]
        self._v_b = [np.zeros_like(b) for b in self.biases]
        self._step = 0
        # Feature standardisation statistics, fitted on the training set
        # and saved with the model so prediction uses identical scaling.
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    # ------------------------------------------------------------- forward
    def _forward(self, X: np.ndarray):
        """Return (probabilities, cache). The cache holds every layer's
        pre-activation (z) and activation (a); backprop needs them."""
        activations = [X]
        pre_activations = []
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            pre_activations.append(z)
            is_output = i == len(self.weights) - 1
            a = softmax(z) if is_output else relu(z)
            activations.append(a)
        return a, (activations, pre_activations)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._standardise(np.asarray(X, dtype=float), fit=False)
        probs, _ = self._forward(X)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ---------------------------------------------------------------- loss
    @staticmethod
    def _one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
        out = np.zeros((len(y), num_classes))
        out[np.arange(len(y)), y] = 1.0
        return out

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean cross-entropy + L2 penalty (on raw, unstandardised X the
        caller is responsible -- training code passes standardised data
        through _loss_and_gradients; this public helper standardises)."""
        X_std = self._standardise(np.asarray(X, dtype=float), fit=False)
        value, _, _ = self._loss_and_gradients(X_std, np.asarray(y))
        return value

    def _loss_and_gradients(self, X: np.ndarray, y: np.ndarray):
        """Forward pass, then manual backpropagation.

        Key derivative: for softmax + cross-entropy combined, the gradient
        w.r.t. the output logits simplifies beautifully to
        ``(predicted_probabilities - one_hot_label) / batch_size``.
        From there the chain rule walks backwards layer by layer:
        dW = a_prev^T @ delta,  db = sum(delta),
        delta_prev = (delta @ W^T) * relu'(z_prev),  where relu'(z) = z > 0.
        """
        n = len(X)
        probs, (activations, pre_activations) = self._forward(X)
        targets = self._one_hot(y, self.layer_sizes[-1])
        # Clip away from 0 so log() never sees log(0) = -inf.
        clipped = np.clip(probs, 1e-12, 1.0)
        data_loss = -float(np.mean(np.sum(targets * np.log(clipped), axis=1)))
        reg_loss = 0.5 * self.l2 * sum(float(np.sum(w * w)) for w in self.weights)

        grad_w: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        grad_b: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        delta = (probs - targets) / n  # d loss / d output logits
        for i in reversed(range(len(self.weights))):
            grad_w[i] = activations[i].T @ delta + self.l2 * self.weights[i]
            grad_b[i] = np.sum(delta, axis=0)
            if i > 0:
                delta = (delta @ self.weights[i].T) * (pre_activations[i - 1] > 0)
        return data_loss + reg_loss, grad_w, grad_b

    # ------------------------------------------------------------- training
    def _standardise(self, X: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            self.std_[self.std_ == 0] = 1.0  # constant feature: leave as-is
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def _adam_update(self, grad_w, grad_b, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam step: keep running averages of the gradient (m) and its
        square (v); divide by sqrt(v) so parameters with consistently large
        gradients take smaller effective steps and vice versa."""
        self._step += 1
        t = self._step
        for params, grads, ms, vs in (
            (self.weights, grad_w, self._m_w, self._v_w),
            (self.biases, grad_b, self._m_b, self._v_b),
        ):
            for i in range(len(params)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * grads[i]
                vs[i] = beta2 * vs[i] + (1 - beta2) * grads[i] ** 2
                m_hat = ms[i] / (1 - beta1 ** t)   # bias correction
                v_hat = vs[i] / (1 - beta2 ** t)
                params[i] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 200,
        batch_size: int = 32,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        X_std = self._standardise(X, fit=True)
        history: dict[str, list[float]] = {"loss": [], "train_acc": [], "val_acc": []}
        n = len(X_std)
        for epoch in range(epochs):
            order = self.rng.permutation(n)  # shuffle -> fresh mini-batches
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                _, grad_w, grad_b = self._loss_and_gradients(X_std[idx], y[idx])
                self._adam_update(grad_w, grad_b)
            epoch_loss, _, _ = self._loss_and_gradients(X_std, y)
            history["loss"].append(epoch_loss)
            history["train_acc"].append(self.accuracy(X, y))
            if X_val is not None and y_val is not None:
                history["val_acc"].append(self.accuracy(X_val, y_val))
            if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
                msg = (f"epoch {epoch:4d}  loss {epoch_loss:.4f}  "
                       f"train_acc {history['train_acc'][-1]:.3f}")
                if history["val_acc"]:
                    msg += f"  val_acc {history['val_acc'][-1]:.3f}"
                print(msg)
        return history

    # ---------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Save weights + standardisation stats to a single .npz file."""
        arrays: dict[str, np.ndarray] = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"] = w
            arrays[f"b{i}"] = b
        if self.mean_ is not None:
            arrays["mean"] = self.mean_
            arrays["std"] = self.std_
        arrays["meta"] = np.array(json.dumps({
            "layer_sizes": self.layer_sizes,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
        }))
        np.savez(Path(path), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            model = cls(meta["layer_sizes"],
                        learning_rate=meta["learning_rate"], l2=meta["l2"])
            model.weights = [data[f"W{i}"] for i in range(len(model.weights))]
            model.biases = [data[f"b{i}"] for i in range(len(model.biases))]
            if "mean" in data:
                model.mean_ = data["mean"]
                model.std_ = data["std"]
            # Fresh optimiser state sized to the loaded parameters.
            model._m_w = [np.zeros_like(w) for w in model.weights]
            model._v_w = [np.zeros_like(w) for w in model.weights]
            model._m_b = [np.zeros_like(b) for b in model.biases]
            model._v_b = [np.zeros_like(b) for b in model.biases]
        return model
