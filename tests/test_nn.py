"""Tests for the from-scratch MLP. Run: python -m unittest discover -s tests -v"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import MLP, make_blobs, make_moons, softmax, train_test_split  # noqa: E402


class TestForwardPass(unittest.TestCase):
    def test_shapes_and_probabilities_sum_to_one(self):
        model = MLP([2, 16, 8, 3], seed=0)
        X = np.random.default_rng(0).normal(size=(10, 2))
        probs = model.predict_proba(X)
        self.assertEqual(probs.shape, (10, 3))
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-9)
        self.assertTrue(np.all(probs >= 0))

    def test_softmax_is_numerically_stable_for_large_logits(self):
        probs = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertEqual(int(np.argmax(probs)), 1)

    def test_weight_shapes_follow_layer_sizes(self):
        model = MLP([2, 32, 32, 2], seed=0)
        self.assertEqual([w.shape for w in model.weights],
                         [(2, 32), (32, 32), (32, 2)])
        self.assertEqual([b.shape for b in model.biases],
                         [(32,), (32,), (2,)])


class TestGradients(unittest.TestCase):
    def test_gradient_check_against_numerical_gradients(self):
        """The strongest correctness test for hand-written backprop:
        compare analytic gradients with finite-difference estimates."""
        rng = np.random.default_rng(7)
        X = rng.normal(size=(6, 3))
        y = np.array([0, 1, 2, 1, 0, 2])
        model = MLP([3, 5, 3], l2=1e-3, seed=3)
        _, grad_w, grad_b = model._loss_and_gradients(X, y)

        eps = 1e-5
        max_rel_error = 0.0
        for params, grads in ((model.weights, grad_w), (model.biases, grad_b)):
            for layer in range(len(params)):
                it = np.nditer(params[layer], flags=["multi_index"])
                while not it.finished:
                    idx = it.multi_index
                    original = params[layer][idx]
                    params[layer][idx] = original + eps
                    loss_plus, _, _ = model._loss_and_gradients(X, y)
                    params[layer][idx] = original - eps
                    loss_minus, _, _ = model._loss_and_gradients(X, y)
                    params[layer][idx] = original
                    numerical = (loss_plus - loss_minus) / (2 * eps)
                    analytic = grads[layer][idx]
                    denom = max(1e-8, abs(numerical) + abs(analytic))
                    max_rel_error = max(
                        max_rel_error, abs(numerical - analytic) / denom
                    )
                    it.iternext()
        self.assertLess(max_rel_error, 1e-5,
                        f"gradient check failed: rel error {max_rel_error:.2e}")


class TestLearning(unittest.TestCase):
    def test_loss_decreases_and_moons_are_learned(self):
        X, y = make_moons(n_samples=2000, seed=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
        model = MLP([2, 32, 32, 2], learning_rate=0.01, seed=42)
        initial_loss = model.loss(X_train, y_train)
        history = model.fit(X_train, y_train, epochs=120, batch_size=32)
        self.assertLess(history["loss"][-1], initial_loss * 0.2)
        # Chance level is 50%; a working MLP should clear 90% easily.
        self.assertGreater(model.accuracy(X_test, y_test), 0.90)

    def test_three_class_blobs_are_learned(self):
        X, y = make_blobs(n_samples=1500, seed=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
        model = MLP([2, 32, 32, 3], learning_rate=0.01, seed=42)
        model.fit(X_train, y_train, epochs=100, batch_size=32)
        self.assertGreater(model.accuracy(X_test, y_test), 0.90)


class TestPersistence(unittest.TestCase):
    def test_save_load_round_trip_preserves_predictions(self):
        X, y = make_moons(n_samples=800, seed=1)
        model = MLP([2, 16, 2], seed=1)
        model.fit(X, y, epochs=30)
        before = model.predict_proba(X[:20])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            model.save(path)
            loaded = MLP.load(path)
        np.testing.assert_allclose(loaded.predict_proba(X[:20]), before)
        self.assertEqual(loaded.layer_sizes, [2, 16, 2])
        # Standardisation statistics must survive the round trip too.
        np.testing.assert_allclose(loaded.mean_, model.mean_)


if __name__ == "__main__":
    unittest.main()
