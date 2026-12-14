# Neural Network From Scratch

A multi-layer perceptron (MLP) classifier implemented with **NumPy only** —
no TensorFlow, no PyTorch, no autograd, no scikit-learn. The forward pass,
manual backpropagation, the Adam optimiser, feature standardisation,
mini-batch training, and even the datasets and train/test split are all
written explicitly so every step of how a neural network learns can be
inspected and explained.

## Results (verified by actually running it)

Default run — two-moons dataset, 2,000 samples, 80/20 split, layers
`[2, 32, 32, 2]`, 200 epochs, seed 42:

```
dataset=moons  samples=2000  train=1600  test=400  layers=[2, 32, 32, 2]
epoch    0  loss 0.2004  train_acc 0.907  val_acc 0.895
epoch   20  loss 0.0450  train_acc 0.987  val_acc 0.970
...
epoch  199  loss 0.0418  train_acc 0.985  val_acc 0.968
final loss 0.0418
train accuracy 0.9850 (98.50%)
test  accuracy 0.9675 (96.75%)
weights saved to weights.npz
```

Chance level on this binary problem is 50%, and no straight line can
separate the two moons — **96.75% held-out test accuracy** is the hidden
layers doing real work. A 3-class Gaussian-blobs run (100 epochs) reached
97.33% test accuracy. Both are reproducible from the fixed seed.

## Quick start

```bash
git clone https://github.com/ARTEMIST06/neural-network-from-scratch.git
cd neural-network-from-scratch
pip install -r requirements.txt        # numpy only

python3 -m nn train --dataset moons --epochs 200 --out weights.npz
python3 -m nn predict --weights weights.npz --input 0.5,0.8
python3 -m nn evaluate --weights weights.npz --dataset moons
```

`predict` output for the model above:

```
input [0.5, 0.8]
  class 0: 0.9991
  class 1: 0.0009
predicted class: 0
```

Options: `--dataset {moons,blobs,xor}`, `--samples`, `--hidden 32 32`
(any depth/width), `--lr`, `--batch-size`, `--seed`.

Using it as a library:

```python
from nn import MLP, make_moons, train_test_split

X, y = make_moons(n_samples=2000, seed=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
model = MLP([2, 32, 32, 2], learning_rate=0.01, seed=42)
history = model.fit(X_train, y_train, epochs=200, batch_size=32,
                    X_val=X_test, y_val=y_test, verbose=True)
print(model.accuracy(X_test, y_test))   # 0.9675
model.save("weights.npz")
model = MLP.load("weights.npz")         # weights + scaling stats restored
```

## Architecture

```
nn/
├── __init__.py   public API
├── __main__.py   `python -m nn` entry point
├── cli.py        train / predict / evaluate commands
├── model.py      MLP: forward pass, backprop, Adam, save/load
└── data.py       moons / blobs / XOR generators + train/test split
tests/
└── test_nn.py    7 unittest tests incl. a numerical gradient check
requirements.txt  numpy
```

Network shape (default): `2 -> 32 (ReLU) -> 32 (ReLU) -> 2 (softmax)`,
trained with cross-entropy loss, L2 weight decay (`1e-4`), mini-batches of
32, and Adam at learning rate 0.01.

## How it works

### Forward pass

Each layer computes `z = a_prev @ W + b`, then applies an activation:
ReLU (`max(0, z)`) in hidden layers, softmax on the output layer to turn
raw scores (logits) into class probabilities that sum to 1. Softmax
subtracts the largest logit before exponentiating — mathematically a no-op
(`softmax(z) = softmax(z - c)`), numerically essential, because `exp(1000)`
overflows to `inf`. Every layer's inputs and pre-activations are cached;
backpropagation needs them.

Before any of this, features are **standardised** (`(x - mean) / std`)
using statistics fitted on the training set only. The mean/std are saved
inside the weights file so prediction applies exactly the same scaling —
forgetting this is a classic source of "works in training, broken in
production" bugs.

### Loss

Cross-entropy between the softmax probabilities `p` and the one-hot label
`y`: `loss = -mean(sum(y * log(p)))`, plus an L2 penalty
`0.5 * l2 * sum(W^2)` that discourages huge weights. Probabilities are
clipped at `1e-12` so `log(0)` can never produce `-inf`.

### Backpropagation (manual, no autograd)

The elegant fact this implementation is built around: when softmax and
cross-entropy are combined, the gradient of the loss w.r.t. the output
logits simplifies to

```
delta_output = (predicted_probabilities - one_hot_label) / batch_size
```

From there the chain rule walks backwards through the layers. For layer
`i`, given the incoming error signal `delta`:

```
dW_i       = a_{i-1}^T @ delta + l2 * W_i     (gradient for the weights)
db_i       = sum over batch of delta           (gradient for the biases)
delta_prev = (delta @ W_i^T) * (z_{i-1} > 0)   (pass error back; ReLU
                                                derivative is 1 where the
                                                input was positive, else 0)
```

That is the entire learning algorithm: forward to get predictions,
backward to get a gradient for every parameter, then step each parameter
against its gradient.

**Correctness is proven, not assumed:** the test suite runs a *numerical
gradient check* — every analytic gradient from backprop is compared
against a finite-difference estimate `(loss(w+eps) - loss(w-eps)) / 2eps`
on a small network, and the maximum relative error must be below `1e-5`.
This catches sign errors, transposed matrices, and missing terms that
accuracy alone might hide.

### Adam optimiser

Plain gradient descent uses one step size for every parameter. Adam keeps
two running averages per parameter — `m`, the mean of recent gradients,
and `v`, the mean of their squares — and updates with
`lr * m_hat / (sqrt(v_hat) + eps)`, where the hats are bias corrections
for the early steps when the averages are still warming up. Parameters
with consistently large gradients automatically get smaller effective
steps; rarely-updated parameters get larger ones. In practice this is why
the moons loss drops from ~0.90 to ~0.20 within the first epoch.

### Weight initialisation

He initialisation: weights drawn from `N(0, sqrt(2 / fan_in))`. The
`sqrt(2 / fan_in)` scaling keeps activation variance roughly constant as
signals pass through ReLU layers (which zero out half their inputs), so
the network starts training in a healthy regime instead of with vanished
or exploded activations. Biases start at zero.

### Datasets (generated, no downloads)

- **moons** — two interleaving half-circles with Gaussian noise. Not
  linearly separable; the standard demonstration that hidden layers matter.
- **blobs** — three Gaussian clusters (3-class problem, tests that the
  code is not hard-wired to binary classification).
- **xor** — label = 1 when the signs of x and y agree; the textbook
  problem a single perceptron provably cannot solve.

Synthetic data is deliberate: the project runs anywhere with only NumPy
installed, results are exactly reproducible from the seed, and the
decision boundary is visualisable. The train/test split is a hand-written
seeded shuffle.

### Persistence

`save()` writes one `.npz` containing every weight matrix and bias vector,
the standardisation mean/std, and JSON metadata (layer sizes, learning
rate, L2). `load()` rebuilds the model and fresh Adam state; a test
verifies predictions are bit-identical after a save/load round trip.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

7 tests covering: forward-pass shapes and probabilities summing to 1,
softmax stability at logits around 1000, weight shapes following the
architecture, the numerical gradient check described above, loss
decreasing to under 20% of its initial value with >90% test accuracy on
moons, >90% test accuracy on the 3-class blobs problem, and save/load
round-trip fidelity.

## Honest limitations

- **Tabular/2-D data only.** This is a fully-connected MLP; it has no
  convolutions, recurrence, or attention, so it is the wrong tool for
  images, text, or sequences without feature engineering.
- **Datasets are synthetic.** 96.75% on two moons proves the learning
  machinery works; it says nothing about performance on a real-world
  problem with messy features, class imbalance, or distribution shift.
- No early stopping, learning-rate scheduling, dropout, or batch
  normalisation — training runs a fixed number of epochs. Validation
  accuracy is reported but not used to select the best epoch.
- Pure NumPy on CPU with full-batch matrix ops per mini-batch; fine at this
  scale, orders of magnitude slower than a GPU framework on large data.
- Classification only (softmax + cross-entropy); no regression head.
- The gradient check is O(parameters) forward passes, so it is only run on
  a tiny network in tests, not during real training.

## Possible extensions

Decision-boundary plotting, dropout and learning-rate decay, a regression
mode (linear output + MSE), loading a real CSV dataset, and comparing
against a hand-written logistic-regression baseline to quantify what the
hidden layers add.

## Explaining this project in a viva

1. *"What does backpropagation actually compute?"* — The gradient of the
   loss w.r.t. every weight and bias, by applying the chain rule backwards
   from the output. Each gradient says: nudge this parameter this way to
   reduce the loss.
2. *"Why softmax + cross-entropy together?"* — Softmax gives probabilities;
   cross-entropy punishes confident wrong answers heavily. Combined, their
   gradient simplifies to `prediction - label`, which is both stable and
   easy to implement correctly.
3. *"Why ReLU and not sigmoid in hidden layers?"* — Sigmoid saturates and
   its gradient shrinks toward 0, stalling learning in deep stacks
   (vanishing gradients). ReLU's gradient is exactly 1 for positive inputs.
4. *"Why standardise the inputs?"* — So both features are on the same scale
   and gradients are well-conditioned; otherwise the larger-magnitude
   feature dominates the updates.
5. *"How do you know your gradients are correct?"* — Numerical gradient
   checking in the tests: finite differences vs analytic gradients,
   relative error < 1e-5. Plus the network demonstrably learns
   (50% chance → 96.75% test accuracy on a non-linearly-separable problem).
6. *"What is Adam doing that SGD doesn't?"* — It adapts a per-parameter
   effective learning rate using running averages of the gradient and its
   square, so it converges faster and is less sensitive to the initial
   learning-rate choice.
