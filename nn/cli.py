"""CLI:  python -m nn train | predict | evaluate"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .data import DATASETS, train_test_split
from .model import MLP


def _cmd_train(args) -> int:
    X, y = DATASETS[args.dataset](n_samples=args.samples, seed=args.seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=args.seed)
    num_classes = int(np.max(y)) + 1
    layer_sizes = [X.shape[1], *args.hidden, num_classes]
    model = MLP(layer_sizes, learning_rate=args.lr, seed=args.seed)
    print(f"dataset={args.dataset}  samples={len(X)}  "
          f"train={len(X_train)}  test={len(X_test)}  layers={layer_sizes}")
    history = model.fit(X_train, y_train, epochs=args.epochs,
                        batch_size=args.batch_size,
                        X_val=X_test, y_val=y_test, verbose=True)
    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    print(f"final loss {history['loss'][-1]:.4f}")
    print(f"train accuracy {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"test  accuracy {test_acc:.4f} ({test_acc * 100:.2f}%)")
    model.save(args.out)
    print(f"weights saved to {args.out}")
    return 0


def _cmd_predict(args) -> int:
    model = MLP.load(args.weights)
    try:
        point = np.array([[float(v) for v in args.input.split(",")]])
    except ValueError:
        print("error: --input must look like '0.5,-0.2'", file=sys.stderr)
        return 1
    if point.shape[1] != model.layer_sizes[0]:
        print(f"error: model expects {model.layer_sizes[0]} features, "
              f"got {point.shape[1]}", file=sys.stderr)
        return 1
    probs = model.predict_proba(point)[0]
    print(f"input {point[0].tolist()}")
    for label, prob in enumerate(probs):
        print(f"  class {label}: {prob:.4f}")
    print(f"predicted class: {int(np.argmax(probs))}")
    return 0


def _cmd_evaluate(args) -> int:
    model = MLP.load(args.weights)
    # Same seed as training regenerates the identical dataset/split, so the
    # held-out test set here is exactly the one the model never trained on.
    X, y = DATASETS[args.dataset](n_samples=args.samples, seed=args.seed)
    _, X_test, _, y_test = train_test_split(X, y, seed=args.seed)
    acc = model.accuracy(X_test, y_test)
    print(f"test accuracy {acc:.4f} ({acc * 100:.2f}%) on {len(X_test)} samples")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nn", description="Neural network from scratch (NumPy only)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train an MLP and save its weights")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="moons")
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="weights.npz")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="predict one point, e.g. --input 0.5,-0.2")
    p.add_argument("--weights", default="weights.npz")
    p.add_argument("--input", required=True)
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("evaluate", help="accuracy on the held-out test split")
    p.add_argument("--weights", default="weights.npz")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="moons")
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
