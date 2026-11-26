#!/usr/bin/env python3
"""Independent NumPy implementation of the same network, for an exact-match check.

Starting from the C++ program's initial weights and replaying its batch order,
this trains epoch by epoch in float32 (or float64 with --f64) and compares the
weights after every epoch with the ones ./fnn dumped via --dump-epochs.

  reference_numpy.py --train blobs3_train.csv --prefix out/run \
      --hidden 8,6 --activation tanh --output softmax \
      --lr 0.05 --batch 16 --momentum 0.9 --l2 0.001 --epochs 5

reads  out/run.epoch0.weights            (initial weights)
       out/run.epoch<E>.order            (row order of epoch E)
       out/run.epoch<E>.weights          (C++ weights after epoch E)
prints the max |numpy - fnn| per epoch and exits 1 if any exceeds --tol.

The math is the textbook one written directly with NumPy array operations;
nothing is shared with the C++ code except the weight-file format.
"""
import argparse
import csv
import sys

import numpy as np


def load_csv(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    X = np.array([[float(v) for v in r[:-1]] for r in rows[1:]], dtype=np.float64)
    labels = [r[-1].strip() for r in rows[1:]]
    return X, labels


def encode(labels):
    """Same rule as src/data.cpp: non-negative ints are used as-is, else sorted strings."""
    if all(s.isdigit() for s in labels):
        y = np.array([int(s) for s in labels])
        return y, max(int(y.max()) + 1, 2)
    names = sorted(set(labels))
    idx = {s: i for i, s in enumerate(names)}
    return np.array([idx[s] for s in labels]), max(len(names), 2)


def load_weights(path, dtype):
    tokens = []
    with open(path) as f:
        for line in f:
            tokens += line.split("#", 1)[0].split()
    layers, p = [], 0
    while p < len(tokens):
        assert tokens[p] == "layer", f"{path}: expected 'layer'"
        n_in, n_out = int(tokens[p + 2]), int(tokens[p + 3])
        p += 4
        W = np.array(tokens[p:p + n_in * n_out], dtype=np.float64).reshape(n_in, n_out)
        p += n_in * n_out
        b = np.array(tokens[p:p + n_out], dtype=np.float64)
        p += n_out
        layers.append([W.astype(dtype), b.astype(dtype)])
    return layers


def act(name, Z):
    if name == "sigmoid":
        return 1 / (1 + np.exp(-Z))
    if name == "tanh":
        return np.tanh(Z)
    return np.maximum(Z, 0)


def act_deriv_from_output(name, A):
    if name == "sigmoid":
        return A * (1 - A)
    if name == "tanh":
        return 1 - A * A
    return (A > 0).astype(A.dtype)


def train_step(layers, vel, X, T, args, dtype):
    """One mini-batch: forward, error terms, gradients, then update all layers."""
    B = X.shape[0]
    # Forward pass: O = f(O_prev @ W + theta)
    outs = [X]
    for li, (W, b) in enumerate(layers):
        Z = outs[-1] @ W + b
        last = li == len(layers) - 1
        if last and args.output == "softmax":
            E = np.exp(Z - Z.max(axis=1, keepdims=True))
            outs.append(E / E.sum(axis=1, keepdims=True))
        elif last:
            outs.append(act("sigmoid", Z))
        else:
            outs.append(act(args.activation, Z))

    # Output error (as dE/dI, averaged over the batch)
    O = outs[-1]
    delta = (O - T) / dtype(B)
    if args.output == "sigmoid":
        delta = delta * O * (1 - O)

    # Backward: gradients for every layer, using the current (old) weights
    grads = [None] * len(layers)
    for li in range(len(layers) - 1, -1, -1):
        W, b = layers[li]
        gW = outs[li].T @ delta + dtype(args.l2) * W
        gb = delta.sum(axis=0)
        grads[li] = (gW, gb)
        if li > 0:
            delta = (delta @ W.T) * act_deriv_from_output(args.activation, outs[li])

    # Update
    lr, mom = dtype(args.lr), dtype(args.momentum)
    for li, ((W, b), (gW, gb)) in enumerate(zip(layers, grads)):
        if args.momentum == 0:
            layers[li] = [W - lr * gW, b - lr * gb]
        else:
            vel[li][0] = mom * vel[li][0] - lr * gW
            vel[li][1] = mom * vel[li][1] - lr * gb
            layers[li] = [W + vel[li][0], b + vel[li][1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--prefix", required=True, help="--dump-epochs prefix used for ./fnn")
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--activation", default="sigmoid")
    ap.add_argument("--output", default="softmax")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--f64", action="store_true")
    args = ap.parse_args()
    dtype = np.float64 if args.f64 else np.float32

    Xall, labels = load_csv(args.train)
    y, K = encode(labels)
    Xall = Xall.astype(dtype)
    n_out = 1 if (args.output == "sigmoid" and K == 2) else K
    if n_out == 1:
        Tall = y.reshape(-1, 1).astype(dtype)
    else:
        Tall = np.eye(K, dtype=dtype)[y]

    layers = load_weights(args.prefix + ".epoch0.weights", dtype)
    assert layers[-1][0].shape[1] == n_out, "output size mismatch"
    vel = [[np.zeros_like(W), np.zeros_like(b)] for W, b in layers]
    n = Xall.shape[0]
    B = n if args.batch <= 0 or args.batch > n else args.batch

    worst = 0.0
    print(f"{'epoch':>5} {'max|numpy-fnn|':>15} {'max|w|':>8}")
    for e in range(1, args.epochs + 1):
        order = np.loadtxt(f"{args.prefix}.epoch{e}.order", dtype=np.int64, ndmin=1)
        assert sorted(order.tolist()) == list(range(n)), "order file is not a permutation"
        for s in range(0, n, B):
            idx = order[s:s + B]
            train_step(layers, vel, Xall[idx], Tall[idx], args, dtype)
        ref = load_weights(f"{args.prefix}.epoch{e}.weights", np.float64)
        diff = max(max(np.abs(W.astype(np.float64) - rW).max(), np.abs(b.astype(np.float64) - rb).max())
                   for (W, b), (rW, rb) in zip(layers, ref))
        wmax = max(np.abs(rW).max() for rW, _ in ref)
        worst = max(worst, diff)
        print(f"{e:>5} {diff:>15.3e} {wmax:>8.3f}")
    ok = worst <= args.tol
    print(f"NUMPY_MATCH max_abs_diff={worst:.3e} tol={args.tol:.0e} {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
