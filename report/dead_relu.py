#!/usr/bin/env python3
"""Dead ReLU units on connect4: the sanity config (1 x 64 ReLU, He init, momentum 0.9,
batch 32, at most 50 epochs, val-frac 0.1, patience 5; scripts/explib.py BASE) trained
with lr 0.01 and lr 0.3, seeds 1-3, exactly as in results/sweeps.csv. For the final
model (after early stopping restored the best weights) it counts the hidden units whose
output is 0 on every training row ("dead"), and reports test accuracy and the fraction
of test rows predicted as the majority class.
  usage: .venv/bin/python report/dead_relu.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from explib import BASE, cfg_args  # noqa: E402

P = os.path.join(ROOT, "data", "processed")


def load_weights(path):
    tok = []
    for line in open(path):
        tok += line.split("#", 1)[0].split()
    layers, p = [], 0
    while p < len(tok):
        n_in, n_out = int(tok[p + 2]), int(tok[p + 3])
        p += 4
        W = np.array(tok[p:p + n_in * n_out], dtype=np.float64).reshape(n_in, n_out)
        p += n_in * n_out
        b = np.array(tok[p:p + n_out], dtype=np.float64)
        p += n_out
        layers.append((W, b))
    return layers


print("connect4, sanity config, 1 x 64 ReLU; dead unit = output 0 on every training row")
print(f"{'lr':>5} {'seed':>4} {'epochs':>6} {'test_acc':>9} {'dead units':>11} {'dead frac':>9} {'pred. majority':>15}")
with tempfile.TemporaryDirectory() as d:
    for lr in ("0.01", "0.3"):
        for seed in (1, 2, 3):
            w, enc, pred = (os.path.join(d, f"{lr}_{seed}.{s}") for s in ("w", "enc", "pred"))
            cfg = dict(BASE, lr=lr, seed=str(seed))
            out = subprocess.run([os.path.join(ROOT, "fnn"), "train", "--train", f"{P}/connect4.train.csv", "--test",
                                  f"{P}/connect4.test.csv", "--log-every", "0", "--dump-weights", w, "--dump-encoded", enc,
                                  "--dump-predictions", pred] + cfg_args(cfg), capture_output=True, text=True, check=True).stdout
            s = dict(kv.split("=", 1) for kv in next(l for l in out.splitlines() if l.startswith("SUMMARY")).split()[1:])
            X = np.loadtxt(enc + ".train.csv", delimiter=",", skiprows=1)[:, :-1]
            (W1, b1), _ = load_weights(w)
            H = np.maximum(X @ W1 + b1, 0.0)
            dead = int((H.max(axis=0) == 0).sum())
            p = np.loadtxt(pred, dtype=int)
            maj = np.bincount(p).argmax()
            print(f"{lr:>5} {seed:>4} {s['epochs']:>6} {s['test_acc']:>9} {dead:>5} of {W1.shape[1]:<3} {dead / W1.shape[1]:>9.3f} "
                  f"{(p == maj).mean():>14.3f}")
print("(training rows = the 90% left after the validation split, as encoded by fnn --dump-encoded; "
      "computed in float64 from the dumped float32 weights)")
