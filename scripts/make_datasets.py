#!/usr/bin/env python3
"""Generates the small validation datasets in data/examples/ with fixed seeds.

Pure Python (random module), so the output does not depend on the NumPy version.

  xor.csv                      the 4 XOR points (train = test)
  linsep_train.csv / _test.csv 2-D, two classes separated by a line with a margin
  blobs3_train.csv / _test.csv 2-D, three Gaussian blobs, string class labels

Usage: make_datasets.py OUTDIR
"""
import os
import random
import sys


def write_csv(path, header, rows):
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(x if isinstance(x, str) else f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def split(rows, n_test, rng):
    rows = rows[:]
    rng.shuffle(rows)
    return rows[n_test:], rows[:n_test]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/examples"
    os.makedirs(out, exist_ok=True)

    # XOR
    write_csv(os.path.join(out, "xor.csv"), ["x1", "x2", "class"],
              [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])

    # Linearly separable: class = [x1 + 0.5 x2 - 0.1 > 0], points within 0.1 of the line dropped.
    rng = random.Random(42)
    rows = []
    while len(rows) < 200:
        x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
        s = (x1 + 0.5 * x2 - 0.1) / (1.25 ** 0.5)  # signed distance to the line
        if abs(s) < 0.1:
            continue
        rows.append([x1, x2, 1 if s > 0 else 0])
    tr, te = split(rows, 50, rng)
    write_csv(os.path.join(out, "linsep_train.csv"), ["x1", "x2", "class"], tr)
    write_csv(os.path.join(out, "linsep_test.csv"), ["x1", "x2", "class"], te)

    # Three Gaussian blobs (std 0.5, centres 3 apart), 100 points each, string labels.
    rng = random.Random(7)
    centres = {"red": (0.0, 0.0), "green": (3.0, 0.0), "blue": (1.5, 2.6)}
    rows = []
    for name, (cx, cy) in centres.items():
        for _ in range(100):
            rows.append([rng.gauss(cx, 0.5), rng.gauss(cy, 0.5), name])
    tr, te = split(rows, 75, rng)
    write_csv(os.path.join(out, "blobs3_train.csv"), ["x1", "x2", "class"], tr)
    write_csv(os.path.join(out, "blobs3_test.csv"), ["x1", "x2", "class"], te)
    print(f"wrote datasets to {out}/")


if __name__ == "__main__":
    main()
