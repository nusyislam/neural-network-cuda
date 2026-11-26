#!/usr/bin/env python3
"""Per-dataset statistics -> results/dataset_stats.csv.

Attribute types and the encoded input dimension come from ./fnn's own encoder
(the "fnn: encoding:" stderr line of a 0-epoch run), not from a Python copy of it.

  rows, class distribution, majority baseline   over data/processed/<name>.csv
  categorical / continuous                       inferred on the 70/30 training split
  input_dim                                      after one-hot encoding fitted on the training split
                                                 (what the network sees in results/sanity.csv)
  input_dim_full                                 the same, fitted on all of <name>.csv
  majority_test                                  accuracy of predicting the training split's
                                                 majority class on the test split

usage: dataset_stats.py [--bin ./fnn]
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]


def encoding(binary, train, test):
    p = subprocess.run([binary, "train", "--train", train, "--test", test, "--epochs", "0", "--log-every", "0"],
                       capture_output=True, text=True, check=True)
    m = re.search(r"input_dim=(\d+) categorical=(\d+) continuous=(\d+) classes=(\d+)", p.stderr)
    return [int(g) for g in m.groups()]


def labels(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        return Counter(r[-1] for r in rd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "fnn"))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    out_rows = []
    for name in DATASETS:
        full, tr, te = (os.path.join(PROC, f"{name}{s}.csv") for s in ("", ".train", ".test"))
        for p in (full, tr, te):
            if not os.path.exists(p):
                sys.exit(f"missing {p}; run `make data` first")
        dim, cat, cont, k = encoding(a.bin, tr, te)
        dim_full, _, _, _ = encoding(a.bin, full, full)
        cls = labels(full)
        n = sum(cls.values())
        dist = sorted(cls.items(), key=lambda kv: (-kv[1], kv[0]))
        tr_major = max(labels(tr).items(), key=lambda kv: (kv[1], kv[0]))[0]
        te_cls = labels(te)
        out_rows.append({
            "dataset": name,
            "rows": n,
            "train_rows": sum(labels(tr).values()),
            "test_rows": sum(te_cls.values()),
            "attributes": cat + cont,
            "categorical": cat,
            "continuous": cont,
            "input_dim": dim,
            "input_dim_full": dim_full,
            "classes": k,
            "class_distribution": " ".join(f"{c}:{v}" for c, v in dist),
            "majority_baseline": round(dist[0][1] / n, 4),
            "majority_test": round(te_cls[tr_major] / sum(te_cls.values()), 4),
        })

    out = os.path.join(RESULTS, "dataset_stats.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"{'dataset':<15} {'rows':>7} {'cat/cont':>8} {'in_dim':>6} {'cls':>3} {'majority':>8} {'maj_test':>8}  class distribution")
    for r in out_rows:
        print(f"{r['dataset']:<15} {r['rows']:>7} {str(r['categorical']) + '/' + str(r['continuous']):>8} {r['input_dim']:>6} "
              f"{r['classes']:>3} {100 * r['majority_baseline']:>7.2f}% {100 * r['majority_test']:>7.2f}%  {r['class_distribution']}")
    print(f"-> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
