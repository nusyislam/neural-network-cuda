#!/usr/bin/env python3
"""Per-class precision, recall and F1 of the tuned fnn config on the 70/30 test split
(seed 1) of connect4 and adult. Python standard library only.

For each dataset: runs ./fnn with the tuned config (results/tuned_configs.csv, as used
in results/tuning.csv, early stopping included) and --dump-predictions, maps the
predicted class ids back to labels the way fnn numbers them (distinct labels sorted;
src/data.cpp encode_labels), and compares with the label column of the test CSV.
Also checks that its accuracy and macro-F1 equal fnn's own SUMMARY values.
  usage: python3 report/per_class.py
"""
import csv
import os
import subprocess
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "data", "processed")


def tuned():
    with open(os.path.join(ROOT, "results", "tuned_configs.csv"), newline="") as f:
        return {r["dataset"]: dict(kv.split("=", 1) for kv in r["config"].split()) for r in csv.DictReader(f)}


def labels(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        next(rd)
        return [r[-1].strip() for r in rd if r]


cfgs = tuned()
for name in ("connect4", "adult"):
    tr, te = f"{P}/{name}.train.csv", f"{P}/{name}.test.csv"
    cfg = dict(cfgs[name], seed="1")
    args = []
    for k in sorted(cfg):
        args += [f"--{k}", cfg[k]]
    with tempfile.TemporaryDirectory() as d:
        pred_path = os.path.join(d, "pred.txt")
        out = subprocess.run([os.path.join(ROOT, "fnn"), "train", "--train", tr, "--test", te, "--log-every", "0",
                              "--dump-predictions", pred_path] + args, capture_output=True, text=True, check=True).stdout
        pred = [int(x) for x in open(pred_path).read().split()]
    s = dict(kv.split("=", 1) for kv in next(l for l in out.splitlines() if l.startswith("SUMMARY")).split()[1:])
    y_tr, y_te = labels(tr), labels(te)
    classes = sorted(set(y_tr) | set(y_te))  # fnn's numbering (no all-integer labels here)
    assert not all(c.isdigit() for c in classes)
    truth = [classes.index(v) for v in y_te]
    assert len(truth) == len(pred)
    print(f"== {name}: tuned config, seed 1, 70/30 split ({len(truth)} test rows)")
    print(f"   config: {' '.join(f'{k}={v}' for k, v in sorted(cfg.items()))}")
    print(f"   {'class':<8} {'support':>8} {'share':>7} {'predicted':>9} {'precision':>9} {'recall':>7} {'F1':>7}")
    f1s = []
    for k, c in enumerate(classes):
        tp = sum(1 for t, p in zip(truth, pred) if t == k and p == k)
        fp = sum(1 for t, p in zip(truth, pred) if t != k and p == k)
        fn = sum(1 for t, p in zip(truth, pred) if t == k and p != k)
        sup, npred = tp + fn, tp + fp
        prec = tp / npred if npred else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        f1s.append(f1)
        print(f"   {c:<8} {sup:>8} {sup / len(truth):>7.4f} {npred:>9} {prec:>9.4f} {rec:>7.4f} {f1:>7.4f}")
    acc = sum(t == p for t, p in zip(truth, pred)) / len(truth)
    macro = sum(f1s) / len(f1s)
    print(f"   accuracy {acc:.6f} (fnn SUMMARY test_acc {s['test_acc']}); macro-F1 {macro:.6f} "
          f"(fnn SUMMARY macro_f1 {s['macro_f1']}); epochs {s['epochs']}")
    assert abs(acc - float(s["test_acc"])) < 1e-6 and abs(macro - float(s["macro_f1"])) < 1e-6
