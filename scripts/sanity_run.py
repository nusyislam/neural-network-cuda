#!/usr/bin/env python3
"""Sanity run: ./fnn with one fixed configuration on every dataset's 70/30 split.

Config: 1 hidden layer of 64 ReLU units, softmax output, He init, lr 0.01,
momentum 0.9, batch 32, at most 50 epochs, --val-frac 0.1 with patience 5, seed 1.
Per-dataset deviations go in OVERRIDES (with the reason); none were needed.

Runs are serial. A run longer than --timeout seconds (default 600) is killed and
recorded as "timeout". Each run's stderr (per-epoch log) is saved under
results/sanity_logs/<dataset>.log. Writes results/sanity.csv.

usage: sanity_run.py [--bin ./fnn] [--timeout 600] [--datasets a,b,...]
"""
import argparse
import csv
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
CONFIG = ["--hidden", "64", "--activation", "relu", "--output", "softmax", "--init", "he", "--lr", "0.01",
          "--momentum", "0.9", "--batch", "32", "--epochs", "50", "--val-frac", "0.1", "--patience", "5", "--seed", "1"]
OVERRIDES = {}  # name -> extra args appended to CONFIG
FIELDS = ["dataset", "status", "input_dim", "train_acc", "test_acc", "macro_f1", "epochs", "params", "load_ms", "train_ms",
          "predict_ms", "peak_rss_kb", "first_val_loss", "best_val_loss", "wall_s", "config"]


def run(binary, name, timeout):
    args = CONFIG + OVERRIDES.get(name, [])
    cmd = [binary, "train", "--train", os.path.join(PROC, f"{name}.train.csv"),
           "--test", os.path.join(PROC, f"{name}.test.csv"), "--log-every", "1"] + args
    row = {"dataset": name, "config": " ".join(args)}
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        row.update(status="timeout", wall_s=round(time.perf_counter() - t0, 1))
        return row
    row["wall_s"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.join(RESULTS, "sanity_logs"), exist_ok=True)
    with open(os.path.join(RESULTS, "sanity_logs", f"{name}.log"), "w") as fh:
        fh.write(p.stderr)
    if p.returncode != 0:
        row["status"] = f"error({p.returncode})"
        print(p.stderr, file=sys.stderr)
        return row
    kv = dict(t.split("=", 1) for t in next(l for l in p.stdout.splitlines() if l.startswith("SUMMARY")).split()[1:])
    row.update({k: kv[k] for k in FIELDS if k in kv})
    row["input_dim"] = re.search(r"input_dim=(\d+)", p.stderr).group(1)
    vl = [float(m) for m in re.findall(r"val_loss (\S+)  val_acc", p.stderr)]
    row["first_val_loss"], row["best_val_loss"] = (vl[0], min(vl)) if vl else ("", "")
    bad = any(math.isnan(v) or math.isinf(v) for v in vl)
    flat = vl and vl[0] - min(vl) < 1e-3 * max(vl[0], 1e-12)
    row["status"] = "nan" if bad else "flat" if flat else "ok"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "fnn"))
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default=os.path.join(RESULTS, "sanity.csv"))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    print(f"{'dataset':<15} {'status':<8} {'dim':>4} {'train%':>7} {'test%':>7} {'mF1':>6} {'ep':>3} {'params':>7} "
          f"{'load_ms':>8} {'train_ms':>10} {'pred_ms':>8} {'rss_MB':>7}")
    for name in a.datasets.split(","):
        r = run(a.bin, name, a.timeout)
        rows.append(r)
        if "train_acc" in r:
            print(f"{name:<15} {r['status']:<8} {r['input_dim']:>4} {100 * float(r['train_acc']):>7.2f} "
                  f"{100 * float(r['test_acc']):>7.2f} {float(r['macro_f1']):>6.4f} {r['epochs']:>3} {r['params']:>7} "
                  f"{float(r['load_ms']):>8.0f} {float(r['train_ms']):>10.0f} {float(r['predict_ms']):>8.1f} "
                  f"{int(r['peak_rss_kb']) / 1024:>7.1f}", flush=True)
        else:
            print(f"{name:<15} {r['status']:<8} after {r['wall_s']} s", flush=True)
            if r["status"] == "timeout":
                print("STOPPING: run exceeded the timeout", file=sys.stderr)
                break
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"-> {os.path.relpath(a.out, ROOT)}")


if __name__ == "__main__":
    main()
