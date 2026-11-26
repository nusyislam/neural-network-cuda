#!/usr/bin/env python3
"""Part C: 5-fold cross-validation and scaling.

  run_bench.py cv       -> results/bench_cv.csv
  run_bench.py scaling  -> results/scaling.csv
  run_bench.py          (both)

cv: data/processed/<name>.folds.csv over <name>.csv (the same stratified folds as
    dtree), for mushroom, chess, connect4, adult, covertype_50k, covertype_200k and
    covertype. Fold k is the test set; the other four folds are the training data,
    and --val-frac 0.1 takes the validation split (early stopping) out of them. Two
    configs: "sanity" (explib.BASE) and "tuned" (results/tuned_configs.csv;
    covertype_50k and covertype use covertype_200k's tuned config, mushroom the
    sanity config). Seed 1 per fold: the folds supply the variation.
scaling, rows: train on all rows of the covertype subsamples dtree's scaling benchmark
    used (covertype_10k, 25k, 50k, 100k, 200k, 400k and the full set in shuffled
    order, covertype_581k; stratified, seed 42, from make_splits.py), sanity
    architecture, exactly 10 epochs, no validation split or early stopping.
scaling, params: covertype_200k.train.csv, hidden units 16 ... 1024 (one layer),
    exactly 5 epochs, no validation split.
Each scaling point is run 3 times (rep 1-3); plots use the median.

Resumable: finished runs are skipped. A run over --timeout seconds is recorded as
"timeout".
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import (BASE, CV_DATASETS, PROC, RESULTS, ResumableCSV, cfg_args, cfg_str, fmt_hms, parse_cfg,  # noqa
                    read_csv, run_fnn)

CV_FIELDS = ["dataset", "config_name", "fold", "status", "config", "train_acc", "val_acc", "test_acc", "macro_f1",
             "epochs", "params", "train_ms", "ms_per_epoch", "predict_ms", "load_ms", "peak_rss_kb", "wall_s"]
SCALING_FIELDS = ["kind", "dataset", "rows", "hidden", "params", "rep", "status", "epochs", "train_ms", "ms_per_epoch",
                  "load_ms", "peak_rss_kb", "wall_s"]
SCALING_ROWS = [("covertype_10k", 10_000), ("covertype_25k", 25_000), ("covertype_50k", 50_000),
                ("covertype_100k", 100_000), ("covertype_200k", 200_000), ("covertype_400k", 400_000),
                ("covertype_581k", 581_012)]  # the list in ~/dtree/scripts/run_bench.py
SCALING_HIDDEN = [16, 32, 64, 128, 256, 512, 1024]
REPS = [1, 2, 3]


def tuned_configs():
    t = {r["dataset"]: r["config"] for r in read_csv(os.path.join(RESULTS, "tuned_configs.csv"))}
    t["covertype_50k"] = t["covertype"] = t["covertype_200k"]
    return t


def fill(row, status, s, wall):
    row["status"], row["wall_s"] = status, wall
    for k in row:
        if k in s:
            row[k] = s[k]
    if s.get("epochs") and float(s["epochs"]) > 0:
        row["ms_per_epoch"] = round(float(s["train_ms"]) / float(s["epochs"]), 3)
    return row


def cv(timeout):
    out = ResumableCSV(os.path.join(RESULTS, "bench_cv.csv"), CV_FIELDS, ["dataset", "config_name", "fold"])
    tuned = tuned_configs()
    t0 = time.time()
    for name in CV_DATASETS:
        for cname, cstr in (("sanity", cfg_str(BASE)), ("tuned", tuned[name])):
            for fold in range(5):
                if out.done(dataset=name, config_name=cname, fold=fold):
                    continue
                args = ["--train", os.path.join(PROC, f"{name}.csv"), "--folds", os.path.join(PROC, f"{name}.folds.csv"),
                        "--fold", str(fold), "--log-every", "0"] + cfg_args(dict(parse_cfg(cstr), seed=1))
                status, s, err, wall = run_fnn(args, timeout)
                if status.startswith("error"):
                    print(err[-2000:], file=sys.stderr)
                row = out.append(fill({f: "" for f in CV_FIELDS} | {"dataset": name, "config_name": cname, "fold": fold,
                                                                     "config": cstr}, status, s, wall))
                print(f"[{fmt_hms(time.time() - t0)}] cv {name:<15} {cname:<6} fold {fold} {row['status']:<8} "
                      f"test {row['test_acc']:<8} ep {row['epochs']:>3} train_ms {row['train_ms']}", flush=True)


def scaling(timeout):
    out = ResumableCSV(os.path.join(RESULTS, "scaling.csv"), SCALING_FIELDS, ["kind", "dataset", "hidden", "rep"])
    t0 = time.time()
    base = dict(BASE, **{"val-frac": "0", "patience": "0"})
    jobs = [("rows", name, n, "64", dict(base, epochs="10"), os.path.join(PROC, f"{name}.csv"),
             os.path.join(PROC, f"{name}.csv")) for name, n in SCALING_ROWS]
    jobs += [("params", "covertype_200k", 140_000, str(h), dict(base, hidden=str(h), epochs="5"),
              os.path.join(PROC, "covertype_200k.train.csv"), os.path.join(PROC, "covertype_200k.test.csv"))
             for h in SCALING_HIDDEN]
    for rep in REPS:  # reps outermost, so repeated measurements are spread out in time
        for kind, name, n, hidden, cfg, tr, te in jobs:
            if out.done(kind=kind, dataset=name, hidden=hidden, rep=rep):
                continue
            status, s, err, wall = run_fnn(["--train", tr, "--test", te, "--log-every", "0"] + cfg_args(dict(cfg, seed=1)),
                                           timeout)
            row = out.append(fill({f: "" for f in SCALING_FIELDS} | {"kind": kind, "dataset": name, "rows": n,
                                                                     "hidden": hidden, "rep": rep}, status, s, wall))
            print(f"[{fmt_hms(time.time() - t0)}] scaling {kind:<6} {name:<15} hidden {hidden:>4} rep {rep} "
                  f"{row['status']} {row['ms_per_epoch']} ms/epoch, peak {row['peak_rss_kb']} KB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["cv", "scaling"], choices=["cv", "scaling"])
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    if "cv" in a.parts:
        cv(a.timeout)
    if "scaling" in a.parts:
        scaling(a.timeout)


if __name__ == "__main__":
    main()
