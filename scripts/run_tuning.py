#!/usr/bin/env python3
"""Part B: a small combined grid around the Part A optimum, then a 3-seed confirmation.

For each of chess, connect4, adult, covertype_200k (70/30 split):
 1. From results/sweeps.csv, rank each factor's values by mean validation accuracy
    over the 3 seeds; values with a diverged seed are ranked last.
 2. Grid (seed 1): top-2 hidden widths x top-2 depths x top-2 learning rates x top-2
    batch sizes = 16 configs. Activation (+ its init), momentum, output and L2 are
    fixed: at their best sweep value if that beats the sanity value by >= 0.1 points
    of mean validation accuracy, else at the sanity value. Max 100 epochs, patience 5.
 3. covertype_200k only (1x64 underfits): extra wider/deeper nets 2x128 and 3x128 with
    up to 200 epochs and 2x256 with up to 100, each at the top-2 learning rates,
    patience 10. Cost cut: every covertype candidate must satisfy
    params x max_epochs <= 8.4M (2x256 at 100 epochs). The winner is rerun in 5-fold
    CV on the full 581k-row covertype (Part C) and in sklearn (Part D), and e.g.
    3x256 at 200 epochs would take ~2.75 h for the fnn CV alone, so 3x256 and 2x256
    beyond 100 epochs are not tried. Grid configs over the cap are skipped and listed.
 4. The config with the highest validation accuracy wins (ties: fewer parameters).
    It is rerun with seeds 2 and 3; seed 1 is reused from the grid.
The test set is never used for a choice; test accuracy is only reported.
Mushroom uses the sanity config (it reaches 100% test accuracy already).

-> results/tuning.csv (one row per run), results/tuned_configs.csv (chosen config per dataset)
Resumable: finished runs are skipped.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import (BASE, PROC, RESULTS, SEEDS, SWEEP_DATASETS, ResumableCSV, cfg_args, cfg_str, fmt_hms,  # noqa
                    mean_std, parse_cfg, read_csv, run_fnn)
from run_sweeps import FACTORS, result_row  # noqa: E402

COST_CAP = 8.4e6  # params x max_epochs, covertype family only
MIN_GAIN = 0.001  # validation accuracy a fixed factor must gain over the sanity value
FIELDS = ["dataset", "stage", "config_id", "config", "seed", "status", "epochs", "train_acc", "val_acc", "test_acc",
          "macro_f1", "params", "train_ms", "ms_per_epoch", "peak_rss_kb", "load_ms", "predict_ms", "val_loss", "wall_s",
          "reused_from"]
TUNED_FIELDS = ["dataset", "config", "val_acc_mean", "test_acc_mean", "test_acc_std", "macro_f1_mean", "epochs_mean",
                "params", "train_ms_mean", "sanity_test_acc_mean", "sanity_test_acc_std", "improvement_points"]


def n_params(d_in, hidden, k_out):
    sizes = [d_in] + [int(h) for h in hidden.split(",")] + [k_out]
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))


def ranked(sweeps, name, factor):
    """Values of one factor, best mean validation accuracy first; any diverged seed ranks last."""
    out = []
    for value, over in FACTORS[factor]:
        rows = [r for r in sweeps if r["dataset"] == name and r["factor"] == factor and r["value"] == value]
        m, _ = mean_std(r["val_acc"] for r in rows)
        bad = any(r["status"] != "ok" for r in rows)
        out.append((bad, -(m or 0), value, over))
    out.sort(key=lambda t: (t[0], t[1]))
    return [(v, over, -negm, bad) for bad, negm, v, over in out]


def build_grid(sweeps, name, dims):
    top = {f: ranked(sweeps, name, f) for f in FACTORS}
    best = lambda f: top[f][0][1]  # noqa: E731
    fixed = dict(BASE, epochs="100")
    for f in ("activation", "momentum", "output", "l2"):
        # Keep the sanity value unless another value is better by at least MIN_GAIN in
        # mean validation accuracy, so noise-level differences do not change the config.
        base_val = next(m for v, over, m, bad in top[f] if all(BASE.get(k) == x for k, x in over.items()))
        v0, over0, m0, bad0 = top[f][0]
        if not bad0 and m0 >= base_val + MIN_GAIN:
            fixed.update(over0)
    widths = [v for v, _, _, _ in top["hidden_units"][:2]]
    depths = [int(v) for v, _, _, _ in top["depth"][:2]]
    lrs = [v for v, _, _, _ in top["lr"][:2]]
    batches = [v for v, _, _, _ in top["batch"][:2]]
    grid, skipped = [], []
    cap = name.startswith("covertype")
    d_in, k = dims
    for w in widths:
        for dpt in depths:
            for lr in lrs:
                for b in batches:
                    cfg = dict(fixed, hidden=",".join([w] * dpt), lr=lr, batch=b)
                    grid.append(cfg)
    if name == "covertype_200k":
        for hidden, epochs in (("128,128", 200), ("128,128,128", 200), ("256,256", 100)):
            for lr in lrs:
                grid.append(dict(fixed, hidden=hidden, lr=lr, batch=batches[0], epochs=str(epochs), patience="10"))
    keep = []
    for cfg in grid:
        cost = n_params(d_in, cfg["hidden"], k) * int(cfg["epochs"])
        if cap and cost > COST_CAP:
            skipped.append((cfg_str(cfg), cost))
        elif cfg_str(cfg) not in {cfg_str(c) for c in keep}:
            keep.append(cfg)
    summary = {f: [(v, round(m, 4), bad) for v, _, m, bad in top[f]] for f in FACTORS}
    return keep, skipped, summary


def dims_of(name):
    rows = {r["dataset"]: r for r in read_csv(os.path.join(RESULTS, "dataset_stats.csv"))}
    k = int(rows[name]["classes"])
    return int(rows[name]["input_dim"]), k


def data_args(name):
    return ["--train", os.path.join(PROC, f"{name}.train.csv"), "--test", os.path.join(PROC, f"{name}.test.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--dry-run", action="store_true", help="print the grids and exit")
    a = ap.parse_args()
    sweeps = read_csv(os.path.join(RESULTS, "sweeps.csv"))
    out = ResumableCSV(os.path.join(RESULTS, "tuning.csv"), FIELDS, ["dataset", "stage", "config_id", "seed"])
    t0 = time.time()
    tuned = []
    for name in SWEEP_DATASETS:
        grid, skipped, summary = build_grid(sweeps, name, dims_of(name))
        print(f"\n== {name}: {len(grid)} grid configs")
        for f in ("hidden_units", "depth", "lr", "batch", "activation", "momentum", "output", "l2"):
            print(f"   {f:<12} by val acc: " + ", ".join(f"{v}={m}{'(div)' if b else ''}" for v, m, b in summary[f][:3]))
        for s, cost in skipped:
            print(f"   skipped (params x epochs = {cost / 1e6:.1f}M > {COST_CAP / 1e6:.1f}M): {s}")
        if a.dry_run:
            for i, cfg in enumerate(grid):
                print(f"   g{i:02d} {cfg_str(cfg)}")
            continue
        for i, cfg in enumerate(grid):
            cid = f"g{i:02d}"
            if out.done(dataset=name, stage="grid", config_id=cid, seed=1):
                continue
            status, s, err, wall = run_fnn(data_args(name) + cfg_args(dict(cfg, seed=1)) + ["--log-every", "0"], a.timeout)
            row = out.append(dict(result_row(status, s, wall), dataset=name, stage="grid", config_id=cid,
                                  config=cfg_str(cfg), seed=1))
            print(f"   [{fmt_hms(time.time() - t0)}] {cid} {row['status']:<8} val {row['val_acc']:<8} test {row['test_acc']:<8}"
                  f" ep {row['epochs']:>3} {row['ms_per_epoch']:>9} ms/ep  {row['config']}", flush=True)
        rows = [r for r in out.rows if r["dataset"] == name and r["stage"] == "grid"]
        ok = [r for r in rows if r["status"] == "ok"]
        win = max(ok, key=lambda r: (float(r["val_acc"]), -int(r["params"])))
        print(f"   winner {win['config_id']}: val {win['val_acc']}  {win['config']}")
        for seed in SEEDS:
            if out.done(dataset=name, stage="confirm", config_id=win["config_id"], seed=seed):
                continue
            if seed == 1:
                row = dict(win, stage="confirm", reused_from=f"grid {win['config_id']}")
            else:
                status, s, err, wall = run_fnn(data_args(name) + cfg_args(dict(parse_cfg(win["config"]), seed=seed))
                                               + ["--log-every", "0"], a.timeout)
                row = dict(result_row(status, s, wall), dataset=name, stage="confirm", config_id=win["config_id"],
                           config=win["config"], seed=seed)
            row = out.append(row)
            print(f"   confirm seed {seed}: {row['status']} val {row['val_acc']} test {row['test_acc']}", flush=True)
        conf = [r for r in out.rows if r["dataset"] == name and r["stage"] == "confirm"]
        base = [r for r in sweeps if r["dataset"] == name and r["factor"] == "hidden_units" and r["value"] == "64"]
        tm, ts = mean_std(r["test_acc"] for r in conf)
        bm, bs = mean_std(r["test_acc"] for r in base)
        tuned.append({"dataset": name, "config": win["config"], "val_acc_mean": round(mean_std(r["val_acc"] for r in conf)[0], 6),
                      "test_acc_mean": round(tm, 6), "test_acc_std": round(ts, 6),
                      "macro_f1_mean": round(mean_std(r["macro_f1"] for r in conf)[0], 6),
                      "epochs_mean": round(mean_std(r["epochs"] for r in conf)[0], 1), "params": win["params"],
                      "train_ms_mean": round(mean_std(r["train_ms"] for r in conf)[0], 1),
                      "sanity_test_acc_mean": round(bm, 6), "sanity_test_acc_std": round(bs, 6),
                      "improvement_points": round(100 * (tm - bm), 2)})
    if a.dry_run:
        return
    tuned.append({"dataset": "mushroom", "config": cfg_str(BASE), "improvement_points": 0.0})
    with open(os.path.join(RESULTS, "tuned_configs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TUNED_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(tuned)
    print(f"\nChosen configs ({fmt_hms(time.time() - t0)}):")
    for t in tuned:
        extra = (f"test {100 * t['test_acc_mean']:.2f} ± {100 * t['test_acc_std']:.2f} vs sanity "
                 f"{100 * t['sanity_test_acc_mean']:.2f} ({t['improvement_points']:+.2f} pts)") if "test_acc_mean" in t else "(sanity config)"
        print(f"  {t['dataset']:<15} {extra}\n      {t['config']}")
    print("-> results/tuning.csv, results/tuned_configs.csv")


if __name__ == "__main__":
    main()
