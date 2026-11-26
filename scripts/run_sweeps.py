#!/usr/bin/env python3
"""Part A: one-factor-at-a-time parameter sweeps and learning curves.

  run_sweeps.py sweeps   -> results/sweeps.csv
  run_sweeps.py curves   -> results/curves.csv
  run_sweeps.py          (both)

Datasets: chess, connect4, adult, covertype_200k (70/30 split; mushroom is left out
because nearly every configuration reaches 100%). Each sweep starts from the sanity
configuration (explib.BASE: 1x64 ReLU, softmax, He init, lr 0.01, momentum 0.9,
batch 32, at most 50 epochs, --val-frac 0.1, patience 5) and changes one factor.
Seeds 1, 2, 3. The validation split comes from the training file; the test file
is only evaluated, never used for any choice.

A configuration that appears in several factors (e.g. the base config) is run once
per (dataset, seed); later rows copy its results and name the source in reused_from.
Runs with a NaN/inf validation loss, or one above 10x its value before training,
stop and are recorded with status "diverged" (fnn's diverged=1).

Resumable: rows already in the CSV are skipped. Each row is appended as soon as its
run finishes.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import (BASE, PROC, RESULTS, SEEDS, SWEEP_DATASETS, ResumableCSV, cfg_args, cfg_str,  # noqa: E402
                    fmt_hms, run_fnn)

ACTIVATIONS = {"relu+he": {"activation": "relu", "init": "he"},
               "sigmoid+xavier": {"activation": "sigmoid", "init": "xavier"},
               "tanh+xavier": {"activation": "tanh", "init": "xavier"},
               "sigmoid+uniform": {"activation": "sigmoid", "init": "uniform"}}

# factor -> list of (value label, overrides of BASE)
FACTORS = {
    "hidden_units": [(str(h), {"hidden": str(h)}) for h in (2, 4, 8, 16, 32, 64, 128, 256)],
    "depth": [(str(d), {"hidden": ",".join(["64"] * d)}) for d in (1, 2, 3)],
    "activation": [(k, v) for k, v in ACTIVATIONS.items()],
    "lr": [(v, {"lr": v}) for v in ("0.0003", "0.001", "0.003", "0.01", "0.03", "0.1", "0.3")],
    "batch": [(v, {"batch": v}) for v in ("1", "8", "32", "128", "512", "0")],
    "momentum": [(v, {"momentum": v}) for v in ("0", "0.5", "0.9")],
    "output": [("softmax+ce", {"output": "softmax"}), ("sigmoid+se", {"output": "sigmoid"})],
    "l2": [(v, {"l2": v}) for v in ("0", "1e-5", "1e-4", "1e-3", "1e-2")],
}
# Epoch caps per (dataset, factor, value), to stay within the time budget. None were needed:
# batch 1 on covertype_200k costs ~0.22 s/epoch, i.e. at most ~11 s for 50 epochs.
EPOCH_CAPS = {}

SWEEP_FIELDS = ["dataset", "factor", "value", "seed", "status", "config", "epochs", "train_acc", "val_acc", "test_acc",
                "macro_f1", "params", "train_ms", "ms_per_epoch", "peak_rss_kb", "load_ms", "predict_ms", "val_loss",
                "wall_s", "reused_from"]
CURVE_FIELDS = ["dataset", "seed", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"]


def data_args(name):
    return ["--train", os.path.join(PROC, f"{name}.train.csv"), "--test", os.path.join(PROC, f"{name}.test.csv")]


def result_row(status, s, wall):
    row = {"status": status, "wall_s": wall}
    for k in ("epochs", "train_acc", "val_acc", "test_acc", "macro_f1", "params", "train_ms", "peak_rss_kb", "load_ms",
              "predict_ms", "val_loss"):
        row[k] = s.get(k, "")
    if s.get("epochs") and float(s["epochs"]) > 0:
        row["ms_per_epoch"] = round(float(s["train_ms"]) / float(s["epochs"]), 3)
    return row


def plan():
    for name in SWEEP_DATASETS:
        for factor, values in FACTORS.items():
            for value, over in values:
                cfg = dict(BASE, **over)
                if (name, factor, value) in EPOCH_CAPS:
                    cfg["epochs"] = str(EPOCH_CAPS[(name, factor, value)])
                for seed in SEEDS:
                    yield name, factor, value, seed, cfg


def sweeps(timeout):
    out = ResumableCSV(os.path.join(RESULTS, "sweeps.csv"), SWEEP_FIELDS, ["dataset", "factor", "value", "seed"])
    by_cfg = {(r["dataset"], r["config"], r["seed"]): r for r in out.rows if not r["reused_from"]}
    todo = list(plan())
    t0 = time.time()
    ran = 0
    for i, (name, factor, value, seed, cfg) in enumerate(todo):
        if out.done(dataset=name, factor=factor, value=value, seed=seed):
            continue
        row = {"dataset": name, "factor": factor, "value": value, "seed": seed, "config": cfg_str(cfg)}
        src = by_cfg.get((name, row["config"], str(seed)))
        if src:
            row.update({k: src[k] for k in SWEEP_FIELDS if k not in row and k != "reused_from"})
            row["reused_from"] = f"{src['factor']}={src['value']}"
        else:
            status, s, err, wall = run_fnn(data_args(name) + cfg_args(dict(cfg, seed=seed)) + ["--log-every", "0"], timeout)
            if status.startswith("error"):
                print(err[-2000:], file=sys.stderr)
            row.update(result_row(status, s, wall))
            ran += 1
        row = out.append(row)
        if not row["reused_from"]:
            by_cfg[(name, row["config"], str(seed))] = row
        el = time.time() - t0
        print(f"[{i + 1:>3}/{len(todo)} {fmt_hms(el)}] {name:<15} {factor:<12} {value:<16} seed {seed} "
              f"{row['status']:<8} ep {row['epochs']:>3} val {row['val_acc']:<8} test {row['test_acc']:<8} "
              f"{row['ms_per_epoch']:>9} ms/ep{'  (reused ' + row['reused_from'] + ')' if row['reused_from'] else ''}",
              flush=True)
    print(f"sweeps: {ran} runs in {fmt_hms(time.time() - t0)} -> results/sweeps.csv")


def curves(timeout):
    """Sanity config, early stopping off, 100 epochs, seed 1; every epoch logged."""
    out = ResumableCSV(os.path.join(RESULTS, "curves.csv"), CURVE_FIELDS, ["dataset", "seed", "epoch"])
    cfg = dict(BASE, epochs="100", patience="0")
    for name in SWEEP_DATASETS:
        if out.done(dataset=name, seed=1, epoch=100):
            continue
        t0 = time.time()
        status, s, err, wall = run_fnn(data_args(name) + cfg_args(dict(cfg, seed=1)) + ["--log-every", "1"], timeout)
        pat = re.compile(r"^epoch\s+(\d+)\s+loss (\S+)\s+train_acc (\S+)\s+val_loss (\S+)\s+val_acc (\S+)", re.M)
        n = 0
        for m in pat.finditer(err):
            if not out.done(dataset=name, seed=1, epoch=m.group(1)):
                out.append({"dataset": name, "seed": 1, "epoch": m.group(1), "train_loss": m.group(2),
                            "train_acc": m.group(3), "val_loss": m.group(4), "val_acc": m.group(5)})
                n += 1
        print(f"curves {name:<15} {status} {n} epochs logged in {fmt_hms(time.time() - t0)}", flush=True)


def summary():
    """Mean test accuracy per (factor value, dataset) -> results/sweeps_summary.md (also printed).
    ± is the std over seeds; † marks values where seeds diverged (mean over the others; "div" if all did)."""
    from explib import mean_std, read_csv
    rows = read_csv(os.path.join(RESULTS, "sweeps.csv"))
    md = ["# Part A sweeps: test accuracy % (mean ± std over seeds 1-3)", "",
          "One factor changed at a time from the sanity config. Model choice in Part B uses validation accuracy;",
          "test accuracy is shown here only as the outcome. † = some seeds diverged (mean over the rest), "
          "div = all diverged. Generated by `scripts/run_sweeps.py summary`.", ""]
    for factor, values in FACTORS.items():
        md += [f"## {factor}", "", "| value | " + " | ".join(SWEEP_DATASETS) + " | ms/epoch (" + SWEEP_DATASETS[-1] + ") |",
               "|---|" + "---|" * (len(SWEEP_DATASETS) + 1)]
        for value, _ in values:
            cells = []
            for name in SWEEP_DATASETS:
                rs = [r for r in rows if r["dataset"] == name and r["factor"] == factor and r["value"] == value]
                ok = [r for r in rs if r["status"] == "ok"]
                if not ok:
                    cells.append("div" if rs else "–")
                    continue
                m, s = mean_std(r["test_acc"] for r in ok)
                cells.append(f"{100 * m:.2f} ± {100 * s:.2f}" + ("†" if len(ok) < len(rs) else ""))
            t, _ = mean_std(r["ms_per_epoch"] for r in rows if r["dataset"] == SWEEP_DATASETS[-1]
                            and r["factor"] == factor and r["value"] == value)
            label = "full" if factor == "batch" and value == "0" else value
            md.append(f"| {label} | " + " | ".join(cells) + (f" | {t:.0f} |" if t is not None else " | – |"))
        md.append("")
    with open(os.path.join(RESULTS, "sweeps_summary.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["sweeps", "curves", "summary"], choices=["sweeps", "curves", "summary"])
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    if "sweeps" in a.parts:
        sweeps(a.timeout)
    if "curves" in a.parts:
        curves(a.timeout)
    if "summary" in a.parts:
        summary()


if __name__ == "__main__":
    main()
