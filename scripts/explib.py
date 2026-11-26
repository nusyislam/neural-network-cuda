"""Shared helpers for the experiment scripts (run_sweeps.py, run_tuning.py, run_bench.py,
compare_classifiers.py, plot.py).

Every experiment writes one CSV and appends one row per finished run (flushed), so a
crash or a stopped terminal loses at most the run in progress. On restart, rows whose
key columns are already present are skipped (ResumableCSV).
"""
import csv
import math
import os
import statistics
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
FNN = os.path.join(ROOT, "fnn")
SEEDS = [1, 2, 3]
SWEEP_DATASETS = ["chess", "connect4", "adult", "covertype_200k"]
CV_DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]

# The sanity configuration (results/sanity.csv), as a dict of fnn options.
BASE = {"hidden": "64", "activation": "relu", "init": "he", "output": "softmax", "lr": "0.01", "momentum": "0.9",
        "batch": "32", "l2": "0", "epochs": "50", "patience": "5", "val-frac": "0.1"}
SINGLE_THREAD_ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def cfg_args(cfg):
    """fnn command-line options for a config dict (keys in a fixed order)."""
    out = []
    for k in sorted(cfg):
        out += [f"--{k}", str(cfg[k])]
    return out


def cfg_str(cfg):
    """Canonical one-line description, used as a key and stored in the CSVs."""
    return " ".join(f"{k}={cfg[k]}" for k in sorted(cfg))


def parse_cfg(s):
    return dict(kv.split("=", 1) for kv in s.split())


def run_fnn(args, timeout=None):
    """Runs ./fnn train with the given arguments. Returns (status, summary dict, stderr, wall_s).
    status: ok | diverged | timeout | error(<code>)."""
    t0 = time.perf_counter()
    try:
        p = subprocess.run([FNN, "train"] + args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", {}, "", round(time.perf_counter() - t0, 1)
    wall = round(time.perf_counter() - t0, 2)
    if p.returncode != 0:
        return f"error({p.returncode})", {}, p.stderr, wall
    line = next(l for l in p.stdout.splitlines() if l.startswith("SUMMARY"))
    s = dict(t.split("=", 1) for t in line.split()[1:])
    return ("diverged" if s.get("diverged") == "1" else "ok"), s, p.stderr, wall


class ResumableCSV:
    """Append-only CSV keyed by some columns. `done(key)` tells whether a row exists."""

    def __init__(self, path, fields, key):
        self.path, self.fields, self.key = path, fields, key
        self.rows = []
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as fh:
                rd = csv.DictReader(fh)
                if rd.fieldnames != fields:
                    raise SystemExit(f"{path}: columns differ from this script's; move the file away to start over")
                self.rows = list(rd)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=fields, lineterminator="\n").writeheader()
        self.index = {self._k(r): r for r in self.rows}

    def _k(self, row):
        return tuple(str(row[k]) for k in self.key)

    def get(self, **key):
        return self.index.get(tuple(str(key[k]) for k in self.key))

    def done(self, **key):
        return self.get(**key) is not None

    def append(self, row):
        row = {f: row.get(f, "") for f in self.fields}
        with open(self.path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=self.fields, lineterminator="\n").writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
        self.rows.append(row)
        self.index[self._k(row)] = row
        return row


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean_std(values):
    v = [x for x in (fnum(x) for x in values) if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def fmt_hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"
