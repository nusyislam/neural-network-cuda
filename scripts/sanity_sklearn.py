#!/usr/bin/env python3
"""Reference for results/sanity.csv: sklearn's MLPClassifier, same split, same encoding.

For every dataset's 70/30 split:
 1. Encode in Python: the same type rule as fnn/dtree (continuous if every
    non-missing value parses as a finite number; "?" and "" are missing), then
    per column, in column order, OneHotEncoder(handle_unknown="ignore") or
    StandardScaler, both fitted on the training split. Missing continuous values
    become 0 (the training mean), as in fnn.
 2. Check that this matrix equals ./fnn's encoding (--dump-encoded, fitted on the
    same rows: no --val-frac) to 1e-5, including feature names. Done in this
    parent process so it does not count towards the reference's memory.
 3. In a fresh child process with OMP/OpenBLAS/MKL threads = 1, fit
    MLPClassifier(hidden_layer_sizes=(64,), activation="relu", solver="sgd",
    learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False,
    batch_size=32, max_iter=50, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=5, alpha=0, random_state=1) on float32 inputs, and record
    accuracy, fit/predict time and peak RSS (VmHWM of the child).

Known differences from fnn (results will not match exactly):
  - init: sklearn uses Glorot uniform for every activation; fnn uses He normal.
  - early stopping: sklearn watches validation *accuracy* (tol 1e-4) and its
    validation split is stratified; fnn watches validation loss, random split.
  - sklearn fits the encoding on the whole training split, and its train_acc is
    over the whole split; fnn fits on the 90% left after the validation split.
  - RNG streams (shuffling, init, split) differ.

Writes results/sanity_sklearn.csv. Runs are serial, timeout 600 s each.

usage: sanity_sklearn.py [--bin ./fnn] [--datasets a,b,...] [--timeout 600]
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
THREAD_VARS = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]
FIELDS = ["dataset", "status", "input_dim", "encoding_max_diff", "train_acc", "test_acc", "macro_f1", "epochs", "params",
          "fit_ms", "predict_ms", "rss_before_fit_kb", "peak_rss_kb", "blas_threads", "wall_s"]


def vm_kb(key):
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return -1


def is_number(s):
    try:
        return math.isfinite(float(s)) and "_" not in s
    except ValueError:
        return False


def encode(name):
    """Returns (Xtr, Xte, feature_names, ytr_labels, yte_labels)."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    read = lambda s: pd.read_csv(os.path.join(PROC, f"{name}.{s}.csv"), dtype=str, keep_default_na=False, na_filter=False)
    return encode_frames(read("train"), read("test"))


def encode_frames(tr, te):
    """fnn's encoding fitted on the string DataFrame `tr`, applied to `tr` and `te`."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    blocks_tr, blocks_te, names = [], [], []
    for col in tr.columns[:-1]:
        vals = tr[col].str.strip()
        present = [v for v in vals.unique() if v not in ("?", "")]
        if all(is_number(v) for v in present):
            to_f = lambda s: pd.to_numeric(s.str.strip().replace({"?": np.nan, "": np.nan}), errors="coerce").to_numpy(float)
            sc = StandardScaler().fit(to_f(tr[col]).reshape(-1, 1))
            blocks_tr.append(np.nan_to_num(sc.transform(to_f(tr[col]).reshape(-1, 1)), nan=0.0))
            blocks_te.append(np.nan_to_num(sc.transform(to_f(te[col]).reshape(-1, 1)), nan=0.0))
            names.append(col)
        else:
            oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(vals.to_frame())
            blocks_tr.append(oh.transform(vals.to_frame()))
            blocks_te.append(oh.transform(te[col].str.strip().to_frame()))
            names += [f"{col}={c}" for c in oh.categories_[0]]
    Xtr = np.hstack(blocks_tr).astype(np.float32)
    Xte = np.hstack(blocks_te).astype(np.float32)
    return Xtr, Xte, names, tr.iloc[:, -1].str.strip().to_numpy(), te.iloc[:, -1].str.strip().to_numpy()


def check_encoding(binary, name, Xtr, Xte, names):
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tests")) as d:
        prefix = os.path.join(d, name)
        subprocess.run([binary, "train", "--train", os.path.join(PROC, f"{name}.train.csv"), "--test",
                        os.path.join(PROC, f"{name}.test.csv"), "--epochs", "0", "--log-every", "0", "--dump-encoded",
                        prefix], check=True, capture_output=True)
        worst = 0.0
        for part, X in (("train", Xtr), ("test", Xte)):
            df = pd.read_csv(f"{prefix}.{part}.csv", dtype=np.float32, keep_default_na=False)
            fnn_names = list(df.columns[:-1])
            if fnn_names != names:
                bad = next(i for i, (a, b) in enumerate(zip(fnn_names + [""] * 9999, names)) if a != b)
                raise SystemExit(f"{name}: feature names differ at {bad}: fnn {fnn_names[bad:bad+3]} vs {names[bad:bad+3]}")
            worst = max(worst, float(np.abs(df.to_numpy()[:, :-1] - X).max()))
    return worst


def child(name):
    import warnings

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neural_network import MLPClassifier
    from threadpoolctl import threadpool_info

    Xtr, Xte, names, ytr, yte = encode(name)
    rss0 = vm_kb("VmRSS")
    clf = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", solver="sgd", learning_rate="constant",
                        learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, batch_size=32, max_iter=50,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, tol=1e-4, alpha=0.0,
                        shuffle=True, random_state=1)
    warnings.simplefilter("ignore", ConvergenceWarning)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    fit_ms = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    pte = clf.predict(Xte)
    predict_ms = 1000 * (time.perf_counter() - t0)
    ptr = clf.predict(Xtr)
    params = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)
    threads = sorted({p["num_threads"] for p in threadpool_info()})
    print(json.dumps({
        "input_dim": Xtr.shape[1], "train_acc": accuracy_score(ytr, ptr), "test_acc": accuracy_score(yte, pte),
        "macro_f1": f1_score(yte, pte, average="macro"), "epochs": clf.n_iter_, "params": params,
        "fit_ms": round(fit_ms, 1), "predict_ms": round(predict_ms, 1), "rss_before_fit_kb": rss0,
        "peak_rss_kb": vm_kb("VmHWM"), "blas_threads": "/".join(map(str, threads)),
    }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "fnn"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        return child(a.child)

    env = dict(os.environ, **{v: "1" for v in THREAD_VARS})
    rows = []
    print(f"{'dataset':<15} {'status':<8} {'dim':>4} {'enc_diff':>9} {'train%':>7} {'test%':>7} {'mF1':>6} {'ep':>3} "
          f"{'fit_ms':>10} {'pred_ms':>8} {'rss_MB':>7} {'thr':>4}")
    for name in a.datasets.split(","):
        Xtr, Xte, names, _, _ = encode(name)
        diff = check_encoding(a.bin, name, Xtr, Xte, names)
        del Xtr, Xte
        row = {"dataset": name, "encoding_max_diff": f"{diff:.2e}"}
        t0 = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", name], env=env, capture_output=True,
                               text=True, timeout=a.timeout)
            row["wall_s"] = round(time.perf_counter() - t0, 1)
            if p.returncode != 0:
                row["status"] = f"error({p.returncode})"
                print(p.stderr, file=sys.stderr)
            else:
                row.update(json.loads(p.stdout.strip().splitlines()[-1]), status="ok")
        except subprocess.TimeoutExpired:
            row.update(status="timeout", wall_s=round(time.perf_counter() - t0, 1))
        rows.append(row)
        if row["status"] == "ok":
            print(f"{name:<15} {'ok':<8} {row['input_dim']:>4} {row['encoding_max_diff']:>9} {100 * row['train_acc']:>7.2f} "
                  f"{100 * row['test_acc']:>7.2f} {row['macro_f1']:>6.4f} {row['epochs']:>3} {row['fit_ms']:>10.0f} "
                  f"{row['predict_ms']:>8.1f} {row['peak_rss_kb'] / 1024:>7.1f} {row['blas_threads']:>4}", flush=True)
        else:
            print(f"{name:<15} {row['status']:<8} enc_diff {row['encoding_max_diff']} after {row['wall_s']} s", flush=True)
            if row["status"] == "timeout":
                print("STOPPING: run exceeded the timeout", file=sys.stderr)
                break
    out = os.path.join(RESULTS, "sanity_sklearn.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"-> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
