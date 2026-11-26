#!/usr/bin/env python3
"""Part D: classifier comparison on the same 5 folds.

  compare_classifiers.py copy    copy ~/dtree/results/{compare,bench_cv}.csv to
                                 results/dtree_{compare,bench_cv}.csv, source commit in
                                 results/dtree_source.txt (not re-run)
  compare_classifiers.py run     sklearn MLPClassifier and LogisticRegression per fold
                                 -> results/compare_sklearn.csv
  compare_classifiers.py table   -> results/comparison_table.csv and .md
  compare_classifiers.py         (all three)

New classifiers, per (dataset, fold), each in its own subprocess with every BLAS/OpenMP
library limited to one thread; peak memory is the child's VmHWM (as for fnn):
  sk_mlp  MLPClassifier with each dataset's tuned fnn config (results/tuned_configs.csv;
          covertype_50k/covertype use covertype_200k's, mushroom the sanity config):
          same hidden layers and activation, solver="sgd", constant learning rate,
          classic momentum (nesterovs_momentum=False), batch size, max_iter = max
          epochs, early_stopping with validation_fraction 0.1 and n_iter_no_change =
          patience, random_state 1. L2: sklearn adds alpha/2 * ||W||^2 / batch_size per
          batch while fnn adds l2/2 * ||W||^2, so alpha = l2 * batch_size. Output layer
          is always softmax (sklearn has no squared-error classifier), init is Glorot.
  logreg  LogisticRegression() (lbfgs, C=1, max_iter=1000): no hidden layer.
Encoding: fnn's (one-hot + z-score, see sanity_sklearn.py), fitted on the training folds
only. A run longer than --timeout seconds (default 900) is killed and recorded as
"timeout"; that classifier's remaining folds on that dataset are recorded as
"skipped_after_timeout" and not run. Resumable.

The table combines, per dataset, mean ± std over the 5 folds of: fnn sanity and tuned
(results/bench_cv.csv), dtree with the metric that had the best mean CV accuracy
(best_dtree=1 in dtree's compare.csv; chosen on the test folds, so slightly optimistic)
and dtree_tuned (chosen on a validation split), sk_mlp, logreg, and dtree's naive
Bayes, k-NN, random forest and sklearn DecisionTreeClassifier (gini) rows.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import (BASE, CV_DATASETS, PROC, RESULTS, SINGLE_THREAD_ENV, ResumableCSV, cfg_str, fmt_hms,  # noqa
                    mean_std, parse_cfg, read_csv)

DTREE = os.path.expanduser("~/dtree")
FIELDS = ["dataset", "fold", "classifier", "status", "test_acc", "macro_f1", "fit_ms", "predict_ms", "peak_rss_kb",
          "rss_after_load_kb", "train_rows", "epochs", "config", "wall_s"]
CLASSIFIERS = ["sk_mlp", "logreg"]
TABLE_ORDER = [("fnn_sanity", "fnn (sanity 1x64)"), ("fnn_tuned", "fnn (tuned)"), ("dtree_best", "dtree (best metric)"),
               ("dtree_tuned", "dtree (val-tuned)"), ("sk_mlp", "sklearn MLP (tuned arch)"),
               ("logreg", "LogisticRegression"), ("nb", "naive Bayes"), ("knn", "k-NN (k=5)"),
               ("rf", "random forest (100)"), ("dt_gini", "sklearn DecisionTree (gini)")]


def vm(key):
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return -1


# ----------------------------------------------------------------------------- copy

def git(*args):
    return subprocess.run(["git", "-C", DTREE] + list(args), capture_output=True, text=True, check=True).stdout.strip()


def copy():
    lines = [f"Copied from {DTREE} on {time.strftime('%Y-%m-%d %H:%M:%S %z')} (not re-run).",
             f"dtree HEAD: {git('rev-parse', 'HEAD')} ({git('log', '-1', '--format=%s')})"]
    for src, dst in (("compare.csv", "dtree_compare.csv"), ("bench_cv.csv", "dtree_bench_cv.csv")):
        rel = f"results/{src}"
        shutil.copyfile(os.path.join(DTREE, rel), os.path.join(RESULTS, dst))
        commit = git("log", "-1", "--format=%H %ci %s", "--", rel)
        dirty = git("status", "--porcelain", "--", rel)
        lines.append(f"{rel} -> results/{dst}: last changed in commit {commit}; "
                     f"{'UNCOMMITTED CHANGES in dtree working tree' if dirty else 'identical to that commit'}")
    with open(os.path.join(RESULTS, "dtree_source.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- run

def fold_frames(name, fold):
    import pandas as pd
    df = pd.read_csv(os.path.join(PROC, f"{name}.csv"), dtype=str, keep_default_na=False, na_filter=False)
    folds = pd.read_csv(os.path.join(PROC, f"{name}.folds.csv"))["fold"].to_numpy()
    assert len(folds) == len(df)
    return df[folds != fold].reset_index(drop=True), df[folds == fold].reset_index(drop=True)


def child(name, fold, clf, config):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neural_network import MLPClassifier
    from sanity_sklearn import encode_frames

    tr, te = fold_frames(name, fold)
    Xtr, Xte, _, ytr, yte = encode_frames(tr, te)
    del tr, te
    rss_load = vm("VmRSS")
    warnings.simplefilter("ignore", ConvergenceWarning)
    epochs = ""
    if clf == "sk_mlp":
        c = parse_cfg(config)
        batch = int(c["batch"]) or len(Xtr)
        model = MLPClassifier(hidden_layer_sizes=tuple(int(h) for h in c["hidden"].split(",")),
                              activation={"sigmoid": "logistic"}.get(c["activation"], c["activation"]), solver="sgd",
                              learning_rate="constant", learning_rate_init=float(c["lr"]),
                              momentum=float(c["momentum"]), nesterovs_momentum=False, batch_size=batch,
                              max_iter=int(c["epochs"]), early_stopping=True, validation_fraction=float(c["val-frac"]),
                              n_iter_no_change=int(c["patience"]), tol=1e-4, alpha=float(c["l2"]) * batch,
                              shuffle=True, random_state=1)
    else:
        model = LogisticRegression(max_iter=1000)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_ms = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    p = model.predict(Xte)
    predict_ms = 1000 * (time.perf_counter() - t0)
    epochs = int(getattr(model, "n_iter_", [0])[0] if clf == "logreg" else model.n_iter_)
    print(json.dumps({"test_acc": accuracy_score(yte, p), "macro_f1": f1_score(yte, p, average="macro"),
                      "fit_ms": round(fit_ms, 1), "predict_ms": round(predict_ms, 1), "peak_rss_kb": vm("VmHWM"),
                      "rss_after_load_kb": rss_load, "train_rows": len(Xtr), "epochs": epochs}))


def tuned_configs():
    t = {r["dataset"]: r["config"] for r in read_csv(os.path.join(RESULTS, "tuned_configs.csv"))}
    t["covertype_50k"] = t["covertype"] = t["covertype_200k"]
    return t


def run(timeout, datasets, classifiers):
    out = ResumableCSV(os.path.join(RESULTS, "compare_sklearn.csv"), FIELDS, ["dataset", "fold", "classifier"])
    tuned = tuned_configs()
    t0 = time.time()
    for name in datasets:
        for clf in classifiers:
            config = tuned[name] if clf == "sk_mlp" else "LogisticRegression(max_iter=1000)"
            timed_out = any(r["status"] == "timeout" for r in out.rows if r["dataset"] == name and r["classifier"] == clf)
            for fold in range(5):
                if out.done(dataset=name, fold=fold, classifier=clf):
                    continue
                row = {"dataset": name, "fold": fold, "classifier": clf, "config": config}
                if timed_out:
                    out.append(dict(row, status="skipped_after_timeout"))
                    continue
                ts = time.perf_counter()
                try:
                    p = subprocess.run([sys.executable, os.path.abspath(__file__), "_child", name, str(fold), clf, config],
                                       env=SINGLE_THREAD_ENV, capture_output=True, text=True, timeout=timeout)
                    row["wall_s"] = round(time.perf_counter() - ts, 1)
                    if p.returncode != 0:
                        row["status"] = f"error({p.returncode})"
                        print(p.stderr[-3000:], file=sys.stderr)
                    else:
                        row.update(json.loads(p.stdout.strip().splitlines()[-1]), status="ok")
                except subprocess.TimeoutExpired:
                    row.update(status="timeout", wall_s=round(time.perf_counter() - ts, 1))
                    timed_out = True
                row = out.append(row)
                print(f"[{fmt_hms(time.time() - t0)}] {name:<15} fold {fold} {clf:<7} {row['status']:<8} "
                      f"acc {row['test_acc']:<20} fit_ms {row['fit_ms']:<10} epochs {row['epochs']}", flush=True)


# ----------------------------------------------------------------------------- table

def table():
    groups = {}  # (dataset, key) -> list of per-fold rows {status, test_acc, macro_f1, fit_ms, predict_ms, peak_rss_kb}
    def add(d, k, status, acc, f1, fit, pred, rss):  # noqa: E306
        groups.setdefault((d, k), []).append({"status": status, "test_acc": acc, "macro_f1": f1, "fit_ms": fit,
                                              "predict_ms": pred, "peak_rss_kb": rss})
    for r in read_csv(os.path.join(RESULTS, "bench_cv.csv")):
        add(r["dataset"], f"fnn_{r['config_name']}", r["status"], r["test_acc"], r["macro_f1"], r["train_ms"],
            r["predict_ms"], r["peak_rss_kb"])
    for r in read_csv(os.path.join(RESULTS, "dtree_compare.csv")):
        k = r["classifier"]
        if k.startswith("dtree_") and k != "dtree_tuned":
            if r["best_dtree"] != "1":
                continue
            k = "dtree_best"
        if k == "dt_entropy":
            continue
        add(r["dataset"], k, r["status"], r["test_acc"], r["macro_f1"], r["fit_ms"], r["predict_ms"], r["peak_rss_kb"])
    for r in read_csv(os.path.join(RESULTS, "compare_sklearn.csv")):
        add(r["dataset"], r["classifier"], r["status"], r["test_acc"], r["macro_f1"], r["fit_ms"], r["predict_ms"],
            r["peak_rss_kb"])
    dtree_metric = {}
    for r in read_csv(os.path.join(RESULTS, "dtree_compare.csv")):
        if r["best_dtree"] == "1":
            dtree_metric[r["dataset"]] = r["classifier"].replace("dtree_", "")

    rows = []
    for d in CV_DATASETS:
        for k, label in TABLE_ORDER:
            g = groups.get((d, k), [])
            ok = [x for x in g if x["status"] == "ok"]
            status = "ok" if len(ok) == 5 else (f"{len(ok)}/5 folds ok; " + ",".join(sorted({x['status'] for x in g if x['status'] != 'ok'}))
                                                if g else "missing")
            row = {"dataset": d, "classifier": k, "label": label + (f" [{dtree_metric[d]}]" if k == "dtree_best" else ""),
                   "folds_ok": len(ok), "status": status}
            for m in ("test_acc", "macro_f1", "fit_ms", "predict_ms", "peak_rss_kb"):
                mu, sd = mean_std(x[m] for x in ok)
                row[f"{m}_mean"], row[f"{m}_std"] = ("" if mu is None else round(mu, 6)), ("" if sd is None else round(sd, 6))
            rows.append(row)
    fields = list(rows[0])
    with open(os.path.join(RESULTS, "comparison_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    def ms(v):
        v = float(v)
        return f"{v / 1000:,.1f} s" if v >= 10000 else f"{v:,.1f} ms" if v >= 1 else f"{v:.2f} ms"
    md = ["# Classifier comparison (5-fold CV, same folds)", "",
          "Mean ± std over the 5 test folds. Fit time excludes loading; fnn's covers all epochs including the",
          "per-epoch validation pass. Peak memory is each process's VmHWM: fnn and dtree are C++ processes, the",
          "sklearn rows are whole Python processes (interpreter, NumPy/pandas, encoded data). dtree (best metric)",
          "chooses its metric on the test folds (slightly optimistic); every other model is chosen without the",
          "test folds. Generated by scripts/compare_classifiers.py table.", ""]
    for d in CV_DATASETS:
        md += [f"## {d}", "", "| classifier | test accuracy % | macro-F1 | fit time | predict time | peak memory MB | status |",
               "|---|---|---|---|---|---|---|"]
        accs = [float(r["test_acc_mean"]) for r in rows if r["dataset"] == d and r["test_acc_mean"] != ""]
        best = max(accs) if accs else None
        for r in rows:
            if r["dataset"] != d:
                continue
            if r["test_acc_mean"] == "":
                md.append(f"| {r['label']} | – | – | – | – | – | {r['status']} |")
                continue
            acc = f"{100 * float(r['test_acc_mean']):.2f} ± {100 * float(r['test_acc_std']):.2f}"
            if best is not None and float(r["test_acc_mean"]) == best:
                acc = f"**{acc}**"
            md.append(f"| {r['label']} | {acc} | {float(r['macro_f1_mean']):.4f} ± {float(r['macro_f1_std']):.4f} | "
                      f"{ms(r['fit_ms_mean'])} | {ms(r['predict_ms_mean'])} | {float(r['peak_rss_kb_mean']) / 1024:,.1f} | "
                      f"{r['status']} |")
        md.append("")
    with open(os.path.join(RESULTS, "comparison_table.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print("-> results/comparison_table.csv, results/comparison_table.md")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        return child(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["copy", "run", "table"], choices=["copy", "run", "table"])
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--datasets", default=",".join(CV_DATASETS))
    ap.add_argument("--classifiers", default=",".join(CLASSIFIERS))
    a = ap.parse_args()
    if "copy" in a.parts:
        copy()
    if "run" in a.parts:
        run(a.timeout, a.datasets.split(","), a.classifiers.split(","))
    if "table" in a.parts:
        table()


if __name__ == "__main__":
    main()
