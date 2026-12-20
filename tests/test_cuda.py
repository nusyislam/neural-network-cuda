#!/usr/bin/env python3
"""GPU test suite for ./fnn_cuda (run by `make test-cuda`). Python standard library only,
so it runs on the lab machines; the NumPy check runs only if NumPy can be imported.

  1. fmath on the device: tests/test_fmath_cuda (all 2^32 inputs)
  2. Textbook Example 9.1 on ./fnn_cuda, --exact and fast
  3. NumPy exact-match check (as in `make test`) on ./fnn_cuda, --exact and fast
  4. CPU vs GPU: mushroom, adult, connect4, covertype_50k with their tuned configs
     (results/tuned_configs.csv; covertype_50k uses covertype_200k's), a fixed number
     of epochs, no early stopping. --exact: final weights and test predictions must be
     byte-identical to ./fnn. Fast: reports the max weight difference and the
     test-accuracy difference; tolerance |delta acc| <= 1 point after training, and
     max |delta w| <= 1e-6 after a single full-batch update step.
  5. compute-sanitizer --tool memcheck on a small run (both modes)

Exits 0 without failing if no CUDA device is usable (prints SKIP). Writes
results/gpu_exactness_<hostname>.csv.
"""
import argparse
import csv
import os
import re
import shutil
import socket
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_tests as rt  # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "tests", "out", "cuda")
CHECKS = []  # (name, status PASS/FAIL/SKIP, detail)


def check(name, status, detail=""):
    CHECKS.append((name, status, detail))


def sh(cmd, timeout=None):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def summary(stdout):
    line = next(l for l in stdout.splitlines() if l.startswith("SUMMARY"))
    return dict(kv.split("=", 1) for kv in line.split()[1:])


def read_weights(path):
    vals = []
    with open(path) as f:
        for line in f:
            t = line.split("#", 1)[0].split()
            if t and t[0] != "layer":
                vals += [float(x) for x in t]
    return vals


def tuned_configs():
    rows = {}
    with open(os.path.join(ROOT, "results", "tuned_configs.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            rows[r["dataset"]] = r["config"]
    rows["covertype_50k"] = rows["covertype_200k"]
    return rows


def cfg_args(cfg_str, **over):
    cfg = dict(kv.split("=", 1) for kv in cfg_str.split())
    cfg.update({k.replace("_", "-"): str(v) for k, v in over.items()})
    args = []
    for k in sorted(cfg):
        args += [f"--{k}", cfg[k]]
    return args


def numpy_python(explicit):
    cands = [explicit] if explicit else [os.path.join(ROOT, ".venv", "bin", "python"), sys.executable]
    for p in cands:
        if p and os.path.exists(p) and sh([p, "-c", "import numpy"]).returncode == 0:
            return p
    return None


def compare_run(gpu, cpu, name, args, mode_args, label):
    """Runs CPU and GPU with the same args; returns dict with comparison results."""
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for who, binary, extra in (("cpu", cpu, []), ("gpu", gpu, mode_args)):
        w = os.path.join(OUT, f"{label}.{who}.weights")
        p = os.path.join(OUT, f"{label}.{who}.pred")
        r = sh([binary, "train"] + args + extra + ["--log-every", "0", "--dump-weights", w, "--dump-predictions", p])
        if r.returncode != 0:
            raise RuntimeError(f"{binary} failed: {r.stderr[-1500:]}")
        res[who] = (summary(r.stdout), w, p)
    (sc, wc, pc), (sg, wg, pg) = res["cpu"], res["gpu"]
    with open(wc, "rb") as a, open(wg, "rb") as b:
        same_w = a.read() == b.read()
    with open(pc) as a, open(pg) as b:
        pa, pb = a.read().split(), b.read().split()
    va, vb = read_weights(wc), read_weights(wg)
    diffs = [abs(x - y) for x, y in zip(va, vb)]
    first = next((i for i, d in enumerate(diffs) if d), None)
    return {"same_weights": same_w, "max_dw": max(diffs) if diffs else 0.0, "n_params": len(va),
            "n_weights_differing": sum(1 for d in diffs if d), "first_diff_index": first,
            "same_preds": pa == pb, "pred_differing": sum(x != y for x, y in zip(pa, pb)),
            "acc_cpu": float(sc["test_acc"]), "acc_gpu": float(sg["test_acc"]),
            "train_ms_cpu": float(sc["train_ms"]), "train_ms_gpu": float(sg["train_ms"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="./fnn_cuda")
    ap.add_argument("--cpu", default="./fnn")
    ap.add_argument("--python", default=None, help="Python with NumPy for the NumPy check (default: .venv, then this one)")
    ap.add_argument("--epochs", type=int, default=5, help="fixed epochs for the CPU vs GPU comparison")
    ap.add_argument("--fmath-stride", type=int, default=1, help="test every n-th float input only (1 = all 2^32)")
    a = ap.parse_args()
    host = socket.gethostname()
    os.makedirs(OUT, exist_ok=True)

    # ---- is there a usable GPU? ----
    probe = sh([a.gpu, "train", "--train", "data/examples/xor.csv", "--test", "data/examples/xor.csv", "--epochs", "1",
                "--log-every", "0", "--scale", "none"])
    if probe.returncode != 0:
        print(f"SKIP: {a.gpu} cannot use a CUDA device here:\n{probe.stderr.strip()[-600:]}")
        return 0
    gline = next((l for l in probe.stdout.splitlines() if l.startswith("GPU ")), "")
    print(f"host {host}: {gline}")

    # ---- 1. fmath on the device ----
    print("\n[1] fmath.h on the device vs the host, all float inputs")
    fm = os.path.join(ROOT, "tests", "test_fmath_cuda")
    r = sh([fm, str(a.fmath_stride)])
    print("    " + r.stdout.strip().replace("\n", "\n    "))
    check("fmath device == host (expf, tanhf)", "PASS" if r.returncode == 0 else "FAIL",
          "exhaustive" if a.fmath_stride == 1 else f"every {a.fmath_stride}th input")

    # ---- 2. textbook ----
    for extra in (["--exact"], []):
        rt.results.clear()
        rt.test_textbook(a.gpu, extra)
        ok = all(x[2] for x in rt.results)
        check("textbook Example 9.1" + (" --exact" if extra else " fast"), "PASS" if ok else "FAIL", rt.results[-1][3])

    # ---- 3. NumPy ----
    py = numpy_python(a.python)
    for extra in (["--exact"], []):
        name = "NumPy exact-match" + (" --exact" if extra else " fast")
        if not py:
            check(name, "SKIP", "NumPy not available")
            continue
        rt.results.clear()
        rt.test_numpy(a.gpu, py, extra)
        ok = all(x[2] for x in rt.results)
        check(name, "PASS" if ok else "FAIL", "; ".join(x[3] for x in rt.results))

    # ---- 4. CPU vs GPU ----
    print(f"\n[4] CPU vs GPU, tuned configs, {a.epochs} epochs, no early stopping")
    rows = []
    tuned = tuned_configs()
    for name in ("mushroom", "adult", "connect4", "covertype_50k"):
        tr, te = os.path.join(PROC, f"{name}.train.csv"), os.path.join(PROC, f"{name}.test.csv")
        if not (os.path.exists(tr) and os.path.exists(te)):
            check(f"CPU vs GPU {name}", "SKIP", "data/processed missing (run make data, or unpack fnn_data.tgz offline)")
            continue
        args = ["--train", tr, "--test", te] + cfg_args(tuned[name], epochs=a.epochs, patience=0, seed=1)
        for mode, extra in (("exact", ["--exact"]), ("fast", [])):
            c = compare_run(a.gpu, a.cpu, name, args, extra, f"{name}.{mode}")
            dacc = 100 * (c["acc_gpu"] - c["acc_cpu"])
            if mode == "exact":
                ok = c["same_weights"] and c["same_preds"]
                detail = ("weights and predictions byte-identical" if ok else
                          f"{c['n_weights_differing']}/{c['n_params']} weights differ (first at parameter "
                          f"{c['first_diff_index']}), max |dw| {c['max_dw']:.3g}, {c['pred_differing']} predictions differ")
            else:
                ok = abs(dacc) <= 1.0
                detail = f"max |dw| {c['max_dw']:.3g}, test acc {100 * c['acc_cpu']:.2f} vs {100 * c['acc_gpu']:.2f} ({dacc:+.2f})"
            print(f"    {name:<14} {mode:<5} {'PASS' if ok else 'FAIL'}  {detail}")
            check(f"CPU vs GPU {name} {mode}", "PASS" if ok else "FAIL", detail)
            rows.append(dict(host=host, dataset=name, mode=mode, epochs=a.epochs, byte_identical=int(c["same_weights"]),
                             preds_identical=int(c["same_preds"]), max_abs_weight_diff=f"{c['max_dw']:.3e}",
                             weights_differing=c["n_weights_differing"], params=c["n_params"],
                             test_acc_cpu=c["acc_cpu"], test_acc_gpu=c["acc_gpu"], train_ms_cpu=c["train_ms_cpu"],
                             train_ms_gpu=c["train_ms_gpu"]))
    # single full-batch step, fast mode
    ex = os.path.join(ROOT, "data", "examples")
    step = ["--train", f"{ex}/blobs3_train.csv", "--test", f"{ex}/blobs3_test.csv", "--hidden", "16,16", "--activation",
            "tanh", "--init", "xavier", "--batch", "0", "--epochs", "1", "--lr", "0.1", "--seed", "3"]
    c = compare_run(a.gpu, a.cpu, "step", step, [], "onestep.fast")
    ok = c["max_dw"] <= 1e-6
    print(f"    one full-batch step, fast: max |dw| {c['max_dw']:.3g}  {'PASS' if ok else 'FAIL'}")
    check("fast mode, one update step: max |dw| <= 1e-6", "PASS" if ok else "FAIL", f"max |dw| {c['max_dw']:.3g}")
    if rows:
        path = os.path.join(ROOT, "results", f"gpu_exactness_{host}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"    -> {os.path.relpath(path, ROOT)}")

    # ---- 5. compute-sanitizer ----
    print("\n[5] compute-sanitizer --tool memcheck")
    cs = shutil.which("compute-sanitizer") or ("/usr/local/cuda/bin/compute-sanitizer"
                                               if os.path.exists("/usr/local/cuda/bin/compute-sanitizer") else None)
    small = ["train", "--train", f"{ex}/blobs3_train.csv", "--test", f"{ex}/blobs3_test.csv", "--hidden", "8,8",
             "--epochs", "2", "--batch", "16", "--val-frac", "0.2", "--log-every", "0"]
    for extra in (["--exact"], []):
        name = "memcheck" + (" --exact" if extra else " fast")
        if not cs:
            check(name, "SKIP", "compute-sanitizer not found")
            continue
        r = sh([cs, "--tool", "memcheck", "--leak-check", "full", a.gpu] + small + extra, timeout=900)
        text = r.stdout + r.stderr
        m = re.search(r"ERROR SUMMARY: (\d+) error", text)
        if "Device not supported" in text or "Failed to initialize" in text:
            reason = "sanitizer cannot attach on this system"
            if "WDDM" in text:
                reason += " (WSL2: needs EnableDebuggerInterface.bat run as administrator on Windows)"
            check(name, "SKIP", reason)
            print(f"    {name}: SKIP, {reason}")
        elif m:
            n = int(m.group(1))
            check(name, "PASS" if n == 0 else "FAIL", f"{n} errors")
            print(f"    {name}: {n} errors")
            if n:
                print(text[-3000:])
        else:
            check(name, "FAIL", "no ERROR SUMMARY in output")

    print("\n================ GPU RESULTS ================")
    for name, status, detail in CHECKS:
        print(f"  {status:<4}  {name:<48} {detail}")
    nfail = sum(s == "FAIL" for _, s, _ in CHECKS)
    print(f"  {len(CHECKS)} checks, {nfail} failures, {sum(s == 'SKIP' for _, s, _ in CHECKS)} skipped")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
