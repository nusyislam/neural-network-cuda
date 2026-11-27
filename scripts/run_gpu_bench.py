#!/usr/bin/env python3
"""GPU benchmarks: CPU (./fnn) vs GPU (./fnn_cuda). Python standard library only, so it
runs on the lab machines (no numpy/pandas/matplotlib). Every row records the hostname and
the device; files are per host:

  results/gpu_<host>.csv          e2e: tuned config of every dataset, 70/30 split, fixed
                                  epochs, no early stopping (both do the same work);
                                  impl = cpu | gpu_fast | gpu_exact; 3 reps
  results/gpu_sweep_<host>.csv    covertype_200k ms/epoch, CPU vs GPU, batch size
                                  {8, 32, 128, 512, 2048} x hidden width {16, 64, 256, 1024}
                                  (1 layer), 3 epochs, 3 reps
  results/gpu_kernels_<host>.csv  per-operation time for one epoch of the tuned covertype
                                  config (--kernel-timing: cudaEvents around every op on the
                                  GPU, wall time on the CPU), plus the GEMM micro-benchmark
                                  (fnn's tiled kernel vs cuBLAS SGEMM, bench/gemm_bench)
  results/gpu_machine_<host>.txt  host, CPU, RAM, GPU, driver, nvcc, power mode

Resumable: rows already present are skipped; each row is appended when its run finishes.
--quick runs a reduced subset (about 10 minutes on a Jetson Orin Nano): 3 datasets,
3 epochs, 1 rep; a 3 x 3 sweep with 2 epochs; the kernel breakdown.

usage: run_gpu_bench.py [--quick] [--parts e2e,sweep,kernels] [--gpu ./fnn_cuda] [--cpu ./fnn]
"""
import argparse
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import PROC, RESULTS, ROOT, ResumableCSV, cfg_args, fmt_hms, parse_cfg, read_csv  # noqa: E402

E2E_DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
QUICK_E2E = ["chess", "adult", "covertype_50k"]
SWEEP_BATCH = [8, 32, 128, 512, 2048]
SWEEP_HIDDEN = [16, 64, 256, 1024]
QUICK_BATCH = [8, 128, 2048]
QUICK_HIDDEN = [16, 256, 1024]
SWEEP_BASE = {"activation": "relu", "init": "he", "output": "softmax", "lr": "0.01", "momentum": "0.9", "l2": "0",
              "val-frac": "0", "patience": "0", "seed": "1"}

E2E_FIELDS = ["run", "host", "device", "dataset", "impl", "rep", "epochs", "status", "train_ms", "ms_per_epoch", "init_ms",
              "h2d_ms", "predict_ms", "load_ms", "wall_ms", "test_acc", "peak_rss_kb", "gpu_peak_mb", "params", "config"]
SWEEP_FIELDS = ["run", "host", "device", "impl", "batch", "hidden", "rep", "epochs", "status", "train_ms", "ms_per_epoch",
                "params"]
KERNEL_FIELDS = ["run", "host", "device", "kind", "impl", "op", "calls", "ms", "gflop", "gflops", "pct_peak",
                 "peak_gflops", "note"]


def env_for_cuda():
    """Under WSL, the WSL driver library must come first: cuBLAS otherwise loads a non-WSL
    libcuda stub and finds no device."""
    env = dict(os.environ)
    if os.path.isdir("/usr/lib/wsl/lib"):
        env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def run(cmd, timeout=None):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env_for_cuda())
    except subprocess.TimeoutExpired:
        return "timeout", "", "", time.perf_counter() - t0
    return ("ok" if p.returncode == 0 else f"error({p.returncode})"), p.stdout, p.stderr, time.perf_counter() - t0


def summary(stdout):
    line = next((l for l in stdout.splitlines() if l.startswith("SUMMARY")), None)
    return dict(kv.split("=", 1) for kv in line.split()[1:]) if line else {}


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        with open("/proc/device-tree/model") as f:
            return f.read().strip("\x00\n ") + " CPU"
    except OSError:
        return platform.processor() or platform.machine()


def gpu_info(gpu):
    st, out, err, _ = run([gpu, "train", "--train", "data/examples/xor.csv", "--test", "data/examples/xor.csv", "--epochs",
                           "1", "--scale", "none", "--log-every", "0"])
    m = re.search(r'^GPU .*name="([^"]*)".*peak_gflops=(\S+)', out, re.M)
    if st != "ok" or not m:
        sys.exit(f"{gpu} cannot use a CUDA device:\n{err[-800:]}")
    return m.group(1), float(m.group(2)), next(l for l in out.splitlines() if l.startswith("GPU "))


def machine_info(host, gpu_line):
    lines = [f"host: {host}", f"date: {time.strftime('%Y-%m-%d %H:%M:%S %z')}", f"platform: {platform.platform()}",
             f"cpu: {cpu_name()} ({os.cpu_count()} logical CPUs)"]
    try:
        with open("/proc/meminfo") as f:
            lines.append("memory: " + f.readline().strip())
    except OSError:
        pass
    lines.append(f"gpu: {gpu_line}")
    for cmd in (["nvcc", "--version"], ["/usr/local/cuda/bin/nvcc", "--version"], ["nvidia-smi",
                "--query-gpu=name,driver_version,clocks.max.sm,power.limit", "--format=csv,noheader"],
                ["nvpmodel", "-q"], ["g++", "--version"], ["cat", "/etc/nv_tegra_release"]):
        if shutil.which(cmd[0]) or os.path.exists(cmd[0]):
            st, out, err, _ = run(cmd, timeout=30)
            text = [t.strip() for t in (out + err).strip().splitlines() if t.strip()]
            if st != "ok" or not text:
                continue
            keep = text[:1] if cmd[0] == "g++" else text[-2:] if "nvcc" in cmd[0] else text[-3:]
            lines.append(f"{' '.join(cmd)}: " + " | ".join(keep))
    with open(os.path.join(RESULTS, f"gpu_machine_{host}.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def tuned():
    t = {r["dataset"]: r["config"] for r in read_csv(os.path.join(RESULTS, "tuned_configs.csv"))}
    t["covertype_50k"] = t["covertype"] = t["covertype_200k"]
    return t


# ----------------------------------------------------------------------------- e2e

def e2e(a, host, dev_name, cpu_dev):
    out = ResumableCSV(os.path.join(RESULTS, f"gpu_{host}.csv"), E2E_FIELDS, ["run", "dataset", "impl", "rep"])
    t = tuned()
    datasets = QUICK_E2E if a.quick else E2E_DATASETS
    epochs = a.epochs or (3 if a.quick else 10)
    reps = a.reps or (1 if a.quick else 3)
    run_name = "quick" if a.quick else "full"
    t0 = time.time()
    for rep in range(1, reps + 1):  # reps outermost: repeated measurements spread out in time
        for name in datasets:
            tr, te = os.path.join(PROC, f"{name}.train.csv"), os.path.join(PROC, f"{name}.test.csv")
            if not os.path.exists(tr):
                print(f"  skip {name}: {tr} missing")
                continue
            cfg = dict(parse_cfg(t[name]), epochs=str(epochs), patience="0", seed="1")
            for impl, binary, extra in (("cpu", a.cpu, []), ("gpu_fast", a.gpu, []), ("gpu_exact", a.gpu, ["--exact"])):
                if out.done(run=run_name, dataset=name, impl=impl, rep=rep):
                    continue
                st, so, se, wall = run([binary, "train", "--train", tr, "--test", te, "--log-every", "0"] + cfg_args(cfg) + extra,
                                       timeout=a.timeout)
                s = summary(so)
                row = {"run": run_name, "host": host, "device": cpu_dev if impl == "cpu" else dev_name, "dataset": name,
                       "impl": impl, "rep": rep, "epochs": epochs, "status": st, "config": " ".join(f"{k}={v}" for k, v in sorted(cfg.items()))}
                for k in ("train_ms", "init_ms", "h2d_ms", "predict_ms", "load_ms", "wall_ms", "test_acc", "peak_rss_kb",
                          "gpu_peak_mb", "params"):
                    row[k] = s.get(k, "")
                if s.get("train_ms"):
                    row["ms_per_epoch"] = round(float(s["train_ms"]) / epochs, 3)
                if st != "ok":
                    print(se[-1500:], file=sys.stderr)
                out.append(row)
                print(f"  [{fmt_hms(time.time() - t0)}] e2e {name:<15} {impl:<9} rep {rep} {st} train_ms {row['train_ms']} "
                      f"test_acc {row['test_acc']}", flush=True)
    # summary table
    rows = [r for r in out.rows if r["run"] == run_name and r["status"] == "ok"]
    med = lambda ds, impl, k: statistics.median(float(r[k]) for r in rows if r["dataset"] == ds and r["impl"] == impl) \
        if any(r["dataset"] == ds and r["impl"] == impl for r in rows) else None  # noqa: E731
    print(f"\n  End-to-end ({run_name}, {epochs} epochs, median of {reps}): times in ms")
    print(f"  {'dataset':<15} {'cpu train':>10} {'gpu train':>10} {'gpu +init+h2d':>14} {'speedup':>8} {'incl':>6} "
          f"{'exact train':>12} {'acc cpu':>8} {'acc gpu':>8}")
    for ds in datasets:
        c, g = med(ds, "cpu", "train_ms"), med(ds, "gpu_fast", "train_ms")
        if c is None or g is None:
            continue
        gi = g + med(ds, "gpu_fast", "init_ms") + med(ds, "gpu_fast", "h2d_ms")
        ex = med(ds, "gpu_exact", "train_ms")
        print(f"  {ds:<15} {c:>10.0f} {g:>10.0f} {gi:>14.0f} {c / g:>7.2f}x {c / gi:>5.2f}x {ex or 0:>12.0f} "
              f"{100 * med(ds, 'cpu', 'test_acc'):>8.2f} {100 * med(ds, 'gpu_fast', 'test_acc'):>8.2f}")


# ----------------------------------------------------------------------------- sweep

def sweep(a, host, dev_name, cpu_dev):
    out = ResumableCSV(os.path.join(RESULTS, f"gpu_sweep_{host}.csv"), SWEEP_FIELDS,
                       ["run", "impl", "batch", "hidden", "rep"])
    batches, hiddens = (QUICK_BATCH, QUICK_HIDDEN) if a.quick else (SWEEP_BATCH, SWEEP_HIDDEN)
    epochs = 2 if a.quick else 3
    reps = 1 if a.quick else (a.reps or 3)
    run_name = "quick" if a.quick else "full"
    tr, te = os.path.join(PROC, "covertype_200k.train.csv"), os.path.join(PROC, "covertype_200k.test.csv")
    t0 = time.time()
    for rep in range(1, reps + 1):
        for h in hiddens:
            for b in batches:
                cfg = dict(SWEEP_BASE, hidden=str(h), batch=str(b), epochs=str(epochs))
                for impl, binary in (("cpu", a.cpu), ("gpu", a.gpu)):
                    if out.done(run=run_name, impl=impl, batch=b, hidden=h, rep=rep):
                        continue
                    st, so, se, wall = run([binary, "train", "--train", tr, "--test", te, "--log-every", "0"] + cfg_args(cfg),
                                           timeout=a.timeout)
                    s = summary(so)
                    row = {"run": run_name, "host": host, "device": cpu_dev if impl == "cpu" else dev_name, "impl": impl,
                           "batch": b, "hidden": h, "rep": rep, "epochs": epochs, "status": st,
                           "train_ms": s.get("train_ms", ""), "params": s.get("params", "")}
                    if s.get("train_ms"):
                        row["ms_per_epoch"] = round(float(s["train_ms"]) / epochs, 3)
                    out.append(row)
                    print(f"  [{fmt_hms(time.time() - t0)}] sweep hidden {h:>4} batch {b:>4} {impl:<3} rep {rep} "
                          f"{row['ms_per_epoch']} ms/epoch", flush=True)
    rows = [r for r in out.rows if r["run"] == run_name and r["status"] == "ok"]
    print(f"\n  covertype_200k ms/epoch (median), CPU / GPU / GPU speedup")
    print("  " + f"{'hidden':>8}" + "".join(f"{'batch ' + str(b):>24}" for b in batches))
    for h in hiddens:
        cells = []
        for b in batches:
            v = {impl: [float(r["ms_per_epoch"]) for r in rows if r["impl"] == impl and int(r["batch"]) == b and int(r["hidden"]) == h]
                 for impl in ("cpu", "gpu")}
            if v["cpu"] and v["gpu"]:
                c, g = statistics.median(v["cpu"]), statistics.median(v["gpu"])
                cells.append(f"{c:>8.0f}/{g:>7.0f} {c / g:>5.1f}x")
            else:
                cells.append(f"{'-':>22}")
        print("  " + f"{h:>8}" + "".join(f"{c:>24}" for c in cells))


# ----------------------------------------------------------------------------- kernels

def kernels(a, host, dev_name, cpu_dev, peak):
    run_name = "quick" if a.quick else "full"
    out = ResumableCSV(os.path.join(RESULTS, f"gpu_kernels_{host}.csv"), KERNEL_FIELDS, ["run", "kind", "impl", "op"])
    cfg = dict(parse_cfg(tuned()["covertype_200k"]), epochs="1", patience="0", seed="1")
    cfg["val-frac"] = "0"
    tr, te = os.path.join(PROC, "covertype_200k.train.csv"), os.path.join(PROC, "covertype_200k.test.csv")
    base = ["train", "--train", tr, "--test", te, "--log-every", "0"] + cfg_args(cfg)
    for impl, binary, extra in (("cpu", a.cpu, []), ("gpu_fast", a.gpu, []), ("gpu_exact", a.gpu, ["--exact"])):
        if out.done(run=run_name, kind="op", impl=impl, op="TOTAL_untimed_epoch"):
            continue
        dev = cpu_dev if impl == "cpu" else dev_name
        # The same epoch without per-op timing: the real train time, incl. launch overhead.
        st, so, se, _ = run([binary] + base + extra, timeout=a.timeout)
        total = float(summary(so).get("train_ms", "nan"))
        st, so, se, _ = run([binary] + base + extra + ["--kernel-timing"], timeout=a.timeout)
        summed = 0.0
        for m in re.finditer(r"^KERNEL op=(\S+) calls=(\d+) ms=(\S+) gflop=(\S+) gflops=(\S+)", so, re.M):
            ms, gf = float(m.group(3)), float(m.group(5))
            summed += ms
            out.append({"run": run_name, "host": host, "device": dev, "kind": "op", "impl": impl, "op": m.group(1),
                        "calls": m.group(2), "ms": ms, "gflop": m.group(4), "gflops": gf,
                        "pct_peak": round(100 * gf / peak, 2) if impl != "cpu" else "",
                        "peak_gflops": peak if impl != "cpu" else "",
                        "note": "cudaEvents around each op (GPU execution time)" if impl != "cpu" else "wall time per op"})
        out.append({"run": run_name, "host": host, "device": dev, "kind": "op", "impl": impl, "op": "TOTAL_untimed_epoch",
                    "ms": total, "note": f"train_ms of the same epoch without per-op timing; sum of op times = {summed:.1f} ms"})
        print(f"  kernels {impl}: epoch {total:.0f} ms, sum of timed ops {summed:.0f} ms")
    # GEMM micro-benchmark vs cuBLAS
    if not out.done(run=run_name, kind="gemm_micro", impl="cublas", op="square_4096"):
        gb = os.path.join(ROOT, "bench", "gemm_bench")
        st, so, se, _ = run([gb], timeout=a.timeout)
        if st != "ok":
            print(f"  gemm_bench failed: {se[-800:]}")
        for m in re.finditer(r"^GEMM shape=(\S+) M=\d+ K=\d+ N=\d+ impl=(\S+) ms=(\S+) gflops=(\S+) pct_peak=(\S+) max_abs_diff=(\S+)",
                             so, re.M):
            if out.done(run=run_name, kind="gemm_micro", impl=m.group(2), op=m.group(1)):
                continue
            out.append({"run": run_name, "host": host, "device": dev_name, "kind": "gemm_micro", "impl": m.group(2),
                        "op": m.group(1), "calls": 1, "ms": m.group(3), "gflops": m.group(4), "pct_peak": m.group(5),
                        "peak_gflops": peak, "note": f"max |fnn - cublas| = {m.group(6)}"})
    rows = [r for r in out.rows if r["run"] == run_name]
    print(f"\n  Per-operation time, one epoch of the tuned covertype_200k config (ms)")
    ops = sorted({r["op"] for r in rows if r["kind"] == "op"})
    print(f"  {'op':<20} {'cpu':>10} {'gpu_fast':>10} {'gpu_exact':>10} {'gpu GFLOP/s':>12} {'% peak':>7}")
    for op in ops:
        v = {r["impl"]: r for r in rows if r["kind"] == "op" and r["op"] == op}
        f = lambda i: f"{float(v[i]['ms']):>10.1f}" if i in v else f"{'-':>10}"  # noqa: E731
        g = v.get("gpu_fast", {})
        print(f"  {op:<20} {f('cpu')} {f('gpu_fast')} {f('gpu_exact')} {g.get('gflops', ''):>12} {g.get('pct_peak', ''):>7}")
    print(f"\n  GEMM micro-benchmark (GFLOP/s, % of {peak:.0f} peak)")
    for r in rows:
        if r["kind"] == "gemm_micro":
            print(f"  {r['op']:<24} {r['impl']:<10} {float(r['gflops']):>9.1f} {float(r['pct_peak']):>6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--parts", default="e2e,sweep,kernels")
    ap.add_argument("--gpu", default=os.path.join(ROOT, "fnn_cuda"))
    ap.add_argument("--cpu", default=os.path.join(ROOT, "fnn"))
    ap.add_argument("--epochs", type=int, default=0, help="override e2e epochs")
    ap.add_argument("--reps", type=int, default=0, help="override repetitions")
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    host = socket.gethostname()
    os.makedirs(RESULTS, exist_ok=True)
    dev_name, peak, gline = gpu_info(a.gpu)
    cpu_dev = cpu_name()
    machine_info(host, gline)
    t0 = time.time()
    parts = a.parts.split(",")
    if "e2e" in parts:
        print("\n== end-to-end"); e2e(a, host, dev_name, cpu_dev)
    if "sweep" in parts:
        print("\n== batch x width sweep"); sweep(a, host, dev_name, cpu_dev)
    if "kernels" in parts:
        print("\n== kernel breakdown"); kernels(a, host, dev_name, cpu_dev, peak)
    print(f"\nrun_gpu_bench: {fmt_hms(time.time() - t0)} -> results/gpu_*_{host}.csv")


if __name__ == "__main__":
    main()
