#!/usr/bin/env python3
"""Part E: figures -> results/figures/*.png and *.pdf.

  sweep_<factor>         test accuracy (mean ± std over 3 seeds) vs one factor, one line per dataset
  time_per_epoch         ms per epoch vs batch size and vs hidden units (log-log)
  learning_curves        train vs validation loss and accuracy per epoch, one column per dataset
  scaling                train time and peak memory vs rows (log-log) and vs parameter count
  compare_accuracy       5-fold CV test accuracy of every classifier, one panel per dataset
  compare_fit_time       the same for fit time (log scale)
  before_after           CPU optimization: train_ms before/after (v0-baseline vs now)
  gpu_speedup            CPU vs GPU end-to-end speedup per dataset, one bar per host
                         (results/gpu_<host>.csv; hosts appear as their CSVs are added)
  gpu_sweep_batch        ms/epoch vs batch size, CPU and GPU of every host, one panel per width
  gpu_sweep_width        ms/epoch vs hidden width, one panel per batch size
  gpu_kernels            per-operation time of one epoch (tuned covertype config), and the
                         tiled GEMM vs cuBLAS in GFLOP/s

Colors: the first categorical slots of the dataviz reference palette, in fixed order
per dataset (never re-assigned); each dataset also has its own marker, so identity
does not rely on color alone.
"""
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explib import CV_DATASETS, RESULTS, SWEEP_DATASETS, fnum, read_csv  # noqa: E402

FIG = os.path.join(RESULTS, "figures")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
DS_STYLE = {d: (SERIES[i], MARKERS[i]) for i, d in enumerate(SWEEP_DATASETS)}
LOG_FACTORS = {"lr", "l2", "hidden_units", "batch"}
FACTOR_TITLE = {"hidden_units": "Hidden units (1 layer)", "depth": "Hidden layers (64 units each)",
                "activation": "Hidden activation + init", "lr": "Learning rate", "batch": "Batch size",
                "momentum": "Momentum", "output": "Output layer + loss", "l2": "L2 penalty"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  results/figures/{name}.png/.pdf")


def train_rows():
    rows = {r["dataset"]: r for r in read_csv(os.path.join(RESULTS, "dataset_stats.csv"))}
    return {d: round(int(rows[d]["train_rows"]) * 0.9) for d in rows}  # after --val-frac 0.1


# ----------------------------------------------------------------------------- sweeps

def sweep_points(rows, d, factor, key="test_acc"):
    """[(value, mean, std, n_diverged, n)] in the factor's defined order."""
    from run_sweeps import FACTORS
    out = []
    for value, _ in FACTORS[factor]:
        rs = [r for r in rows if r["dataset"] == d and r["factor"] == factor and r["value"] == value]
        ok = [fnum(r[key]) for r in rs if r["status"] == "ok" and fnum(r[key]) is not None]
        div = sum(r["status"] == "diverged" for r in rs)
        m = statistics.mean(ok) if ok else None
        s = statistics.stdev(ok) if len(ok) > 1 else 0.0
        out.append((value, m, s, div, len(rs)))
    return out


def xpos(factor, value, d, ntr):
    if factor == "batch" and value == "0":
        return float(ntr[d])
    if factor == "l2" and value == "0":
        return 1e-6
    return float(value)


def plot_sweeps():
    rows = read_csv(os.path.join(RESULTS, "sweeps.csv"))
    ntr = train_rows()
    from run_sweeps import FACTORS
    for factor in FACTORS:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        logx = factor in LOG_FACTORS
        cats = [v for v, _ in FACTORS[factor]]
        any_div = False
        for d in SWEEP_DATASETS:
            color, marker = DS_STYLE[d]
            pts = sweep_points(rows, d, factor)
            xs = [xpos(factor, v, d, ntr) if logx else i for i, (v, *_rest) in enumerate(pts)]
            ys = [p[1] for p in pts]
            es = [p[2] for p in pts]
            xy = [(x, y, e) for x, y, e in zip(xs, ys, es) if y is not None]
            ax.errorbar([a for a, _, _ in xy], [100 * b for _, b, _ in xy], yerr=[100 * c for _, _, c in xy], color=color,
                        marker=marker, capsize=2.5, elinewidth=1, label=d, markeredgecolor="white", markeredgewidth=0.8)
            for x, (v, m, s, div, n) in zip(xs, pts):
                if div:
                    any_div = True
                    y = 100 * m if m is not None else ax.get_ylim()[0]
                    ax.plot([x], [y], marker="x", color=TEXT, markersize=9, markeredgewidth=1.8, zorder=5)
                    ax.annotate(f"{div}/{n} diverged", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7,
                                color=TEXT2)
        if logx:
            ax.set_xscale("log")
            if factor == "l2":
                ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2], ["0", "1e-5", "1e-4", "1e-3", "1e-2"])
            if factor == "batch":
                ax.set_xticks([1, 8, 32, 128, 512], ["1", "8", "32", "128", "512"])
                ax.text(0.99, 0.02, "rightmost point per line: full batch (= its training rows)", transform=ax.transAxes,
                        ha="right", fontsize=7, color=TEXT2)
            if factor == "hidden_units":
                ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 256], ["2", "4", "8", "16", "32", "64", "128", "256"])
            if factor == "lr":
                ax.set_xticks([3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1], ["3e-4", "1e-3", "3e-3", "0.01", "0.03", "0.1", "0.3"])
            ax.minorticks_off()
        else:
            ax.set_xticks(range(len(cats)), cats)
        ax.set_xlabel(FACTOR_TITLE[factor])
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"Sweep: {FACTOR_TITLE[factor].lower()} (mean ± std, 3 seeds; others at sanity config)",
                     loc="left", fontsize=9)
        handles, labels = ax.get_legend_handles_labels()
        if any_div:
            handles.append(plt.Line2D([], [], marker="x", color=TEXT, linestyle="none", markersize=8))
            labels.append("diverged run(s)")
        ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5))
        save(fig, f"sweep_{factor}")


def plot_time_per_epoch():
    rows = read_csv(os.path.join(RESULTS, "sweeps.csv"))
    ntr = train_rows()
    from run_sweeps import FACTORS
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, factor in zip(axes, ("batch", "hidden_units")):
        for d in SWEEP_DATASETS:
            color, marker = DS_STYLE[d]
            xs, ys = [], []
            for value, _ in FACTORS[factor]:
                v = [fnum(r["ms_per_epoch"]) for r in rows if r["dataset"] == d and r["factor"] == factor
                     and r["value"] == value and fnum(r["ms_per_epoch"])]
                if v:
                    xs.append(xpos(factor, value, d, ntr))
                    ys.append(statistics.median(v))
            ax.plot(xs, ys, color=color, marker=marker, label=d, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("batch size (rightmost: full batch)" if factor == "batch" else "hidden units (1 layer)")
        ax.set_ylabel("ms per epoch (median of 3 seeds)")
        ax.set_title(f"Time per epoch vs {'batch size' if factor == 'batch' else 'hidden units'}", loc="left")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "time_per_epoch")


def plot_curves():
    rows = read_csv(os.path.join(RESULTS, "curves.csv"))
    fig, axes = plt.subplots(2, len(SWEEP_DATASETS), figsize=(12, 5.2), sharex=True)
    for j, d in enumerate(SWEEP_DATASETS):
        rs = sorted((r for r in rows if r["dataset"] == d), key=lambda r: int(r["epoch"]))
        ep = [int(r["epoch"]) for r in rs]
        for i, (tk, vk, lab) in enumerate((("train_loss", "val_loss", "loss"), ("train_acc", "val_acc", "accuracy (%)"))):
            ax = axes[i][j]
            sc = 1 if i == 0 else 100
            ax.plot(ep, [sc * float(r[tk]) for r in rs], color=SERIES[0], label="train")
            ax.plot(ep, [sc * float(r[vk]) for r in rs], color=SERIES[1], label="validation")
            if i == 0:
                vals = [float(r[vk]) for r in rs]
                b = min(range(len(vals)), key=vals.__getitem__)
                ax.axvline(ep[b], color=TEXT2, linewidth=0.8, linestyle=":")
                ax.annotate(f"min val loss\nepoch {ep[b]}", (ep[b], vals[b]), textcoords="offset points", xytext=(4, 12),
                            fontsize=7, color=TEXT2)
                ax.set_title(d, loc="left")
            ax.set_ylabel(lab if j == 0 else "")
            if i == 1:
                ax.set_xlabel("epoch")
    axes[0][-1].legend(loc="upper right")
    fig.suptitle("Learning curves: sanity config, early stopping off, 100 epochs, seed 1", x=0.01, ha="left", fontsize=10)
    save(fig, "learning_curves")


def plot_scaling():
    rows = [r for r in read_csv(os.path.join(RESULTS, "scaling.csv")) if r["status"] == "ok"]

    def med(kind, xkey, ykey):
        pts = {}
        for r in rows:
            if r["kind"] == kind:
                pts.setdefault(float(r[xkey]), []).append(float(r[ykey]))
        xs = sorted(pts)
        return xs, [statistics.median(pts[x]) for x in xs]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    x, y = med("rows", "rows", "train_ms")
    axes[0][0].plot(x, [v / 1000 for v in y], color=SERIES[0], marker="o")
    lo = y[0] / x[0]
    axes[0][0].plot(x, [lo * xx / 1000 for xx in x], color=TEXT2, linestyle="--", linewidth=1, label="linear in rows")
    axes[0][0].set(xscale="log", yscale="log", xlabel="training rows", ylabel="train time, 10 epochs (s)",
                   title="Train time vs rows (covertype, 1x64)")
    axes[0][0].legend(loc="upper left")
    x, y = med("rows", "rows", "peak_rss_kb")
    axes[0][1].plot(x, [v / 1024 for v in y], color=SERIES[0], marker="o")
    axes[0][1].set(xscale="log", yscale="log", xlabel="training rows", ylabel="peak RSS (MB)", title="Peak memory vs rows")
    x, y = med("params", "params", "ms_per_epoch")
    axes[1][0].plot(x, y, color=SERIES[1], marker="s")
    axes[1][0].set(xscale="log", yscale="log", xlabel="parameters (hidden 16 ... 1024)", ylabel="ms per epoch",
                   title="Time per epoch vs parameters (covertype_200k)")
    x, y = med("params", "params", "peak_rss_kb")
    axes[1][1].plot(x, [v / 1024 for v in y], color=SERIES[1], marker="s")
    axes[1][1].set(xscale="log", xlabel="parameters (hidden 16 ... 1024)", ylabel="peak RSS (MB)",
                   title="Peak memory vs parameters")
    axes[1][1].set_ylim(0, max(v for v in [v / 1024 for v in y]) * 1.25)
    for ax in axes.flat:
        t = ax.get_title()
        ax.set_title("")
        ax.set_title(t, loc="left")
    fig.tight_layout()
    save(fig, "scaling")


# ----------------------------------------------------------------------------- comparison

FAMILY = {"fnn_sanity": 0, "fnn_tuned": 0, "dtree_best": 1, "dtree_tuned": 1}


def plot_compare():
    rows = read_csv(os.path.join(RESULTS, "comparison_table.csv"))
    for metric, name, xlabel, logx in (("test_acc", "compare_accuracy", "test accuracy (%)", False),
                                       ("fit_ms", "compare_fit_time", "fit time (ms, log scale)", True)):
        fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
        for ax, d in zip(axes.flat, CV_DATASETS):
            rs = [r for r in rows if r["dataset"] == d]
            labels = [r["label"] for r in rs]
            vals = [fnum(r[f"{metric}_mean"]) for r in rs]
            errs = [fnum(r[f"{metric}_std"]) or 0 for r in rs]
            sc = 100 if metric == "test_acc" else 1
            ys = list(range(len(rs)))[::-1]
            colors = [SERIES[FAMILY[r["classifier"]]] if r["classifier"] in FAMILY else "#9c9c9c" for r in rs]
            for y, v, e, c, r in zip(ys, vals, errs, colors, rs):
                if v is None:
                    ax.text(0.02, y, r["status"], va="center", fontsize=7, color=TEXT2, transform=ax.get_yaxis_transform())
                    continue
                ax.barh(y, sc * v, xerr=sc * e if metric == "test_acc" else None, color=c, height=0.7, edgecolor="white",
                        linewidth=1, error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TEXT2})
            ax.set_yticks(ys, labels, fontsize=7)
            ax.set_title(d, loc="left")
            ax.grid(axis="y", visible=False)
            if logx:
                ax.set_xscale("log")
            else:
                ok = [sc * v for v in vals if v is not None]
                ax.set_xlim(max(0, min(ok) - 5), min(100, max(ok) + 2))
            ax.set_xlabel(xlabel, fontsize=8)
        ax = axes.flat[-1]
        ax.axis("off")
        for i, (lab, c) in enumerate((("fnn (this project)", SERIES[0]), ("dtree (previous project)", SERIES[1]),
                                      ("scikit-learn", "#9c9c9c"))):
            ax.barh([2 - i], [1], color=c, height=0.5)
            ax.text(1.1, 2 - i, lab, va="center")
        ax.set_xlim(0, 4)
        ax.set_ylim(-1, 3.5)
        fig.suptitle("Classifier comparison, 5-fold CV on the same folds" +
                     (" (mean ± std)" if metric == "test_acc" else " (mean fit time)"), x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        save(fig, name)


def plot_before_after():
    rows = read_csv(os.path.join(RESULTS, "before_after.csv"))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    xs = range(len(rows))
    w = 0.38
    b = [float(r["train_ms_before"]) / 1000 for r in rows]
    a = [float(r["train_ms_after"]) / 1000 for r in rows]
    ax.bar([x - w / 2 - 0.01 for x in xs], b, w, color="#9c9c9c", label="v0-baseline (i-k-j loops, -O2)")
    ax.bar([x + w / 2 + 0.01 for x in xs], a, w, color=SERIES[0], label="register-blocked kernels, -O3")
    for x, r, av in zip(xs, rows, a):
        ax.annotate(f"{float(r['speedup']):.1f}x", (x + w / 2, av), textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=8)
    ax.set_xticks(list(xs), [r["dataset"] for r in rows])
    ax.set_ylabel("train time (s), median of 3")
    ax.set_title("CPU optimization: bit-identical results, single-threaded", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "before_after")


# ----------------------------------------------------------------------------- GPU

def gpu_hosts():
    """{host: {"e2e": rows, "sweep": rows, "kernels": rows}} from results/gpu_*_<host>.csv.
    A host's "full" rows are used if present, else its "quick" rows."""
    import glob
    hosts = {}
    for path in glob.glob(os.path.join(RESULTS, "gpu_*.csv")):
        base = os.path.basename(path)[:-4]
        for kind, prefix in (("sweep", "gpu_sweep_"), ("kernels", "gpu_kernels_"), ("exactness", "gpu_exactness_"),
                             ("e2e", "gpu_")):
            if base.startswith(prefix):
                host = base[len(prefix):]
                hosts.setdefault(host, {})[kind] = read_csv(path)
                break
    for h, kinds in hosts.items():
        for kind, rows in list(kinds.items()):
            if rows and "run" in rows[0]:
                full = [r for r in rows if r["run"] == "full"]
                kinds[kind] = full or rows
    return {h: k for h, k in sorted(hosts.items()) if "e2e" in k or "sweep" in k or "kernels" in k}


# Display names of the hosts that have GPU results: (GPU, CPU). "ubuntu" is the hostname of
# the lab's Jetson board (results/lab_machine_ubuntu.txt: "NVIDIA Jetson Orin Nano Engineering
# Reference Developer Kit Super"); fnn is single-threaded, hence "1 core".
HOST_NAMES = {
    "BLACK-OUT": ("RTX 4070", "i7-14700K (1 core)"),
    "ubuntu": ("Jetson Orin Nano Super", "Jetson CPU (ARM, 1 core)"),
}


def host_label(rows, host, impl="gpu"):
    """Display name of the host's GPU (impl gpu*) or CPU (impl cpu); for an unknown host,
    the device name from the rows plus the hostname."""
    if host in HOST_NAMES:
        return HOST_NAMES[host][0 if impl.startswith("gpu") else 1]
    want = (lambda i: i.startswith("gpu")) if impl.startswith("gpu") else (lambda i: i == "cpu")
    dev = next((r["device"] for r in rows if want(r.get("impl", ""))), impl.upper())
    for junk in ("NVIDIA ", "GeForce ", "(R)", "(TM)", " CPU", "Intel Core ", "Intel "):
        dev = dev.replace(junk, "")
    return " ".join(dev.split()) + f" ({host})"


def med(vals):
    v = [float(x) for x in vals if fnum(x) is not None]
    return statistics.median(v) if v else None


def plot_gpu_speedup():
    hosts = {h: k["e2e"] for h, k in gpu_hosts().items() if "e2e" in k}
    if not hosts:
        print("  skip gpu_speedup: no results/gpu_<host>.csv")
        return
    datasets = [d for d in CV_DATASETS if any(r["dataset"] == d for rows in hosts.values() for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    w = 0.8 / max(1, len(hosts))
    for ax, incl, title in ((axes[0], False, "training only (train_ms)"),
                            (axes[1], True, "including CUDA init and data upload")):
        for hi, (host, rows) in enumerate(hosts.items()):
            ok = [r for r in rows if r["status"] == "ok"]
            ys = []
            for d in datasets:
                c = med(r["train_ms"] for r in ok if r["dataset"] == d and r["impl"] == "cpu")
                g = med(r["train_ms"] for r in ok if r["dataset"] == d and r["impl"] == "gpu_fast")
                if incl and g is not None:
                    g += (med(r["init_ms"] for r in ok if r["dataset"] == d and r["impl"] == "gpu_fast") or 0) + \
                         (med(r["h2d_ms"] for r in ok if r["dataset"] == d and r["impl"] == "gpu_fast") or 0)
                ys.append(c / g if c and g else 0)
            xs = [i + (hi - (len(hosts) - 1) / 2) * w for i in range(len(datasets))]
            ax.bar(xs, ys, w * 0.95, color=SERIES[hi],
                   label=f"{host_label(rows, host)} vs {host_label(rows, host, 'cpu')}")
            for x, y in zip(xs, ys):
                if y:
                    ax.annotate(f"{y:.1f}x", (x, y), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
        ax.axhline(1, color=TEXT2, linewidth=1, linestyle="--")
        ax.set_xticks(range(len(datasets)), datasets, rotation=20)
        ax.set_yscale("log")
        ax.set_title(f"GPU speedup over the same host's CPU, {title}", loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("speedup (CPU time / GPU time), log scale")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(hosts), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("End-to-end, tuned config per dataset, fixed epochs (median of reps); below 1 = GPU slower",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "gpu_speedup")


def plot_gpu_sweep():
    hosts = {h: k["sweep"] for h, k in gpu_hosts().items() if "sweep" in k}
    if not hosts:
        print("  skip gpu_sweep: no results/gpu_sweep_<host>.csv")
        return
    batches = sorted({int(r["batch"]) for rows in hosts.values() for r in rows})
    widths = sorted({int(r["hidden"]) for rows in hosts.values() for r in rows})

    def series(rows, impl, key, fixed_key, fixed):
        pts = {}
        for r in rows:
            if r["status"] == "ok" and r["impl"] == impl and int(r[fixed_key]) == fixed:
                pts.setdefault(int(r[key]), []).append(float(r["ms_per_epoch"]))
        xs = sorted(pts)
        return xs, [statistics.median(pts[x]) for x in xs]

    for name, xkey, fkey, xs_all, fs_all, xlabel in (
            ("gpu_sweep_batch", "batch", "hidden", batches, widths, "batch size"),
            ("gpu_sweep_width", "hidden", "batch", widths, batches, "hidden units (1 layer)")):
        n = len(fs_all)
        fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.4), sharey=True)
        axes = list(axes) if n > 1 else [axes]
        for ax, f in zip(axes, fs_all):
            for hi, (host, rows) in enumerate(hosts.items()):
                label = host_label(rows, host)
                for impl, ls, mk in (("cpu", "--", "s"), ("gpu", "-", "o")):
                    xs, ys = series(rows, impl, xkey, fkey, f)
                    if xs:
                        ax.plot(xs, ys, color=SERIES[hi], linestyle=ls, marker=mk,
                                label=f"{'CPU' if impl == 'cpu' else 'GPU'}: {host_label(rows, host, impl)}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(xs_all, [str(x) for x in xs_all])
            ax.minorticks_off()
            ax.set_title(f"{fkey} = {f}", loc="left")
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("ms per epoch (covertype_200k)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(f"CPU (dashed) vs GPU (solid): time per epoch vs {xlabel}", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(labels), fontsize=8)
        save(fig, name)


def plot_gpu_kernels():
    hosts = {h: k["kernels"] for h, k in gpu_hosts().items() if "kernels" in k}
    if not hosts:
        print("  skip gpu_kernels: no results/gpu_kernels_<host>.csv")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ops = sorted({r["op"] for rows in hosts.values() for r in rows if r["kind"] == "op" and r["op"] != "TOTAL_untimed_epoch"})
    impls = [("cpu", "CPU"), ("gpu_fast", "GPU")]
    bars = [(h, i, lab) for h in hosts for i, lab in impls]
    w = 0.8 / len(bars)
    for bi, (host, impl, lab) in enumerate(bars):
        rows = hosts[host]
        v = {r["op"]: float(r["ms"]) for r in rows if r["kind"] == "op" and r["impl"] == impl}
        ys = [i + (bi - (len(bars) - 1) / 2) * w for i in range(len(ops))]
        hi = list(hosts).index(host)
        ax.barh(ys, [v.get(o, 0) for o in ops], w * 0.95, color=SERIES[hi], alpha=1.0 if impl == "gpu_fast" else 0.45,
                label=f"{lab}: {host_label(rows, host, impl)}")
    ax.set_yticks(range(len(ops)), ops)
    ax.set_xscale("log")
    ax.set_xlabel("ms in one epoch (log)")
    ax.set_title("Time per operation, one epoch of the tuned covertype_200k config", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    gm = [(h, r) for h, rows in hosts.items() for r in rows if r["kind"] == "gemm_micro"]
    shapes = list(dict.fromkeys(r["op"] for _, r in gm))
    combos = list(dict.fromkeys((h, r["impl"]) for h, r in gm))
    w = 0.8 / max(1, len(combos))
    for ci, (host, impl) in enumerate(combos):
        v = {r["op"]: float(r["gflops"]) for h, r in gm if h == host and r["impl"] == impl}
        xs = [i + (ci - (len(combos) - 1) / 2) * w for i in range(len(shapes))]
        hi = list(hosts).index(host)
        ax.bar(xs, [v.get(s, 0) for s in shapes], w * 0.95, color=SERIES[hi], alpha=1.0 if impl == "fnn_tiled" else 0.45,
               hatch="" if impl == "fnn_tiled" else "//", edgecolor="white",
               label=f"{'fnn tiled' if impl == 'fnn_tiled' else 'cuBLAS'}: {host_label(hosts[host], host)}")
    for host, rows in hosts.items():
        pk = next((float(r["peak_gflops"]) for r in rows if r.get("peak_gflops")), None)
        if pk:
            ax.axhline(pk, color=SERIES[list(hosts).index(host)], linestyle=":", linewidth=1)
            ax.annotate(f"{host_label(rows, host)} FP32 peak {pk / 1000:.1f} TFLOP/s", (-0.5, pk),
                        fontsize=7, ha="left",
                        va="bottom", color=TEXT2)
    ax.set_xticks(range(len(shapes)), shapes, rotation=35, ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("GFLOP/s (log)")
    ax.set_title("GEMM micro-benchmark: fnn's tiled kernel vs cuBLAS SGEMM", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "gpu_kernels")


def main():
    parts = {"sweeps": plot_sweeps, "time": plot_time_per_epoch, "curves": plot_curves, "scaling": plot_scaling,
             "compare": plot_compare, "before_after": plot_before_after, "gpu_speedup": plot_gpu_speedup,
             "gpu_sweep": plot_gpu_sweep, "gpu_kernels": plot_gpu_kernels}
    want = sys.argv[1:] or list(parts)
    for p in want:
        try:
            parts[p]()
        except FileNotFoundError as e:
            print(f"  skip {p}: {e.filename} not found yet")


if __name__ == "__main__":
    main()
