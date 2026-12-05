#!/usr/bin/env python3
"""Aggregates quoted by report/report.md, computed from results/*.csv (no new runs).
Writes Markdown to stdout; report/make_evidence.sh saves it as report/evidence/derived.md.
Every section names the CSV it reads and how it aggregates (mean/std over folds or
seeds, median over repetitions)."""
import csv
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "results")
CV = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]


def rd(name):
    with open(os.path.join(R, name), newline="") as f:
        return list(csv.DictReader(f))


def ms(vals):
    v = [float(x) for x in vals]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def med(vals):
    return st.median(float(x) for x in vals)


# Display names of the GPU hosts (hostname -> GPU, CPU); "ubuntu" is the lab's Jetson board
# (results/lab_machine_ubuntu.txt). The same names as scripts/plot.py.
HOSTS = {"BLACK-OUT": ("RTX 4070", "i7-14700K, 1 core"),
         "ubuntu": ("Jetson Orin Nano Super", "Jetson ARM CPU, 1 core")}


def hname(host):
    g, c = HOSTS.get(host, (host, "CPU"))
    return f"{host}: {g} vs {c}"


out = []
P = out.append

# ---------------------------------------------------------------- 5-fold CV
P("## A. 5-fold CV of fnn (results/bench_cv.csv; mean ± sample std over the 5 folds)\n")
P("| dataset | config | test acc % | macro-F1 | epochs (mean) | train s (mean) | predict ms (mean) | peak RSS MB (mean) |")
P("|---|---|---|---|---|---|---|---|")
cv = rd("bench_cv.csv")
for d in CV:
    for c in ("sanity", "tuned"):
        rs = [r for r in cv if r["dataset"] == d and r["config_name"] == c]
        a, sa = ms(r["test_acc"] for r in rs)
        f, sf = ms(r["macro_f1"] for r in rs)
        P(f"| {d} | {c} | {100*a:.2f} ± {100*sa:.2f} | {f:.4f} ± {sf:.4f} | {ms(r['epochs'] for r in rs)[0]:.1f} | "
          f"{ms(r['train_ms'] for r in rs)[0]/1000:.2f} | {ms(r['predict_ms'] for r in rs)[0]:.1f} | "
          f"{ms(r['peak_rss_kb'] for r in rs)[0]/1024:.1f} |")

# ---------------------------------------------------------------- scaling
P("\n## B. Scaling (results/scaling.csv; median of the 3 reps)\n")
P("| kind | data | rows | hidden | params | ms/epoch | µs per row per epoch | peak RSS MB |")
P("|---|---|---|---|---|---|---|---|")
sc = rd("scaling.csv")
keys = []
for r in sc:
    k = (r["kind"], r["dataset"], r["hidden"])
    if k not in keys:
        keys.append(k)
for k in keys:
    rs = [r for r in sc if (r["kind"], r["dataset"], r["hidden"]) == k]
    m = med(r["ms_per_epoch"] for r in rs)
    rows = int(rs[0]["rows"])
    P(f"| {k[0]} | {k[1]} | {rows:,} | {k[2]} | {int(rs[0]['params']):,} | {m:.1f} | {1000*m/rows:.2f} | "
      f"{med(r['peak_rss_kb'] for r in rs)/1024:.1f} |")

# ---------------------------------------------------------------- learning curves
P("\n## C. Learning curves (results/curves.csv; seed 1, early stopping off)\n")
P("| dataset | epoch of min val loss | min val loss | val loss @100 | train loss @100 | train acc @100 | val acc @100 |")
P("|---|---|---|---|---|---|---|")
cu = rd("curves.csv")
for d in ["chess", "connect4", "adult", "covertype_200k"]:
    rs = sorted((r for r in cu if r["dataset"] == d), key=lambda r: int(r["epoch"]))
    b = min(rs, key=lambda r: float(r["val_loss"]))
    last = rs[-1]
    P(f"| {d} | {b['epoch']} | {b['val_loss']} | {last['val_loss']} | {last['train_loss']} | {last['train_acc']} | {last['val_acc']} |")

# ---------------------------------------------------------------- classifier comparison extras
P("\n## D. Hidden layer vs none, and memory ratios (results/comparison_table.csv)\n")
ct = rd("comparison_table.csv")
g = {(r["dataset"], r["classifier"]): r for r in ct}
P("| dataset | fnn tuned acc % | LogisticRegression acc % | difference (points) | sk MLP peak MB / fnn tuned peak MB |")
P("|---|---|---|---|---|")
for d in CV:
    f, l, s = g[(d, "fnn_tuned")], g[(d, "logreg")], g[(d, "sk_mlp")]
    P(f"| {d} | {100*float(f['test_acc_mean']):.2f} | {100*float(l['test_acc_mean']):.2f} | "
      f"{100*(float(f['test_acc_mean'])-float(l['test_acc_mean'])):+.2f} | "
      f"{float(s['peak_rss_kb_mean'])/float(f['peak_rss_kb_mean']):.1f} |")
P("\nRanking by mean test accuracy per dataset (all classifiers in the table):\n")
for d in CV:
    rs = sorted((r for r in ct if r["dataset"] == d and r["test_acc_mean"]), key=lambda r: -float(r["test_acc_mean"]))
    P(f"- {d}: " + ", ".join(f"{r['classifier']} {100*float(r['test_acc_mean']):.2f}±{100*float(r['test_acc_std']):.2f}" for r in rs))
P("\nfnn tuned fit time / dtree (best) fit time:\n")
for d in CV:
    a, b = float(g[(d, 'fnn_tuned')]["fit_ms_mean"]), float(g[(d, 'dtree_best')]["fit_ms_mean"])
    P(f"- {d}: fnn tuned {a:,.1f} ms, dtree best {b:,.1f} ms, ratio {a/b:,.1f}")

# ---------------------------------------------------------------- GPU end-to-end
for host_file in sorted(f for f in os.listdir(R) if f.startswith("gpu_") and f.endswith(".csv")
                        and not f.startswith(("gpu_sweep_", "gpu_kernels_", "gpu_exactness_"))):
    host = host_file[4:-4]
    rows = [r for r in rd(host_file) if r["run"] == "full" and r["status"] == "ok"]
    if not rows:
        continue
    P(f"\n## E. GPU end-to-end, {hname(host)} ({host_file}; run=full; median of reps)\n")
    P("| dataset | epochs | reps | CPU train ms | GPU train ms | GPU init ms | GPU h2d ms | GPU train+init+h2d ms | speedup train | speedup incl. | GPU exact train ms | exact/fast | test acc CPU % | GPU fast % | GPU exact % | GPU peak MB | CPU peak RSS MB | GPU peak RSS MB |")
    P("|" + "---|" * 18)
    for d in CV:
        sel = lambda impl: [r for r in rows if r["dataset"] == d and r["impl"] == impl]  # noqa: E731
        c, gf, ge = sel("cpu"), sel("gpu_fast"), sel("gpu_exact")
        if not (c and gf and ge):
            continue
        ct_, gt = med(r["train_ms"] for r in c), med(r["train_ms"] for r in gf)
        gi, gh = med(r["init_ms"] for r in gf), med(r["h2d_ms"] for r in gf)
        ex = med(r["train_ms"] for r in ge)
        P(f"| {d} | {c[0]['epochs']} | {len(c)} | {ct_:,.0f} | {gt:,.0f} | {gi:.0f} | {gh:.1f} | {gt+gi+gh:,.0f} | "
          f"{ct_/gt:.2f} | {ct_/(gt+gi+gh):.2f} | {ex:,.0f} | {ex/gt:.3f} | {100*med(r['test_acc'] for r in c):.2f} | "
          f"{100*med(r['test_acc'] for r in gf):.2f} | {100*med(r['test_acc'] for r in ge):.2f} | "
          f"{med(r['gpu_peak_mb'] for r in gf):.1f} | {med(r['peak_rss_kb'] for r in c)/1024:.1f} | "
          f"{med(r['peak_rss_kb'] for r in gf)/1024:.1f} |")
    inits = [float(r["init_ms"]) for r in rows if r["impl"].startswith("gpu")]
    P(f"\nGPU init_ms over all {len(inits)} GPU runs: min {min(inits):.1f}, median {st.median(inits):.1f}, max {max(inits):.1f}")

# ---------------------------------------------------------------- GPU sweep
for f in sorted(x for x in os.listdir(R) if x.startswith("gpu_sweep_")):
    rows = [r for r in rd(f) if r["run"] == "full" and r["status"] == "ok"]
    if not rows:
        continue
    P(f"\n## F. Batch x width sweep, {hname(f[10:-4])} ({f}; covertype_200k; run=full; median of reps): CPU ms/epoch / GPU ms/epoch (CPU/GPU)\n")
    bs = sorted({int(r["batch"]) for r in rows})
    hs = sorted({int(r["hidden"]) for r in rows})
    P("| hidden | " + " | ".join(f"batch {b}" for b in bs) + " |")
    P("|---|" + "---|" * len(bs))
    for h in hs:
        cells = []
        for b in bs:
            c = med(r["ms_per_epoch"] for r in rows if r["impl"] == "cpu" and int(r["batch"]) == b and int(r["hidden"]) == h)
            gg = med(r["ms_per_epoch"] for r in rows if r["impl"] == "gpu" and int(r["batch"]) == b and int(r["hidden"]) == h)
            cells.append(f"{c:,.0f} / {gg:,.0f} ({c/gg:.2f}×)")
        P(f"| {h} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- kernels
for f in sorted(x for x in os.listdir(R) if x.startswith("gpu_kernels_")):
    rows = [r for r in rd(f) if r["run"] == "full"]
    P(f"\n## G. Kernel breakdown, {hname(f[12:-4])} ({f}; run=full; one epoch of the tuned covertype_200k config)\n")
    ops = sorted({r["op"] for r in rows if r["kind"] == "op"})
    P("| op | CPU ms | GPU fast ms | GPU exact ms | GPU fast GFLOP/s | % of peak |")
    P("|---|---|---|---|---|---|")
    tot = {}
    for op in ops:
        v = {r["impl"]: r for r in rows if r["kind"] == "op" and r["op"] == op}
        if op == "TOTAL_untimed_epoch":
            tot = v
            continue
        f_ = lambda i: f"{float(v[i]['ms']):.1f}" if i in v else "-"  # noqa: E731
        P(f"| {op} | {f_('cpu')} | {f_('gpu_fast')} | {f_('gpu_exact')} | {v.get('gpu_fast', {}).get('gflops', '')} | {v.get('gpu_fast', {}).get('pct_peak', '')} |")
    for i in ("cpu", "gpu_fast", "gpu_exact"):
        if i in tot:
            P(f"\nTOTAL_untimed_epoch {i}: {float(tot[i]['ms']):.1f} ms ({tot[i]['note']})")
    gemm_ops = {r["op"] for r in rows if r["kind"] == "op" and r["op"].startswith("matmul") and r["impl"] == "gpu_fast"}
    gsum = sum(float(r["ms"]) for r in rows if r["kind"] == "op" and r["impl"] == "gpu_fast" and r["op"] in gemm_ops)
    allsum = sum(float(r["ms"]) for r in rows if r["kind"] == "op" and r["impl"] == "gpu_fast" and r["op"] != "TOTAL_untimed_epoch")
    P(f"\nGPU fast: the three GEMM ops take {gsum:.1f} ms of {allsum:.1f} ms summed op time ({100*gsum/allsum:.1f}%)")
    csum = sum(float(r["ms"]) for r in rows if r["kind"] == "op" and r["impl"] == "cpu" and r["op"] != "TOTAL_untimed_epoch")
    cab = next(float(r["ms"]) for r in rows if r["kind"] == "op" and r["impl"] == "cpu" and r["op"] == "matmul_a_bt")
    P(f"CPU: matmul_a_bt {cab:.1f} ms of {csum:.1f} ms summed op time ({100*cab/csum:.1f}%)")
    P("\nGEMM micro-benchmark:\n")
    P("| shape | impl | ms | GFLOP/s | % of peak | note |")
    P("|---|---|---|---|---|---|")
    for r in rows:
        if r["kind"] == "gemm_micro":
            P(f"| {r['op']} | {r['impl']} | {r['ms']} | {r['gflops']} | {r['pct_peak']} | {r["note"].replace("|", "\\|")} |")

# ---------------------------------------------------------------- sanity per epoch
P("\n## H. Sanity runs, time per epoch (results/sanity.csv, results/sanity_sklearn.csv)\n")
P("| dataset | fnn epochs | fnn train ms | fnn ms/epoch | sklearn epochs | sklearn fit ms | sklearn ms/epoch | sklearn/fnn per epoch |")
P("|---|---|---|---|---|---|---|---|")
sa = {r["dataset"]: r for r in rd("sanity.csv")}
sk = {r["dataset"]: r for r in rd("sanity_sklearn.csv")}
for d in CV:
    a, b = sa[d], sk[d]
    fe, se = float(a["train_ms"]) / int(a["epochs"]), float(b["fit_ms"]) / int(b["epochs"])
    P(f"| {d} | {a['epochs']} | {float(a['train_ms']):.1f} | {fe:.1f} | {b['epochs']} | {float(b['fit_ms']):.1f} | {se:.1f} | {se/fe:.1f} |")

# ---------------------------------------------------------------- memory of all classifiers
P("\n## I. Peak memory MB per classifier (results/comparison_table.csv, peak_rss_kb_mean / 1024)\n")
order = ["fnn_sanity", "fnn_tuned", "dtree_best", "sk_mlp", "logreg", "nb", "knn", "rf", "dt_gini"]
P("| dataset | " + " | ".join(order) + " |")
P("|---|" + "---|" * len(order))
for d in CV:
    P(f"| {d} | " + " | ".join(f"{float(g[(d, k)]['peak_rss_kb_mean'])/1024:,.1f}" for k in order) + " |")

# ---------------------------------------------------------------- the two GPU hosts side by side
A_, B_ = "BLACK-OUT", "ubuntu"   # RTX 4070 desktop, Jetson Orin Nano Super
if all(os.path.exists(os.path.join(R, f"gpu_{h}.csv")) for h in (A_, B_)):
    def e2e(host):
        rows = [r for r in rd(f"gpu_{host}.csv") if r["run"] == "full" and r["status"] == "ok"]
        return {(d, i): med(r["train_ms"] for r in rows if r["dataset"] == d and r["impl"] == i)
                for d in CV for i in ("cpu", "gpu_fast") if any(r["dataset"] == d and r["impl"] == i for r in rows)}
    ea, eb = e2e(A_), e2e(B_)
    P(f"\n## J. Both GPU hosts side by side (gpu_{A_}.csv, gpu_{B_}.csv; run=full; train ms, median of 3; "
      f"GPU = fast mode)\n")
    P(f"{A_} = {HOSTS[A_][0]} + {HOSTS[A_][1]}; {B_} = {HOSTS[B_][0]} + {HOSTS[B_][1]}. "
      "Speedup = CPU / GPU on the same host. 'Jetson/desktop' = Jetson time / desktop time (how much slower "
      "the Jetson's part is). Jetson speedup / desktop speedup = (CPU ratio) / (GPU ratio).\n")
    P("| dataset | i7 CPU ms | RTX 4070 ms | speedup | Jetson CPU ms | Orin GPU ms | speedup | CPU Jetson/desktop | "
      "GPU Jetson/desktop | Jetson speedup / desktop speedup |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for d in CV:
        ca, ga, cb, gb = ea[(d, "cpu")], ea[(d, "gpu_fast")], eb[(d, "cpu")], eb[(d, "gpu_fast")]
        P(f"| {d} | {ca:,.0f} | {ga:,.0f} | {ca/ga:.2f} | {cb:,.0f} | {gb:,.0f} | {cb/gb:.2f} | {cb/ca:.2f} | "
          f"{gb/ga:.2f} | {(cb/gb)/(ca/ga):.2f} |")

    def sweep(host):
        rows = [r for r in rd(f"gpu_sweep_{host}.csv") if r["run"] == "full" and r["status"] == "ok"]
        out_ = {}
        for r in rows:
            out_.setdefault((int(r["hidden"]), int(r["batch"]), r["impl"]), []).append(float(r["ms_per_epoch"]))
        return {k: st.median(v) for k, v in out_.items()}
    sa_, sb_ = sweep(A_), sweep(B_)
    hs = sorted({k[0] for k in sa_}); bs = sorted({k[1] for k in sa_})
    P("\nBatch x width (covertype_200k): smallest batch at which the GPU is faster than the same host's CPU "
      "(speedup > 1), per width:\n")
    P("| hidden | " + " | ".join(f"{HOSTS[h][0]}" for h in (A_, B_)) + " |")
    P("|---|---|---|")
    for h in hs:
        cells = []
        for sw in (sa_, sb_):
            win = [b for b in bs if sw[(h, b, "cpu")] / sw[(h, b, "gpu")] > 1]
            cells.append(f"batch {win[0]} ({sw[(h, win[0], 'cpu')] / sw[(h, win[0], 'gpu')]:.2f}×)" if win else "never")
        P(f"| {h} | " + " | ".join(cells) + " |")
    P("\nSweep, Jetson/desktop time ratio per cell (CPU ratio ; GPU ratio):\n")
    P("| hidden | " + " | ".join(f"batch {b}" for b in bs) + " |")
    P("|---|" + "---|" * len(bs))
    for h in hs:
        P(f"| {h} | " + " | ".join(f"{sb_[(h, b, 'cpu')]/sa_[(h, b, 'cpu')]:.2f} ; {sb_[(h, b, 'gpu')]/sa_[(h, b, 'gpu')]:.2f}"
                                   for b in bs) + " |")
    P("\nGPU ms per training step at batch 8 (ms/epoch / ceil(140,000 / 8) steps; covertype_200k train rows "
      "from results/dataset_stats.csv):\n")
    nrows = int(next(r["train_rows"] for r in rd("dataset_stats.csv") if r["dataset"] == "covertype_200k"))
    steps = -(-nrows // 8)
    for h in hs:
        P(f"- hidden {h}: {HOSTS[A_][0]} {1000*sa_[(h, 8, 'gpu')]/steps:.1f} µs, {HOSTS[B_][0]} "
          f"{1000*sb_[(h, 8, 'gpu')]/steps:.1f} µs per step ({steps:,} steps)")

    def kern(host):
        rows = [r for r in rd(f"gpu_kernels_{host}.csv") if r["run"] == "full"]
        return ({(r["op"], r["impl"]): float(r["ms"]) for r in rows if r["kind"] == "op"},
                {(r["op"], r["impl"]): r for r in rows if r["kind"] == "gemm_micro"})
    (ka, ga_), (kb, gb_) = kern(A_), kern(B_)
    P("\nKernel breakdown, Jetson/desktop time ratios (gpu_kernels_*.csv, run=full):\n")
    P("| op | CPU Jetson/desktop | GPU fast Jetson/desktop | exact - fast ms, desktop | exact - fast ms, Jetson | "
      "exact/fast, desktop | exact/fast, Jetson |")
    P("|---|---|---|---|---|---|---|")
    for op in sorted({k[0] for k in ka}):
        P(f"| {op} | {kb[(op, 'cpu')]/ka[(op, 'cpu')]:.2f} | {kb[(op, 'gpu_fast')]/ka[(op, 'gpu_fast')]:.2f} | "
          f"{ka[(op, 'gpu_exact')]-ka[(op, 'gpu_fast')]:+.1f} | {kb[(op, 'gpu_exact')]-kb[(op, 'gpu_fast')]:+.1f} | "
          f"{ka[(op, 'gpu_exact')]/ka[(op, 'gpu_fast')]:.2f} | {kb[(op, 'gpu_exact')]/kb[(op, 'gpu_fast')]:.2f} |")
    pa = float(next(iter(ga_.values()))["peak_gflops"]); pb = float(next(iter(gb_.values()))["peak_gflops"])
    P(f"\nFP32 peak (from the GPU line, peak_gflops column): {HOSTS[A_][0]} {pa:,.0f}, {HOSTS[B_][0]} {pb:,.0f} GFLOP/s; "
      f"ratio {pa/pb:.1f}")
    P("\nGEMM micro-benchmark, both hosts (GFLOP/s and % of own peak; cuBLAS/fnn = cuBLAS GFLOP/s / fnn GFLOP/s):\n")
    P(f"| shape | {HOSTS[A_][0]} fnn | {HOSTS[A_][0]} cuBLAS | cuBLAS/fnn | {HOSTS[B_][0]} fnn | {HOSTS[B_][0]} cuBLAS | "
      "cuBLAS/fnn |")
    P("|---|---|---|---|---|---|---|")
    for shp in dict.fromkeys(k[0] for k in ga_):
        c = []
        for g_ in (ga_, gb_):
            f_, cu = g_[(shp, "fnn_tiled")], g_[(shp, "cublas")]
            c += [f"{float(f_['gflops']):,.1f} ({f_['pct_peak']}%)", f"{float(cu['gflops']):,.1f} ({cu['pct_peak']}%)",
                  f"{float(cu['gflops'])/float(f_['gflops']):.2f}"]
        P(f"| {shp} | " + " | ".join(c) + " |")

# ---------------------------------------------------------------- tegrastats on the Jetson
TEG = os.path.join(R, "tegrastats_ubuntu.log")
if os.path.exists(TEG):
    import datetime as dt
    import re
    P("\n## K. tegrastats during the Jetson session (results/tegrastats_ubuntu.log, 1 s interval)\n")
    P("Fields used: `RAM used/totalMB` (RAM in use, MB), `SWAP used/totalMB`, `GR3D_FREQ n%` (GPU busy share "
      "reported by tegrastats), `VDD_IN cur mW/avg mW` (board input power; the first, instantaneous value), and "
      "the `@MHz` of each core in `CPU [...]`.\n")
    smp = []
    for line in open(TEG):
        m = re.match(r"(\S+ \S+) RAM (\d+)/(\d+)MB .*?SWAP (\d+)/\d+MB.*?CPU \[([^\]]*)\] GR3D_FREQ (\d+)%.*?VDD_IN (\d+)mW", line)
        if m:
            smp.append((dt.datetime.strptime(m[1], "%m-%d-%Y %H:%M:%S"), int(m[2]), int(m[3]), int(m[4]),
                        {c.split("@")[1] for c in m[5].split(",") if "@" in c}, int(m[6]), int(m[7])))
    # full benchmark window: start = "date:" of results/lab_bench_full_ubuntu.log, length = its final run_gpu_bench line
    blog = open(os.path.join(R, "lab_bench_full_ubuntu.log")).read()
    t0 = dt.datetime.strptime(re.search(r"^date: (\S+ \S+)", blog, re.M)[1], "%Y-%m-%d %H:%M:%S")
    hh, mm, ss = map(int, re.search(r"run_gpu_bench: (\d+)h(\d+)m(\d+)s", blog).groups())
    t1 = t0 + dt.timedelta(hours=hh, minutes=mm, seconds=ss)
    P(f"Log: {len(smp)} samples, {smp[0][0]} to {smp[-1][0]}. Full benchmark window: {t0.time()} to {t1.time()} "
      f"(start from the log's date line, length {hh}h{mm:02d}m{ss:02d}s from its last line).\n")

    def summ(name, w):
        ram, gr, vin = [x[1] for x in w], [x[5] for x in w], [x[6] for x in w]
        pk = max(w, key=lambda x: x[1])
        pv = max(w, key=lambda x: x[6])
        P(f"- {name} ({len(w)} samples): RAM used min {min(ram):,} / median {st.median(ram):,.0f} / max {max(ram):,} "
          f"of {w[0][2]:,} MB (max at {pk[0].time()}); swap max {max(x[3] for x in w)} MB; GR3D_FREQ min {min(gr)}% / "
          f"median {st.median(gr):.0f}% / max {max(gr)}%, {100*sum(g >= 90 for g in gr)/len(gr):.0f}% of samples "
          f">= 90%, {100*sum(g == 0 for g in gr)/len(gr):.0f}% at 0%; VDD_IN min {min(vin)/1000:.1f} / median "
          f"{st.median(vin)/1000:.1f} / max {max(vin)/1000:.1f} W (max at {pv[0].time()}); CPU clocks seen: "
          f"{', '.join(sorted(set().union(*[x[4] for x in w])))} MHz")
    summ("first sample, before any test", smp[:1])
    summ("whole log", smp)
    summ("full benchmark", [x for x in smp if t0 <= x[0] <= t1])
    # Individual GPU runs, aligned with the log's per-run timestamps (each section's timestamps count from
    # the section's start and are printed when a run ends; alignment is good to about 1-2 s, so the first
    # 2 s and last 1 s of each run are dropped).
    runs, base, prev, last, started = [], t0, None, dt.timedelta(0), False
    for line in blog.splitlines():
        if line.startswith("== "):
            if started:
                base += last
            started, prev, last = True, dt.timedelta(0), dt.timedelta(0)
        m = re.match(r"\s+\[(\d+)h(\d+)m(\d+)s\] (.*)", line)
        if m:
            t = dt.timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=int(m[3]))
            runs.append((base + prev, base + t, m[4]))
            prev = last = t
    P("\nGR3D_FREQ during individual GPU runs of the full benchmark (samples inside the run):\n")
    for label, pat in (("e2e covertype, gpu_fast and gpu_exact, 3 reps each", r"^e2e covertype +gpu_"),
                       ("sweep, batch 8, GPU, all widths and reps (launch-bound regime)", r"^sweep hidden +\d+ batch +8 gpu"),
                       ("sweep, hidden 1024, batch 32, GPU, 3 reps", r"^sweep hidden 1024 batch +32 gpu")):
        sel = [x for a, b, d in runs if re.search(pat, d)
               for x in smp if a + dt.timedelta(seconds=2) <= x[0] <= b - dt.timedelta(seconds=1)]
        if sel:
            gr = [x[5] for x in sel]
            P(f"- {label}: {len(sel)} samples, GR3D_FREQ min {min(gr)}% / median {st.median(gr):.0f}% / max {max(gr)}%; "
              f"VDD_IN median {st.median(x[6] for x in sel)/1000:.1f} W")
    cpu_runs = [x for a, b, d in runs if re.search(r"^e2e covertype +cpu", d)
                for x in smp if a + dt.timedelta(seconds=2) <= x[0] <= b - dt.timedelta(seconds=1)]
    if cpu_runs:
        P(f"- e2e covertype, CPU, 3 reps: {len(cpu_runs)} samples, GR3D_FREQ max {max(x[5] for x in cpu_runs)}%; "
          f"VDD_IN median {st.median(x[6] for x in cpu_runs)/1000:.1f} W")

print("\n".join(out))
