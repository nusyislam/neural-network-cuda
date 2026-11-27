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
    P(f"\n## E. GPU end-to-end, {host} ({host_file}; run=full; median of reps)\n")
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
    P(f"\n## F. Batch x width sweep ({f}; covertype_200k; run=full; median of reps): CPU ms/epoch / GPU ms/epoch (CPU/GPU)\n")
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
    P(f"\n## G. Kernel breakdown ({f}; run=full; one epoch of the tuned covertype_200k config)\n")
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

print("\n".join(out))
