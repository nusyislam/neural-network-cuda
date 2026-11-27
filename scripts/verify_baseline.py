#!/usr/bin/env python3
"""Check that the current ./fnn gives byte-identical results to the v0-baseline tag,
and measure the speed difference.

1. Builds the v0-baseline sources (git archive of the tag, same Makefile flags)
   into tests/out/baseline/fnn.
2. Identity: for each --identity dataset, runs both binaries with the
   results/sanity.csv configuration and --dump-weights, and compares the weight
   files byte for byte, plus every SUMMARY field except the timings and RSS.
3. Timing: for each --timing dataset, runs both binaries --runs times
   (alternating) and reports the median train_ms and peak_rss_kb.

Exit status 1 if any identity check fails. With --write, writes results/before_after.csv.

usage: verify_baseline.py [--identity mushroom,adult] [--timing mushroom,adult,covertype_200k] [--runs 3]
"""
import argparse
import csv
import filecmp
import os
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sanity_run import CONFIG  # noqa: E402  (the exact sanity configuration)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "tests", "out", "baseline")
TIMING_KEYS = {"load_ms", "train_ms", "predict_ms", "peak_rss_kb"}


def build_baseline(tag):
    src = os.path.join(OUT, "src")
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(src)
    archive = subprocess.run(["git", "-C", ROOT, "archive", tag], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", src], input=archive, check=True)
    subprocess.run(["make", "-C", src, "fnn"], check=True, capture_output=True)
    return os.path.join(src, "fnn")


def run(binary, name, weights=None):
    cmd = [binary, "train", "--train", os.path.join(PROC, f"{name}.train.csv"), "--test",
           os.path.join(PROC, f"{name}.test.csv"), "--log-every", "0"] + CONFIG
    if weights:
        cmd += ["--dump-weights", weights]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = next(l for l in p.stdout.splitlines() if l.startswith("SUMMARY"))
    return dict(t.split("=", 1) for t in line.split()[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v0-baseline")
    ap.add_argument("--identity", default="mushroom,adult")
    ap.add_argument("--timing", default="mushroom,adult,covertype_200k")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--write", action="store_true", help="write results/before_after.csv (make verify-baseline does)")
    a = ap.parse_args()
    base = build_baseline(a.tag)
    cur = os.path.join(ROOT, "fnn")
    print(f"baseline: {a.tag} -> {os.path.relpath(base, ROOT)};  current: ./fnn")

    ok = True
    for name in a.identity.split(","):
        wb, wc = os.path.join(OUT, f"{name}.base.weights"), os.path.join(OUT, f"{name}.cur.weights")
        sb, sc = run(base, name, wb), run(cur, name, wc)
        same_w = filecmp.cmp(wb, wc, shallow=False)
        diff = {k: (sb[k], sc[k]) for k in sb if k not in TIMING_KEYS and sb[k] != sc.get(k)}
        good = same_w and not diff
        ok = ok and good
        print(f"identity {name:<15} weights {'byte-identical' if same_w else 'DIFFER'} "
              f"({os.path.getsize(wc)} bytes); SUMMARY {'identical' if not diff else diff} "
              f"(test_acc={sc['test_acc']} epochs={sc['epochs']})  {'PASS' if good else 'FAIL'}")

    rows = []
    for name in [n for n in a.timing.split(",") if n]:
        t = {"base": [], "cur": []}
        rss = {"base": [], "cur": []}
        for _ in range(a.runs):
            for key, b in (("base", base), ("cur", cur)):
                s = run(b, name)
                t[key].append(float(s["train_ms"]))
                rss[key].append(int(s["peak_rss_kb"]))
        r = {"dataset": name, "runs": a.runs,
             "train_ms_before": round(statistics.median(t["base"]), 1), "train_ms_after": round(statistics.median(t["cur"]), 1),
             "peak_rss_kb_before": int(statistics.median(rss["base"])), "peak_rss_kb_after": int(statistics.median(rss["cur"]))}
        r["speedup"] = round(r["train_ms_before"] / r["train_ms_after"], 2)
        rows.append(r)
        print(f"timing   {name:<15} train_ms {r['train_ms_before']:>9.0f} -> {r['train_ms_after']:>9.0f} "
              f"({r['speedup']:.2f}x)   peak_rss_kb {r['peak_rss_kb_before']} -> {r['peak_rss_kb_after']}")
    if rows and a.write:
        out = os.path.join(ROOT, "results", "before_after.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"-> {os.path.relpath(out, ROOT)}")
    print("IDENTITY " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
