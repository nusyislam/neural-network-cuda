#!/usr/bin/env python3
"""Validation suite for fnn (run by `make test`).

  a. Han/Kamber/Pei Example 9.1 worked example (one case update)
  b. Gradient check (./fnn_f64 gradcheck)
  c. XOR, 20 seeds, 2-2-1 and 2-4-1
  d. Linearly separable 2-D data and three Gaussian blobs
  e. Exact-match cross-check against scripts/reference_numpy.py
  f. Feature encoding (one-hot, z-score, unseen category, constant column)
  g. --folds/--fold row selection and CLI error messages

Every fnn run is checked for sanitizer reports (AddressSanitizer,
LeakSanitizer, UndefinedBehaviorSanitizer) in its stderr.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "examples")
OUT = os.path.join(ROOT, "tests", "out")
SAN_PATTERNS = ("AddressSanitizer", "LeakSanitizer", "runtime error:", "UndefinedBehaviorSanitizer")

results = []        # (section, binary, ok, detail)
sanitizer_hits = []  # (binary, args, excerpt)


def run(binary, args, expect_rc=0):
    p = subprocess.run([binary] + args, cwd=ROOT, capture_output=True, text=True)
    for pat in SAN_PATTERNS:
        if pat in p.stderr:
            i = p.stderr.index(pat)
            sanitizer_hits.append((binary, " ".join(args), p.stderr[max(0, i - 200):i + 400]))
            break
    if expect_rc is not None and p.returncode != expect_rc:
        raise RuntimeError(f"{binary} {' '.join(args)} exited {p.returncode}\n{p.stderr[-2000:]}")
    return p


def summary(stdout):
    m = re.search(r"^SUMMARY (.*)$", stdout, re.M)
    assert m, "no SUMMARY line"
    return {k: (float("nan") if v == "NA" else float(v)) for k, v in (kv.split("=") for kv in m.group(1).split())}


def record(section, binary, ok, detail=""):
    results.append((section, binary, ok, detail))


def tag(binary):
    return os.path.basename(binary)


# ---------------------------------------------------------------------------
# a. Textbook example
# ---------------------------------------------------------------------------
def read_expected(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if line:
                rows.append((line[0], float(line[1]), int(line[2])))
    return rows


def read_weights(path):
    tokens = []
    with open(path) as f:
        for line in f:
            tokens += line.split("#", 1)[0].split()
    layers, p = [], 0
    while p < len(tokens):
        n_in, n_out = int(tokens[p + 2]), int(tokens[p + 3])
        p += 4
        W = [[float(tokens[p + i * n_out + j]) for j in range(n_out)] for i in range(n_in)]
        p += n_in * n_out
        b = [float(t) for t in tokens[p:p + n_out]]
        p += n_out
        layers.append((W, b))
    return layers


def test_textbook(binary, extra=()):
    d = os.path.join(DATA, "textbook_9_1")
    wout = os.path.join(OUT, f"textbook_{tag(binary)}.weights")
    p = run(binary, ["train", "--train", f"{d}/train.csv", "--test", f"{d}/train.csv", "--hidden", "2",
                     "--activation", "sigmoid", "--output", "sigmoid", "--lr", "0.9", "--batch", "1", "--epochs", "1",
                     "--load-weights", f"{d}/init_weights.txt", "--trace", "--dump-weights", wout, "--log-every", "0",
                     "--scale", "none", "--classes", "0,1"] + list(extra))
    trace = {}
    for m in re.finditer(r"TRACE layer=(\d+) unit=(\d+) O=(\S+) Err=(\S+)", p.stdout):
        trace[(int(m.group(1)), int(m.group(2)))] = (float(m.group(3)), float(m.group(4)))
    (W1, b1), (W2, b2) = read_weights(wout)
    # Textbook unit numbers: inputs 1,2,3 -> hidden 4,5 (layer 1 units 0,1) -> output 6 (layer 2 unit 0)
    mine = {
        "O4": trace[(1, 0)][0], "O5": trace[(1, 1)][0], "O6": trace[(2, 0)][0],
        "Err4": trace[(1, 0)][1], "Err5": trace[(1, 1)][1], "Err6": trace[(2, 0)][1],
        "w14": W1[0][0], "w15": W1[0][1], "w24": W1[1][0], "w25": W1[1][1], "w34": W1[2][0], "w35": W1[2][1],
        "theta4": b1[0], "theta5": b1[1], "w46": W2[0][0], "w56": W2[1][0], "theta6": b2[0],
    }
    print(f"\n[a] Textbook Example 9.1 ({tag(binary)}{' ' + ' '.join(extra) if extra else ''})")
    print(f"    {'value':<7} {'expected':>9} {'mine':>12} {'mine rounded':>13}  status")
    all_ok, notes = True, []
    for name, exp, dec in read_expected(os.path.join(d, "expected.txt")):
        v = mine[name]
        r = round(v, dec)
        if abs(r - exp) < 1e-12:
            status = "match"
        elif abs(v - exp) <= 10 ** (-dec) + 1e-12:
            # Within one unit of the last printed digit: the book rounds intermediate
            # values before using them (see README).
            status = "match within 1 unit of last digit (textbook rounding)"
            notes.append(name)
        else:
            status = "MISMATCH"
            all_ok = False
        print(f"    {name:<7} {exp:>9.{dec}f} {v:>12.7f} {r:>13.{dec}f}  {status}")
    record("a textbook example" + (" " + " ".join(extra) if extra else ""), binary, all_ok, ("rounding-only differences: " + ", ".join(notes)) if notes else "all exact")


# ---------------------------------------------------------------------------
# b. Gradient check
# ---------------------------------------------------------------------------
def test_gradcheck(binary):
    p = run(binary, ["gradcheck", "--seed", "1"], expect_rc=None)
    print(f"\n[b] Gradient check ({tag(binary)})")
    for line in p.stdout.splitlines():
        print("    " + line)
    m = re.search(r"max_rel_err=(\S+)", p.stdout)
    record("b gradient check", binary, p.returncode == 0, f"max rel err {m.group(1) if m else '?'}")


# ---------------------------------------------------------------------------
# c. XOR
# ---------------------------------------------------------------------------
XOR_EPOCHS = 5000


def xor_run(binary, hidden, seed):
    p = run(binary, ["train", "--train", f"{DATA}/xor.csv", "--test", f"{DATA}/xor.csv", "--hidden", str(hidden),
                     "--activation", "sigmoid", "--output", "sigmoid", "--init", "uniform", "--lr", "0.5", "--batch", "1",
                     "--epochs", str(XOR_EPOCHS), "--seed", str(seed), "--log-every", "1", "--scale", "none"])
    first = None
    for m in re.finditer(r"^epoch\s+(\d+)\s+loss \S+\s+train_acc (\S+)", p.stderr, re.M):
        if float(m.group(2)) == 1.0:
            first = int(m.group(1))
            break
    return summary(p.stdout)["test_acc"] == 1.0, first


def test_xor(binary):
    print(f"\n[c] XOR, 20 seeds, sigmoid units, squared error, lr 0.5, case updating, max {XOR_EPOCHS} epochs ({tag(binary)})")
    for hidden, need in ((2, None), (4, 18)):
        succ, epochs, failed = 0, [], []
        for seed in range(1, 21):
            ok, first = xor_run(binary, hidden, seed)
            if ok:
                succ += 1
                epochs.append(first)
            else:
                failed.append(seed)
        med = statistics.median(epochs) if epochs else float("nan")
        print(f"    2-{hidden}-1: {succ}/20 seeds reach 100%  (epochs to first 100%: median {med:.0f}, "
              f"min {min(epochs) if epochs else '-'}, max {max(epochs) if epochs else '-'})"
              + (f"; failed seeds: {failed}" if failed else ""))
        if need is None:  # 2-2-1 is reported, failures are expected (local minima)
            record(f"c XOR 2-{hidden}-1 (report only)", binary, True, f"{succ}/20 seeds")
        else:
            record(f"c XOR 2-{hidden}-1 (>= {need}/20)", binary, succ >= need, f"{succ}/20 seeds")


# ---------------------------------------------------------------------------
# d. Small separable datasets
# ---------------------------------------------------------------------------
def test_small(binary):
    print(f"\n[d] Small 2-D datasets ({tag(binary)})")
    cases = [
        ("linsep (2 classes)", "linsep",
         ["--hidden", "4", "--activation", "sigmoid", "--output", "softmax", "--lr", "0.1", "--batch", "1", "--epochs", "200"]),
        ("linsep, sigmoid output", "linsep",
         ["--hidden", "4", "--activation", "tanh", "--output", "sigmoid", "--lr", "0.2", "--batch", "4", "--epochs", "300",
          "--init", "xavier"]),
        ("blobs3 (3 classes)", "blobs3",
         ["--hidden", "8", "--activation", "tanh", "--output", "softmax", "--lr", "0.05", "--batch", "8", "--epochs", "100",
          "--init", "xavier"]),
        ("blobs3, relu+momentum+l2+early stop", "blobs3",
         ["--hidden", "16,8", "--activation", "relu", "--output", "softmax", "--lr", "0.02", "--batch", "16",
          "--momentum", "0.9", "--l2", "1e-4", "--epochs", "300", "--init", "he", "--val-frac", "0.2", "--patience", "15"]),
    ]
    for label, name, opts in cases:
        p = run(binary, ["train", "--train", f"{DATA}/{name}_train.csv", "--test", f"{DATA}/{name}_test.csv",
                         "--seed", "1", "--log-every", "0"] + opts)
        s = summary(p.stdout)
        ok = s["test_acc"] >= 0.98
        print(f"    {label:<38} test_acc {s['test_acc']:.4f}  macro_f1 {s['macro_f1']:.4f}  epochs {s['epochs']:.0f}")
        record(f"d {label}", binary, ok, f"test acc {s['test_acc']:.4f}")


# ---------------------------------------------------------------------------
# e. NumPy exact-match cross-check
# ---------------------------------------------------------------------------
def test_numpy(binary, python, extra=()):
    print(f"\n[e] NumPy reference, weights after each epoch, float32 ({tag(binary)}{' ' + ' '.join(extra) if extra else ''})")
    if subprocess.run([python, "-c", "import numpy"], capture_output=True).returncode != 0:
        print(f"    SKIP: {python} cannot import numpy (offline machine without the .venv)")
        return
    configs = [
        ("tanh 8,6 softmax, batch 16, momentum 0.9, l2 1e-3",
         dict(hidden="8,6", activation="tanh", output="softmax", lr="0.05", batch="16", momentum="0.9", l2="0.001")),
        ("sigmoid 5, sigmoid output, case updating",
         dict(hidden="5", activation="sigmoid", output="sigmoid", lr="0.5", batch="1", momentum="0", l2="0")),
        ("relu 10, softmax, full batch (epoch updating), l2",
         dict(hidden="10", activation="relu", output="softmax", lr="0.5", batch="0", momentum="0", l2="0.01")),
    ]
    epochs = "5"
    train = f"{DATA}/blobs3_train.csv"
    for i, (label, c) in enumerate(configs):
        opts = ["--scale", "none"]  # the NumPy reference reads the raw features
        for k in ("hidden", "activation", "output", "lr", "batch", "momentum", "l2"):
            opts += [f"--{k}", c[k]]
        prefix = os.path.join(OUT, f"numpy_{tag(binary)}{''.join(extra)}_{i}")
        init = prefix + ".init.weights"
        run(binary, ["train", "--train", train, "--test", train, "--init", "xavier", "--seed", str(10 + i),
                     "--epochs", "0", "--dump-weights", init, "--log-every", "0"] + opts)
        run(binary, ["train", "--train", train, "--test", train, "--load-weights", init, "--seed", str(10 + i),
                     "--epochs", epochs, "--dump-epochs", prefix, "--log-every", "0"] + opts + list(extra))
        p = subprocess.run([python, os.path.join(ROOT, "scripts", "reference_numpy.py"), "--train", train,
                            "--prefix", prefix, "--epochs", epochs, "--tol", "1e-5"] + opts[2:],
                           cwd=ROOT, capture_output=True, text=True)
        print(f"    {label}")
        for line in p.stdout.splitlines():
            print("      " + line)
        if p.returncode not in (0, 1):
            print(p.stderr)
        m = re.search(r"max_abs_diff=(\S+)", p.stdout)
        record(f"e numpy: {label}" + (" " + " ".join(extra) if extra else ""), binary, p.returncode == 0,
               f"max |diff| {m.group(1) if m else '?'}")


# ---------------------------------------------------------------------------
# f. Feature encoding (one-hot, z-score, unseen category, constant column)
# ---------------------------------------------------------------------------
def read_encoded(path):
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return lines[0], [[float(v) for v in ln.split(",")] for ln in lines[1:]]


def test_encoder(binary):
    d = os.path.join(DATA, "encoder")
    prefix = os.path.join(OUT, f"enc_{tag(binary)}")
    p = run(binary, ["train", "--train", f"{d}/train.csv", "--test", f"{d}/test.csv", "--categorical", "flag",
                     "--epochs", "0", "--dump-encoded", prefix, "--log-every", "0"])
    expected = {"train": [], "test": []}
    header = None
    with open(os.path.join(d, "expected.txt")) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            kind, rest = line.split(None, 1)
            if kind == "header":
                header = rest
            else:
                expected[kind].append([float(v) for v in rest.split(",")])
    print(f"\n[f] Feature encoding ({tag(binary)})")
    ok = "input_dim=9 categorical=2 continuous=3 classes=2" in p.stderr
    print(f"    stderr: {next(l for l in p.stderr.splitlines() if 'encoding:' in l)}")
    for part in ("train", "test"):
        h, rows = read_encoded(f"{prefix}.{part}.csv")
        worst = max(abs(a - b) for r, e in zip(rows, expected[part]) for a, b in zip(r, e)) if rows else 1
        good = h == header and len(rows) == len(expected[part]) and worst < 1e-6
        ok = ok and good
        print(f"    {part}: header {'ok' if h == header else 'MISMATCH ' + h}, {len(rows)} rows, "
              f"max |mine - expected| = {worst:.1e}  {'ok' if good else 'MISMATCH'}")
    # Without --categorical, the 0/1 flag column is inferred as continuous.
    p2 = run(binary, ["train", "--train", f"{d}/train.csv", "--test", f"{d}/test.csv", "--epochs", "0", "--log-every", "0"])
    ok2 = "input_dim=8 categorical=1 continuous=4" in p2.stderr
    print(f"    without --categorical flag: {'input_dim=8, 1 categorical, 4 continuous: ok' if ok2 else 'MISMATCH'}")
    # With --val-frac the encoder is fitted on the training part only: the dumped training
    # rows then have mean exactly 0 and population std 1, the validation rows do not.
    vp = os.path.join(OUT, f"encval_{tag(binary)}")
    run(binary, ["train", "--train", f"{DATA}/linsep_train.csv", "--test", f"{DATA}/linsep_test.csv", "--val-frac", "0.3",
                 "--epochs", "0", "--dump-encoded", vp, "--log-every", "0"])
    ok3 = True
    for part in ("train", "val"):
        _, rows = read_encoded(f"{vp}.{part}.csv")
        cols = list(zip(*rows))[:2]
        means = [sum(c) / len(c) for c in cols]
        sds = [(sum((x - m) ** 2 for x in c) / len(c)) ** 0.5 for c, m in zip(cols, means)]
        print(f"    --val-frac 0.3, {part:<5} rows {len(rows):>3}: column means {means[0]:+.2e} {means[1]:+.2e}, "
              f"stds {sds[0]:.6f} {sds[1]:.6f}")
        if part == "train":
            ok3 = all(abs(m) < 1e-6 for m in means) and all(abs(s - 1) < 1e-6 for s in sds)
        else:
            ok3 = ok3 and any(abs(m) > 1e-3 for m in means)
    record("f encoder: one-hot/z-score/unseen/constant", binary, ok and ok2)
    record("f encoder: fitted on train part, not val rows", binary, ok3)


# ---------------------------------------------------------------------------
# g. Folds and CLI errors
# ---------------------------------------------------------------------------
def test_folds_cli(binary):
    print(f"\n[g] Folds and CLI errors ({tag(binary)})")
    data = f"{DATA}/linsep_train.csv"
    folds = os.path.join(OUT, "linsep.folds.csv")
    n = sum(1 for _ in open(data)) - 1
    with open(folds, "w") as f:
        f.write("row_index,fold\n" + "".join(f"{i},{i % 5}\n" for i in range(n)))
    # Fold 2 as test: dump the encoded rows with --scale none and check they are exactly
    # rows i % 5 == 2 (test) and the rest (train), in file order.
    prefix = os.path.join(OUT, f"folds_{tag(binary)}")
    run(binary, ["train", "--train", data, "--folds", folds, "--fold", "2", "--epochs", "0", "--scale", "none",
                 "--dump-encoded", prefix, "--log-every", "0"])
    with open(data) as f:
        raw = [[float(v) for v in ln.strip().split(",")] for ln in list(f)[1:]]
    _, tr = read_encoded(prefix + ".train.csv")
    _, te = read_encoded(prefix + ".test.csv")
    want_te = [r for i, r in enumerate(raw) if i % 5 == 2]
    want_tr = [r for i, r in enumerate(raw) if i % 5 != 2]
    close = lambda A, B: len(A) == len(B) and all(abs(a - b) < 1e-6 for x, y in zip(A, B) for a, b in zip(x, y))
    ok_f = close(tr, want_tr) and close(te, want_te)
    print(f"    --folds/--fold 2 on linsep: train {len(tr)} rows, test {len(te)} rows, rows as expected: {ok_f}")
    record("g folds: train = other folds, test = fold K", binary, ok_f)

    checks = []
    bad = os.path.join(OUT, "bad_folds.csv")
    with open(bad, "w") as f:
        f.write("row_index,fold\n0,0\n1,1\n")
    checks.append(("folds file with wrong row count", ["--train", data, "--folds", bad, "--fold", "0"], "has 2 rows"))
    checks.append(("--hidden 0", ["--train", data, "--test", data, "--hidden", "0"], "--hidden"))
    checks.append(("unknown --categorical column", ["--train", data, "--test", data, "--categorical", "nope"], "nope"))
    one = os.path.join(DATA, "textbook_9_1", "train.csv")
    checks.append(("single class without --classes", ["--train", one, "--test", one], "--classes"))
    ok = True
    for label, args, needle in checks:
        p = run(binary, ["train"] + args, expect_rc=2)
        good = needle in p.stderr
        ok = ok and good
        print(f"    {label:<34} -> {p.stderr.strip()}")
    record("g CLI error messages", binary, ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", nargs="+", default=["./fnn", "./fnn_debug"])
    ap.add_argument("--f64", default="./fnn_f64")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    test_gradcheck(args.f64)
    for b in args.bins:
        test_textbook(b)
        test_xor(b)
        test_small(b)
        test_numpy(b, args.python)
        test_encoder(b)
        test_folds_cli(b)

    print("\n================ RESULTS ================")
    for section, binary, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {tag(binary):<10} {section:<52} {detail}")
    print(f"  sanitizer reports: {len(sanitizer_hits)}")
    for b, a, ex in sanitizer_hits:
        print(f"    {b} {a}\n{ex}")
    n_fail = sum(not r[2] for r in results) + len(sanitizer_hits)
    print(f"  {len(results)} checks, {n_fail} failures")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
