#!/usr/bin/env python3
"""Per-epoch training time on the tuned covertype configuration (3 x 128, batch 128,
lr 0.01, momentum 0.9; results/tuned_configs.csv covertype_200k), on the full covertype
70/30 training split (406,708 rows), single-threaded:

  fnn tanh+xavier   ./fnn, the tuned config itself
  fnn relu+he       ./fnn, same architecture with ReLU (cost of tanh vs ReLU)
  sklearn tanh      MLPClassifier(hidden (128,128,128), tanh, sgd, lr 0.01, momentum 0.9,
                    nesterovs_momentum=False, batch 128, alpha 0) on the same encoding

Every run trains exactly EPOCHS epochs with no validation split and no early stopping,
so all three do the same number of updates. Reps alternate between the three; the
reported value is the median per-epoch time. sklearn runs in its own process with
every BLAS/OpenMP pool at one thread.
  usage: .venv/bin/python report/time_epochs.py [epochs] [reps]
"""
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
_args = [a for a in sys.argv[1:] if a != "--child"]
EPOCHS = int(_args[0]) if len(_args) > 0 else 3
REPS = int(_args[1]) if len(_args) > 1 else 3
TR, TE = (os.path.join(ROOT, "data", "processed", f"covertype.{s}.csv") for s in ("train", "test"))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def fnn(act, init):
    cmd = [os.path.join(ROOT, "fnn"), "train", "--train", TR, "--test", TE, "--hidden", "128,128,128", "--activation", act,
           "--init", init, "--output", "softmax", "--lr", "0.01", "--momentum", "0.9", "--batch", "128", "--l2", "0",
           "--epochs", str(EPOCHS), "--patience", "0", "--val-frac", "0", "--seed", "1", "--log-every", "0"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    s = dict(kv.split("=", 1) for kv in next(l for l in out.splitlines() if l.startswith("SUMMARY")).split()[1:])
    return float(s["train_ms"]) / int(s["epochs"]), int(s["epochs"])


def sk_child():
    import time
    from sklearn.neural_network import MLPClassifier
    from sanity_sklearn import encode
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
    Xtr, Xte, _, ytr, _ = encode("covertype")
    m = MLPClassifier(hidden_layer_sizes=(128, 128, 128), activation="tanh", solver="sgd", learning_rate="constant",
                      learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, batch_size=128, max_iter=EPOCHS,
                      early_stopping=False, alpha=0.0, shuffle=True, random_state=1, tol=0.0, n_iter_no_change=10**6)
    t0 = time.perf_counter()
    m.fit(Xtr, ytr)
    ms = 1000 * (time.perf_counter() - t0)
    print(json.dumps({"ms_per_epoch": ms / m.n_iter_, "epochs": m.n_iter_}))


def sk():
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", str(EPOCHS)], env=ENV, capture_output=True,
                       text=True, check=True)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    return r["ms_per_epoch"], r["epochs"]


def main():
    if "--child" in sys.argv:
        return sk_child()
    res = {"fnn tanh+xavier": [], "fnn relu+he": [], "sklearn tanh": []}
    for rep in range(REPS):
        for name, f in (("fnn tanh+xavier", lambda: fnn("tanh", "xavier")), ("fnn relu+he", lambda: fnn("relu", "he")),
                        ("sklearn tanh", sk)):
            ms, ep = f()
            res[name].append(ms)
            print(f"rep {rep + 1} {name:<16} {ep} epochs  {ms:9.1f} ms/epoch", flush=True)
    med = {k: statistics.median(v) for k, v in res.items()}
    print(f"\nfull covertype train split, 3x128, batch 128, {EPOCHS} epochs, median of {REPS} reps (ms/epoch):")
    for k, v in med.items():
        print(f"  {k:<16} {v:9.1f}")
    print(f"  fnn tanh / sklearn tanh   = {med['fnn tanh+xavier'] / med['sklearn tanh']:.2f}")
    print(f"  fnn tanh / fnn relu       = {med['fnn tanh+xavier'] / med['fnn relu+he']:.2f}")


if __name__ == "__main__":
    main()
