# fnn: a feedforward neural network classifier in C++17

A multilayer feedforward network trained with backpropagation, written from scratch
(the C++ code uses only the standard library). It covers the core implementation, small
validation examples, a UCI benchmark data pipeline shared with the `dtree` project,
feature encoding, and a first sanity run against scikit-learn's `MLPClassifier`.

## Build and test

```sh
make          # builds ./fnn (-O3 -march=native), ./fnn_debug (ASan+UBSan), ./fnn_f64 (double, -O3)
make test     # creates .venv with NumPy if missing, then runs the validation suite
make examples   # regenerates data/examples/*.csv (fixed seeds)
make verify-baseline   # trained weights byte-identical to the v0-baseline tag, plus before/after timing
```

## Benchmark data (UCI)

```sh
make data          # download into data/raw/, preprocess and split into data/processed/
make verify-data   # sha256 of every data/processed/ file vs ~/dtree (DTREE=path to override)
.venv/bin/python scripts/dataset_stats.py    # -> results/dataset_stats.csv
.venv/bin/python scripts/sanity_run.py       # -> results/sanity.csv, results/sanity_logs/
.venv/bin/python scripts/sanity_sklearn.py   # -> results/sanity_sklearn.csv
```

`scripts/download_data.sh`, `preprocess.py` and `make_splits.py` are copied unchanged
from the dtree project. `requirements.txt` pins the same NumPy, pandas and scikit-learn
versions, so the splits and folds come out byte-identical to dtree's. `make verify-data`
checks this. Datasets: mushroom, chess (kr-vs-kp), connect4, adult and covertype, plus the
stratified subsamples covertype_50k and covertype_200k. Each has a stratified 70/30 split
(seed 42), except adult, which uses UCI's own adult.data/adult.test split. Each also has a
stratified 5-fold file `<name>.folds.csv` (`row_index,fold` over the rows of
`<name>.csv`). The rest of `data/processed/` (covertype_10k … covertype_581k) is written
for dtree's scaling benchmark.

## Usage

```sh
./fnn train --train X.csv --test Y.csv [options]
./fnn train --train D.csv --folds D.folds.csv --fold K [options]   # test on fold K, train on the others
./fnn_f64 gradcheck [--seed N]
```

| option | meaning | default |
|---|---|---|
| `--categorical a,b` | force these attribute columns to be categorical | inferred |
| `--scale zscore\|none` | standardize continuous columns with the training mean and std | `zscore` |
| `--classes a,b,…` | class labels in index order (needed if a file holds only one class) | sorted labels |
| `--folds F --fold K` | dtree-style folds file for `--train`: rows with fold K are the test set, the rest (file order) the training set; replaces `--test` | |
| `--dump-encoded PREFIX` | write `PREFIX.{train,val,test}.csv`: encoded inputs (named `col` or `col=value`) and `class_id` | |
| `--hidden 32,16` | hidden layer sizes (at least one) | `8` |
| `--activation sigmoid\|tanh\|relu` | hidden activation | `sigmoid` |
| `--output softmax\|sigmoid` | softmax + cross-entropy, or sigmoid units + squared error (Han/Kamber) | `softmax` |
| `--init uniform\|xavier\|he` | U(-0.5, 0.5) for weights and biases (textbook) / Glorot uniform / He normal (biases 0) | `uniform` |
| `--seed N` | seeds init, validation split and shuffling (separate streams) | `1` |
| `--lr`, `--epochs` | learning rate, maximum epochs (`0` = no training) | `0.1`, `100` |
| `--batch N` | mini-batch size; `1` = case updating, `0` (or ≥ n) = epoch updating | `1` |
| `--momentum M`, `--l2 L` | momentum; L2 penalty `(L/2)·Σw²` on weights (not biases) | `0`, `0` |
| `--val-frac F`, `--patience N` | hold out F of the training rows; stop after N epochs without a lower validation loss and restore the best weights (`--patience 0`: never stop early, keep the last weights); a run whose validation loss turns NaN/inf or exceeds 10× its pre-training value stops as diverged | `0`, `10` |
| `--log-every N` | log loss and train accuracy (whole training set, end of epoch) to stderr every N epochs | `1` |
| `--load-weights F`, `--dump-weights F` | start from / write a weight file (`-` = stdout) | |
| `--dump-epochs PREFIX` | write `PREFIX.epoch<E>.weights` (E = 0 is the start) and `PREFIX.epoch<E>.order` (row order used in epoch E) | |
| `--trace` | print O_j and Err_j of every unit for the first training step | |

stdout ends with one line:

```
SUMMARY train_acc=… val_acc=… val_loss=… test_acc=… macro_f1=… epochs=… diverged=0|1 params=… load_ms=… train_ms=… predict_ms=… peak_rss_kb=…
```

- `train_acc`: accuracy on the training rows (without the validation rows) with the final
  weights.
- `macro_f1`: test macro-F1, averaged over the classes that occur in the true or predicted
  test labels.
- `load_ms`: reading both CSVs, the folds file and the validation split, and fitting and
  applying the encoding.
- `train_ms`: all epochs, including the per-epoch validation pass that early stopping
  needs. It excludes the whole-training-set evaluation done only for the `--log-every`
  lines.
- `predict_ms`: the forward pass over the test set.
- `peak_rss_kb`: `VmHWM` from `/proc/self/status`. `getrusage`'s `ru_maxrss` is not used:
  Linux carries it over from the parent across fork+exec, so a run started from a large
  Python driver would report the driver's size. dtree found this out the hard way.

Before training, one line goes to stderr:
`fnn: encoding: input_dim=… categorical=… continuous=… classes=… (train …, val …, test … rows)`.

### Input and feature encoding

The input is a CSV file with a header row, with the class label in the last column.
Fields are whitespace-trimmed. Encoding (`src/data.cpp`, class `Encoder`) is fitted on the
**training rows only** and applied unchanged to validation and test rows:

1. **Choosing the rows.** Train and test come from `--train`/`--test`, or from
   `--folds`/`--fold`. With `--val-frac F`, a seeded random fraction F of the training
   rows becomes the validation set. **The validation rows are not used to fit the
   encoder.** Types, categories, mean and std all come from the remaining training rows,
   so the validation set is treated exactly like test data. A category that occurs only
   in validation rows is therefore "unseen".
2. **Type inference** (the same rule as dtree). An attribute is continuous if every
   non-missing value (missing means `?` or empty) in the training rows parses fully as a
   finite number. Otherwise it is categorical. `--categorical` forces columns to be
   categorical. Under this rule covertype's 0/1 indicator columns are continuous, as in
   dtree.
3. **Categorical** columns are one-hot encoded with one input per category seen in
   training, in sorted order. `?` is an ordinary category. A value never seen in training
   becomes an all-zero block.
4. **Continuous** columns become `(x − mean) / std`, using the training mean and the
   population std (ddof 0). A constant column (std 0) uses std = 1, so it becomes 0 on
   the training rows, as with sklearn's `StandardScaler`. A missing or non-numeric value
   becomes 0, i.e. the training mean. `--scale none` passes values through unchanged; the
   textbook, XOR and NumPy tests use it.
5. **Inputs** are laid out in column order: one input per continuous column, k inputs
   per categorical column.
6. **Labels.** The distinct labels of all sets are sorted, numerically if all are
   non-negative integers, and numbered 0..K−1; `--classes` overrides this. With two
   classes and `--output sigmoid`, the second label is the positive class (target 1).
   Columns of a separate test file are matched to the training columns by header name.

`scripts/sanity_sklearn.py` rebuilds this encoding with sklearn's `OneHotEncoder` and
`StandardScaler`. It matches `--dump-encoded` exactly on every benchmark dataset.

With `--output sigmoid` and two classes the network has a single output unit with target
0/1, predicting class 1 when O ≥ 0.5. Otherwise there is one output unit per class.

### Weight file format

```
# comments start with '#'
layer 0 3 2        # layer index, n_in, n_out
 0.2 -0.3          # n_in rows: row i holds w_ij for j = 0..n_out-1
 0.4  0.1
-0.5  0.2
-0.4  0.2          # one row of biases theta_j
layer 1 2 1
...
```

Values are written with 9 (float) or 17 (double) significant digits, so a dump and reload
is exact.

## Sanity run (`results/sanity.csv`, `results/sanity_sklearn.csv`)

Timings in this table are from `v0-baseline`; `results/sanity.csv` now holds the optimized
build's, with identical accuracies (see Performance).

Every dataset's 70/30 split, with one configuration: 1 hidden layer of 64 ReLU units, softmax output,
He init, lr 0.01, momentum 0.9, batch 32, at most 50 epochs, `--val-frac 0.1 --patience 5`, seed 1.
Every dataset trained without changes to this configuration.
The sklearn reference is `MLPClassifier` with the same architecture, activation, solver (`sgd`, classic momentum),
lr, batch size, `max_iter` and early-stopping settings, `alpha=0`, on the identical encoding,
single-threaded. It uses a different init (Glorot) and stops on validation *accuracy* rather than loss, so results
are not expected to match exactly (see the docstring of `scripts/sanity_sklearn.py`).

| dataset | fnn test acc | sklearn test acc | fnn macro-F1 | sklearn macro-F1 | fnn epochs | sklearn epochs | fnn train ms | sklearn fit ms | fnn peak RSS MB | sklearn peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| mushroom | 100.00 | 99.71 | 1.0000 | 0.9971 | 50 | 9 | 1,197 | 149 | 9.7 | 169.8 |
| chess | 98.85 | 96.98 | 0.9885 | 0.9697 | 35 | 16 | 213 | 99 | 6.4 | 158.7 |
| connect4 | 83.41 | 83.15 | 0.6742 | 0.6333 | 30 | 24 | 6,733 | 3,304 | 50.8 | 310.9 |
| adult | 85.50 | 85.71 | 0.7871 | 0.7918 | 14 | 8 | 1,820 | 760 | 31.2 | 243.0 |
| covertype_50k | 78.87 | 77.55 | 0.6418 | 0.6443 | 41 | 29 | 3,289 | 2,615 | 28.3 | 220.8 |
| covertype_200k | 81.05 | 80.50 | 0.7003 | 0.6883 | 29 | 28 | 9,375 | 10,218 | 98.0 | 484.6 |
| covertype | 81.16 | 81.33 | 0.6935 | 0.7090 | 15 | 18 | 14,099 | 19,582 | 274.4 | 1040.0 |

sklearn's peak RSS is the whole Python process, including the interpreter, NumPy/sklearn, and the pandas frames used for encoding.

## Performance (single-threaded CPU baseline)

Profiled with gprof (`perf` is not available under this WSL2 kernel) on covertype_200k
with the sanity configuration. At `v0-baseline`, 88% of the time went to three kernels:

| function | self time |
|---|---|
| `mat::matmul` (forward pass) | 45.8% |
| `mat::outer_product_accumulate` (weight gradients) | 36.5% |
| `mat::matmul_a_bt` (backpropagating error terms) | 6.4% |
| `mat::activation_backward` | 4.9% |
| `mat::sgd_update` | 1.8% |

The baseline loops were not vectorized at `-O2`, and the i-k-j `matmul` loaded and
stored C at every reduction step, about 3 GMAC/s. The changes, all in `src/matrix.cpp`:

- **Register blocking.** `matmul` and `outer_product_accumulate` share one kernel that
  accumulates 4 × 16 output tiles in registers over the whole reduction.
- **`matmul_a_bt`.** It transposes B into a reusable buffer, allocated once, then
  accumulates 16-wide tiles.
- **Activation derivatives.** These loops use `__restrict` so they vectorize.
- **`-O3`.** It is another 1.6× over `-O2` on the new code, with identical results.

Training is still single-threaded.

| dataset | train_ms before | train_ms after | speedup | peak_rss_kb before | after |
|---|---|---|---|---|---|
| mushroom | 1,203 | 134 | 8.94× | 9,960 | 9,992 |
| adult | 1,809 | 212 | 8.54× | 31,796 | 31,976 |
| covertype_200k | 9,363 | 1,661 | 5.64× | 100,164 | 100,188 |

Median of 3 alternating runs each (`results/before_after.csv`, `make verify-baseline`).
On all seven sanity datasets, every SUMMARY field except timings is identical, as is every
per-epoch log line. The speedups there range from 5.6× (covertype) to 8.9× (mushroom). They
are larger for the one-hot datasets, whose wide first layer gains most from the blocked
kernel. After the change, about 82% of training time is in the two GEMM kernels, at about
18 GMAC/s.

**Arithmetic contract (bit-identity).** Each matrix product kernel keeps the baseline's
order of operations for every output element, so results are byte-identical. The baseline
rounding, which the compiler chose for the simple loops at `-O2 -march=native`, is now
written down and enforced:
- `matmul` and `outer_product_accumulate` are a fused multiply-add chain over the reduction
  index in ascending order, written with `std::fma`.
- `matmul_a_bt` is a sum of separately rounded products, j ascending. Its functions are
  compiled with `optimize("fp-contract=off")`.

`scripts/verify_baseline.py` builds the `v0-baseline` tag from git. It then checks that
the trained weights on mushroom and adult are byte-identical. The remaining element-wise
kernels are unchanged.

A CUDA port that should match the CPU results bit for bit must follow the same contract.
nvcc fuses multiply-adds by default. `./fnn_debug` is built without `-march=native`, so it
cannot use FMA where the release build contracts (e.g. `sgd_update`). Its weights
therefore differ from `./fnn` in the last bits; this was already true at `v0-baseline`.
Use `./fnn` for any identity comparison.

## GPU build (`./fnn_cuda`)

See **GPU_DESIGN.md** for the design: data layout, kernels, tiling, exact mode and FMA
handling, and why small batches lose. See **LAB_RUN.md** for running everything on a
Jetson without internet (`make lab-bundle`, `make test-offline`).

```sh
make cuda        # ./fnn_cuda; needs nvcc (CPU targets and `make test` never do)
make test-cuda   # GPU tests (skips cleanly without a GPU)
```

**GPU tests (`make test-cuda`, `tests/test_cuda.py`).** The runner uses only the Python
standard library; the NumPy check runs only if NumPy is importable.
1. `tests/test_fmath_cuda`: device `fmath::expf`/`tanhf` vs the host's on all 2³² inputs. (`make test` runs the host-vs-libm check `tests/test_fmath`; a difference there is informational, since fnn uses `fmath.h` on every machine. `--strict` makes it an error.)
   Both are identical on the 4070. CUDA's own `expf`/`tanhf`, used by the fast mode,
   differ on 3.7% / 0.9% of inputs, by ≤ 2 ulp.
2. The textbook Example 9.1 table on `./fnn_cuda`, `--exact` and fast.
3. The NumPy exact-match check, both modes.
4. CPU vs GPU on mushroom, adult, connect4 and covertype_50k: tuned configs, 5 fixed
   epochs, no early stopping.
   - `--exact` must give byte-identical weights and test predictions. If not, the test
     reports how many parameters differ, the first one, and the max |Δw|.
   - Fast mode must stay within 1 point of test accuracy, and within 1e-6 in weights
     after one full-batch update step. Results go to
     `results/gpu_exactness_<host>.csv`.
5. `compute-sanitizer --tool memcheck` on a small run, both modes. Under WSL2 it cannot
   attach ("Failed to initialize WDDM debugger interface") unless
   `EnableDebuggerInterface.bat` is run as administrator on Windows, so it is reported
   as SKIP there. On the Jetson it needs root: as a normal user it prints "GPU debugging
   features are disabled", which the test reports as FAIL. Run with sudo (LAB_RUN.md,
   step 5), it found 0 errors in both modes.

**Building.**
- **Code split.** Only `src/matrix_cuda.cu` (plus `gemm_kernel.cuh`) goes through nvcc. It
  implements the same `mat::` interface as `src/matrix.cpp`. The rest (`network.cpp`,
  `data.cpp`, `main.cpp`, `gradcheck.cpp`) is compiled by `$(CXX)` with the same flags
  as `./fnn`, which also links the binary. Loading, encoding, initialization, shuffling,
  early stopping and output are therefore the same code and give the same numbers.
- **Host compiler.** `scripts/find_nvcc_host.sh` picks the first host compiler nvcc
  accepts. nvcc 12.4 rejects g++ 15, so on the dev machine it uses g++-13.
- **Targets.** SASS for sm_89 (RTX 4070) and sm_87 (Jetson Orin), plus PTX.
- **Flags.** `-fmad=false -ftz=false -prec-div=true -prec-sqrt=true`.

**Usage.** Same CLI as `./fnn`, plus:
- `--device N`: CUDA device index.
- `--exact`: bit-identical to `./fnn`.
- `--kernel-timing`: per-operation times and GFLOP/s, also available in `./fnn`.
- `--dump-predictions FILE`: also in `./fnn`.

**What stays on the GPU.** The encoded data is uploaded once. Each epoch's shuffled row
order, which comes from the same host RNG as the CPU's, is uploaded as int32 indices, and
every mini-batch is gathered on the device. Weights, gradients, momentum and the
early-stopping snapshot never leave the GPU. Validation loss and accuracy, and test
predictions, are computed on the GPU. Only scalars and the final predictions are copied
back.

**SUMMARY fields of `./fnn_cuda`**, in addition to `./fnn`'s:
- `device`, `device_name`, `cc`, `exact`, `integrated`.
- `init_ms`: CUDA context creation.
- `h2d_ms`: uploading the encoded data.
- `train_ms`: cudaEvents around the epoch loop.
- `predict_ms`: test forward pass plus copying back the predictions.
- `wall_ms`: the whole process; `./fnn` reports it too.
- `gpu_peak_mb`: peak device memory in use since init, from `cudaMemGetInfo` after
  every allocation.

`peak_rss_kb` is the host's VmHWM as before. It is ~100 MB larger for `./fnn_cuda`
because of the CUDA runtime. A `GPU name=... sms=... peak_gflops=...` line comes before
SUMMARY.

**Jetson.** Host and GPU share the same physical RAM (`integrated=1`). Peak RSS and
`gpu_peak_mb` then come out of the same 7.4 GB, and "H2D" copies are memory-to-memory.

**Exact arithmetic on both builds.** `src/matrix.cpp` is now compiled without
floating-point contraction (`#pragma GCC optimize("fp-contract=off")`). Every fused
multiply-add is an explicit `std::fma`, placed exactly where GCC had contracted the
v0-baseline code. exp and tanh come from `src/fmath.h`: explicit ports of glibc 2.43's
`expf` (FMA variant) and `tanhf` (CORE-MATH, correctly rounded).
- **Checked exhaustively.** `tests/test_fmath` (run by `make test`) compares both against
  the host libm on all 2³² float inputs: 0 differ on the dev machine. The float build's
  results are therefore unchanged (`make verify-baseline` passes; 48 extra configs
  checked byte for byte).
- **Machine-independent.** They no longer depend on the host's libm or compiler, so a
  Jetson computes exactly what `./fnn_cuda --exact` computes. The lab Jetson's glibc 2.35
  differs from the ports (`expf` on 2 inputs, `tanhf` on 118,658,824), and its `--exact`
  runs are still byte-identical to its CPU.
- **`./fnn_f64`.** It uses the same explicit FMAs and the host libm in double. Its
  gradient-check maximum relative error moved from 1.107e-8 to 1.258e-8, still far below
  1e-6.

### GPU benchmarks (`make bench-gpu`, `scripts/run_gpu_bench.py`)

**How it runs.**
- **Requirements.** Python standard library only, so it runs on the lab machines.
  Resumable, with one row per run; every row records the hostname and the device.
  `--quick` runs a reduced subset (49 s on the 4070, 2 min 5 s on the Jetson Orin Nano
  Super). The full run took 7 min 35 s on the 4070 and 24 min 25 s on the Jetson.
- **End-to-end** (`results/gpu_<host>.csv`): the tuned config of every dataset, 70/30
  split, 10 fixed epochs (`--patience 0`), the same work on both, median of 3.
- **Sweep** (`results/gpu_sweep_<host>.csv`): covertype_200k, batch × width, 3 epochs.
- **Kernels** (`results/gpu_kernels_<host>.csv`): per-operation time for one epoch of
  the tuned covertype config (`--kernel-timing`), plus `bench/gemm_bench`, the tiled GEMM
  against cuBLAS SGEMM (cuBLAS is used only in that micro-benchmark).
- **Machine** (`results/gpu_machine_<host>.txt`): CPU, RAM, GPU, driver, nvcc and the
  power mode.

**RTX 4070 vs i7-14700K (one core), end-to-end, tuned configs, 10 epochs (train ms, median of 3):**

| dataset | CPU | GPU | GPU + init + upload | speedup (train) | speedup (incl.) | GPU --exact | test acc CPU / GPU |
|---|---|---|---|---|---|---|---|
| mushroom (1×64, batch 32) | 24 | 163 | 320 | 0.15× | 0.07× | 174 | 100.00 / 100.00 |
| chess (2×128, batch 8) | 163 | 387 | 534 | 0.42× | 0.31× | 402 | 97.91 / 98.33 |
| connect4 (3×256, batch 128) | 5,869 | 1,154 | 1,313 | **5.08×** | 4.47× | 1,237 | 79.03 / 78.86 |
| adult (1×256, batch 128) | 525 | 320 | 468 | 1.64× | 1.12× | 340 | 85.69 / 85.69 |
| covertype_50k (3×128 tanh, batch 128) | 1,704 | 644 | 799 | 2.65× | 2.13× | 675 | 77.19 / 77.19 |
| covertype_200k | 5,294 | 2,559 | 2,714 | 2.07× | 1.95× | 2,711 | 85.23 / 85.23 |
| covertype (581k) | 19,825 | 7,339 | 7,509 | 2.70× | 2.64× | 7,939 | 90.82 / 90.81 |

CUDA context creation costs ~150–190 ms per run. GPU `--exact` is 3–8% slower than fast
mode. Fast-mode test accuracies differ from the CPU's only on chess and connect4 (fast
mode is not bit-exact).

**ms per epoch on covertype_200k, CPU / GPU (GPU speedup), 1 hidden layer:**

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 22 / 1648 (0.01×) | 20 / 441 (0.04×) | 19 / 125 (0.15×) | 18 / 60 (0.31×) | 19 / 45 (0.41×) |
| 64 | 69 / 1739 (0.04×) | 58 / 455 (0.13×) | 56 / 132 (0.43×) | 59 / 62 (0.96×) | 59 / 46 (1.30×) |
| 256 | 260 / 1832 (0.14×) | 226 / 483 (0.47×) | 229 / 156 (1.47×) | 232 / 67 (3.48×) | 267 / 50 (5.31×) |
| 1024 | 1149 / 3058 (0.38×) | 939 / 800 (1.17×) | 991 / 248 (4.00×) | 1069 / 95 (11.21×) | 1571 / 64 (24.63×) |

At batch 8, GPU time per epoch is ~1.6–1.8 s whatever the width: it is the cost of
~17,500 steps × ~20 kernel launches, not of arithmetic. See GPU_DESIGN.md.

## Experiments

```sh
make sweeps    # Part A (run_sweeps.py: sweeps, learning curves) + Part B (run_tuning.py)
make bench     # Part C (run_bench.py: 5-fold CV, scaling)
make compare   # Part D (compare_classifiers.py: sklearn MLP + LogisticRegression, combined table)
make plots     # Part E (plot.py -> results/figures/)
```

**Rules for every experiment.**
- **No model selection on the test set.** Each run holds out a random 10% of its
  training data as the validation set (`--val-frac 0.1`, early stopping). Configurations
  are compared and chosen only by validation accuracy. Test accuracy is reported for the
  chosen configurations but never used to choose.
- **Three seeds** (1, 2, 3) per configuration, reported as mean ± std, unless stated
  otherwise.
- **Serial and single-threaded.** Every run is one fnn process. sklearn runs with all
  BLAS/OpenMP pools at 1 thread.
- **Resumable.** Each script appends one CSV row per run as soon as it finishes
  (`scripts/explib.py`, `ResumableCSV`), and a restart skips rows already present.
- **Divergence.** fnn stops a run whose validation loss becomes NaN/inf or exceeds 10× its
  value before training. Such runs are reported (`diverged=1` in SUMMARY, status
  `diverged`) and are not dropped.

### Part A: one-factor sweeps (`results/sweeps.csv`, `results/sweeps_summary.md`, `results/curves.csv`)

The sweeps run on chess, connect4, adult and covertype_200k (70/30 splits). **Mushroom is
skipped**: the sanity config already reaches 100% test accuracy, and nearly every variant
does too, so it would add no information. Each sweep changes one factor of the sanity
config (1×64 ReLU, softmax, He init, lr 0.01, momentum 0.9, batch 32, at most 50 epochs,
patience 5):

| factor | values |
|---|---|
| hidden units | 2 … 256 |
| depth | 1–3 layers × 64 |
| activation + init | relu+he, sigmoid+xavier, tanh+xavier, sigmoid+uniform (textbook) |
| learning rate | 0.0003 … 0.3 |
| batch size | 1, 8, 32, 128, 512, full |
| momentum | 0, 0.5, 0.9 |
| output + loss | softmax+CE, sigmoid+SE |
| L2 | 0 … 1e-2 |

A configuration shared by several factors (such as the base config) is run once per
seed, and its row is reused (`reused_from`). Mean test accuracy per value is in
`results/sweeps_summary.md`.

- **Batch size and step size.** The loss is *averaged* over each mini-batch. A fixed lr
  therefore means the same step size per update, and the number of updates per epoch is
  n / batch. With batch 1 an epoch makes n small steps; a full batch makes one step per
  epoch, so 50 epochs are only 50 updates. The batch sweep confounds batch size with this
  effective learning rate per epoch.
- **No epoch cap was needed for batch 1.** On covertype_200k it costs ~0.3 s/epoch, and
  all three seeds diverged in epoch 1 anyway.
- **Diverged runs:** covertype_200k with lr 0.3 (3/3 seeds) and with batch 1 (3/3).
- **Collapsed runs.** Connect4 at lr 0.3 and at batch 1 did not diverge but collapsed.
  The loss stayed finite, and every seed predicts the majority class, giving exactly
  65.83% test accuracy, the majority baseline.
- **Learning curves** (`results/curves.csv`) use the sanity config with early stopping
  off (`--patience 0`), 100 epochs, seed 1, logging train/validation loss and accuracy
  after every epoch.

**Denormal slowdown (found while estimating the runtime).** With momentum and batch 1 on
the one-hot datasets, an epoch is ~9× slower than it should be. Most weights get a zero
gradient on any single example, so their velocity `v ← 0.9 v` decays into the subnormal
range, where x86 arithmetic is very slow. Setting flush-to-zero/denormals-are-zero
(FTZ/DAZ, via an `LD_PRELOAD` shim) made connect4 9.2× and adult 8.6× faster for
batch 1 + momentum 0.9, with **byte-identical weights** on those runs. Without momentum
there is no slowdown. FTZ is *not* enabled in fnn, because it is not guaranteed
bit-identical to `v0-baseline` in general. The batch-1/8 timings in the sweeps include
this effect; it changes no accuracy.

### Part B: tuned configurations (`results/tuning.csv`, `results/tuned_configs.csv`)

`scripts/run_tuning.py` builds one grid per dataset from the Part A results, ranking
values by mean **validation** accuracy:
- **Searched:** the top-2 hidden widths × top-2 depths × top-2 learning rates × top-2
  batch sizes, 16 configs, seed 1, at most 100 epochs.
- **Fixed factors.** Activation (with its init), momentum, output and L2 take their best
  value only if it beats the sanity value by ≥ 0.1 points of validation accuracy.
  Smaller differences are noise; without this rule, for example, covertype would have
  switched to squared-error output for a 0.02-point gain.
- **Covertype extras.** covertype_200k also tries 2×128 and 3×128 for up to 200 epochs
  and 2×256 for up to 100, at the top-2 learning rates (patience 10).
- **Covertype cost cap.** The covertype winner is reused for 5-fold CV on the full 581k
  rows (Part C) and in sklearn (Part D). Every covertype candidate therefore needs
  params × max epochs ≤ 8.4M (2×256 at 100 epochs). This **cut 3×256 entirely and 2×256
  beyond 100 epochs**: a 3×256/200-epoch winner would have taken ~2.75 h for the fnn
  full-covertype CV alone. Four grid points (3×256) were skipped.
- **Winner and confirmation.** The best validation accuracy wins (ties go to fewer
  parameters), and the winner is rerun with seeds 2 and 3.

| dataset | tuned config (changes from sanity) | params | test % tuned (3 seeds) | test % sanity | Δ points |
|---|---|---|---|---|---|
| chess | batch=8, epochs=100, hidden=128,128, lr=0.03 | 26,242 | 98.12 ± 0.48 | 98.99 ± 0.24 | -0.87 |
| connect4 | batch=128, epochs=100, hidden=256,256,256, l2=1e-5, lr=0.003 | 164,867 | 84.68 ± 0.18 | 83.51 ± 0.34 | +1.17 |
| adult | batch=128, epochs=100, hidden=256, l2=1e-4, lr=0.03, output=sigmoid | 28,161 | 85.75 ± 0.18 | 85.74 ± 0.20 | +0.01 |
| covertype_200k | activation=tanh, batch=128, epochs=100, hidden=128,128,128, init=xavier | 40,967 | 92.22 ± 0.11 | 80.91 ± 0.14 | +11.31 |
| mushroom | (sanity config) | 7,682 | – | 100.00 | – |

Covertype gains the most, +11.3 points, from depth plus tanh. **Chess got worse
(−0.87 points).** Its grid winner had a perfect 100% validation accuracy on seed 1's
224-row validation split, a lucky draw. Over three seeds, its validation accuracy
(98.81%) equals the sanity config's. With a validation set this small, the selection
picks up noise: this is the winner's curse, and the result is reported as measured. The
adult winner always used all 100 epochs, so its validation loss was still improving
slowly.

### Part C: 5-fold CV and scaling (`results/bench_cv.csv`, `results/scaling.csv`)

`scripts/run_bench.py cv` uses dtree's stratified folds (`<name>.folds.csv`): fold k is
the test set and the other four folds are the training data. Each fold's validation
split (10%, early stopping) comes out of its own training data, and the encoder is fitted
on the remaining 90%. Configs are the sanity config and the Part B tuned config.
covertype_50k and the full covertype use covertype_200k's tuned config, and mushroom
uses sanity for both. Each fold runs with seed 1; the five folds supply the variation.

| dataset | config | test acc % | macro-F1 | epochs | train s | peak RSS MB |
|---|---|---|---|---|---|---|
| mushroom | sanity = tuned | 100.00 ± 0.00 | 1.0000 | 50.0 | 0.15 | 9.6 |
| chess | sanity | 98.97 ± 0.42 | 0.9897 | 45.6 | 0.04 | 6.7 |
| chess | tuned | 98.18 ± 1.08 | 0.9818 | 12.0 | 0.24 | 9.9 |
| connect4 | sanity | 83.48 ± 0.51 | 0.6543 | 28.0 | 1.18 | 50.7 |
| connect4 | tuned | 83.97 ± 0.89 | 0.6785 | 33.0 | 22.36 | 52.0 |
| adult | sanity | 85.72 ± 0.42 | 0.7922 | 14.4 | 0.26 | 31.3 |
| adult | tuned | 85.81 ± 0.29 | 0.7925 | 100.0 | 5.68 | 31.3 |
| covertype_50k | sanity | 77.64 ± 0.62 | 0.6260 | 28.8 | 0.46 | 28.1 |
| covertype_50k | tuned | 86.15 ± 0.83 | 0.7719 | 52.6 | 8.73 | 28.1 |
| covertype_200k | sanity | 80.82 ± 0.47 | 0.6810 | 28.0 | 1.87 | 97.8 |
| covertype_200k | tuned | 92.08 ± 0.55 | 0.8614 | 44.2 | 37.51 | 97.9 |
| covertype | sanity | 81.87 ± 0.36 | 0.7199 | 23.4 | 4.64 | 273.4 |
| covertype | tuned | 95.07 ± 0.08 | 0.9134 | 54.2 | 132.50 | 273.4 |

**Scaling** (`run_bench.py scaling`, median of 3 runs):
- **Rows.** Training uses all rows of dtree's covertype scaling subsamples, 10k … 581k
  (stratified, seed 42, shuffled order). The architecture is the sanity one, run for
  exactly 10 epochs without a validation split or early stopping. Time per epoch is
  linear in rows: 0.42–0.44 µs per row per epoch, 4.2 ms at 10k rows and 258 ms at 581k.
- **Memory with rows.** Peak memory grows linearly, from 14.7 MB to 561 MB. The scaling
  runs pass the same file as `--test`, so the data is loaded and encoded twice, about
  1 KB per row in total.
- **Parameters.** covertype_200k's 140k training rows, one hidden layer of 16 … 1024
  units, 5 epochs. Time is linear in the parameter count, from 20 ms/epoch at 1k
  parameters to 931 ms at 63k, while peak memory stays flat at 98.5 MB. The weights are
  a few hundred KB at most, so memory is dominated by the data.

### Part D: classifier comparison (`results/comparison_table.md`, `.csv`)

`scripts/compare_classifiers.py`:
- **dtree results are copied, not re-run.** `~/dtree/results/compare.csv` and
  `bench_cv.csv` (same folds, same machine) go to `results/dtree_compare.csv` and
  `results/dtree_bench_cv.csv`. Their source commits (dtree `adb5223` and `a64bde8`, both
  unmodified since) are recorded in `results/dtree_source.txt`.
- **sklearn's `MLPClassifier`** uses each dataset's tuned architecture, activation, lr,
  momentum (classic), batch size, max epochs and early stopping. The L2 term is converted
  to sklearn's per-batch scaling (`alpha = l2 × batch`). The output layer is always
  softmax, and the init is Glorot.
- **`LogisticRegression`** is the "no hidden layer" model.
- **Shared setup.** Both run on the same folds with fnn's encoding, fitted inside each
  training fold. Each fit runs single-threaded in its own subprocess, with peak memory
  from VmHWM and a 15-minute timeout. No run timed out (`results/compare_sklearn.csv`).

The combined table has mean ± std over the 5 folds of accuracy, macro-F1, fit time,
predict time and peak memory for fnn (sanity, tuned), dtree (best metric, and
validation-tuned), sklearn MLP, LogisticRegression, naive Bayes, k-NN, random forest and
sklearn's DecisionTree (gini). Caveats:
- **dtree's "best metric"** is chosen on the test folds, which is slightly optimistic;
  every other model is chosen without the test folds.
- **sklearn's peak memory** is the whole Python process.

Mean test accuracy %, 5-fold CV:

| dataset | fnn sanity | fnn tuned | dtree best | dtree val-tuned | sk MLP | LogReg | NB | k-NN | RF | sk DT |
|---|---|---|---|---|---|---|---|---|---|---|
| mushroom | **100.00** | **100.00** | **100.00** | **100.00** | 99.86 | **100.00** | 95.27 | **100.00** | **100.00** | **100.00** |
| chess | 98.97 | 98.18 | 99.56 | 99.44 | 98.59 | 96.46 | 87.70 | 93.34 | 99.22 | **99.59** |
| connect4 | 83.48 | 83.97 | 78.16 | 78.03 | **84.17** | 75.71 | 72.15 | 72.94 | 83.00 | 76.25 |
| adult | 85.72 | 85.81 | 81.68 | **85.98** | 85.69 | 85.23 | 82.71 | 83.48 | 85.40 | 81.43 |
| covertype_50k | 77.64 | 86.15 | 82.60 | 82.14 | 86.85 | 72.47 | 65.72 | 83.17 | **87.59** | 82.11 |
| covertype_200k | 80.82 | 92.08 | 90.36 | 90.35 | 92.71 | 72.33 | 65.44 | 89.24 | **92.77** | 89.84 |
| covertype | 81.87 | 95.07 | 94.36 | 94.35 | 95.25 | 72.47 | 65.44 | 92.89 | **95.53** | 93.87 |

### Part E: figures (`results/figures/`, PNG and PDF; `make plots`)

| figure | content |
|---|---|
| `sweep_<factor>` (8) | test accuracy (mean ± std, 3 seeds) vs hidden units, depth, activation, lr, batch, momentum, output, L2; one line per dataset; log x for lr, L2, hidden units, batch; diverged runs marked ✕ |
| `time_per_epoch` | ms/epoch vs batch size and vs hidden units (log-log) |
| `learning_curves` | train vs validation loss and accuracy per epoch, one column per dataset |
| `scaling` | train time and peak memory vs rows (log-log) and vs parameter count |
| `compare_accuracy`, `compare_fit_time` | every classifier per dataset (5-fold CV), fit time on a log scale |
| `before_after` | CPU optimization from the performance pass (v0-baseline vs now) |

Colors follow a fixed per-dataset order (the dataviz reference palette's first slots).
Each dataset also has its own marker, so color is not the only cue.

### Findings

- **The hidden layer matters on covertype and connect4, not on adult.**
  LogisticRegression (no hidden layer) vs tuned fnn: covertype 72.47% vs 95.07%,
  connect4 75.71% vs 83.97%, adult 85.23% vs 85.81%, mushroom 100% for both.
- **Covertype needs depth, a smooth activation and more epochs.** One-factor changes from
  the sanity config each help: 3 layers 86.97%, tanh 84.30%, 256 units 83.10%, against
  80.91% for 1×64. The combined 3×128 tanh net reaches 92.22% on covertype_200k (+11.3
  points). In 5-fold CV on all 581k rows it reaches 95.07 ± 0.08%, above dtree
  (94.36%) and sklearn's tree (93.87%), and just under random forest (95.53%) and
  sklearn's MLP with the same architecture (95.25%).
- **Learning rate and batch size have a wide plateau and sharp edges.** lr 0.003–0.03
  and batch 8–128 are within about 1 point everywhere. lr 0.3 diverges on covertype
  (3/3 seeds) and collapses connect4 to the majority class (65.83%). Batch 1 does the
  same. Full batch makes only 50 updates in 50 epochs: covertype 65.97%, chess
  73.3 ± 22.1%.
- **The learning curves show overfitting directly.** On adult, validation loss is lowest
  at epoch 9 (0.303) and rises to 0.339 by epoch 100, while training loss keeps falling
  and train accuracy climbs to 88%. Covertype's validation loss is still falling at
  epoch 83, so 1×64 underfits there.
- **Selecting on a small validation set can backfire.** The chess winner scored 100% on
  seed 1's 224-row validation split but tests 98.12% vs 98.99% for the sanity config.
  5-fold CV gives 98.18% vs 98.97%.
- **The textbook choices, tested one at a time, are competitive.** Sigmoid output with
  squared error stays within 2 points of softmax+CE everywhere and is +0.3 on covertype.
  Sigmoid hidden units with uniform init stay within 1.4 points of ReLU and beat it on
  covertype (84.01% vs 80.91%). Removing momentum costs 2.6 points on chess; L2 helps by
  at most ~0.2 points and costs 8.3 at 1e-2 on covertype.
- **Cost: time scales linearly, memory follows the data.** Time is linear in rows
  (0.43 µs per row per epoch) and in parameters, while memory stays at the size of the
  data (98.5 MB from 1k to 63k parameters). fnn processes use 4–25× less peak memory than the
  sklearn processes on the same data. On the tuned covertype net, though, sklearn's MLP is 1.5× faster per
  epoch: its OpenBLAS SGEMM beats fnn's kernels at 128-wide layers and batch 128, and
  tanh adds 25% over ReLU in fnn. Training the tuned fnn on full covertype takes 132 s
  per fold, against 2.1 s for dtree.
- **Denormals slow down batch-1 training with momentum on one-hot data by ~9×.** The cause
  and fix are described under Part A. Separately, the slower epochs at 2–8 hidden units
  than at 16 come from the 16-wide register tiles, which tiny layers never fill.

## Code layout

| file | contents |
|---|---|
| `src/matrix.h/.cpp` | every heavy operation as a plain function over flat row-major arrays: `matmul`, `matmul_a_bt`, `outer_product_accumulate`, `column_sum`, `add_bias`, `activation_forward/backward`, `softmax_rows`, `scaled_difference`, loss sums, `axpy`, `sgd_update`. `real` is `float`, or `double` with `-DFNN_DOUBLE`. |
| `src/network.h/.cpp` | `Network`: layers, init, forward, backward, update, weight I/O. It only calls `mat::` functions on its buffers, so these can be swapped for GPU kernels later. |
| `src/data.h/.cpp` | CSV loading (each cell stored as a per-column dictionary id, 4 bytes per cell), folds files, the feature `Encoder`, label encoding |
| `src/gradcheck.cpp` | finite-difference gradient check (`fnn gradcheck`) |
| `src/main.cpp` | CLI, training loop, metrics, timing |
| `src/fmath.h` | explicit ports of glibc's expf/tanhf, shared by CPU and GPU |
| `src/matrix_cuda.cu`, `src/gemm_kernel.cuh` | the `mat::` interface in CUDA (./fnn_cuda) |
| `scripts/download_data.sh`, `preprocess.py`, `make_splits.py` | UCI data pipeline, copied from dtree |
| `scripts/verify_data.sh` | checksum comparison with dtree's `data/processed/` |
| `scripts/dataset_stats.py` | `results/dataset_stats.csv` |
| `scripts/sanity_run.py`, `sanity_sklearn.py` | sanity run of fnn and the sklearn `MLPClassifier` reference |
| `scripts/verify_baseline.py` | byte-identity and before/after timing against the `v0-baseline` tag |
| `scripts/explib.py` | shared experiment helpers: resumable CSVs, fnn runner, base config |
| `scripts/run_sweeps.py` | Part A sweeps, learning curves, `summary` |
| `scripts/run_tuning.py` | Part B grid + 3-seed confirmation |
| `scripts/run_bench.py` | Part C: 5-fold CV and scaling |
| `scripts/compare_classifiers.py` | Part D: copy dtree results, sklearn MLP + LogisticRegression, combined table |
| `scripts/plot.py` | Part E figures, plus the GPU figures (`gpu_speedup`, `gpu_sweep_batch`, `gpu_sweep_width`, `gpu_kernels`) for every host with results |
| `scripts/run_gpu_bench.py`, `bench/gemm_bench.cu` | GPU benchmarks (standard library only) |
| `tests/test_cuda.py`, `tests/test_fmath_cuda.cu` | `make test-cuda` |
| `scripts/make_datasets.py` | generates the XOR, linearly separable and 3-blob datasets (pure Python, fixed seeds) |
| `scripts/reference_numpy.py` | independent NumPy implementation for the exact-match check |
| `tests/run_tests.py` | the validation suite run by `make test` |
| `data/examples/textbook_9_1/` | Han/Kamber/Pei Example 9.1: input, initial weights, expected values |

## The backpropagation step

Layer l's weights are a row-major `[n_in × n_out]` array, so `W[i*n_out + j]` is w_ij,
the weight from unit i to unit j. For a batch of B tuples (`Network::backward` and
`Network::update` in `src/network.cpp`):

1. **Forward pass.** For each layer, I_j = Σ_i w_ij O_i + θ_j, then O_j = f(I_j).
   The output layer uses softmax or the logistic sigmoid.
2. **Output error terms.** The code stores D_j = ∂E/∂I_j averaged over the batch,
   which is −Err_j / B in the textbook's notation:
   * sigmoid + squared error, E = ½ Σ (T_j − O_j)²: Err_j = O_j (1 − O_j)(T_j − O_j)
   * softmax + cross-entropy, E = −Σ T_j log O_j: Err_j = T_j − O_j
3. **Hidden error terms**, from the last hidden layer back to the first:
   Err_j = f′(I_j) Σ_k Err_k w_jk. f′ is written in terms of the output:
   O(1−O) for sigmoid, 1−O² for tanh, and [O > 0] for ReLU. No weight has changed at
   this point, so these are the weights that were used in the forward pass.
4. **Gradients.** ∂E/∂w_ij = Σ_batch O_i D_j (one outer product per tuple),
   ∂E/∂θ_j = Σ_batch D_j, plus l2·w_ij for weights.
5. **Update**, after all gradients are known: v ← μv − lr·g, w ← w + v (with μ = 0 this
   is w ← w − lr·g). With B = 1 and no momentum or L2 this is exactly the textbook's
   w_ij ← w_ij + l·Err_j·O_i and θ_j ← θ_j + l·Err_j.

The loss is the **mean** over the batch. With `--batch 0` (epoch updating), the step is
therefore 1/n of the textbook's summed increments. Multiply `--lr` by n to reproduce the
summed form.

## Validation (`make test`)

The suite runs on both `./fnn` and `./fnn_debug`. It reports any ASan, LSan or UBSan
output as a failure.

* **a. Textbook example.** Han, Kamber & Pei, *Data Mining: Concepts and Techniques*,
  3rd ed., Example 9.1 (Figure 9.5, Tables 9.1–9.4, pp. 404–405). The suite runs one case
  update with lr 0.9 from the Table 9.1 weights and compares O4–O6 and every updated weight
  and bias to 3 decimals, and Err4–Err6 to 4 decimals. All 17 values match except Err6.
  It computes to 0.131169, which rounds to 0.1312 where the book prints 0.1311. The book
  appears to compute Err6 from the rounded O6 = 0.474 (0.474·0.526·0.526 = 0.13114). The
  test accepts a difference of at most one unit in the last printed digit and names the
  value whenever that allowance is used.
* **b. Gradient check** (`./fnn_f64 gradcheck`). The suite compares backprop gradients
  with finite differences on 60 small random networks: 5 shapes, 3 activations, 2 output
  modes, and L2 on or off, with 3138 parameters in total. The pass/fail check uses a
  fourth-order central difference with h = 1e-3. A plain central difference with h = 1e-5
  is also printed for reference. It reaches only ~1e-6 on the smallest gradients (~1e-6)
  because of floating-point round-off in the loss. For ReLU networks, the inputs are
  redrawn until every pre-activation is at least 0.05 from the kink. Each finite
  difference is also checked to confirm it does not cross a kink.
* **c. XOR.** 20 seeds each for 2-2-1 and 2-4-1, with sigmoid units, squared error,
  lr 0.5, case updating and at most 5000 epochs. 2-2-1 is reported only, since some seeds
  get stuck in local minima. 2-4-1 must succeed for at least 18 of 20 seeds.
* **d. Small datasets.** A linearly separable 2-D set and three Gaussian blobs (string
  labels), with several configurations. Test accuracy must be at least 98%.
* **e. NumPy cross-check.** Each run starts from weights written by `--epochs 0
  --dump-weights` and reloaded with `--load-weights`. `scripts/reference_numpy.py`
  replays the same batch order (`--dump-epochs`) in float32 and compares all weights after
  each of 5 epochs (tolerance 1e-5). It covers three configurations: momentum + L2
  mini-batches, sigmoid-output case updating, and full-batch ReLU.
* **f. Feature encoding.** `data/examples/encoder/` holds a tiny mixed CSV with
  hand-computed expected values. It covers one-hot with `?` as a category, z-scores, a
  missing continuous value, a test category unseen in training, a constant column, a
  forced `--categorical` column, and a test file with its columns in a different order.
  A second check confirms that with `--val-frac` the training rows have mean 0 and std 1
  exactly, while the validation rows do not, i.e. the encoder ignores validation rows.
* **g. Folds and CLI errors.** `--folds/--fold` must select exactly the other folds'
  rows, in file order, as training and fold K as test. Bad input must give a clear
  message: a folds file of the wrong length, `--hidden 0`, an unknown `--categorical`
  column, and a single-class file without `--classes`.
