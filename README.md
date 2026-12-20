# fnn: a feedforward neural network classifier in C++17 and CUDA

A multilayer feedforward neural network, trained with backpropagation and written
from scratch in C++17 with no machine-learning or linear-algebra libraries. A CUDA build,
`fnn_cuda`, replaces the matrix operations with hand-written kernels. In its `--exact`
mode it gives the same trained weights as the CPU, bit for bit. Both builds were
benchmarked on seven UCI datasets, on a desktop with an RTX 4070 and on an NVIDIA Jetson
Orin Nano Super.

I built it as a course project. The full write-up is in
[`report/report.pdf`](report/report.pdf) (also [`report/report.docx`](report/report.docx),
built from [`report/report.md`](report/report.md)). The GPU design is described in
[`GPU_DESIGN.md`](GPU_DESIGN.md), and running on a Jetson without internet access in
[`LAB_RUN.md`](LAB_RUN.md).

## Results

Each number below comes from a file in the repository, named in parentheses.

- **Correct on the textbook example.** The network reproduces all 17 values of Han, Kamber
  and Pei's backpropagation Example 9.1. One of them, Err6, differs by one unit in the
  fourth decimal because the book rounds an intermediate value
  (`report/evidence/make_test.txt`).
- **Gradients checked.** Backpropagation gradients agree with fourth-order finite
  differences to a maximum relative error of 1.258×10⁻⁸, over 3,138 parameters in 60
  random networks (`report/evidence/gradcheck.txt`).
- **95.07 ± 0.08% test accuracy on full Covertype** (581,012 rows, 5-fold
  cross-validation) with a tuned network, up from 81.87% for an untuned 1×64 network.
  On the same folds, scikit-learn's MLP with the same architecture reaches 95.25%, a
  100-tree random forest 95.53%, and logistic regression 72.47%
  (`results/comparison_table.csv`).
- **5.64× to 8.94× faster CPU training** after register-blocking the matrix kernels, with
  byte-identical trained weights (`results/before_after.csv`).
- **The GPU's `--exact` mode is byte-identical to the CPU** in weights and test
  predictions on four datasets, on both the RTX 4070 and the Jetson
  (`results/gpu_exactness_BLACK-OUT.csv`, `results/gpu_exactness_ubuntu.csv`).
- **The GPU helps only when each mini-batch has enough work.** On the RTX 4070, training
  ranges from 0.15× the CPU's speed (slower) on Mushroom to 5.08× on Connect-4, and is
  2.70× on full Covertype (`results/gpu_BLACK-OUT.csv`). On Covertype-200k it ranges from
  0.01× at batch size 8 with 16 hidden units to 24.63× at batch size 2048 with 1,024
  (`results/gpu_sweep_BLACK-OUT.csv`). On the Jetson the GPU is 6.61× faster than one of
  its own ARM cores on full Covertype (`results/gpu_ubuntu.csv`).

The derived numbers (means over folds, medians over repeats, ratios) are recomputed from
the result files by `report/derive_numbers.py` into
[`report/evidence/derived.md`](report/evidence/derived.md).

![Test accuracy of fnn and other classifiers on seven datasets](results/figures/compare_accuracy.png)

*Test accuracy in 5-fold cross-validation on the same folds (mean ± std). Blue is this
network, orange the decision tree from an earlier project, and grey scikit-learn's
classifiers.*

![CPU and GPU time per epoch against batch size on two machines](results/figures/gpu_sweep_batch.png)

*Time per epoch on Covertype-200k against batch size, for four hidden-layer widths
(log scale). Dashed lines are one CPU core and solid lines the GPU. The GPU overtakes the
CPU at a smaller batch size as the network gets wider.*

## Features

- Any number of hidden layers with sigmoid, tanh or ReLU units.
- Two output modes: sigmoid units with squared error (as in the textbook), or softmax with
  cross-entropy.
- Mini-batch gradient descent with momentum, L2 regularization and early stopping on a
  validation split.
- Categorical attributes one-hot encoded and continuous ones standardized, fitted on the
  training rows only.
- A CUDA build with a fast mode and an `--exact` mode that matches the CPU bit for bit.
  To do that it uses its own ports of glibc's `expf` and `tanhf`, shared by the CPU and
  GPU (`src/fmath.h`).

## Building and testing

Requirements: a C++17 compiler (g++), make, and Python 3. `make test` creates a virtual
environment in `.venv` and installs NumPy, pandas and scikit-learn from
`requirements.txt`. The CUDA build needs the CUDA toolkit (`nvcc`). It is compiled for the
RTX 40 series (sm_89) and Jetson Orin (sm_87), plus PTX for newer GPUs.

```sh
git clone https://github.com/nusyislam/neural-network-cuda.git
cd fnn
make              # ./fnn (-O3), ./fnn_debug (AddressSanitizer + UBSan), ./fnn_f64 (double precision)
make test         # validation suite, run on both ./fnn and ./fnn_debug
make cuda         # ./fnn_cuda (needs nvcc; add /usr/local/cuda/bin to PATH if needed)
make test-cuda    # GPU tests: exact and fast modes against the CPU
```

`make test` checks the textbook example, the gradients, XOR and two small synthetic
datasets, an independent NumPy implementation (trained weights must match after each of
five epochs), the feature encoding, and error handling. `make test-cuda` checks the
GPU's `expf` and `tanhf` against the CPU's on all 2³² inputs, runs the textbook and NumPy
checks on `./fnn_cuda`, and compares GPU and CPU training on four UCI datasets. That last
comparison needs the benchmark data from `make data` (below) and is skipped without it.
The memory check with `compute-sanitizer` is skipped under WSL2, where the sanitizer
cannot attach to the GPU by default.

A small example, on a synthetic three-class dataset in the repository:

```
$ ./fnn train --train data/examples/blobs3_train.csv --test data/examples/blobs3_test.csv \
      --hidden 8 --epochs 50 --batch 16 --log-every 25
fnn: encoding: input_dim=2 categorical=0 continuous=2 classes=3 (train 225, val 0, test 75 rows)
fnn: 225 train rows, 75 test rows, 2 features, 3 classes, layers 2 8 3, 51 parameters
epoch     1  loss 1.027484  train_acc 0.3289
epoch    25  loss 0.113416  train_acc 1.0000
epoch    50  loss 0.047123  train_acc 1.0000
SUMMARY train_acc=1.000000 val_acc=NA val_loss=NA test_acc=1.000000 macro_f1=1.000000 epochs=50 ...
```

### Command-line options

```
./fnn train --train X.csv --test Y.csv [options]
./fnn train --train D.csv --folds D.folds.csv --fold K [options]   # test on fold K, train on the rest
./fnn_f64 gradcheck [--seed N]
./fnn_cuda train ... [--exact] [--device N] [--kernel-timing]
```

| option | meaning | default |
|---|---|---|
| `--categorical a,b` | force these attribute columns to be categorical | inferred |
| `--scale zscore\|none` | standardize continuous columns with the training mean and std | `zscore` |
| `--classes a,b,…` | class labels in index order (needed if a file holds only one class) | sorted labels |
| `--folds F --fold K` | folds file (`row_index,fold`) for `--train`: rows with fold K are the test set, the rest (file order) the training set; replaces `--test` | |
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

Every run ends with one `SUMMARY` line on stdout with train, validation and test accuracy,
test macro-F1, the number of epochs, the parameter count, load, train and predict times in
milliseconds, and peak resident memory.

## Benchmark data

The UCI datasets (Mushroom, Chess, Connect-4, Adult and Covertype, plus 50k and 200k
stratified subsamples of Covertype) are not stored in the repository. `make data`
downloads them into `data/raw/` and writes the preprocessed files, train/test splits and
5-fold assignments into `data/processed/`, all with fixed seeds. Only the small validation
datasets in `data/examples/` are committed.

```sh
make data         # download and preprocess the UCI datasets
make sweeps       # parameter sweeps (results/sweeps.csv)
make bench        # 5-fold cross-validation and scaling runs
make compare      # comparison with scikit-learn classifiers
make plots        # figures in results/figures/
make bench-gpu    # GPU benchmarks (results/gpu_*_<hostname>.csv)
```

The committed results come from two machines: `BLACK-OUT` (Intel i7-14700K and RTX 4070,
under WSL2) and `ubuntu` (Jetson Orin Nano Super). The CPU timings use one core.

## Repository layout

| path | contents |
|---|---|
| `src/` | the network (`network.*`), CPU matrix operations (`matrix.*`), CUDA kernels (`matrix_cuda.cu`, `gemm_kernel.cuh`), data loading and encoding (`data.*`), the gradient check, `expf`/`tanhf` ports (`fmath.h`) and the command line (`main.cpp`) |
| `tests/` | the validation suite (`run_tests.py`) and GPU tests (`test_cuda.py`, `test_fmath*.c*`) |
| `scripts/` | data download and preprocessing, experiment drivers, the NumPy reference implementation and plotting |
| `bench/` | a GEMM micro-benchmark against cuBLAS (for reference only; `fnn_cuda` does not use cuBLAS) |
| `data/examples/` | small validation datasets, including the textbook example's inputs and expected values |
| `results/` | every benchmark result as CSV, and the figures in `results/figures/` |
| `report/` | the report and the scripts and evidence files behind its numbers |
| [`GPU_DESIGN.md`](GPU_DESIGN.md) | GPU data layout, kernels, tiling, exact mode, and why small batches are slow |
| [`LAB_RUN.md`](LAB_RUN.md) | building, testing and benchmarking on a Jetson with no internet access |

## License

MIT. See [`LICENSE`](LICENSE).
