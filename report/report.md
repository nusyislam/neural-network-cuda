# ESE 327 Project 3: Feedforward Neural Network Classifier

Nusy Islam  
ESE 327, Prof. Alex Doboli  
Stony Brook University  
December 10, 2026

Every table and numeric claim is followed by an HTML comment naming the file it comes from. Datasets are named by their lowercase identifiers (mushroom, chess, connect4, adult, covertype_50k, covertype_200k, covertype), as in the tables, figures and result files. `report/evidence/` holds the outputs of the committed binaries and test scripts that the report quotes, and `report/evidence/derived.md` holds the aggregates (means over folds, medians over repetitions) computed from `results/*.csv` by `report/derive_numbers.py`. `report/make_evidence.sh` regenerates both; with `--perf` it also reruns the performance measurements (`report/rerun_measurements.sh`).

## 1. Introduction and summary of results

The task is to implement a feedforward neural network (FNN) classifier with at least one hidden layer, trained with backpropagation. It must be validated on small examples and on large benchmarks, and its parameters, execution time, memory and accuracy compared with other classifiers. A CUDA implementation for the department's Jetson GPUs is extra credit.

**What was built.**

- **`fnn`.** A from-scratch C++17 implementation with no machine-learning or linear-algebra libraries. It supports any number of hidden layers with sigmoid, tanh or ReLU units, and two output modes: sigmoid units with squared error, as in the textbook, or softmax with cross-entropy. Training is mini-batch gradient descent with momentum, L2 regularization and early stopping. Categorical attributes are one-hot encoded and continuous ones standardized, fitted on the training rows only.
- **`fnn_cuda`.** The same program with its arithmetic layer replaced by hand-written CUDA kernels. An `--exact` mode reproduces the CPU's results bit for bit.
- **Validation and benchmarks.** A validation suite and a benchmark pipeline. The benchmarks comprise one-factor parameter sweeps (372 runs), tuning (74 runs), 5-fold cross-validation of two configurations on seven datasets (70 runs), scaling runs (42), and a comparison with seven other classifiers on the same folds, one of them (the decision tree) in two variants (70 new scikit-learn runs, plus the previous project's results). <!-- src: results/sweeps.csv (456 rows, 372 not reused), results/tuning.csv (78 rows, 4 reused), results/bench_cv.csv, results/scaling.csv, results/compare_sklearn.csv row counts -->

**Headline results.**

- **Correctness.** The network reproduces all 17 values of Han, Kamber and Pei's Example 9.1. The only difference is one unit in the fourth decimal of Err6, which comes from rounding in the book. <!-- src: report/evidence/make_test.txt, [a] Textbook Example 9.1 (fnn) -->
  - **Gradients.** Backpropagation gradients agree with fourth-order finite differences to a maximum relative error of 1.258×10⁻⁸ over 3,138 parameters in 60 networks. <!-- src: report/evidence/gradcheck.txt, GRADCHECK line -->
  - **NumPy cross-check.** An independent NumPy implementation matches the trained weights to within 8.345×10⁻⁷. <!-- src: report/evidence/make_test.txt, e numpy rows -->
- **Accuracy.** On the full covertype data (581,012 rows), the tuned network reaches 95.07 ± 0.08% test accuracy in 5-fold cross-validation, up from 81.87% for the untuned 1×64 network. <!-- src: report/evidence/derived.md section A, covertype tuned / sanity -->
  - **Against other models.** This is comparable to scikit-learn's MLP with the same architecture (95.25 ± 0.10%) and 0.46 points below a 100-tree random forest (95.53 ± 0.06%). It is above the decision tree from the previous project (94.36%) and far above logistic regression (72.47%). <!-- src: results/comparison_table.csv, covertype rows sk_mlp, rf, dtree_best, logreg test_acc_mean -->
- **CPU speed.** Register-blocked matrix kernels make single-threaded CPU training 5.64–8.94× faster while keeping the trained weights byte-identical. <!-- src: results/before_after.csv speedup column -->
- **GPU (extra credit).** On an RTX 4070, `--exact` mode gives weights and predictions byte-identical to the CPU on four tuned configurations. <!-- src: report/evidence/test_cuda.txt, CPU vs GPU ... exact rows -->
  - **End to end.** The GPU ranges from 0.15× (slower) on mushroom to 5.08× on connect4, and is 2.70× on full covertype. <!-- src: report/evidence/derived.md section E, speedup train column -->
  - **Where it pays off.** It wins only when each mini-batch carries enough work: on covertype_200k it is 0.01× at batch 8 with 16 hidden units and 24.63× at batch 2048 with 1,024. <!-- src: report/evidence/derived.md section F -->
  - **Jetson Orin Nano Super.** `--exact` is byte-identical to the CPU there too, and compute-sanitizer finds no memory errors in the kernels (on a small network). <!-- src: results/gpu_exactness_ubuntu.csv; results/lab_memcheck_sudo_ubuntu.log -->
  - **A larger GPU speedup on a weaker CPU.** Against its own CPU core, the Jetson's GPU ranges from 0.64× (chess, slower) to 15.82× (connect4), and is 6.61× on full covertype. That is more than on the desktop because its ARM core is 4.81× slower than the i7 on full covertype while its GPU is only 1.96× slower than the RTX 4070. <!-- src: report/evidence/derived.md section J -->

## 2. Algorithm

### 2.1 Network structure

A network with L weight layers maps an input vector x (the encoded attributes, Section 3.3) to K outputs, one per class.
- **Hidden layers.** Layer l has n_l units. Unit j in layer l receives the outputs O_i of every unit i in layer l−1 through weights w_ij and has a bias θ_j.
- **Output layer.** For a binary problem with sigmoid output there is a single output unit, which predicts class 1 when its output is at least 0.5. Otherwise there is one output unit per class, and the prediction is the unit with the largest output.

All weights of one layer are stored as an n_{l−1} × n_l row-major matrix, so `W[i*n_out + j]` is w_ij. A mini-batch of B rows is processed as a B × n matrix, so every step below is a matrix operation. <!-- src: src/network.h (Layer::W layout) -->

### 2.2 Forward pass

For each layer, with the outputs of the previous layer as input (the input layer's outputs are the attributes):

$$I_j = \sum_i w_{ij} O_i + \theta_j, \qquad O_j = f(I_j)$$

The hidden activation f is one of:

| activation | f(I) | f′ written through the output O |
|---|---|---|
| sigmoid | 1 / (1 + e^(−I)) | O (1 − O) |
| tanh | tanh(I) | 1 − O² |
| ReLU | max(0, I) | 1 if O > 0, else 0 |

Writing the derivative in terms of O means the backward pass needs only the stored outputs, not the net inputs. The sigmoid is evaluated as 1/(1 + e^(−I)) for I ≥ 0 and as e^I/(1 + e^I) otherwise, so that e^x never overflows.

### 2.3 The two output layers and losses

**Textbook mode: sigmoid output units, squared error** (Han, Kamber and Pei, Section 9.2). The output units use the sigmoid, and the error of one tuple with target vector T is

$$E = \tfrac12 \sum_j (T_j - O_j)^2.$$

The error term of an output unit is

$$Err_j = O_j (1 - O_j)(T_j - O_j),$$

which is −∂E/∂I_j: the derivative of the error with respect to the unit's net input, with the sign flipped.

**Softmax output with cross-entropy.** The output layer computes

$$O_j = \frac{e^{I_j - m}}{\sum_k e^{I_k - m}}, \qquad m = \max_k I_k,$$

where subtracting the maximum m changes nothing mathematically but prevents overflow. With one-hot targets T the error is

$$E = -\sum_j T_j \ln O_j,$$

and the softmax and logarithm combine into the simple error term

$$Err_j = -\frac{\partial E}{\partial I_j} = T_j - O_j.$$

### 2.4 Backpropagation

The error terms of hidden units are propagated backwards from the output layer:

$$Err_j = f'(I_j) \sum_k Err_k \, w_{jk},$$

where k runs over the units of the next layer. For sigmoid hidden units this is the textbook's Err_j = O_j (1 − O_j) Σ_k Err_k w_jk.
- **Old weights.** The w_jk used here are the weights from the forward pass, before any update in this step. The implementation computes every error term and every gradient first and only then updates the weights, so this holds by construction.
- **Textbook update.** For case updating, with one tuple per step and learning rate l:

$$w_{ij} \leftarrow w_{ij} + l \, Err_j \, O_i, \qquad \theta_j \leftarrow \theta_j + l \, Err_j.$$

### 2.5 Mini-batch updating, momentum and L2

The implementation generalizes the textbook update in three ways, all of which reduce to it with batch size 1, momentum 0 and L2 0.
- **Mini-batches.** For a mini-batch of B tuples, the loss is the *mean* of the per-tuple errors plus an optional L2 penalty (λ/2) Σ w² on the weights (not the biases). The gradient of a weight is

$$g_{ij} = -\frac1B \sum_{t=1}^{B} Err_j^{(t)} O_i^{(t)} + \lambda w_{ij}, \qquad g_{\theta_j} = -\frac1B \sum_{t=1}^{B} Err_j^{(t)}.$$

  The sum over t of O_i Err_j is a sum of outer products, computed as one matrix product Xᵀ·Err.
- **Momentum.** With momentum μ, each parameter keeps a velocity v:

$$v \leftarrow \mu v - l g, \qquad w \leftarrow w + v,$$

  and with μ = 0 the update is w ← w − l g.
- **Batch size and step size.** Because the loss is averaged, a fixed l gives the same step size per update for every batch size. Batch 1 is the textbook's case updating. `--batch 0` (the whole training set) is epoch updating, except that the textbook sums the increments where this implementation averages them; multiplying l by n gives the summed form.

### 2.6 Initialization

| `--init` | weights | biases |
|---|---|---|
| uniform (textbook) | U(−0.5, 0.5) | U(−0.5, 0.5) |
| xavier | U(−r, r), r = √(6 / (n_in + n_out)) | 0 |
| he | N(0, 2 / n_in) | 0 |

<!-- src: src/network.cpp, Network::init_weights -->

The random numbers come from a seeded `mt19937_64` with a portable uniform draw, so a seed gives the same uniform and Xavier initializations on any platform. The He initialization's Box–Muller normal draw calls the C library's `log` and `cos`, so it can differ in the last bits between C library versions.

### 2.7 Early stopping and divergence

- **Validation split.** With `--val-frac f`, a seeded random fraction f of the training rows is held out as a validation set.
- **Early stopping.** After every epoch the validation loss is computed. Training stops when it has not improved for `--patience` epochs, and the weights with the lowest validation loss are restored. `--patience 0` disables early stopping.
- **Divergence.** A run whose validation loss becomes NaN or infinite, or exceeds 10× its value before training, stops and is reported as diverged.
- **Shuffling.** The training rows are shuffled at the start of every epoch with a seeded Fisher–Yates shuffle. <!-- src: src/main.cpp (divergence check: 10 * val_loss0) -->

### 2.8 One training step

```
train_step(X[B x d], y[B]):                     # one mini-batch
    T = targets(y)                               # one-hot, or 0/1 for one sigmoid output
    # forward
    A_0 = X
    for l = 1..L:  Z_l = A_{l-1} W_l + b_l ;  A_l = f_l(Z_l)        # f_L = softmax or sigmoid
    # output error terms, stored as D = dE/dI / B = -Err / B
    D_L = (A_L - T) / B ;  if sigmoid output:  D_L = D_L * A_L * (1 - A_L)
    # hidden error terms, from the old weights
    for l = L-1..1:  D_l = (D_{l+1} W_{l+1}^T) * f_l'(A_l)
    # gradients (all layers first, then updates)
    for l = 1..L:  dW_l = A_{l-1}^T D_l + lambda W_l ;  db_l = column sums of D_l
    # update
    for each W, b:  v = mu v - lr g ;  W = W + v        # mu = 0: W = W - lr g
```

Every line is one call into the matrix layer (Section 3.2). The cost of a step is dominated by three matrix products per layer (forward, backward error, gradient), each with B × n_{l−1} × n_l multiply-adds. Training time is therefore linear in the number of rows and in the number of weights, which Section 7.1 confirms.

## 3. Implementation

### 3.1 Code structure

| file | contents |
|---|---|
| `src/matrix.h`, `src/matrix.cpp` | the `mat::` interface: every arithmetic operation and the memory it runs on (CPU build) |
| `src/matrix_cuda.cu`, `src/gemm_kernel.cuh` | the same interface in CUDA (`fnn_cuda`) |
| `src/fmath.h` | explicit ports of glibc's `expf` and `tanhf`, shared by CPU and GPU (Section 9.3) |
| `src/network.h`, `src/network.cpp` | layers, initialization, forward, backward, update, weight files |
| `src/data.h`, `src/data.cpp` | CSV loading, type inference, the feature encoder, labels, fold files |
| `src/main.cpp` | command line, training loop, early stopping, metrics, timing |
| `src/gradcheck.cpp` | finite-difference gradient check (`fnn_f64 gradcheck`) |
| `tests/`, `scripts/` | validation suite, benchmark and plotting scripts |

Four binaries are built from these sources:
- `fnn`: `-O3 -march=native`.
- `fnn_debug`: `-g` with AddressSanitizer and UndefinedBehaviorSanitizer.
- `fnn_f64`: double precision, used for the gradient check.
- `fnn_cuda`: the GPU build.

### 3.2 The `mat::` interface

All matrices are flat row-major float arrays. Every heavy operation is a plain function over raw pointers: the three matrix products, bias add, activations and derivatives, softmax, the loss sums, column sums, the L2 term and the SGD/momentum update.
- **Memory.** It is also behind the interface (`mat::Buffer`, `to_device`, `to_host`), along with the mini-batch gather, target construction, argmax and counting.
- **One training code, two builds.** `network.cpp` and `main.cpp` never touch numbers except through `mat::`. They are therefore the same code for the CPU build (host memory, C++ loops) and the CUDA build (device memory, kernels).
- **Shared host-side code.** Loading, encoding, initialization, shuffling and early stopping are shared, so the GPU sees exactly the CPU's initial weights and batch order.

### 3.3 Data encoding

The encoder (`src/data.cpp`) works as follows.

1. **Rows first.** The training, validation and test rows are chosen first. The encoder is then fitted on the *training rows only*; validation rows are treated exactly like test rows.
2. **Type inference** uses the decision-tree project's rule. An attribute is continuous if every non-missing value (missing means `?` or empty) parses as a finite number, and categorical otherwise. `--categorical` forces a column to categorical.
3. **Categorical attributes** are one-hot encoded with one input per training category, in sorted order. `?` is an ordinary category, and a value never seen in training becomes an all-zero block.
4. **Continuous attributes** are standardized with the training mean and population standard deviation. A constant column uses standard deviation 1, and a missing value becomes 0, the training mean.
5. **Class labels** are sorted and numbered. <!-- src: src/data.cpp (Encoder::fit, encode_labels); README.md Input and feature encoding -->

scikit-learn's `OneHotEncoder` and `StandardScaler`, applied the same way, give the identical matrix on all seven benchmark datasets (maximum difference 0, Section 5.2). <!-- src: results/sanity_sklearn.csv encoding_max_diff column (0.00e+00 for all) -->

### 3.4 Command line

```
fnn train --train X.csv --test Y.csv [options]
fnn train --train D.csv --folds D.folds.csv --fold K [options]
  --hidden 32,16  --activation sigmoid|tanh|relu  --output softmax|sigmoid
  --init uniform|xavier|he  --seed N  --lr R  --epochs N  --batch N (0 = full)
  --momentum M  --l2 L  --val-frac F  --patience N  --dump-weights F  --load-weights F
fnn_cuda train ... [--exact] [--device N] [--kernel-timing]
```

Every run ends with one `SUMMARY` line. It holds train, validation and test accuracy, macro-F1, epochs, parameter count, load/train/predict time in ms, peak resident memory (VmHWM) and total wall time.

### 3.5 CPU performance pass

**Profile.** gprof on covertype_200k with the sanity configuration shows three matrix kernels taking 86.87% of the time at the first working version (tagged `v0-baseline`, rebuilt and re-profiled for this report): <!-- src: report/evidence/gprof_v0_baseline.txt (44.51 + 37.44 + 4.92) -->

| function | self time |
|---|---|
| `mat::matmul` (forward pass) | 44.51% |
| `mat::outer_product_accumulate` (weight gradients) | 37.44% |
| `mat::activation_backward` | 5.44% |
| `mat::matmul_a_bt` (backpropagated error terms) | 4.92% |
| `mat::sgd_update` | 1.85% |

<!-- src: report/evidence/gprof_v0_baseline.txt (v0-baseline built -O2 -march=native -pg, covertype_200k sanity run; percent of samples) -->

**Why the baseline was slow.** None of these loops was vectorized, and the i-k-j matrix product loaded and stored its output at every step of the reduction. The three products ran at 3.83 GMAC/s: 32.48 billion multiply-adds in 8.47 s of profiled time. <!-- src: report/evidence/gprof_v0_baseline.txt (self seconds 4.34 + 3.65 + 0.48); multiply-adds = report/evidence/kernel_timing_cpu_covertype200k_sanity.txt (63.5049 GFLOP / 2 for the training steps) + 0.73 billion for the 366 extra evaluation calls in v0's call counts ((60,000 + 126,000) rows × 3,904 multiply-adds) -->

**The changes.**
- **Register blocking.** The forward product and the gradient product now share one register-blocked kernel. Each call computes 4 × 16 tiles of the output in registers over the whole reduction, so each loaded value is reused 4 or 16 times.
- **Backprop product.** `matmul_a_bt` transposes its second operand into a reused buffer and accumulates 16-wide tiles.
- **Vectorized activations.** The activation derivatives were rewritten so the compiler vectorizes them.
- **`-O3`.** On the current source it is 1.64× faster than `-O2` (median 1,608.2 vs 2,643.4 ms), with byte-identical weights. <!-- src: report/evidence/O2_vs_O3.txt (3 alternating runs each) -->

Afterwards the three products take 1,354.3 ms of a 1,732.8 ms run (78.2%) and run at 23.4 GMAC/s, measured with the program's per-operation timer (`--kernel-timing`); gprof cannot attribute the optimized, cloned kernel functions. <!-- src: report/evidence/kernel_timing_cpu_covertype200k_sanity.txt (664.159 + 627.596 + 62.525 ms; 63.5049 GFLOP / 2 / 1.3543 s); report/evidence/gprof_current.txt (samples land in frame_dummy) -->

| dataset | train ms before | train ms after | speedup | peak RSS KB before | after |
|---|---|---|---|---|---|
| mushroom | 1,203.0 | 134.5 | 8.94× | 9,960 | 9,992 |
| adult | 1,808.7 | 211.7 | 8.54× | 31,796 | 31,976 |
| covertype_200k | 9,363.0 | 1,661.3 | 5.64× | 100,164 | 100,188 |

<!-- src: results/before_after.csv (median of 3 alternating runs) -->

![](results/figures/before_after.png){width=72%}

*Figure 1. Training time before and after the CPU performance pass (median of 3 runs). The speedup is largest on the one-hot datasets, which have the widest first layers (108–117 inputs vs 54). Peak memory is unchanged.*

**Bit-identity.** The speedup must not change the results, so `scripts/verify_baseline.py` builds the `v0-baseline` tag and checks that the trained weights are byte-identical. It passes on mushroom and adult. <!-- src: report/evidence/verify_baseline.txt -->
- **The hard part.** The baseline's rounding depended on choices the compiler made: GCC had turned some multiply-adds into fused multiply-add (FMA) instructions and not others. In the v0-baseline binary, `matmul`, the outer product and `axpy` use `vfmadd`, `matmul_a_bt` uses separate multiplies and adds, and `sgd_update` uses `vfmsub`/`vfnmadd`. <!-- src: report/evidence/v0_fma_disassembly.txt -->
- **The fix.** `matrix.cpp` is now compiled with floating-point contraction disabled, and every FMA is written as an explicit `std::fma` exactly where the compiler had placed one. The order of operations is preserved for every output.
- **Payoff.** This fixed arithmetic contract is also what makes the GPU's exact mode possible (Section 9.3).

## 4. Validation on small examples

All results in this section are from `make test`. It runs every check on `fnn` and on the sanitizer build `fnn_debug`, and passed with 29 checks and 0 failures. <!-- src: report/evidence/make_test.txt, last lines -->

### 4.1 Textbook Example 9.1

Han, Kamber and Pei (3rd ed., Example 9.1, Figure 9.5, Tables 9.1–9.4, pp. 404–405) work one case update of a 3-2-1 network by hand: input X = (1, 0, 1), class 1, learning rate 0.9, sigmoid units throughout.
- **Setup.** The test loads the initial weights of Table 9.1 (`--load-weights`) and runs one epoch with batch 1 in textbook mode. `--trace` prints the outputs and error terms of the first step.
- **Comparison.** The test compares outputs and updated weights to 3 decimals and error terms to 4. <!-- src: data/examples/textbook_9_1/expected.txt, init_weights.txt, train.csv -->

| value | textbook | fnn | fnn rounded | result |
|---|---|---|---|---|
| O4 | 0.332 | 0.3318122 | 0.332 | match |
| O5 | 0.525 | 0.5249792 | 0.525 | match |
| O6 | 0.474 | 0.4738889 | 0.474 | match |
| Err6 | 0.1311 | 0.1311691 | 0.1312 | 1 unit in the last digit (see below) |
| Err5 | −0.0065 | −0.0065421 | −0.0065 | match |
| Err4 | −0.0087 | −0.0087246 | −0.0087 | match |
| w46 | −0.261 | −0.2608289 | −0.261 | match |
| w56 | −0.138 | −0.1380251 | −0.138 | match |
| w14 | 0.192 | 0.1921479 | 0.192 | match |
| w15 | −0.306 | −0.3058879 | −0.306 | match |
| w24 | 0.4 | 0.4000000 | 0.400 | match |
| w25 | 0.1 | 0.1000000 | 0.100 | match |
| w34 | −0.508 | −0.5078521 | −0.508 | match |
| w35 | 0.194 | 0.1941121 | 0.194 | match |
| θ6 | 0.218 | 0.2180522 | 0.218 | match |
| θ5 | 0.194 | 0.1941121 | 0.194 | match |
| θ4 | −0.408 | −0.4078521 | −0.408 | match |

<!-- src: report/evidence/make_test.txt, "[a] Textbook Example 9.1 (fnn)"; expected values data/examples/textbook_9_1/expected.txt -->

**Err6.** The exact value 0.1311691 rounds to 0.1312, while the book prints 0.1311. This is consistent with the book computing Err6 from the already-rounded O6 = 0.474: 0.474 × 0.526 × 0.526 = 0.13114, which rounds to 0.1311. <!-- src: README.md, Validation section, "a. Textbook example"; arithmetic -->
- **No downstream effect.** All updated weights still match the book to 3 decimals. The book's rounding is too small to show there.
- **How the test treats it.** It accepts a difference of at most one unit in the last printed digit and names every value where that allowance is used; Err6 is the only one.

The same table is reproduced by the GPU build in both modes (Section 9.4).

### 4.2 Gradient check

`fnn_f64 gradcheck` builds 60 small random networks in double precision. It covers 5 layer shapes from one to three hidden layers, all three activations, both output modes, and L2 on and off. For each of their 3,138 weights and biases, it compares the backpropagation gradient with a finite-difference estimate of the loss gradient. <!-- src: report/evidence/gradcheck.txt, GRADCHECK line (configs=60, params_checked=3138) -->

| finite difference | step h | max relative error | below 10⁻⁶? |
|---|---|---|---|
| plain central, (L(p+h) − L(p−h)) / 2h | 10⁻⁵ | 2.866 × 10⁻⁶ | no |
| fourth order, [8(L(p+h) − L(p−h)) − (L(p+2h) − L(p−2h))] / 12h | 10⁻³ | 1.258 × 10⁻⁸ | yes |

<!-- src: report/evidence/gradcheck.txt, GRADCHECK line: max_rel_err=1.258e-08 (fd2: 2.866e-06) -->

**Why the plain difference misses 10⁻⁶.** The relative error is |backprop − estimate| / max(|backprop|, |estimate|, 10⁻⁷), so small gradients are the most sensitive to any absolute error in the estimate. The following is an estimate, not a measurement:
- **Round-off.** The plain central difference divides a difference of two losses of order 1 by 2h = 2×10⁻⁵. Double-precision round-off in the loss (about 10⁻¹⁶) then becomes an absolute error of order 10⁻¹², which is a relative error of order 10⁻⁶ on a gradient of order 10⁻⁶.
- **The cure.** The fourth-order formula has truncation error O(h⁴) instead of O(h²), so it can use h = 10⁻³. Its round-off term is about 1.5ε/h against ε/h for the plain difference, so the 100× larger h makes it about 67 times smaller. The measured maximum error drops 228-fold (2.866 × 10⁻⁶ / 1.258 × 10⁻⁸).
- **Same backprop numbers.** The backpropagation gradients are the same in both comparisons. Only the reference got more accurate, which is consistent with the remaining 10⁻⁶ being in the reference, not in backpropagation.
- **History.** Built from the commit before the CPU arithmetic was made explicit for the GPU work (Section 9.3), the same check reports 1.107 × 10⁻⁸ (and the same 2.866 × 10⁻⁶ for the plain difference). The double build now uses the explicit FMA placements as well, which changes its last bits. <!-- src: report/evidence/gradcheck_d4cff7d.txt (fnn_f64 built at commit d4cff7d) -->

**ReLU kinks.** ReLU is not differentiable at 0, and a finite difference across the kink is meaningless. For ReLU networks the inputs are redrawn until every hidden pre-activation is at least 0.05 from 0, and every evaluation is checked for a sign change. There were 0 kink crossings. <!-- src: report/evidence/gradcheck.txt, relu_kink_crossings=0 -->

### 4.3 XOR

XOR is the classic problem a network without a hidden layer cannot solve. The test trains sigmoid networks with squared error (lr 0.5, batch 1, up to 5,000 epochs) from 20 seeds. <!-- src: tests/run_tests.py, xor_run (lr 0.5, batch 1, 5,000 epochs) -->

| network | seeds reaching 100% | epochs to first 100%: median (min–max) | failed seeds |
|---|---|---|---|
| 2-2-1 | 17 / 20 | 1,742 (1,004–4,012) | 5, 13, 14 |
| 2-4-1 | 20 / 20 | 1,252 (396–1,941) | none |

<!-- src: report/evidence/make_test.txt, "2-2-1:" and "2-4-1:" lines -->

With only two hidden units, three seeds end in a local minimum. With four hidden units, every seed succeeds and needs fewer epochs. A plausible explanation, not tested here, is that the extra units give more directions in which to escape a poor start.

### 4.4 Small synthetic datasets

A script with fixed seeds generates two datasets: a linearly separable 2-D set (150 training and 50 test points, two classes with a margin), and three Gaussian blobs (225/75 points, three classes, string labels). Every configuration tested on them, which together cover all activations and output modes, reaches 100% test accuracy. <!-- src: report/evidence/make_test.txt, "[d] Small 2-D datasets (fnn)"; data/examples/ -->

| dataset | configuration | test accuracy | epochs |
|---|---|---|---|
| linearly separable | 1×4 sigmoid, softmax | 1.0000 | 200 |
| linearly separable | 1×4 tanh, sigmoid output | 1.0000 | 300 |
| three blobs | 1×8 tanh, softmax | 1.0000 | 100 |
| three blobs | 16,8 ReLU, momentum, L2, early stopping | 1.0000 | 41 |

<!-- src: report/evidence/make_test.txt, [d] section -->

### 4.5 Exact match with an independent NumPy implementation

`scripts/reference_numpy.py` implements the same forward and backward pass in NumPy, written independently from the C++ code. The two share only the weight-file format. Both programs start from identical weights (`--dump-weights` / `--load-weights`) and use the same batch order (`--dump-epochs` writes it). The test then compares all weights after each of 5 epochs on the three-blob dataset, in float32. <!-- src: tests/run_tests.py test_numpy (5 epochs, blobs3, float32) -->

| configuration | max \|NumPy − fnn\| over 5 epochs |
|---|---|
| tanh 8,6, softmax, batch 16, momentum 0.9, L2 10⁻³ | 1.791 × 10⁻⁷ |
| sigmoid 5, sigmoid output, case updating | 8.345 × 10⁻⁷ |
| ReLU 10, softmax, full batch, L2 | 6.006 × 10⁻⁸ |

<!-- src: report/evidence/make_test.txt, "e numpy" PASS lines for fnn -->

The differences are at the level of float32 rounding (about 10⁻⁷ relative). The two implementations order their sums differently, which likely explains the residual differences. Momentum, L2, both output modes and both ends of the batch-size range are covered.

### 4.6 Encoder tests and sanitizers

- **Encoder.** A tiny mixed CSV with hand-computed expected values covers one-hot encoding with `?` as a category, z-scores, a missing continuous value, a category unseen in training, a constant column and a forced categorical column. The encoder matches the expected values to within 4.1 × 10⁻⁷ (float rounding). <!-- src: report/evidence/make_test.txt, "[f] Feature encoding (fnn)" -->
- **Validation rows excluded.** A second check confirms that, with a validation split, the training rows have mean exactly 0 and standard deviation 1, while the validation rows do not, as expected if the encoder is fitted without the validation rows.
- **Sanitizers.** All checks also ran on `fnn_debug`, built with AddressSanitizer (including leak checking) and UndefinedBehaviorSanitizer. There were 0 sanitizer reports. <!-- src: report/evidence/make_test.txt, "sanitizer reports: 0" -->

## 5. Benchmarks

### 5.1 Datasets

The benchmark data are five UCI datasets plus two stratified covertype subsamples, prepared by the previous project's scripts. The processed files are byte-identical to the decision-tree project's: all 33 files in `data/processed/` have the same SHA-256 checksums. That project's results can therefore be compared fold by fold. <!-- src: report/evidence/verify_data.txt, "33 files compared: all identical" -->

| dataset | rows | train / test | categorical / continuous | inputs after encoding | classes | majority class (test) |
|---|---|---|---|---|---|---|
| mushroom | 8,124 | 5,686 / 2,438 | 22 / 0 | 117 | 2 | 51.80% |
| chess (kr-vs-kp) | 3,196 | 2,237 / 959 | 36 / 0 | 73 | 2 | 52.24% |
| connect4 | 67,557 | 47,289 / 20,268 | 42 / 0 | 126 | 3 | 65.83% |
| adult | 48,842 | 32,561 / 16,281 | 8 / 6 | 108 | 2 | 76.38% |
| covertype_50k | 50,000 | 35,000 / 15,000 | 0 / 54 | 54 | 7 | 48.76% |
| covertype_200k | 200,000 | 140,000 / 60,000 | 0 / 54 | 54 | 7 | 48.76% |
| covertype | 581,012 | 406,708 / 174,304 | 0 / 54 | 54 | 7 | 48.76% |

<!-- src: results/dataset_stats.csv (rows, train_rows, test_rows, categorical, continuous, input_dim, classes, majority_test) -->

- **Splits.** Each dataset has a stratified 70/30 split (seed 42), except adult, which uses UCI's own train/test files, and a stratified 5-fold split of all rows.
- **Majority class.** The last column is the test accuracy of always predicting the most common training class: the floor any classifier must beat.
- **covertype's attributes.** Its 44 binary indicator columns are numeric, so they count as continuous and are standardized, as in the previous project. <!-- src: scripts/preprocess.py covertype() (10 quantitative + 4 Wilderness_Area + 40 Soil_Type binary columns); scripts/make_splits.py (SEED = 42); results/dataset_stats.csv (0 categorical / 54 continuous) -->

### 5.2 Sanity runs and scikit-learn's MLP

**Setup.** Every dataset was first trained with one fixed configuration, the *sanity config*: one hidden layer of 64 ReLU units, softmax output, He initialization, lr 0.01, momentum 0.9, batch 32, at most 50 epochs, 10% validation split with patience 5, seed 1. The reference is scikit-learn's `MLPClassifier` with the same architecture, activation, solver (SGD with classic momentum), learning rate, batch size, epoch limit and early-stopping settings. It runs single-threaded on the identical encoded matrix.
- **Expected differences.** scikit-learn initializes differently (Glorot), uses its own random streams, and stops on validation *accuracy* rather than loss. The results are not expected to match exactly. <!-- src: scripts/explib.py BASE; scripts/sanity_run.py CONFIG; scripts/sanity_sklearn.py docstring -->

| dataset | fnn test % | sklearn test % | fnn epochs | sklearn epochs | fnn train ms | sklearn fit ms | fnn ms/epoch | sklearn ms/epoch |
|---|---|---|---|---|---|---|---|---|
| mushroom | 100.00 | 99.71 | 50 | 9 | 134.1 | 149.2 | 2.7 | 16.6 |
| chess | 98.85 | 96.98 | 35 | 16 | 29.9 | 98.6 | 0.9 | 6.2 |
| connect4 | 83.41 | 83.15 | 30 | 24 | 960.2 | 3,304.3 | 32.0 | 137.7 |
| adult | 85.50 | 85.71 | 14 | 8 | 215.1 | 760.5 | 15.4 | 95.1 |
| covertype_50k | 78.87 | 77.55 | 41 | 29 | 572.7 | 2,615.4 | 14.0 | 90.2 |
| covertype_200k | 81.05 | 80.50 | 29 | 28 | 1,661.4 | 10,218.2 | 57.3 | 364.9 |
| covertype | 81.16 | 81.33 | 15 | 18 | 2,518.1 | 19,581.9 | 167.9 | 1,087.9 |

<!-- src: results/sanity.csv (test_acc, epochs, train_ms), results/sanity_sklearn.csv (test_acc, epochs, fit_ms); per-epoch columns: report/evidence/derived.md section H -->

**Accuracy.** fnn is never more than 0.21 points below scikit-learn, and up to 1.87 points above it (chess). With different initializations and stopping rules, differences of this size are expected. The table shows that both implementations reach the same level, which is the point of the check. <!-- src: results/sanity.csv vs results/sanity_sklearn.csv test_acc: adult 85.50 vs 85.71, chess 98.85 vs 96.98 -->

**Speed.** Per epoch, fnn is 4.3–7.2× faster than scikit-learn at this small architecture. A likely reason, not measured separately, is that with matrices this small scikit-learn's fixed per-mini-batch overhead in Python dominates. Section 8.4 shows that this reverses at wider layers. <!-- src: report/evidence/derived.md section H, last column -->

**Different stopping points.** scikit-learn stops much earlier on mushroom (9 vs 50 epochs), likely because its validation accuracy reaches 100% and then cannot improve. fnn ran all 50 epochs, so its validation loss improved at least once in every 5 epochs. <!-- src: results/sanity.csv, results/sanity_sklearn.csv epochs -->

### 5.3 5-fold cross-validation

Cross-validation uses the previous project's fold files. Fold k is the test set, and the other four folds are the training data; the 10% validation split for early stopping is taken from them. Two configurations are run: the sanity config, and the tuned config of Section 6.11. The covertype_50k and full covertype datasets use covertype_200k's tuned config, and mushroom uses the sanity config for both. Each fold uses seed 1; the five folds supply the variation. <!-- src: scripts/run_bench.py docstring; scripts/explib.py BASE (val-frac 0.1) -->

| dataset | config | test accuracy % | macro-F1 | epochs | train s | peak RSS MB |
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

<!-- src: report/evidence/derived.md section A (from results/bench_cv.csv; mean ± sample std over 5 folds; epochs/train/RSS are fold means) -->

**covertype.** Tuning matters most here: +13.20 points on the full data, with about 465,000 rows per training fold. With the tuned config, accuracy grows with training-set size, from 86.15% on 50k rows to 92.08% on 200k and 95.07% on all of them (+8.92 points). The sanity network gains much less from the same data: 77.64%, 80.82% and 81.87% (+4.23 points). <!-- src: report/evidence/derived.md section A, covertype rows -->

**The other datasets.** The tuned and sanity configs are comparable: the differences are within about two standard deviations. On chess the tuned config is in fact lower; Section 6.11 explains why. Macro-F1 is far below accuracy on connect4 (0.68 vs 84%) and adult (0.79 vs 86%). <!-- src: report/evidence/derived.md section A -->

**Per-class scores** show where the gap comes from. They were measured for the tuned config on the 70/30 split (seed 1; the same runs as the seed-1 tuning rows):

| dataset | class (label) | share of test rows | precision | recall | F1 |
|---|---|---|---|---|---|
| connect4 | draw | 9.55% | 0.4853 | 0.3318 | 0.3941 |
| connect4 | loss | 24.63% | 0.8180 | 0.7934 | 0.8055 |
| connect4 | win | 65.83% | 0.8936 | 0.9446 | 0.9184 |
| adult | <=50K | 76.38% | 0.8857 | 0.9352 | 0.9098 |
| adult | >50K | 23.62% | 0.7442 | 0.6097 | 0.6703 |

<!-- src: report/evidence/per_class.txt (report/per_class.py; accuracy 0.848875 / 0.858301 and macro-F1 0.706008 / 0.790023 equal fnn's SUMMARY and the seed-1 rows of results/tuning.csv) -->

- **The minority classes are the hard ones.** The rarest class has by far the lowest F1: draw on connect4 (0.3941, against 0.8055 and 0.9184 for the others) and >50K on adult (0.6703, against 0.9098).
- **Mostly missed, not over-predicted.** Their recall is lower than their precision. The network finds only a third of the draws (recall 0.3318) and 61% of the >50K rows (recall 0.6097).
- **Why macro-F1 falls further than accuracy.** The majority classes have the highest recall (0.9446 for win, 0.9352 for <=50K). Errors on the small classes cost little accuracy but a full share of the macro average.

## 6. How the parameters influence accuracy

### 6.1 Method

**Design.** Each factor was varied one at a time from the sanity config on chess, connect4, adult and covertype_200k (70/30 split), with seeds 1–3. The mushroom dataset was left out because the sanity config already reaches 100% test accuracy, and every classifier compared in Section 8 reaches at least 95.27% on it, so a sweep would show little. <!-- src: results/sanity.csv mushroom test_acc 1.000000; results/comparison_table.csv mushroom rows (lowest: nb 0.9527) -->
- **Selection.** Model selection uses the validation split only. The test set is reported but never used to choose anything.
- **Results.** The figures show the mean ± standard deviation of test accuracy over the 3 seeds, and the numbers quoted below are from the per-factor tables in `results/sweeps_summary.md`. <!-- src: results/sweeps_summary.md (from results/sweeps.csv) -->
- **"Comparable."** Differences within about two standard deviations are called comparable, not wins: with 3 seeds, smaller differences are not distinguishable from seed noise.
- **Runs.** A configuration shared by several factors (such as the base config) is run once per seed, for 372 distinct runs. <!-- src: results/sweeps.csv (456 rows, 84 reused) -->

### 6.2 Hidden units (one layer)

<!-- src: results/sweeps_summary.md, hidden_units (values 4 and 16 omitted here; see the file) -->

![](results/figures/sweep_hidden_units.png){width=64%}

*Figure 2. Test accuracy vs number of hidden units (log scale). Look at the slopes: covertype keeps improving up to 256 units, connect4 flattens after 64, and adult is flat from 2 units on.*

- **Capacity matters on covertype and connect4.** These two need it: covertype gains 12.90 points from 2 to 256 units and is still rising, consistent with underfitting. On connect4, accuracy rises steeply up to 64 units. <!-- src: results/sweeps_summary.md hidden_units -->
- **adult needs almost none.** A network with 2 hidden units is within half a point of the best (85.31% vs 85.74%). This is consistent with a decision boundary close to linear in the encoded inputs, as is logistic regression's result in Section 8.
- **Variance.** Very small networks are also the least stable across seeds: connect4 with 2 units has a 5.55-point standard deviation.

### 6.3 Depth (64 units per layer)

<!-- src: results/sweeps_summary.md, depth -->

![](results/figures/sweep_depth.png){width=64%}

*Figure 3. Test accuracy vs number of hidden layers. Only the covertype line rises.*

- **covertype.** Depth helps only here, by 6.06 points from one to three layers. That is more than quadrupling the width of a single layer gives (64 → 256: +2.19). One possible explanation, not tested here, is that extra layers let the network combine features hierarchically (for example, elevation ranges within wilderness areas). <!-- src: results/sweeps_summary.md depth and hidden_units, covertype_200k -->
- **The other three datasets.** All three depths are comparable.

### 6.4 Hidden activation and initialization

<!-- src: results/sweeps_summary.md, activation -->

![](results/figures/sweep_activation.png){width=64%}

*Figure 4. Test accuracy for the four activation and initialization pairs. On covertype the smooth activations are better; on chess, ReLU and tanh beat the sigmoid.*

- **covertype.** With one layer of 64 units, tanh is 3.39 points better than ReLU. The sigmoid with the textbook's uniform initialization is also better than ReLU here. Why smooth units do better here was not investigated; one possibility is that a small layer of smooth units fits covertype's continuous attributes better than piecewise-linear units do. <!-- src: results/sweeps_summary.md activation, covertype_200k -->
- **chess.** The sigmoid is 2.12 points below ReLU, outside the noise. On connect4 and adult all four are comparable.
- **Textbook setup.** The sigmoid with uniform initialization is never far from the best: it is within 1.35 points on chess and better than ReLU on covertype.

### 6.5 Learning rate

<!-- src: results/sweeps_summary.md, lr (std shown for lr 0.1 and 0.3 only; all values in the file); diverged runs: results/sweeps.csv status=diverged -->

![](results/figures/sweep_lr.png){width=64%}

*Figure 5. Test accuracy vs learning rate (log scale). Look for the plateau from 0.003 to 0.03 and the sharp drop at 0.1–0.3; the cross marks diverged runs.* <!-- src: results/sweeps_summary.md lr; results/sweeps.csv status=diverged -->

- **A wide plateau.** Together with batch size (Section 6.6), the learning rate has the largest effect of the factors swept. From 0.003 to 0.03, all four datasets stay within 1.25 points of their best learning-rate value.
- **Too small.** At 0.0003, 50 epochs are not enough: chess loses 4.79 points.
- **Too large, two failure modes.** On covertype at 0.3 all three seeds diverge in the first epoch: the validation loss becomes NaN. On connect4 at 0.3 the loss stays finite, but every seed *collapses* to predicting the majority class: 65.83% test accuracy is exactly the majority-class rate (Section 5.1). Measured on the final models: at lr 0.3, 63–64 of the 64 hidden ReLU units output 0 on every training row (98.4–100%), against 2–4 units (3.1–6.2%) at lr 0.01, and every test row is predicted as the majority class. The large steps have killed the hidden layer; whether momentum is needed for this was not tested. <!-- src: results/sweeps.csv connect4 lr 0.3 test_acc 0.658279 (3 seeds); results/dataset_stats.csv connect4 majority_test 0.6583; report/evidence/dead_relu_connect4.txt (report/dead_relu.py) -->
- **adult** is the least sensitive dataset.

### 6.6 Batch size

<!-- src: results/sweeps_summary.md, batch (std shown for the extreme batch sizes only; all values in the file) -->

![](results/figures/sweep_batch.png){width=64%}

*Figure 6. Test accuracy vs batch size (log scale; the rightmost point of each line is the full training set). The batch size changes how many updates an epoch makes, so this figure mixes batch size with the effective learning rate per epoch.*

**The learning rate was kept fixed.** Because the loss is averaged per batch, the step size per update is the same for every batch size, but the number of updates per epoch is n/B.
- **Batch 1** makes n small steps per epoch. With momentum 0.9 this appears too aggressive: covertype diverges in the first epoch, and connect4 collapses to the majority class.
- **The full batch** makes one step per epoch, so 50 epochs are only 50 updates. Every dataset ends lower than at batch 32 (covertype 65.97%), consistent with too few updates, and chess varies wildly between seeds (± 22.08).
- **Between these extremes,** batches of 8–128 are comparable on adult and connect4. On chess, small batches are better (99.24 ± 0.06 at 8, 97.53 ± 0.32 at 128), and covertype is best at 32 (80.91 ± 0.14 vs 79.23 ± 0.65 at 8). <!-- src: results/sweeps_summary.md, batch (covertype_200k full 65.97 ± 0.74; chess full 73.27 ± 22.08); results/sweeps.csv status=diverged for covertype_200k batch 1 -->

### 6.7 Momentum

<!-- src: results/sweeps_summary.md, momentum -->

![](results/figures/sweep_momentum.png){width=64%}

*Figure 7. Test accuracy vs momentum. On chess and connect4 accuracy improves steadily with momentum; adult is flat, and covertype gains 0.68 points from 0 to 0.5.* <!-- src: results/sweeps_summary.md momentum -->

Momentum 0.9 adds 2.64 points on chess and 1.39 on connect4 over plain gradient descent within the 50-epoch budget. It effectively multiplies the step size by up to 1/(1 − μ) = 10 along consistent gradient directions. On adult the three values are comparable. On covertype, momentum 0.5 and 0.9 are comparable and both above no momentum (80.35 ± 0.21 vs 81.03 ± 0.10 and 80.91 ± 0.14). <!-- src: results/sweeps_summary.md momentum -->

### 6.8 Output layer and loss

<!-- src: results/sweeps_summary.md, output -->

![](results/figures/sweep_output.png){width=64%}

*Figure 8. Softmax with cross-entropy vs the textbook's sigmoid units with squared error.*

- **Results.** The textbook's sigmoid units with squared error are comparable on adult, connect4 and covertype (differences of 0.09–0.53 points, within two standard deviations). On chess they are 1.94 points worse.
- **A likely reason for chess.** With squared error, the output error term contains the factor O(1 − O). That factor is small whenever an output unit is confidently wrong, so learning slows where it is most needed, while cross-entropy cancels the factor (Err_j = T_j − O_j, Section 2.3). This mechanism is standard but was not measured here. <!-- src: results/sweeps_summary.md, output -->

### 6.9 L2 regularization

<!-- src: results/sweeps_summary.md, l2 -->

![](results/figures/sweep_l2.png){width=64%}

*Figure 9. Test accuracy vs L2 strength (log scale; the leftmost point is λ = 0).*

- **No dataset benefits clearly.** The best improvement is 0.22 points (connect4 at 10⁻⁵), within the noise.
- **Strong penalties hurt.** At 10⁻², covertype loses 8.29 points and connect4 7.24. This is consistent with these networks underfitting rather than overfitting (Section 6.10 shows underfitting on covertype), so that constraining the weights removes capacity they need.
- **Early stopping** was active in every run and may already provide the regularization that L2 would otherwise add; this was not tested separately. <!-- src: results/sweeps_summary.md, l2 -->

### 6.10 Learning curves: overfitting and underfitting

![](results/figures/learning_curves.png){width=88%}

*Figure 10. Training and validation loss (top) and accuracy (bottom) per epoch for the sanity config with early stopping off (100 epochs, seed 1). Compare the gap between the two lines: it opens early on adult and stays closed on covertype.*

| dataset | epoch of lowest validation loss | lowest validation loss | validation loss at epoch 100 | training loss at epoch 100 | training accuracy at 100 |
|---|---|---|---|---|---|
| chess | 50 | 0.040925 | 0.048806 | 0.005246 | 0.9995 |
| connect4 | 46 | 0.390372 | 0.408577 | 0.297376 | 0.8818 |
| adult | 9 | 0.302962 | 0.338709 | 0.255442 | 0.8803 |
| covertype_200k | 83 | 0.422126 | 0.447177 | 0.421814 | 0.8223 |

<!-- src: report/evidence/derived.md section C (from results/curves.csv) -->

- **adult overfits.** The validation loss is lowest at epoch 9 and rises from 0.303 to 0.339 by epoch 100, while the training loss keeps falling and training accuracy climbs to 88.03%. This is the classic sign of overfitting: the network increasingly fits the training rows rather than the pattern behind them. The sanity run on adult (same seed, so the same first epochs) stopped at epoch 14, exactly the patience of 5 epochs after that minimum. <!-- src: report/evidence/derived.md section C; results/sanity.csv adult epochs 14 -->
- **covertype underfits.** Training and validation loss stay close together (0.422 vs 0.447 at epoch 100), and the lowest validation loss is reached only at epoch 83. This suggests that a 1×64 network cannot represent the data well and that more epochs help only slowly, consistent with the larger tuned covertype network doing much better (Section 6.11).
- **chess and connect4 lie between these.** Their training loss falls far below the validation loss, but the validation loss rises only slightly after its minimum.

### 6.11 Tuning and the winner's curse

**Search procedure.** For each sweep dataset, a 16-configuration grid was built around the sweep results: the top-2 values, by mean *validation* accuracy, of hidden width, depth, learning rate and batch size.
- **Fixed factors.** Activation, momentum, output layer and L2 kept their sanity value unless another value was at least 0.1 points better in validation accuracy.
- **covertype extras.** covertype_200k also tried 2×128 and 3×128 networks with up to 200 epochs and 2×256 with up to 100.
- **Cost cap.** Every covertype candidate had to satisfy parameters × maximum epochs ≤ 8.4 million, so that the winner's 5-fold CV on all 581k rows stayed within the time budget. This excluded 3×256. <!-- src: README.md Part B; scripts/run_tuning.py -->
- **Selection.** The configuration with the highest validation accuracy (seed 1) won and was rerun with seeds 2 and 3.

| dataset | tuned config (changes from sanity) | parameters | test % tuned (3 seeds) | test % sanity | Δ points |
|---|---|---|---|---|---|
| chess | 2×128, lr 0.03, batch 8, max 100 epochs | 26,242 | 98.12 ± 0.48 | 98.99 ± 0.24 | −0.87 |
| connect4 | 3×256, lr 0.003, batch 128, L2 10⁻⁵, max 100 epochs | 164,867 | 84.68 ± 0.18 | 83.51 ± 0.34 | +1.17 |
| adult | 1×256, lr 0.03, batch 128, L2 10⁻⁴, sigmoid output, max 100 epochs | 28,161 | 85.75 ± 0.18 | 85.74 ± 0.20 | +0.01 |
| covertype_200k | 3×128 tanh, Xavier init, batch 128, max 100 epochs | 40,967 | 92.22 ± 0.11 | 80.91 ± 0.14 | +11.31 |

<!-- src: results/tuned_configs.csv (config, params, test_acc_mean, test_acc_std, sanity_test_acc_mean, sanity_test_acc_std, improvement_points); README.md Part B table -->

- **covertype** gains 11.31 points. The winner combines the two largest single-factor gains on covertype, depth and tanh, with batch 128 (the second-best batch size in the sweep).
- **connect4** gains 1.17 points.
- **adult** is unchanged: +0.01 is far below the noise, as the flat sweeps predicted. <!-- src: results/tuned_configs.csv improvement_points -->

**The tuned chess config got worse, and the reason is instructive.** The chess grid winner reached 100% validation accuracy on seed 1, but its seed-1 validation split has only 224 rows: one lucky split. <!-- src: results/tuning.csv chess confirm seed 1 val_acc 1.000000; 224 = round(0.1 × 2,237 training rows, results/dataset_stats.csv), src/main.cpp (llround) -->
- **Over three seeds,** its mean validation accuracy is 98.81%, *identical* to the sanity config's 98.81% (0.988095 for both), and its test accuracy is lower. <!-- src: results/tuned_configs.csv chess val_acc_mean 0.988095; sanity val mean 0.988095 computed from results/sweeps.csv (hidden_units=64, chess, 3 seeds) -->
- **The winner's curse.** When many configurations are compared on a small validation set, the best-looking one is partly selected for its noise; this result is consistent with that. The 5-fold CV confirms the result (98.18% tuned vs 98.97% sanity, Section 5.3).
- **Remedies.** A larger validation set, or averaging the validation score over several seeds before choosing, would avoid it.
- **Honest reporting.** The tuned chess config is reported as it is, since it was chosen without looking at the test set.

## 7. Execution time and memory

All CPU timings are single-threaded, on an Intel Core i7-14700K under WSL2 (Linux 6.18, glibc 2.43), compiled with g++ 15.2.0 at `-O3 -march=native`. <!-- src: results/gpu_machine_BLACK-OUT.txt (cpu, platform, g++ lines) -->
- **`train_ms`** covers all epochs, including the per-epoch validation pass that early stopping needs, but not loading.
- **`peak_rss_kb`** is the process's peak resident memory (VmHWM).

### 7.1 Scaling with rows and parameters

| experiment | rows | hidden units | parameters | ms per epoch | µs per row per epoch | peak RSS MB |
|---|---|---|---|---|---|---|
| rows | 10,000 | 64 | 3,975 | 4.2 | 0.42 | 14.7 |
| rows | 50,000 | 64 | 3,975 | 21.2 | 0.42 | 52.2 |
| rows | 200,000 | 64 | 3,975 | 88.0 | 0.44 | 205.0 |
| rows | 581,012 | 64 | 3,975 | 258.0 | 0.44 | 560.5 |
| parameters | 140,000 | 16 | 999 | 20.2 | 0.14 | 98.5 |
| parameters | 140,000 | 64 | 3,975 | 60.8 | 0.43 | 98.7 |
| parameters | 140,000 | 256 | 15,879 | 233.1 | 1.67 | 98.5 |
| parameters | 140,000 | 1024 | 63,495 | 930.7 | 6.65 | 98.6 |

<!-- src: report/evidence/derived.md section B (from results/scaling.csv, median of 3 reps; 25k, 100k, 400k and 32/128/512 units are in the file) -->

![](results/figures/scaling.png){width=88%}

*Figure 11. Training time and peak memory against the number of rows (top, log-log; the time panel has a dashed line of slope 1) and the number of parameters (bottom). Time follows the slope-1 line in the rows panel and rises steadily with the parameters; memory follows the rows but not the parameters.*

**Rows.** The row experiments train on all rows of the covertype subsamples, sanity architecture, exactly 10 epochs, no validation split. The cost per row is constant (0.42–0.44 µs per row per epoch), so time grows linearly in the number of rows, as the algorithm predicts (Section 2.8). <!-- src: report/evidence/derived.md section B; scripts/run_bench.py (10 epochs, val-frac 0) -->

**Parameters.** Over a 64× range in parameters, time per epoch grows by 46×. Per parameter, the small networks are slower; a likely reason is fixed per-call overhead that small layers cannot amortize. <!-- src: report/evidence/derived.md section B: 20.2 → 930.7 ms/epoch, 999 → 63,495 params -->

**Memory follows the data, not the model.** Peak memory is flat at 98.5–98.7 MB from 999 to 63,495 parameters. Even the largest network's weights, gradients and momentum buffers take only 761,940 bytes, about 0.76 MB (63,495 parameters × 3 arrays × 4 bytes). <!-- src: report/evidence/derived.md section B; arithmetic 63,495 × 12 bytes -->
- **Where it goes.** Memory grows with the rows (14.7 MB at 10k, 560.5 MB at 581k): the raw CSV table, the encoded matrix and the labels.
- **Why the row runs double it.** They pass the same file as test set, so the data is loaded and encoded twice. That gives about 1 KB per row in these runs (560.5 MB / 581,012 rows ≈ 1,011 bytes).

### 7.2 A denormal slowdown, found and not applied

**What was seen.** While estimating the sweep runtime, batch-1 training with momentum on the one-hot datasets turned out to be much slower per row than on covertype.
- **Likely cause.** With one-hot inputs, most weights get a zero gradient on any single example, so their momentum velocity decays geometrically (v ← 0.9 v) into the subnormal floating-point range, where x86 arithmetic is very slow. The test below is consistent with this: the slowdown needs momentum and disappears when subnormals are flushed to zero.
- **Test.** Batch 1, 2 epochs, median of 3. Enabling flush-to-zero / denormals-are-zero through a preloaded shim made training 8.73× faster on connect4 (2,188.8 → 250.7 ms) and 8.72× faster on adult (1,295.4 → 148.6 ms), with byte-identical weights. Without momentum the difference is 1.00× and 1.04×, also with byte-identical weights. <!-- src: report/evidence/denormal_ftz.txt -->

**Why it was not applied.** Flushing subnormals to zero is not guaranteed to give bit-identical results in general, and the bit-identical CPU baseline is what the GPU's exact mode (Section 9) is compared against. The finding is reported, and the batch-1 timings in the sweeps include it. It affects only time, never accuracy.

### 7.3 Memory compared with scikit-learn and the decision tree

| dataset | fnn tuned | dtree (best) | sklearn MLP | logistic regression | random forest |
|---|---|---|---|---|---|
| chess | 9.9 | 4.8 | 163.3 | 163.6 | 171.7 |
| connect4 | 52.0 | 23.8 | 354.2 | 354.0 | 586.9 |
| adult | 31.3 | 14.4 | 264.9 | 264.7 | 353.6 |
| covertype_200k | 97.9 | 129.7 | 535.6 | 536.2 | 1,147.2 |
| covertype | 273.4 | 361.3 | 1,024.3 | 1,018.7 | 2,286.1 |

<!-- src: report/evidence/derived.md section I (peak MB, from results/comparison_table.csv peak_rss_kb_mean; 5-fold CV means) -->

These are peak resident memory in MB, averaged over the 5 CV folds.
- **Not a like-for-like comparison.** The scikit-learn numbers are the *whole Python process*: the interpreter, NumPy, pandas and the encoded data, not only the model.
- **Within that caveat,** fnn's peak is 3.7–18.4× smaller than scikit-learn's MLP on the same data. The gap is largest on the small datasets, consistent with a fixed cost of the Python process (scikit-learn's peak is never below 163 MB, even on 3,196-row chess). <!-- src: report/evidence/derived.md section D, last column -->
- **Against the decision tree,** fnn uses more memory on the categorical datasets and less on covertype. A likely reason is that fnn stores dense one-hot floats where the tree stores integer category codes.


## 8. Comparison with other classifiers

### 8.1 Setup

**Common protocol.** All classifiers use the same 5 stratified folds of each dataset on the same machine, and the table gives the mean ± standard deviation over the folds.
- **fnn** is run with the sanity and the tuned configuration (Section 5.3).
- **Decision tree, from the previous project, not re-run.** Its results (`results/dtree_compare.csv`) were copied from that project, unmodified since its commit `adb5223`; the provenance is recorded in `results/dtree_source.txt`. <!-- src: results/dtree_source.txt -->
  - **"dtree (best)"** is the attribute selection measure (information gain, gain ratio or Gini) with the best mean CV accuracy per dataset. *That choice was made on the test folds, so it is slightly optimistic.*
  - **"dtree (val-tuned)"** chooses measure and depth on a validation split, like every other model here.
- **New scikit-learn runs.** scikit-learn's `MLPClassifier` uses each dataset's tuned fnn architecture and training settings. `LogisticRegression` is a network with no hidden layer. Both use fnn's encoding, fitted inside each training fold.
- **Copied scikit-learn runs.** Naive Bayes, k-NN (k = 5), random forest (100 trees) and scikit-learn's decision tree (Gini) come from the previous project, run on the same folds.
- **Threads and timeouts.** All runs are single-threaded, and no run hit the 15-minute timeout.

### 8.2 Accuracy

| classifier | mushroom | chess | connect4 | adult |
|---|---|---|---|---|
| fnn (sanity) | **100.00** | 98.97 | 83.48 | 85.72 |
| fnn (tuned) | **100.00** | 98.18 | 83.97 | 85.81 |
| dtree (best) | **100.00** | 99.56 | 78.16 | 81.68 |
| dtree val-tuned | **100.00** | 99.44 | 78.03 | **85.98** |
| sklearn MLP | 99.86 | 98.59 | **84.17** | 85.69 |
| logistic regression | **100.00** | 96.46 | 75.71 | 85.23 |
| naive Bayes | 95.27 | 87.70 | 72.15 | 82.71 |
| k-NN (k = 5) | **100.00** | 93.34 | 72.94 | 83.48 |
| random forest | **100.00** | 99.22 | 83.00 | 85.40 |
| sklearn tree, Gini | **100.00** | **99.59** | 76.25 | 81.43 |

<!-- src: results/comparison_table.csv test_acc_mean (×100) -->

| classifier | covertype_50k | covertype_200k | covertype |
|---|---|---|---|
| fnn (sanity) | 77.64 | 80.82 | 81.87 |
| fnn (tuned) | 86.15 | 92.08 | 95.07 |
| dtree (best) | 82.60 | 90.36 | 94.36 |
| dtree val-tuned | 82.14 | 90.35 | 94.35 |
| sklearn MLP | 86.85 | 92.71 | 95.25 |
| logistic regression | 72.47 | 72.33 | 72.47 |
| naive Bayes | 65.72 | 65.44 | 65.44 |
| k-NN (k = 5) | 83.17 | 89.24 | 92.89 |
| random forest | **87.59** | **92.77** | **95.53** |
| sklearn tree, Gini | 82.11 | 89.84 | 93.87 |

<!-- src: results/comparison_table.csv test_acc_mean (×100); standard deviations in results/comparison_table.md -->

![](results/figures/compare_accuracy.png){width=88%}

*Figure 12. 5-fold CV test accuracy of every classifier, one panel per dataset (blue: this project, orange: the decision tree, gray: scikit-learn). The x-axes start at different values per dataset; compare bar lengths within a panel.*

### 8.3 Time

| dataset | fnn sanity | fnn tuned | dtree best | sk MLP | LogReg | k-NN fit / predict | RF |
|---|---|---|---|---|---|---|---|
| chess | 43.7 ms | 237.9 ms | 0.8 ms | 863.6 ms | 5.1 ms | 20.0 / 14.8 ms | 118.0 ms |
| connect4 | 1.18 s | 22.36 s | 59.0 ms | 19.93 s | 1.60 s | 0.18 / 3.45 s | 3.38 s |
| adult | 264.6 ms | 5.68 s | 75.3 ms | 2.08 s | 112.3 ms | 57.3 / 1,608.0 ms | 2.45 s |
| covertype_200k | 1.87 s | 37.51 s | 992.5 ms | 31.98 s | 3.47 s | 0.17 / 17.90 s | 14.47 s |
| covertype | 4.64 s | 132.50 s | 2.15 s | 96.61 s | 9.96 s | 0.52 / 149.55 s | 39.94 s |

<!-- src: results/comparison_table.csv fit_ms_mean (and predict_ms_mean for k-NN); 5-fold means -->

### 8.4 Discussion

**Where the hidden layer helps.** Logistic regression is the same model as fnn without a hidden layer: a softmax over a linear function of the inputs. The difference between the two is what the hidden layer adds:

| dataset | fnn tuned | logistic regression | difference (points) |
|---|---|---|---|
| mushroom | 100.00 | 100.00 | +0.00 |
| chess | 98.18 | 96.46 | +1.72 |
| connect4 | 83.97 | 75.71 | +8.26 |
| adult | 85.81 | 85.23 | +0.58 |
| covertype_50k | 86.15 | 72.47 | +13.68 |
| covertype_200k | 92.08 | 72.33 | +19.74 |
| covertype | 95.07 | 72.47 | +22.60 |

<!-- src: report/evidence/derived.md section D -->

- **covertype and connect4.** The hidden layer gains 8–23 points. This is consistent with these classes depending on interactions between attributes (plausibly elevation together with soil type and wilderness area; the arrangement of pieces on the board), which a linear model cannot represent.
- **adult and mushroom.** A hidden layer adds little. The mushroom dataset is linearly separable in its one-hot encoding (logistic regression reaches 100%). On adult a linear model is nearly as good as the network (85.23% vs 85.81%), which matches the flat hidden-unit sweep (Section 6.2).
- **More data, larger gain.** On covertype the gain grows with the amount of data (+13.68 at 50k rows, +22.60 at 581k). Logistic regression stays at 72% regardless, while the network keeps improving with more rows. <!-- src: report/evidence/derived.md section D -->

**FNN against trees and forests.**
- **connect4.** The tuned network is comparable to scikit-learn's MLP and to the random forest (83.97, 84.17, 83.00) and clearly above every single tree. Its macro-F1 (0.6785) is the highest of all classifiers, which suggests it handles the rare draw class better than the forest (0.6303). The forest's per-class scores were not recorded, so this is not confirmed; fnn's own draw-class F1 is 0.3941 (Section 5.3). <!-- src: results/comparison_table.md connect4 rows; report/evidence/per_class.txt -->
- **covertype.** The tuned network beats both single trees (95.07 vs 94.36 and 93.87). It is slightly below the random forest (95.53) and comparable to scikit-learn's MLP (95.25).
- **chess.** The trees are higher (99.56–99.59 vs 98.97 for fnn's sanity config), but the gap to the sanity config is within about two standard deviations (± 0.32–0.42), so they are comparable; the tuned fnn (98.18 ± 1.08) is lower. One plausible reason trees do well here is that a chess endgame label may be decided by a few attribute tests, which a tree represents directly; this was not tested.
- **adult.** The validation-tuned tree, both fnn configs, scikit-learn's MLP and the random forest span only 85.40–85.98%, about two standard deviations: comparable.

**Cost and benefit of tuning.** Tuning made the covertype network 13.20 points more accurate in CV but 28.6× slower to train (132.50 s vs 4.64 s per fold). On connect4 it bought 0.49 points for a 19× longer training, on adult 0.09 points for 22×, and on chess it lost 0.79 points. <!-- src: report/evidence/derived.md section A (train s and test acc, sanity vs tuned); ratios are quotients of those columns -->
- **Against the tree.** The decision tree trains 38–488× faster than the tuned network on every dataset. Its validation-tuned version is *more* accurate on chess (+1.26 points) and adult (+0.17), equal on mushroom, and less accurate on connect4 (−5.94), covertype_50k (−4.01), covertype_200k (−1.73) and full covertype (−0.72). <!-- src: report/evidence/derived.md section D, "fnn tuned fit time / dtree (best) fit time"; results/comparison_table.csv test_acc_mean, dtree_tuned vs fnn_tuned -->
- **Recommendation.** When training time matters, a tree is the better tool on the categorical datasets. In these experiments the network paid off on covertype, the dataset with the most rows and continuous attributes.

**fnn against scikit-learn's MLP.**
- **Small architectures.** fnn trains the 1×64 sanity network 4.3–7.2× faster per epoch (Section 5.2).
- **Wide layers.** For the tuned 3×128 tanh network on full covertype, scikit-learn is faster: 96.61 s vs 132.50 s per CV fold. With both trained for exactly 3 epochs on the same 406,708 rows, scikit-learn takes 1,638.6 ms per epoch and fnn 2,108.6 ms, 1.29× more. tanh accounts for part of this: the same fnn network with ReLU takes 1,783.5 ms (tanh costs 18% more). A likely further reason is that scikit-learn's matrix products come from OpenBLAS, which is tuned for these shapes. <!-- src: results/comparison_table.csv covertype fit_ms_mean (sk_mlp, fnn_tuned); report/evidence/epoch_time_fnn_vs_sklearn.txt (median of 3) -->
- **Where the time goes.** Section 9.7's CPU kernel breakdown is consistent with this: the backpropagation product `matmul_a_bt` takes 46.7% of fnn's CPU epoch at these shapes. <!-- src: report/evidence/derived.md section G, "CPU: matmul_a_bt" line -->

## 9. CUDA implementation (extra credit)

### 9.1 Design

`fnn_cuda` is the same program as `fnn` with one file swapped. `src/matrix_cuda.cu` implements the `mat::` interface (Section 3.2) with hand-written CUDA kernels and device memory. No cuBLAS or cuDNN is used. Loading, encoding, initialization, the shuffle, early stopping and output are the same compiled C++ code as in `fnn`. The GPU therefore starts from the same weights and sees the same batches in the same order.

**What stays on the GPU.**
- **Data.** The encoded training, validation and test data are uploaded once. Weights, gradients, momentum buffers and the early-stopping snapshot never leave the device.
- **Per epoch,** only the shuffled row order is uploaded (4 bytes per row).
- **Per mini-batch,** nothing crosses the bus: the batch is gathered on the device from that order.
- **Evaluation.** Validation loss and accuracy and the test predictions are computed on the device. Only scalars (one loss sum and one correct-count per 1,024-row chunk) and the final predictions are copied back. <!-- src: GPU_DESIGN.md, "What crosses the bus" -->

**Kernels.**

| operation | kernel and launch |
|---|---|
| forward product A·B, gradient Xᵀ·D, backprop A·Bᵀ | one shared-memory tiled GEMM kernel; 16×16 threads per 64×64 output tile |
| bias add, activations and derivatives, output error, L2, SGD/momentum, gather, targets | one element per thread, grid-stride loop, 256 threads per block |
| softmax, argmax | one row per thread, row processed in the CPU's order |
| bias gradient (column sums) | one column per thread, rows in ascending order |
| loss sums, correct counts | exact: one thread, sequential; fast: shared-memory tree reduction + atomicAdd |

<!-- src: GPU_DESIGN.md, "Kernels and launch configurations" -->

**The tiled GEMM.** A single kernel computes all three products. Strides describe A·B, Xᵀ·D and A·Bᵀ without transposing anything in memory.
- **Tile layout.** A block of 16 × 16 threads owns a 64 × 64 tile of the output, and each thread owns a 4 × 4 register tile.
- **Staging.** The reduction runs in chunks of 16. For each chunk the block stages a 64 × 16 slice of each operand in shared memory, with loads mapped so that consecutive threads read consecutive addresses.
- **Order.** Every output is accumulated over the reduction index in ascending order, starting from 0, and the padding of the last chunk is never added. That makes exact mode possible. <!-- src: GPU_DESIGN.md, "Tiling strategy"; src/gemm_kernel.cuh -->

### 9.2 Machine

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, compute capability 8.9, 46 SMs, 2,610 MHz, 12,282 MB |
| theoretical FP32 peak | 30,735 GFLOP/s (2 FLOP × 128 cores per SM × 46 SMs × 2,610 MHz; cores per SM from `src/matrix_cuda.cu`) |
| driver, toolkit | 610.88; nvcc 12.4 (host compiler g++-13; C++ parts g++ 15.2.0) |
| CPU baseline | Intel Core i7-14700K, **one thread** (`fnn` is single-threaded), 16 GB RAM, WSL2 |

<!-- src: results/gpu_machine_BLACK-OUT.txt (gpu, nvidia-smi, nvcc, g++, cpu, memory lines); README.md GPU build section (g++-13) -->

**The CPU baseline is single-threaded.** All speedups below compare the GPU with one CPU core. The CPU has 28 logical CPUs, so a multithreaded CPU implementation would narrow every GPU advantage reported here. <!-- src: results/gpu_machine_BLACK-OUT.txt "28 logical CPUs" -->

### 9.3 Exact mode: bit-identical to the CPU

**Goal.** `--exact` makes every kernel perform the same sequence of IEEE operations as the CPU, so that the trained weights are byte-identical. Three things make this possible.

1. **A written-down CPU contract.** The CPU code has no compiler-chosen FMAs (Section 3.5): every output of every operation is a fixed sequence of roundings. Matrix products are a chain of fused multiply-adds in ascending order, except A·Bᵀ, which rounds each product separately. The SGD update is `fma(−lr, g, w)`, and so on. <!-- src: src/matrix.h; GPU_DESIGN.md contract table -->
2. **The GPU follows it literally.** Kernels use `__fmaf_rn` exactly where the CPU uses `std::fma`, and `__fmul_rn`/`__fadd_rn`/`__fdiv_rn` elsewhere. Reductions that the CPU does sequentially are sequential on the GPU too. The CUDA file is compiled with `-fmad=false -ftz=false -prec-div=true`, so nvcc cannot fuse operations, flush subnormals or approximate division on its own.
3. **exp and tanh are the same function on both sides.** CUDA's own `expf` and `tanhf` (accurate to 2 ulp) differ from glibc's on a large share of inputs, so a kernel calling them can never match the CPU. `src/fmath.h` therefore ports glibc 2.43's `expf` (the variant glibc dispatches to on x86-64 with FMA) and `tanhf` (the correctly rounded CORE-MATH version) as functions usable on host and device. Every fused multiply-add is written out explicitly, and both builds use these functions.

**Exhaustive verification.** The ports were checked on all 2³² = 4,294,967,296 float inputs:

| comparison | inputs differing | max difference |
|---|---|---|
| fmath `expf` (host) vs glibc `expf` | 0 | 0 ulp |
| fmath `tanhf` (host) vs glibc `tanhf` | 0 | 0 ulp |
| fmath `expf`, device vs host | 0 | 0 ulp |
| fmath `tanhf`, device vs host | 0 | 0 ulp |
| CUDA `expf` vs host fmath (used by fast mode) | 159,897,096 (3.72%) | 2 ulp |
| CUDA `tanhf` vs host fmath (used by fast mode) | 39,501,004 (0.92%) | 2 ulp |

<!-- src: report/evidence/test_fmath.txt (rows 1-2); report/evidence/test_cuda.txt FMATH_CUDA lines (rows 3-6); percentages = differing / 4,294,967,296 -->

**An instructive detail.** The first port of `expf` rounded the product InvLn2N·x before using it. It differs from libm on exactly 2 of the 4.3 billion inputs (first at 0x1.04845ep+5). Fusing that product into both of its uses, as GCC evidently did when compiling glibc, makes all inputs agree; only the exhaustive comparison revealed it. <!-- src: report/evidence/expf_first_port.txt (report/expf_first_port.cpp rebuilds the first variant) -->

**Not covered.** The loss values use `log` in double precision. They never enter the weights; they are only printed and used for early stopping. They could therefore differ in the last bits, and the exactness tests use a fixed number of epochs.

**Fast mode (the default)** uses CUDA's `expf`/`tanhf`, a fused multiply-add in A·Bᵀ, and parallel tree reductions for the loss sums. Its tolerance is:
- **After one update step:** ≤ 10⁻⁶ in the weights.
- **After training:** ≤ 1 point of test accuracy. <!-- src: GPU_DESIGN.md, Fast mode; tests/test_cuda.py (tolerances) -->

### 9.4 GPU tests

`make test-cuda` runs on the RTX 4070 with the following results:

| test | result |
|---|---|
| fmath on the device vs host, all 2³² inputs | PASS (identical) |
| textbook Example 9.1, `--exact` and fast | PASS; same table as Section 4.1 |
| NumPy exact-match check, `--exact` | PASS; max differences 1.791e-07, 8.345e-07, 6.006e-08 (the CPU's own values) |
| NumPy exact-match check, fast | PASS; 2.433e-07, 7.127e-07, 6.006e-08 |
| CPU vs GPU `--exact`, tuned configs, 5 epochs: mushroom, adult, connect4, covertype_50k | weights and predictions **byte-identical** on all four |
| CPU vs GPU fast, same runs | max \|Δw\| 1.79e-07, 6e-08, 0.00638, 1.78e-07; test accuracy difference +0.00 on all four |
| fast mode, one full-batch update | max \|Δw\| 1.5e-08 ≤ 10⁻⁶: PASS |
| compute-sanitizer memcheck | SKIP: cannot attach under WSL2 (needs the Windows debugger interface enabled) |

<!-- src: report/evidence/test_cuda.txt, "GPU RESULTS" block -->

- **The four exact configurations** cover ReLU, tanh, softmax, sigmoid output, momentum and L2; the textbook and NumPy checks add sigmoid hidden units, case updating and full-batch training. Every operation type of the network was exercised in exact mode at least once, which is strong evidence, but not proof, that it is bit-exact in general.
- **Fast mode's connect4 drift.** In fast mode, connect4's 3×256 network drifts furthest from the CPU (6.4 × 10⁻³ after 5 epochs), plausibly because small rounding differences compound through three wide layers. Test accuracy is still unchanged.
- **Memory checking** could not run under WSL2. It ran on the Jetson under `sudo` and found 0 errors in both modes on a small network (Section 9.8). <!-- src: report/evidence/test_cuda.txt (connect4 fast max |dw| 0.00638); results/tuned_configs.csv (configs); results/lab_memcheck_sudo_ubuntu.log -->

### 9.5 End-to-end results on the RTX 4070

**Protocol.** Each dataset's tuned configuration is trained for exactly 10 epochs without early stopping, so that CPU and GPU do the same work. Times are the median of 3 repetitions. <!-- src: scripts/run_gpu_bench.py (e2e: 10 epochs, patience 0, 3 reps) -->

| dataset | CPU train ms | GPU train ms | GPU + init + upload ms | speedup (train) | speedup (incl.) | GPU exact ms |
|---|---|---|---|---|---|---|
| mushroom | 24 | 163 | 320 | 0.15 | 0.07 | 174 |
| chess | 163 | 387 | 534 | 0.42 | 0.31 | 402 |
| connect4 | 5,869 | 1,154 | 1,313 | 5.08 | 4.47 | 1,237 |
| adult | 525 | 320 | 468 | 1.64 | 1.12 | 340 |
| covertype_50k | 1,704 | 644 | 799 | 2.65 | 2.13 | 675 |
| covertype_200k | 5,294 | 2,559 | 2,714 | 2.07 | 1.95 | 2,711 |
| covertype | 19,825 | 7,339 | 7,509 | 2.70 | 2.64 | 7,939 |

<!-- src: report/evidence/derived.md section E (from results/gpu_BLACK-OUT.csv, run=full, median of 3) -->

| dataset | test % CPU | test % GPU fast | test % GPU exact |
|---|---|---|---|
| mushroom | 100.00 | 100.00 | 100.00 |
| chess | 97.91 | 98.33 | 97.91 |
| connect4 | 79.03 | 78.86 | 79.03 |
| adult | 85.69 | 85.69 | 85.69 |
| covertype_50k | 77.19 | 77.19 | 77.19 |
| covertype_200k | 85.23 | 85.23 | 85.23 |
| covertype | 90.82 | 90.81 | 90.82 |

<!-- src: report/evidence/derived.md section E (from results/gpu_BLACK-OUT.csv, run=full, median of 3) -->

- **Small, narrow problems are slower on the GPU.** mushroom (1×64, batch 32) and chess (2×128, batch 8) run only small matrix products, each costing a kernel launch; the batch × width sweep below supports launch overhead as the cause.
- **Wider networks with larger batches win.** connect4's 3×256 network gains 5.08×, and covertype 2.07–2.70×.
- **Fixed costs.** CUDA context creation adds a fixed cost: median 148.4 ms over all 42 GPU runs. That matters for the small datasets and not for full covertype (2.70× vs 2.64×). <!-- src: report/evidence/derived.md section E, "GPU init_ms over all 42 GPU runs" -->
- **Exact mode is nearly free:** 3.8–8.2% slower than fast mode. <!-- src: report/evidence/derived.md section E, exact/fast column (1.038–1.082) -->
- **Accuracy.** Exact mode reproduces the CPU's test accuracy on every dataset. Fast mode differs on chess and connect4, as expected of a mode that is not bit-exact.
- **GPU memory.** Peak device memory is modest: 132.0 MB for full covertype. The CUDA runtime adds about 100 MB of host memory (e.g. 274.6 → 376.7 MB peak RSS on full covertype). <!-- src: report/evidence/derived.md section E, GPU peak MB, CPU/GPU peak RSS MB -->

### 9.6 Where the GPU wins: batch size × layer width

The sweep below measures milliseconds per epoch on covertype_200k with one hidden layer, 3 epochs, median of 3. Each cell is CPU / GPU (speedup): <!-- src: scripts/run_gpu_bench.py (sweep: 3 epochs, 3 reps) -->

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 22 / 1,648 (0.01×) | 20 / 441 (0.04×) | 19 / 125 (0.15×) | 18 / 60 (0.31×) | 19 / 45 (0.41×) |
| 64 | 69 / 1,739 (0.04×) | 58 / 455 (0.13×) | 56 / 132 (0.43×) | 59 / 62 (0.96×) | 59 / 46 (1.30×) |
| 256 | 260 / 1,832 (0.14×) | 226 / 483 (0.47×) | 229 / 156 (1.47×) | 232 / 67 (3.48×) | 267 / 50 (5.31×) |
| 1024 | 1,149 / 3,058 (0.38×) | 939 / 800 (1.17×) | 991 / 248 (4.00×) | 1,069 / 95 (11.21×) | 1,571 / 64 (24.63×) |

<!-- src: report/evidence/derived.md section F (from results/gpu_sweep_BLACK-OUT.csv) -->

![](results/figures/gpu_sweep_batch.png){width=100%}

*Figure 13. Milliseconds per epoch vs batch size, CPU (dashed) and GPU (solid), one panel per hidden width, for the RTX 4070 and i7-14700K (blue) and the Jetson (orange, Section 9.8). Look where the two lines of one color cross: the crossover moves to smaller batches as the layer gets wider, and it lies at smaller batches on the Jetson.*

**On the RTX 4070 at batch 8, the GPU's time hardly depends on the width** (1,648–1,832 ms per epoch for 16–256 units). This is consistent with the time being dominated by about 17,500 steps per epoch (140,000 rows / 8) times about 20 kernel launches per step, not by arithmetic. <!-- src: GPU_DESIGN.md, "Why small batches cannot use the GPU well"; results/dataset_stats.csv covertype_200k train_rows 140000 -->
- **Likely reason.** At batch 8 each kernel has only a few hundred to a few thousand numbers to process, too few to occupy the 46 multiprocessors, while the CPU runs the same small loops with no launch cost.
- **Batch and width both multiply the work per kernel.** The GPU wins once their product is large enough: at batch 2048 with 64 units (batch 512 is break-even, 0.96×), from batch 128 with 256 units, and from batch 32 with 1,024 units. With batch 2048 and 1,024 units it is 24.63× faster.
- **The CPU is nearly flat in batch size up to 512.** Its time per epoch then depends mostly on the width; at 1,024 units and batch 2048 it rises (939 ms at batch 32 to 1,571 ms at 2048).

### 9.7 Kernel breakdown and GEMM efficiency

One epoch of the tuned covertype configuration (3×128 tanh, batch 128) was timed per operation. On the GPU, cudaEvents around each operation measure its execution time; on the CPU, wall time. <!-- src: results/tuned_configs.csv covertype_200k; scripts/run_gpu_bench.py kernels() -->

| operation | CPU ms | GPU ms | GPU GFLOP/s |
|---|---|---|---|
| forward product (`matmul`) | 118.8 | 65.6 | 173.15 |
| gradient product (`matmul_at_b`) | 128.1 | 77.8 | 146.07 |
| backprop product (`matmul_a_bt`) | 336.9 | 43.2 | 218.17 |
| activation forward (tanh) | 116.1 | 10.4 | |
| activation backward | 3.8 | 10.2 | |
| bias add | 2.7 | 14.4 | |
| bias gradient (column sums) | 2.8 | 28.7 | |
| SGD update | 5.8 | 29.1 | |
| gather, targets, softmax, output error | 7.0 | 19.8 | |
| **whole epoch (untimed run)** | **723.6** | **288.6** | |

<!-- src: report/evidence/derived.md section G (from results/gpu_kernels_BLACK-OUT.csv); the "gather, targets, softmax, output error" row sums those four rows (CPU 4.6+0.2+2.1+0.1, GPU 8.1+3.6+4.6+3.5) -->

![](results/figures/gpu_kernels.png){width=100%}

*Figure 14. Left: time per operation in one epoch, CPU vs GPU, on both machines (log scale; blue: desktop, orange: Jetson, Section 9.8). Right: GFLOP/s of fnn's tiled GEMM vs cuBLAS SGEMM on both GPUs, at the network's shapes and on large square matrices, with each GPU's FP32 peak as a dotted line.*

- **The three GEMMs** take 62.3% of the GPU's operation time and run at 146–218 GFLOP/s, under 1% of the 30.7 TFLOP/s peak. At these shapes each call lasts about 9–16 µs, consistent with being limited by latency rather than arithmetic. <!-- src: report/evidence/derived.md section G (GEMM micro-benchmark, fnn_tiled at the network shapes: 0.00944–0.01593 ms) -->
- **Small element-wise kernels cost as much as a GEMM.** The bias gradient (one thread per column) and the SGD update (8 launches per step: weights and biases of 4 layers) take 28.7 and 29.1 ms, comparable to the backprop matrix product (43.2 ms). These would be the first targets for kernel fusion or CUDA graphs.
- **On the CPU,** the unfused A·Bᵀ product alone is 46.7% of the epoch.

**GEMM against cuBLAS** (`bench/gemm_bench`; cuBLAS is used only in this micro-benchmark, never in `fnn_cuda`):

| shape | fnn tiled GFLOP/s (% of peak) | cuBLAS GFLOP/s (% of peak) |
|---|---|---|
| 128×54 · 54×128 (first layer, batch 128) | 187.5 (0.6%) | 160.7 (0.5%) |
| 128×128 · 128×128 (hidden layer, batch 128) | 263.2 (0.9%) | 602.9 (2.0%) |
| 128×128 · 128×7 (output layer) | 14.5 (0.0%) | 21.0 (0.1%) |
| 1024³ | 6,134.1 (20.0%) | 16,080.5 (52.3%) |
| 4096³ | 6,966.1 (22.7%) | 22,807.7 (74.2%) |

<!-- src: report/evidence/derived.md section G, GEMM micro-benchmark (fwd_in, fwd_hid, fwd_out, square_1024, square_4096 rows) -->

- **At the network's own shapes, both are latency-bound.** cuBLAS is at most 2.5× faster (2.53× on the 128×128 gradient shape in the CSV), and on the first layer it is slower.
- **On large matrices,** cuBLAS reaches 74.2% of peak against 22.7% for the simple 4×4 register tile. Closing that gap would likely take double-buffered shared memory, vectorized loads, larger register tiles and tensor cores. It would probably change training time little here, because the products are small. <!-- src: report/evidence/derived.md section G, GEMM micro-benchmark -->

### 9.8 Jetson Orin Nano Super

The final GPU runs were made on one of the department's Jetson boards (lab label CAD03) on December 3, 2026, following `LAB_RUN.md`. The board has no internet access: the code arrived as a git bundle and the data as a tarball of the processed CSVs. Everything was built on the board, and the tests and benchmarks need only the Python standard library. The quick benchmark took 2 min 5 s and the full one 24 min 25 s. <!-- src: results/lab_bench_quick_ubuntu.log, results/lab_bench_full_ubuntu.log (last lines); results/lab_machine_ubuntu.txt (date) -->

**Machine.**

| | |
|---|---|
| board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super; hostname `ubuntu` |
| power mode | MAXN_SUPER (mode 2), left as found |
| GPU | Orin (integrated), compute capability 8.7, 8 SMs, 1,020 MHz, 7,607 MB shared with the CPU |
| theoretical FP32 peak | 2,089 GFLOP/s (2 FLOP × 128 cores per SM × 8 SMs × 1,020 MHz), 14.7× below the RTX 4070's |
| CPU baseline | 6 ARMv8 cores at 1,728 MHz throughout the session, **one thread** used; 7.4 GiB RAM (MemTotal 7,789,948 kB) |
| software | L4T R36.5, Ubuntu 22.04, kernel 5.15.185-tegra, glibc 2.35, nvcc 12.6 (V12.6.68), driver 540.5.0, g++ 11.4.0, Python 3.10.12 |

<!-- src: results/lab_machine_ubuntu.txt (board model, nv_tegra_release "R36 (release), REVISION: 5.0", nvpmodel "MAXN_SUPER 2", uname, free -h, Python); results/gpu_machine_ubuntu.txt (gpu line, platform "glibc2.35", nvcc, nvidia-smi driver, g++ "11.4.0-1ubuntu1~22.04.3", MemTotal); report/evidence/derived.md section J (peak ratio 14.7) and section K (CPU clocks seen: 1728 MHz) -->

**The board differed from the plan.** `LAB_RUN.md` had been written for Ubuntu 24.04, CUDA 13.2, g++ 13.3, glibc 2.39 and a 25 W power mode. The board ran the older software above in the MAXN_SUPER mode, which was not changed. No source changes were needed: the binaries built on the board pass the tests below.

**What is different about the Jetson.**
- **Shared memory.** CPU and GPU use the same physical RAM (`integrated=1`). "Uploading" the data is a memory-to-memory copy, and host and device allocations come out of the same 7,607 MB. <!-- src: results/gpu_machine_ubuntu.txt gpu line (integrated=1, mem_mb=7607); GPU_DESIGN.md, "What crosses the bus" -->
- **Smaller GPU, slower CPU.** 8 SMs at 1,020 MHz against 46 at 2,610 MHz, and an ARM core at 1,728 MHz against the desktop's i7-14700K.
- **A different libm.** glibc 2.35's `expf` and `tanhf` are not the functions `fmath.h` ports, so the host-vs-libm check differs (below). `fnn` uses `fmath.h` on every machine, so this changes nothing in the results.

**Correctness.**

| test | result on the Jetson |
|---|---|
| `make test-offline` (CPU: `fnn`, `fnn_debug` with ASan/UBSan, `fnn_f64`) | 29 checks, 0 failures, 0 sanitizer reports |
| fmath `expf` (host) vs glibc 2.35 `expf` | 2 inputs differ (first at 0x1.04845ep+5), max 1 ulp; informational |
| fmath `tanhf` (host) vs glibc 2.35 `tanhf` | 118,658,824 inputs differ (2.76%), max 2 ulp; informational |
| `make test-cuda` | 14 of 16 PASS; the 2 FAILs are the memcheck rows (below) |
| fmath on the device vs host, all 2³² inputs | identical (0 differ) for `expf` and `tanhf` |
| CPU vs GPU `--exact`, tuned configs, 5 epochs: mushroom, adult, connect4, covertype_50k | weights and predictions **byte-identical** on all four |
| CPU vs GPU fast, same runs | max \|Δw\| 1.79e-07, 6e-08, 0.00638, 1.78e-07; test accuracy difference +0.00 on all four |
| compute-sanitizer memcheck under `sudo`, blobs3, fast and `--exact` | ERROR SUMMARY: 0 errors in both |

<!-- src: results/lab_test_ubuntu.log (FMATH lines, RESULTS block); results/lab_test_cuda_ubuntu.log ([1] FMATH_CUDA lines, GPU RESULTS block); results/gpu_exactness_ubuntu.csv; results/lab_memcheck_sudo_ubuntu.log; 118,658,824 / 4,294,967,296 = 2.76% -->

- **Same numbers as on x86.** Every value that `make test` prints on both machines for the textbook example, the 60-network gradient check (maximum relative error 1.258×10⁻⁸), XOR, the small datasets and the encoder is identical. The fast-mode drifts in the table, and the number of weights that differ in each fast run, equal the RTX 4070's exactly. All 21 test accuracies of the end-to-end benchmark (7 datasets × CPU, fast, exact) equal the desktop's to the six digits recorded. <!-- src: results/lab_test_ubuntu.log vs report/evidence/make_test.txt (diff: only the FMATH lines, the python path and the [e] NumPy lines differ); results/gpu_exactness_ubuntu.csv vs results/gpu_exactness_BLACK-OUT.csv (max_abs_weight_diff, weights_differing); results/gpu_ubuntu.csv vs results/gpu_BLACK-OUT.csv (test_acc, run=full) -->
- **The exception is the NumPy cross-check.** Its maximum differences changed, for example from 8.345×10⁻⁷ to 1.312×10⁻⁶ for the sigmoid network, still far inside the 10⁻⁵ tolerance. The NumPy reference computes its products with `@` through the host's BLAS, and the Jetson ran a different NumPy build (the system Python 3.10), so the change plausibly comes from NumPy's summation order rather than from `fnn`; the two were not separated. On the Jetson, `fnn_cuda --exact` prints the same NumPy differences as the Jetson's CPU. <!-- src: results/lab_test_ubuntu.log and report/evidence/make_test.txt, [e] blocks and RESULTS rows; scripts/reference_numpy.py (@ products); results/lab_test_cuda_ubuntu.log ("NumPy exact-match --exact" row) -->
- **glibc 2.35's `expf`** differs from the port on 2 inputs, first at 0x1.04845ep+5: the same count and the same first input as the first, unfused port of Section 9.3. This is consistent with this glibc build rounding InvLn2N·x before using it, which was not checked further. Its `tanhf` is not the correctly rounded CORE-MATH version.
- **Memory checking.** Run as a normal user, compute-sanitizer refused to attach ("Error: GPU debugging features are disabled") and printed one error of its own; `fnn_cuda` itself ran normally and printed its SUMMARY. `tests/test_cuda.py` recognizes only the WSL2 form of this refusal as a SKIP, so it reported these two rows as FAIL. Rerun with `sudo` on blobs3 (one hidden layer of 8 units, batch 16, 2 epochs, fast and `--exact`), memcheck reported 0 errors in both modes. This is the only device memory check of the kernels in this project. It covers one small network without a validation split, not the tuned configurations. <!-- src: results/lab_test_cuda_ubuntu.log [5]; results/lab_memcheck_sudo_ubuntu.log (layers 2 8 3, val 0, 2 epochs; batch 16 inferred by replaying the run's printed losses); tests/test_cuda.py (SKIP patterns) -->

**End-to-end CPU vs GPU.** The protocol is that of Section 9.5 (tuned configuration, 10 epochs, no early stopping, median of 3). Both machines side by side, training time only, GPU in fast mode:

| dataset | i7 CPU ms | RTX 4070 ms | speedup | Jetson CPU ms | Orin GPU ms | speedup | CPU: Jetson / desktop | GPU: Jetson / desktop |
|---|---|---|---|---|---|---|---|---|
| mushroom | 24 | 163 | 0.15 | 176 | 224 | 0.79 | 7.36 | 1.37 |
| chess | 163 | 387 | 0.42 | 364 | 570 | 0.64 | 2.23 | 1.47 |
| connect4 | 5,869 | 1,154 | 5.08 | 42,655 | 2,696 | **15.82** | 7.27 | 2.34 |
| adult | 525 | 320 | 1.64 | 3,643 | 623 | 5.85 | 6.94 | 1.95 |
| covertype_50k | 1,704 | 644 | 2.65 | 8,189 | 1,244 | 6.58 | 4.80 | 1.93 |
| covertype_200k | 5,294 | 2,559 | 2.07 | 32,845 | 4,965 | 6.61 | 6.20 | 1.94 |
| covertype | 19,825 | 7,339 | 2.70 | 95,286 | 14,420 | 6.61 | 4.81 | 1.96 |

<!-- src: report/evidence/derived.md section J (from results/gpu_BLACK-OUT.csv and results/gpu_ubuntu.csv, run=full, median of 3) -->

The rest of the Jetson's end-to-end results:

| dataset | GPU + init + upload ms | speedup (incl.) | GPU exact ms | exact / fast |
|---|---|---|---|---|
| mushroom | 283 | 0.62 | 240 | 1.071 |
| chess | 627 | 0.58 | 596 | 1.046 |
| connect4 | 2,764 | 15.43 | 3,244 | 1.203 |
| adult | 687 | 5.30 | 676 | 1.085 |
| covertype_50k | 1,307 | 6.26 | 1,619 | 1.302 |
| covertype_200k | 5,035 | 6.52 | 6,474 | 1.304 |
| covertype | 14,507 | 6.57 | 18,818 | 1.305 |

<!-- src: report/evidence/derived.md section E, ubuntu (from results/gpu_ubuntu.csv, run=full, median of 3) -->

![](results/figures/gpu_speedup.png){width=95%}

*Figure 15. GPU speedup over the same machine's single CPU core, per dataset (log scale), for the RTX 4070 (blue) and the Jetson (orange). Left: training time only; right: including CUDA initialization and the data upload. Compare the two bars of each dataset: the Jetson's GPU gains more over its CPU on every dataset.*

- **The GPU wins on the same five datasets as on the desktop,** and by more: 5.85–15.82× instead of 1.64–5.08×. mushroom and chess stay slower on the GPU, but less so (0.79× and 0.64×).
- **Fixed costs are smaller.** CUDA context creation takes a median 59.0 ms on the Jetson against 148.4 ms on the desktop, so including it costs the Jetson little (6.57× vs 6.61× on full covertype). <!-- src: report/evidence/derived.md section E (GPU init_ms over all 42 GPU runs, both hosts) -->
- **Test accuracies are identical to the RTX 4070's** in every dataset and mode (Section 9.5).
- **Exact mode costs more on the Orin:** 1.046–1.305× the fast mode's time, against 1.038–1.082× on the RTX 4070. It is highest on the three covertype runs, whose network uses tanh; the kernel breakdown below explains why.

**Batch × width.** The Section 9.6 sweep on the Jetson (covertype_200k, ms per epoch, CPU / GPU (speedup), median of 3):

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 116 / 1,761 (0.07×) | 100 / 507 (0.20×) | 96 / 197 (0.49×) | 97 / 115 (0.85×) | 99 / 96 (1.03×) |
| 64 | 347 / 1,980 (0.18×) | 298 / 557 (0.53×) | 286 / 212 (1.35×) | 301 / 119 (2.52×) | 308 / 114 (2.70×) |
| 256 | 1,306 / 2,745 (0.48×) | 1,109 / 757 (1.46×) | 1,092 / 271 (4.02×) | 1,073 / 146 (7.35×) | 1,117 / 210 (5.31×) |
| 1024 | 5,105 / 5,752 (0.89×) | 4,628 / 1,559 (2.97×) | 4,446 / 541 (8.22×) | 4,350 / 401 (10.84×) | 5,517 / 333 (16.59×) |

<!-- src: report/evidence/derived.md section F, ubuntu (from results/gpu_sweep_ubuntu.csv) -->

| hidden | smallest batch where the GPU wins: RTX 4070 | Jetson |
|---|---|---|
| 16 | never (best 0.41× at 2048) | 2048 (1.03×, break-even) |
| 64 | 2048 (1.30×) | 128 (1.35×) |
| 256 | 128 (1.47×) | 32 (1.46×) |
| 1024 | 32 (1.17×) | 32 (2.97×) |

<!-- src: report/evidence/derived.md section J (smallest batch with speedup > 1) and section F, BLACK-OUT (0.41×) -->

- **The crossover moves to smaller batches on the Jetson,** by a factor of 4 (one column) at 256 units and 16 at 64 units. Of the two effects anticipated before the lab session, the slower CPU dominates the smaller GPU: the Jetson's CPU is 3.51–5.36× slower than the desktop's in every cell of the sweep, while its GPU is only 1.07–2.50× slower in all cells with up to 64 units. <!-- src: report/evidence/derived.md section J (sweep ratio table) -->
- **At batch 8 both GPUs are about equally slow.** One training step takes 94–105 µs on the RTX 4070 and 101–157 µs on the Orin for 16–256 units. This is consistent with both being launch-bound there, as argued in Section 9.6. In Figure 13 the two GPU lines start almost on top of each other in the 16- and 64-unit panels. <!-- src: report/evidence/derived.md section J (µs per step at batch 8) -->
- **The 4070 keeps its lead in absolute terms where the work is large.** At 1,024 units and batch 2048 the Orin's GPU is 5.22× slower than the 4070 (333 vs 64 ms per epoch), more than its CPU's 3.51×, so the best speedup in the sweep is lower on the Jetson (16.59× vs 24.63×).
- **One irregular cell.** At 256 units the Orin's GPU is slower at batch 2048 than at 512 (210 vs 146 ms per epoch) in all three repetitions; the 4070 does not show this. It was not investigated. <!-- src: results/gpu_sweep_ubuntu.csv (hidden 256, batch 512 and 2048, gpu, 3 reps each) -->

**Kernel breakdown.** One epoch of the tuned covertype configuration (3×128 tanh, batch 128), as in Section 9.7:

| operation | CPU ms | GPU fast ms | GPU exact ms | GPU fast GFLOP/s (% of peak) |
|---|---|---|---|---|
| forward product (`matmul`) | 1,032.3 | 145.2 | 144.7 | 78.25 (3.75%) |
| gradient product (`matmul_at_b`) | 982.8 | 169.4 | 169.8 | 67.07 (3.21%) |
| backprop product (`matmul_a_bt`) | 932.9 | 94.8 | 113.0 | 99.44 (4.76%) |
| activation forward (tanh) | 434.8 | 29.4 | 130.2 | |
| activation backward | 20.3 | 28.9 | 28.7 | |
| bias add | 13.8 | 42.2 | 41.5 | |
| bias gradient (column sums) | 11.4 | 61.9 | 61.8 | |
| SGD update | 27.0 | 74.3 | 73.8 | |
| gather, targets, softmax, output error | 31.7 | 49.7 | 56.1 | |
| **whole epoch (untimed run)** | **3,476.0** | **546.4** | **670.7** | |

<!-- src: report/evidence/derived.md section G, ubuntu (from results/gpu_kernels_ubuntu.csv); the "gather, targets, softmax, output error" row sums those four rows (CPU 22.8+0.4+8.0+0.5, fast 21.2+9.0+10.6+8.9, exact 21.5+9.1+16.6+8.9) -->

Figure 14 shows these operations next to the RTX 4070's.
- **The three GEMMs** take 58.8% of the GPU's operation time, as on the desktop (62.3%). They reach 3.2–4.8% of the Orin's peak against 0.48–0.71% of the 4070's: the smaller GPU is easier to keep busy with the same 128-wide layers. <!-- src: report/evidence/derived.md section G, both hosts (GEMM share; % of peak) -->
- **The per-operation times overstate the GPU epoch.** On the Orin they add up to 695.9 ms against 546.4 ms for the untimed epoch; on the desktop the two agree within 4% (299.3 vs 288.6 ms). The synchronization after each timed operation evidently costs more on the Jetson, so the ratios between operations are more reliable than their absolute times. <!-- src: report/evidence/derived.md section G, both hosts (TOTAL_untimed_epoch notes) -->
- **Why `--exact` costs more on the Orin.** Exact mode adds 124.3 ms to the Orin's epoch (1.23×) but only 7.6 ms to the desktop's (1.03×). Most of it is the tanh activation: exact minus fast is +100.7 ms on the Orin (4.42× the fast kernel) against +8.8 ms on the 4070 (1.85×). The exact `tanhf` is the CORE-MATH port, a rational function evaluated in double precision, with 14 fused multiply-adds and a division for most inputs (`src/fmath.h`), while fast mode calls CUDA's single-precision `tanhf`. The extra cost grows 11.4× from the 4070 to the Orin, close to the 14.7× ratio of their peaks, while the fast kernel is only 2.82× slower. This is consistent with the exact kernel being limited by arithmetic and the fast one by latency; it was not profiled. Most of the rest is the exact A·Bᵀ, which rounds each product separately (+18.2 ms), and the double-precision `expf` in the softmax (+6.0 ms). <!-- src: report/evidence/derived.md section J (kernel ratio table: TOTAL_untimed_epoch, activation_fwd, matmul_a_bt, softmax; peak ratio 14.7); src/fmath.h (tanhf) -->

**GEMM against cuBLAS on both machines** (`bench/gemm_bench`, GFLOP/s and % of each GPU's own peak):

| shape | RTX 4070: fnn tiled | RTX 4070: cuBLAS | Orin: fnn tiled | Orin: cuBLAS |
|---|---|---|---|---|
| 128×54 · 54×128 (first layer, batch 128) | 187.5 (0.6%) | 160.7 (0.5%) | 101.6 (4.9%) | 170.5 (8.2%) |
| 128×128 · 128×128 (hidden layer, batch 128) | 263.2 (0.9%) | 602.9 (2.0%) | 126.5 (6.1%) | 334.0 (16.0%) |
| 128×128 · 128×7 (output layer) | 14.5 (0.0%) | 21.0 (0.1%) | 7.0 (0.3%) | 21.5 (1.0%) |
| 1024³ | 6,134.1 (20.0%) | 16,080.5 (52.3%) | 623.8 (29.9%) | 1,304.2 (62.4%) |
| 4096³ | 6,966.1 (22.7%) | 22,807.7 (74.2%) | 645.9 (30.9%) | 1,293.1 (61.9%) |

<!-- src: report/evidence/derived.md section J, GEMM micro-benchmark, both hosts (fwd_in, fwd_hid, fwd_out, square_1024, square_4096 rows) -->

- **At the network's shapes,** cuBLAS is 1.68–3.07× faster than the tiled kernel on the Orin, including the first layer, where the tiled kernel beats cuBLAS on the 4070.
- **On large matrices** the tiled kernel reaches a larger share of the Orin's peak (30.9% at 4096³) than of the 4070's (22.7%), and the gap to cuBLAS narrows from 3.27× to 2.00×. <!-- src: report/evidence/derived.md section J (cuBLAS/fnn columns) -->

**Why the GPU speedup is larger on the Jetson.** A speedup is CPU time over GPU time, so the Jetson's speedup divided by the desktop's equals (how much slower the Jetson's CPU is) / (how much slower its GPU is). In the end-to-end table:
- **The CPU side.** The Jetson's single ARM core is 4.80–7.36× slower than the i7's on every dataset except chess (2.23×). The register-blocked forward and gradient products of Section 3.5 lose the most (8.69× and 7.67× in the kernel breakdown), the backprop product, which uses a different kernel, the least (2.77×). One candidate reason, not tested, is that the 4 × 16 register tile was tuned on the x86 machine. <!-- src: report/evidence/derived.md section J (end-to-end table; kernel ratio table: matmul, matmul_at_b, matmul_a_bt CPU column) -->
- **The GPU side.** The Orin's GPU is only 1.37–2.34× slower than the RTX 4070, although its FP32 peak is 14.7× lower. At these layer sizes neither GPU is limited by arithmetic: both run their in-network GEMMs far below peak, and both pay similar per-launch costs (batch 8, above).
- **Result.** On full covertype the CPU ratio is 4.81 and the GPU ratio 1.96, so the speedup rises from 2.70× to 6.61× (×2.45). On connect4 the ratios are 7.27 and 2.34 and the speedup rises from 5.08× to 15.82× (×3.11). The larger speedup therefore says as much about the weak CPU baseline as about the GPU. In absolute terms the Orin's GPU is still the slower of the two GPUs on every dataset. <!-- src: report/evidence/derived.md section J -->

**Memory and the shared RAM** (`tegrastats` at 1 s intervals; fields `RAM` used/total, `SWAP`, `GR3D_FREQ` and `VDD_IN`):
- **RAM.** 4,085 MB of the 7,607 MB were already in use before the first test. During the full benchmark the RAM in use peaked at 4,805 MB, in its last seconds, which belong to the GEMM micro-benchmark. Swap never exceeded 2 MB, so the runs had ample headroom.
- **Per process.** The full covertype run peaks at 144.6 MB of device memory, and the CUDA runtime adds about 82 MB of host memory (273.8 → 356.2 MB peak RSS), against about 100 MB on the desktop. On the Jetson both come out of the same RAM. <!-- src: report/evidence/derived.md section E, ubuntu (covertype GPU peak MB, CPU/GPU peak RSS MB) -->
- **GPU utilization.** `GR3D_FREQ` ranged from 0% (CPU runs) to 99%. It read a median 95% during the covertype GPU runs, but also 93% during the launch-bound batch-8 runs of the sweep. It therefore reports the share of time the GPU is busy, and cannot tell a full GPU from one running tiny kernels back to back.
- **Power.** Board input power (`VDD_IN`) was 7.4 W before the tests, a median 9.5 W during the covertype GPU runs and 8.4 W during the CPU runs, and at most 16.1 W, also in the last seconds of the benchmark. <!-- src: report/evidence/derived.md section K (first sample; full benchmark window; GR3D_FREQ during individual GPU runs) -->

### 9.9 Limitations

- **Memory checking.** compute-sanitizer could not attach under WSL2. On the Jetson it ran only under `sudo`, and only on one small network (2-8-3, no validation split, 2 epochs), with 0 errors in both modes. The tuned configurations were never run under memcheck. `tests/test_cuda.py` reports the Jetson's non-root refusal as a FAIL rather than a SKIP. <!-- src: results/lab_memcheck_sudo_ubuntu.log; results/lab_test_cuda_ubuntu.log [5] -->
- **One Jetson session.** All Jetson numbers come from one board in one session (median of 3 repetitions), in the MAXN_SUPER power mode; other power modes would change them.
- **Profiling tool.** `nsys` 2023.4 under WSL2 writes only an unconverted trace, so the kernel breakdown uses the program's own cudaEvent timing.
- **Launch-bound regime.** The small-batch regime appears launch-bound (Section 9.6). CUDA graphs, fusing the element-wise kernels into the GEMM epilogue, or a persistent kernel are the usual remedies; none is implemented.
- **Single-threaded CPU.** The CPU comparison uses one core, as stated in Section 9.2. <!-- src: GPU_DESIGN.md, Timing section (nsys 2023.4) -->

## 10. Conclusion

**Correctness.** A feedforward network trained with backpropagation was implemented from scratch in C++17 and validated at several levels:
- It reproduces the textbook's worked example to the printed precision.
- Its gradients agree with fourth-order finite differences to 1.258 × 10⁻⁸.
- An independent NumPy implementation matches its trained weights to within float32 rounding. <!-- src: report/evidence/make_test.txt; report/evidence/gradcheck.txt -->

**Benchmarks.** On the large benchmarks, the parameter study showed the following.
- **Learning rate and batch size** have a wide safe range and sharp failure modes: divergence, or collapse to the majority class.
- **Capacity.** Depth matters only on covertype; the activation matters on covertype (tanh +3.39 points) and chess (sigmoid −2.12 points).
- **Regularization.** L2 never improved accuracy beyond the noise, with early stopping already in place.
- **Selection noise.** Tuning on a small validation set can select noise (chess). <!-- src: results/sweeps_summary.md (lr, batch, depth, activation, l2); report/evidence/dead_relu_connect4.txt; results/tuned_configs.csv chess -->

The tuned network reaches 95.07% on full covertype, comparable to scikit-learn's MLP, 0.46 points below a random forest, and above the decision tree. That accuracy costs 38–488× more training time than the tree. <!-- src: results/comparison_table.csv covertype; report/evidence/derived.md section D (fit time ratios) -->

**Engineering.** Time scales linearly with rows and roughly linearly with parameters, and memory is dominated by the data.
- **CPU.** The performance pass made training 5.64–8.94× faster without changing a single bit of the results.
- **GPU.** Writing down the CPU's arithmetic contract made a GPU implementation possible whose exact mode is byte-identical to the CPU, including ports of `expf` and `tanhf` verified on all 2³² inputs.
- **Where the GPU helps.** On the RTX 4070 it helps only when each mini-batch carries enough work: up to 24.63× for wide layers and large batches, but slower than one CPU core for small ones. <!-- src: results/before_after.csv; report/evidence/derived.md sections B and F; report/evidence/test_cuda.txt -->

**Jetson.** On the Jetson Orin Nano Super the same code is byte-exact as well, and its GPU gains more over its own CPU core (6.61× on full covertype against 2.70× on the RTX 4070). That reflects mostly the slower ARM core (4.81× slower than the i7) rather than a fast GPU (1.96× slower than the 4070). <!-- src: report/evidence/derived.md section J; results/gpu_exactness_ubuntu.csv -->

## Appendix A. Building and running

```sh
make                    # ./fnn, ./fnn_debug, ./fnn_f64
make test               # validation suite (Section 4)
make data               # download and prepare the UCI data (identical to the decision-tree project)
make sweeps bench compare plots   # Sections 5-8 (results/, results/figures/)
make cuda test-cuda bench-gpu     # Section 9 (needs nvcc)
make report-evidence report       # report/evidence/ and report/report.docx

./fnn train --train data/processed/adult.train.csv --test data/processed/adult.test.csv \
      --hidden 64 --activation relu --init he --lr 0.01 --momentum 0.9 --batch 32 \
      --epochs 50 --val-frac 0.1 --patience 5
./fnn_cuda train ... --exact
```

Running on the Jetson without internet is described step by step in `LAB_RUN.md` (`make lab-bundle` on the PC, `make test-offline`, `make test-cuda` and `make bench-gpu-quick` / `make bench-gpu` on the board).

## Appendix B. Files

| path | contents |
|---|---|
| `src/` | C++ and CUDA sources (Section 3.1) |
| `tests/run_tests.py`, `tests/test_cuda.py` | CPU and GPU test suites |
| `tests/test_fmath.cpp`, `tests/test_fmath_cuda.cu` | exhaustive checks of `fmath.h` |
| `scripts/reference_numpy.py` | independent NumPy implementation (Section 4.5) |
| `scripts/run_sweeps.py`, `run_tuning.py`, `run_bench.py`, `compare_classifiers.py`, `run_gpu_bench.py`, `plot.py` | experiments and figures |
| `bench/gemm_bench.cu` | tiled GEMM vs cuBLAS micro-benchmark |
| `data/examples/` | textbook example, XOR, synthetic and encoder test data |
| `results/*.csv`, `results/*.md` | all experiment results; `results/figures/` all figures |
| `README.md`, `GPU_DESIGN.md`, `LAB_RUN.md` | documentation |
| `report/` | this report, its build (`build.sh`) and evidence (`evidence/`, `make_evidence.sh`, `derive_numbers.py`) |

## Appendix C. AI Usage Disclosure

**AI tool use.** I used Anthropic's Claude Code, an AI coding agent, to write the C++, CUDA, and Python code, the test and benchmark scripts, and the figures, and to draft this report from the measured results. I decided what to build, test, and compare, ran and reviewed each stage, and checked the textbook backpropagation example (Example 9.1, Tables 9.1–9.4) against my copy of the book myself. I ran the Jetson Orin Nano tests and benchmarks myself in the department lab.

**Checking.** Every number in the report was checked against the result files in the repository by a separate automated audit pass. The corrections it made are listed in `report/audit_log.md`. The derived numbers (ratios, medians, differences) are recomputed from the result files by `report/derive_numbers.py` into `report/evidence/derived.md`, and each table and numeric claim in `report/report.md` carries a comment naming its source file.

I reviewed this disclosure before submitting.

