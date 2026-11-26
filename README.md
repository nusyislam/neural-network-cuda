# fnn: a feedforward neural network classifier in C++17

A multilayer feedforward network trained with backpropagation, written from scratch
(the C++ code uses only the standard library). This first stage covers the core
implementation and small validation examples.

## Build and test

```sh
make          # builds ./fnn (-O2 -march=native), ./fnn_debug (ASan+UBSan), ./fnn_f64 (double)
make test     # creates .venv with NumPy if missing, then runs the validation suite
make data     # regenerates data/examples/*.csv (fixed seeds)
```

## Usage

```sh
./fnn train --train X.csv --test Y.csv [options]
./fnn_f64 gradcheck [--seed N]
```

| option | meaning | default |
|---|---|---|
| `--hidden 32,16` | hidden layer sizes (at least one) | `8` |
| `--activation sigmoid\|tanh\|relu` | hidden activation | `sigmoid` |
| `--output softmax\|sigmoid` | softmax + cross-entropy, or sigmoid units + squared error (Han/Kamber) | `softmax` |
| `--init uniform\|xavier\|he` | U(-0.5, 0.5) for weights and biases (textbook) / Glorot uniform / He normal (biases 0) | `uniform` |
| `--seed N` | seeds init, validation split and shuffling (separate streams) | `1` |
| `--lr`, `--epochs` | learning rate, maximum epochs (`0` = no training) | `0.1`, `100` |
| `--batch N` | mini-batch size; `1` = case updating, `0` (or ≥ n) = epoch updating | `1` |
| `--momentum M`, `--l2 L` | momentum; L2 penalty `(L/2)·Σw²` on weights (not biases) | `0`, `0` |
| `--val-frac F`, `--patience N` | hold out F of the training rows; stop after N epochs without a lower validation loss and restore the best weights | `0`, `10` |
| `--log-every N` | log loss and train accuracy (whole training set, end of epoch) to stderr every N epochs | `1` |
| `--load-weights F`, `--dump-weights F` | start from / write a weight file (`-` = stdout) | |
| `--dump-epochs PREFIX` | write `PREFIX.epoch<E>.weights` (E = 0 is the start) and `PREFIX.epoch<E>.order` (row order used in epoch E) | |
| `--trace` | print O_j and Err_j of every unit for the first training step | |

stdout ends with one line:

```
SUMMARY test_acc=… macro_f1=… epochs=… params=… load_ms=… train_ms=… predict_ms=… peak_rss_kb=…
```

`macro_f1` averages over the classes that occur in the true or predicted test labels.
`peak_rss_kb` is `ru_maxrss` from `getrusage`.

### Input

A CSV file with a header row. All columns except the last must be numeric; a non-numeric
value stops the program with the file, line and column. The last column is the class label.
If every label is a non-negative integer, it is used directly as the class index (so `1`
stays class 1 even in a file that only contains class 1). Otherwise the labels are sorted
and numbered 0..K-1. Train and test share one mapping.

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

## Code layout

| file | contents |
|---|---|
| `src/matrix.h/.cpp` | every heavy operation as a plain function over flat row-major arrays: `matmul`, `matmul_a_bt`, `outer_product_accumulate`, `column_sum`, `add_bias`, `activation_forward/backward`, `softmax_rows`, `scaled_difference`, loss sums, `axpy`, `sgd_update`. `real` is `float`, or `double` with `-DFNN_DOUBLE`. |
| `src/network.h/.cpp` | `Network`: layers, init, forward, backward, update, weight I/O. It only calls `mat::` functions on its buffers, so these can be swapped for GPU kernels later. |
| `src/data.h/.cpp` | CSV loading, label encoding, validation split |
| `src/gradcheck.cpp` | finite-difference gradient check (`fnn gradcheck`) |
| `src/main.cpp` | CLI, training loop, metrics, timing |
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
* **f. CLI errors.** A non-numeric feature and an invalid `--hidden` value must each be
  rejected with a clear message.
