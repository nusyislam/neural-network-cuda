# GPU design (`./fnn_cuda`)

`./fnn_cuda` is the same program as `./fnn` with one file swapped. `src/matrix.h`
declares every numerically heavy operation, and the memory it runs on, as plain
functions over raw pointers (the `mat::` interface). There are two implementations:

| file | build | memory | operations |
|---|---|---|---|
| `src/matrix.cpp` | `./fnn`, `./fnn_debug`, `./fnn_f64` | host (`calloc`) | CPU loops |
| `src/matrix_cuda.cu` (+ `src/gemm_kernel.cuh`) | `./fnn_cuda` | device (`cudaMalloc`) | CUDA kernels |

The following code is identical in both binaries: loading, encoding, weight
initialization, the shuffling RNG and batch order, the training loop, early stopping,
metrics and output (`network.cpp`, `data.cpp`, `main.cpp`, compiled by the same g++ with
the same flags). Host code never dereferences backend memory. It goes through
`mat::Buffer`, `to_device`, `to_host` and `copy`, which are `memcpy` on the CPU and
`cudaMemcpy` on the GPU. No cuBLAS or cuDNN is used.

## Data layout

Every matrix is a flat, row-major `float` array: element (r, c) of an R × C matrix is
`p[r*C + c]`.

| buffer | shape | lifetime |
|---|---|---|
| training inputs `X`, labels `y` (int32) | n × d, n | uploaded once after encoding; resident for the whole run |
| validation and test `X`, `y` | same | uploaded once; resident |
| epoch order (int32 row indices) | n | re-uploaded once per epoch (n × 4 bytes) |
| mini-batch `Xb`, `yb`, targets `Tb` | B × d, B, B × K | reused every batch |
| per layer `W`, `dW`, `vW` | n_in × n_out | resident (W[i*n_out + j] = w_ij) |
| per layer `b`, `db`, `vb` | n_out | resident |
| per layer `Z`, `A`, `D` (net input, output, dE/dI) | B_cap × n_out | resident, sized for the largest batch |
| early-stopping snapshot of all `W`, `b` | as `W`, `b` | resident (device-to-device copy) |
| evaluation scratch (targets, predicted class) | 1024 × K, 1024 | reused per 1024-row chunk |
| scalars: one double, one counter | 1 | loss sums and correct counts come back through these |

**What crosses the bus.** The data goes up once. Per epoch: the row order goes up. Per
batch: nothing; the batch is gathered on the device (`gather_rows`, `gather_labels`) from
the uploaded order. Per evaluation chunk: one double (the loss sum) and one counter (the
correct predictions) come down. At the end: the test predictions (n_test int32), plus the
weights only if `--dump-weights` is given. On the Jetson, "host" and "device" are the same
physical RAM (`integrated=1` in SUMMARY). `cudaMemcpy` still copies, but at memory speed,
and `peak_rss_kb` and `gpu_peak_mb` come out of the same 7.4 GB.

## Kernels and launch configurations

| operation (`mat::`) | kernel | launch |
|---|---|---|
| `matmul` (forward, C = A·B) | `gemm::tiled<true>` | 16×16 threads per 64×64 output tile |
| `outer_product_accumulate` (dW = Xᵀ·D) | `gemm::tiled<true>` with transposed strides | same |
| `matmul_a_bt` (backprop, C = A·Bᵀ) | `gemm::tiled<false>` (exact) / `<true>` (fast) | same |
| `add_bias`, `activation_forward/backward`, `scaled_difference`, `axpy`, `sgd_update`, `make_targets`, `gather_*` | one element per thread, grid-stride loop | 256 threads, ⌈n/256⌉ blocks (≤ 524 280) |
| `softmax_rows`, `argmax_rows` | one row per thread, row in CPU order | 256 threads per block |
| `column_sum` (db) | one column per thread, rows ascending | 256 threads per block |
| `cross_entropy_sum`, `squared_error_sum`, `sum_squares` | exact: 1 thread, sequential; fast: per-thread partials, shared-memory tree, one `atomicAdd(double)` per block | ≤ 1024 blocks × 256 |
| `count_equal` | shared-memory tree, `atomicAdd` | ≤ 1024 blocks × 256 |
| `fill_zero` | `cudaMemsetAsync` | |

Everything runs on the default stream, so consecutive kernels are ordered without host
synchronization. The host only waits where it needs a scalar (losses, counts) or at the
end.

## Tiling strategy (`src/gemm_kernel.cuh`)

One kernel serves all three products. It computes
`C[i,j] = Σ_k A[i*sai + k*sak] · B[k*sbk + j*sbj]`, and the strides express A·B, Xᵀ·D and
A·Bᵀ without transposing anything in memory.
- **Block layout.** A block of 16 × 16 threads owns a 64 × 64 tile of C, and each thread
  owns a 4 × 4 register tile (rows ty + 16m, columns tx + 16n).
- **Staging.** The reduction runs in chunks of 16. For each chunk the block stages a
  64 × 16 slice of A and a 16 × 64 slice of B in shared memory (padded by 4 floats to
  limit bank conflicts). Each thread then does 16 × 4 × 4 multiply-adds out of
  registers.
- **Coalesced loads.** Loads are mapped so consecutive threads read consecutive
  addresses, whichever operand dimension is contiguous.
- **Order.** Every output is accumulated over k in ascending order, starting from 0, and
  the padded part of the last chunk is never added. This is what makes the kernel
  bit-exact (below).

On the RTX 4070 the kernel reaches about 7 TFLOP/s on large square matrices (23% of the
30.7 TFLOP/s FP32 peak), against cuBLAS's ~23 TFLOP/s (74%) (`bench/gemm_bench`,
`results/gpu_kernels_<host>.csv`). That is the expected gap for a simple 4 × 4 register
tile without double buffering, vectorized loads or tensor cores. At this network's
shapes (batch 128, layers 54–128 wide), both kernels finish in about 10 µs, and launch
latency, not arithmetic, dominates.

## `--exact`: bit-identical to the CPU

The goal is weights byte-identical to `./fnn` after training. Every output must then be
the same sequence of IEEE operations as on the CPU. Three things make that possible.

**1. A written-down CPU contract.** `src/matrix.cpp` is compiled with
`#pragma GCC optimize("fp-contract=off")`, so the compiler never fuses a multiply and an
add on its own. Every fused multiply-add is an explicit `std::fma`, placed exactly where
GCC `-O3 -march=native` had contracted the v0-baseline code. This was found from the
disassembly and confirmed byte for byte by `scripts/verify_baseline.py` and a 48-config
check. The contract per operation (also in `matrix.h`):

| operation | each output |
|---|---|
| matmul, outer product | c = 0; c = fma(a_k, b_k, c), k ascending |
| A·Bᵀ | c = 0; c = c + (a_k · b_k), k ascending, product rounded |
| bias add, column sum | plain adds, rows ascending |
| sigmoid | z ≥ 0 ? 1/(1 + exp(−z)) : e/(1 + e) |
| softmax | m = max; a_j = exp(z_j − m); s = Σ a_j (j order); a_j / s |
| sigmoid′ / tanh′ / ReLU′ | D·(A·(1 − A)) / D·fma(−A, A, 1) / A > 0 ? D : 0 |
| output error | scale · (A − T) |
| L2 gradient | fma(l2, W, dW) |
| SGD | fma(−lr, g, w); with momentum v = fma(μ, v, −(lr·g)), w = w + v |

**2. The GPU follows it literally.** In exact mode every kernel uses `__fmaf_rn` where the
contract has fma, and `__fmul_rn`/`__fadd_rn`/`__fsub_rn`/`__fdiv_rn` everywhere else.
Reductions run in the same order: one thread per output row or column, and the loss sums
on one thread. `matrix_cuda.cu` is compiled with `-fmad=false -ftz=false -prec-div=true
-prec-sqrt=true`, so nvcc cannot fuse, flush subnormals or approximate division behind
our back.

**3. exp and tanh are the same functions on both sides.** CUDA's `expf`/`tanhf` (≤ 2 ulp)
differ from glibc's on 3.7% / 0.9% of all float inputs, so a kernel calling them can never
match. `src/fmath.h` holds explicit ports of glibc 2.43's `expf` and `tanhf`, as
`__host__ __device__` functions in which every fused multiply-add is spelled out:
- **`expf`.** The FMA variant glibc dispatches to on x86-64: a 32-entry table and a
  degree-3 polynomial in double. GCC fused `InvLn2N·x` into both of its uses, which only
  an exhaustive comparison revealed. The first port differed from libm on 2 of 2³²
  inputs.
- **`tanhf`.** The correctly rounded CORE-MATH rational approximation.

Both builds use them. `tests/test_fmath` shows they equal the dev machine's libm on all
2³² inputs, and `tests/test_fmath_cuda` shows the device versions equal the host versions
on all 2³² inputs. Because `./fnn` no longer calls libm for these, the lab Jetson, whose
glibc 2.35 differs from the ports (`expf` on 2 inputs, `tanhf` on 118,658,824), still
computes exactly what its GPU computes (`results/gpu_exactness_ubuntu.csv`).

**Result** (`make test-cuda`, `results/gpu_exactness_<host>.csv`): on mushroom, adult,
connect4 and covertype_50k with their tuned configs (sigmoid output, softmax, ReLU, tanh,
momentum, L2), final weights and test predictions are byte-identical to `./fnn`. So are the
textbook example and the NumPy cross-check.

**Not covered by the contract.** The loss values themselves use `log` in double (CUDA's
vs glibc's). They are only printed and used for the early-stopping comparison, never in
the weights, so `val_loss` could differ in the last bits. With early stopping that could
in principle flip a near-tie; the exactness tests use fixed epochs.

**Fast mode (default).**
- **Differences.** It uses CUDA's `expf`/`tanhf`, a fused multiply-add in A·Bᵀ, and
  parallel tree reductions for the loss sums. Everything else is identical, because the
  GEMM accumulation order costs nothing.
- **Tolerance.** After one update step the weights differ by ≤ 1e-6 (measured 1.5e-8).
  After training, |Δ test accuracy| ≤ 1 point.
- **Divergence grows with depth.** Measured max |Δw| after 5 epochs: 1.8e-7 for most
  configs, 6.4e-3 for connect4's 3 × 256 net, where rounding differences compound.
  Test accuracy is unchanged on all four.
- **Cost of exactness.** The sequential loss sum (one thread over the validation set) and
  the double-precision exp/tanh ports, which are slow on GeForce cards (FP64 runs at 1/64
  rate). End to end, exact mode is 3.8–8.2% slower on the RTX 4070 but 4.6–30.5% slower
  on the Jetson Orin, where the exact tanh kernel takes 4.4× as long as the fast one
  (report Section 9.8).

## Why small batches cannot use the GPU well

**Launch-bound regime.** One training step of a 1-hidden-layer network launches about 20
kernels: gather ×2 and targets (3); forward GEMM, bias add and activation for each of
the 2 layers (6); output error (1); backprop GEMM and activation derivative (2);
gradient GEMM and column sum per layer (4); 4 SGD updates (4).
- **The work is tiny.** With batch 8 and 64 hidden units, each kernel touches a few
  hundred numbers, so a single block on one of 46 SMs does all the work while the rest of
  the GPU idles. The step costs about 20 × (launch latency + a few µs), independent of
  the arithmetic.
- **The CPU does not pay this.** It runs the same small loops from L1 cache with no
  launch cost.
- **Effect.** An epoch of covertype_200k at batch 8 takes 17,500 steps. The GPU is
  launch-bound there and loses to the CPU (`results/gpu_sweep_<host>.csv`).
- **When the GPU wins.** It pulls ahead when each kernel has enough independent work
  (large batch × wide layer) to fill the SMs. The sweep shows the crossover.

The usual remedies are outside this project's scope: CUDA graphs to cut launch overhead,
fusing the element-wise kernels into the GEMM epilogue, and a persistent kernel that keeps
a small network in shared memory.

## Timing and memory reported by `./fnn_cuda`

- `init_ms`: `cudaSetDevice` + `cudaFree(0)` (context creation).
- `h2d_ms`: uploading the encoded data.
- `train_ms`: cudaEvents around the epoch loop; includes the per-epoch validation pass and
  excludes the log-only training-set evaluation, as in `./fnn`.
- `predict_ms`: test forward pass plus D2H of the predictions.
- `wall_ms`: the whole process.
- `gpu_peak_mb`: peak of (free memory after context creation − free memory now),
  measured with `cudaMemGetInfo` after every allocation.
- `--kernel-timing`: records a cudaEvent pair around each operation and synchronizes, so
  each op's GPU execution time is measured without its launch overhead. Comparing the sum
  with the untimed epoch's `train_ms` shows the overhead (`results/gpu_kernels_<host>.csv`).
  `nsys` 2023.4 on WSL2 writes only a `.qdstrm` and cannot be used there.
