// matrix.h - every numerically heavy operation of the network.
//
// All matrices are flat, row-major arrays of `real`. A matrix with `rows`
// rows and `cols` columns stores element (r, c) at p[r * cols + c].
//
// These are deliberately plain functions over raw pointers with explicit
// sizes: the network code (network.cpp) only ever calls these, so a CUDA port
// can replace this file with kernels (plus device allocations) without
// touching the training logic.
#pragma once

#include <cstddef>

#ifdef FNN_DOUBLE
using real = double;
#else
using real = float;
#endif

enum class Activation { Sigmoid, Tanh, Relu };

namespace mat {

// C[M x N] = A[M x K] * B[K x N]
void matmul(const real* A, const real* B, real* C, std::size_t M, std::size_t K, std::size_t N);

// C[M x K] = A[M x N] * B^T   where B is [K x N]
// (backpropagates error terms through a weight matrix)
void matmul_a_bt(const real* A, const real* B, real* C, std::size_t M, std::size_t N, std::size_t K);

// G[K x N] = sum over the M rows r of outer(X[r, :], D[r, :]) = X^T * D
// X is [M x K] (layer inputs), D is [M x N] (error terms). This is the
// weight gradient; with M == 1 it is literally one outer product.
void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N);

// g[N] = column sums of D[M x N] (bias gradient)
void column_sum(const real* D, real* g, std::size_t M, std::size_t N);

// Z[M x N] += b[N] broadcast over rows
void add_bias(real* Z, const real* b, std::size_t M, std::size_t N);

// A[i] = f(Z[i]) for n elements (A may alias Z)
void activation_forward(Activation f, const real* Z, real* A, std::size_t n);

// D[i] *= f'(z_i), where the derivative is expressed through the activation
// output A[i] = f(z_i):  sigmoid: A(1-A), tanh: 1-A^2, relu: A > 0 ? 1 : 0
void activation_backward(Activation f, const real* A, real* D, std::size_t n);

// A[M x N] = row-wise numerically stable softmax of Z[M x N] (A may alias Z)
void softmax_rows(const real* Z, real* A, std::size_t M, std::size_t N);

// D[i] = scale * (A[i] - T[i])   (output error: prediction minus target)
void scaled_difference(const real* A, const real* T, real* D, std::size_t n, real scale);

// Loss sums over n elements (outputs A, targets T):
//   cross_entropy_sum = -sum T log A      (A are softmax probabilities)
//   squared_error_sum = 1/2 sum (T - A)^2
// Accumulated in double so the float build reports loss accurately.
double cross_entropy_sum(const real* A, const real* T, std::size_t n);
double squared_error_sum(const real* A, const real* T, std::size_t n);

// sum x[i]^2, accumulated in double
double sum_squares(const real* x, std::size_t n);

// y[i] += a * x[i]  (used to add the L2 term l2 * W to a weight gradient)
void axpy(real a, const real* x, real* y, std::size_t n);

// Gradient-descent parameter update with optional momentum:
//   v  = momentum * v - lr * g
//   w += v
// With momentum == 0 this is plain gradient descent, w -= lr * g, and `v`
// is not touched (it may be null).
void sgd_update(real* w, const real* g, real* v, std::size_t n, real lr, real momentum);

// y[i] = 0
void fill_zero(real* y, std::size_t n);

}  // namespace mat
