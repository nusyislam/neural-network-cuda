#include "matrix.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mat {

// ---------------------------------------------------------------------------
// Matrix products
//
// Exact arithmetic contract (kept identical to the v0-baseline build, so the
// optimized kernels give bit-identical results):
//   matmul, outer_product_accumulate: each output is a chain of fused
//     multiply-adds over the reduction index in ascending order, starting at 0:
//     c = fma(a_k, b_k, c).
//   matmul_a_bt: each output is ((0 + p_0) + p_1) + ..., with every product
//     p_j = a_j * b_j rounded separately (no FMA), j ascending.
// The baseline got these from the compiler's choices for simple loops; here
// they are explicit (std::fma, and fp-contract=off for matmul_a_bt), so they
// no longer depend on what the vectorizer decides.
//
// Speed comes from register blocking: a tile of IB rows x JB columns of the
// output is accumulated in registers over the whole reduction, so each B
// element loaded is used IB times and C is written once, instead of
// loading and storing C at every reduction step as the baseline i-k-j loop did.
// ---------------------------------------------------------------------------

namespace {

constexpr std::size_t JB = 64 / sizeof(real);  // 16 floats (2 AVX registers) or 8 doubles
constexpr std::size_t IB = 4;

// C(i, j) = sum_k A(i, k) * B(k, j) over k = 0..KK-1 (fused, ascending k) for a tile
// of R rows and jn columns. A(i, k) = A[i * sai + k * sak]; B and C have row strides
// ldb and ldc. FULL means jn == JB (lets the compiler fully unroll and vectorize).
template <std::size_t R, bool FULL>
inline void fma_tile(const real* __restrict A, std::size_t sai, std::size_t sak, const real* __restrict B, std::size_t ldb,
                     real* __restrict C, std::size_t ldc, std::size_t KK, std::size_t jn) {
    real acc[R][JB] = {};
    const std::size_t n = FULL ? JB : jn;
    for (std::size_t k = 0; k < KK; ++k) {
        const real* b = B + k * ldb;
        for (std::size_t r = 0; r < R; ++r) {
            const real a = A[r * sai + k * sak];
            for (std::size_t j = 0; j < n; ++j) acc[r][j] = std::fma(a, b[j], acc[r][j]);
        }
    }
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t j = 0; j < n; ++j) C[r * ldc + j] = acc[r][j];
}

// C[M x N] = A' * B, where A'(i, k) = A[i * sai + k * sak] (so A' can be A or A^T),
// B is [KK x N] with row stride N, and the reduction runs over k = 0..KK-1.
void gemm_fma(const real* A, std::size_t sai, std::size_t sak, const real* B, real* C, std::size_t M, std::size_t KK,
              std::size_t N) {
    std::size_t i = 0;
    for (; i + IB <= M; i += IB) {
        std::size_t j = 0;
        for (; j + JB <= N; j += JB) fma_tile<IB, true>(A + i * sai, sai, sak, B + j, N, C + i * N + j, N, KK, JB);
        if (j < N) fma_tile<IB, false>(A + i * sai, sai, sak, B + j, N, C + i * N + j, N, KK, N - j);
    }
    for (; i < M; ++i) {
        std::size_t j = 0;
        for (; j + JB <= N; j += JB) fma_tile<1, true>(A + i * sai, sai, sak, B + j, N, C + i * N + j, N, KK, JB);
        if (j < N) fma_tile<1, false>(A + i * sai, sai, sak, B + j, N, C + i * N + j, N, KK, N - j);
    }
}

}  // namespace

void matmul(const real* A, const real* B, real* C, std::size_t M, std::size_t K, std::size_t N) {
    gemm_fma(A, K, 1, B, C, M, K, N);
}

void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N) {
    // G(k, j) = sum over rows r of X[r, k] * D[r, j]: a product with X^T, reduction over r.
    gemm_fma(X, 1, K, D, G, K, M, N);
}

// C[M x K] = A[M x N] * B^T, B is [K x N]. B is first transposed into a reusable
// buffer (BT[j * K + k] = B[k * N + j]) so tiles of JB consecutive k can be
// accumulated in registers:
//   C[i, k] = ((0 + A[i,0] BT[0,k]) + A[i,1] BT[1,k]) + ...   (unfused, j ascending)
// fp-contract=off keeps the products rounded separately, as in the baseline.
namespace {
template <bool FULL>
__attribute__((optimize("fp-contract=off"))) inline void abt_tile(const real* __restrict a, const real* __restrict bt,
                                                                   real* __restrict c, std::size_t N, std::size_t K,
                                                                   std::size_t kn) {
    real acc[JB] = {};
    const std::size_t n = FULL ? JB : kn;
    for (std::size_t j = 0; j < N; ++j) {
        const real aij = a[j];
        const real* b = bt + j * K;
        for (std::size_t k = 0; k < n; ++k) {
            const real p = aij * b[k];
            acc[k] = acc[k] + p;
        }
    }
    for (std::size_t k = 0; k < n; ++k) c[k] = acc[k];
}
}  // namespace

__attribute__((optimize("fp-contract=off"))) void matmul_a_bt(const real* A, const real* B, real* C, std::size_t M,
                                                                std::size_t N, std::size_t K) {
    static thread_local std::vector<real> BT;  // grows once, then reused: no allocation per call
    if (BT.size() < K * N) BT.resize(K * N);
    real* __restrict bt = BT.data();
    for (std::size_t k = 0; k < K; ++k)
        for (std::size_t j = 0; j < N; ++j) bt[j * K + k] = B[k * N + j];
    for (std::size_t i = 0; i < M; ++i) {
        std::size_t k = 0;
        for (; k + JB <= K; k += JB) abt_tile<true>(A + i * N, bt + k, C + i * K + k, N, K, JB);
        if (k < K) abt_tile<false>(A + i * N, bt + k, C + i * K + k, N, K, K - k);
    }
}

void column_sum(const real* D, real* g, std::size_t M, std::size_t N) {
    for (std::size_t j = 0; j < N; ++j) g[j] = 0;
    for (std::size_t r = 0; r < M; ++r)
        for (std::size_t j = 0; j < N; ++j) g[j] += D[r * N + j];
}

void add_bias(real* Z, const real* b, std::size_t M, std::size_t N) {
    for (std::size_t r = 0; r < M; ++r)
        for (std::size_t j = 0; j < N; ++j) Z[r * N + j] += b[j];
}

static inline real sigmoid(real z) {
    // Stable for large |z|.
    if (z >= 0) return real(1) / (real(1) + std::exp(-z));
    const real e = std::exp(z);
    return e / (real(1) + e);
}

void activation_forward(Activation f, const real* Z, real* A, std::size_t n) {
    switch (f) {
        case Activation::Sigmoid:
            for (std::size_t i = 0; i < n; ++i) A[i] = sigmoid(Z[i]);
            break;
        case Activation::Tanh:
            for (std::size_t i = 0; i < n; ++i) A[i] = std::tanh(Z[i]);
            break;
        case Activation::Relu:
            for (std::size_t i = 0; i < n; ++i) A[i] = Z[i] > 0 ? Z[i] : real(0);
            break;
    }
}

// Element-wise loops with __restrict (A and D never overlap), so the compiler can
// vectorize without runtime alias checks. The arithmetic is unchanged.
namespace {
void sigmoid_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] *= A[i] * (real(1) - A[i]);
}
void tanh_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] *= real(1) - A[i] * A[i];
}
void relu_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] = A[i] > 0 ? D[i] : real(0);
}
}  // namespace

void activation_backward(Activation f, const real* A, real* D, std::size_t n) {
    switch (f) {
        case Activation::Sigmoid: sigmoid_backward(A, D, n); break;
        case Activation::Tanh: tanh_backward(A, D, n); break;
        case Activation::Relu: relu_backward(A, D, n); break;
    }
}

void softmax_rows(const real* Z, real* A, std::size_t M, std::size_t N) {
    for (std::size_t r = 0; r < M; ++r) {
        const real* z = Z + r * N;
        real* a = A + r * N;
        real mx = z[0];
        for (std::size_t j = 1; j < N; ++j) mx = std::max(mx, z[j]);
        real s = 0;
        for (std::size_t j = 0; j < N; ++j) {
            a[j] = std::exp(z[j] - mx);
            s += a[j];
        }
        for (std::size_t j = 0; j < N; ++j) a[j] /= s;
    }
}

void scaled_difference(const real* A, const real* T, real* D, std::size_t n, real scale) {
    for (std::size_t i = 0; i < n; ++i) D[i] = scale * (A[i] - T[i]);
}

double cross_entropy_sum(const real* A, const real* T, std::size_t n) {
    double s = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (T[i] != 0) s -= static_cast<double>(T[i]) * std::log(std::max(static_cast<double>(A[i]), 1e-300));
    return s;
}

double squared_error_sum(const real* A, const real* T, std::size_t n) {
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double e = static_cast<double>(T[i]) - static_cast<double>(A[i]);
        s += e * e;
    }
    return 0.5 * s;
}

double sum_squares(const real* x, std::size_t n) {
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    return s;
}

void axpy(real a, const real* x, real* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

void sgd_update(real* w, const real* g, real* v, std::size_t n, real lr, real momentum) {
    if (momentum == 0) {
        for (std::size_t i = 0; i < n; ++i) w[i] -= lr * g[i];
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = momentum * v[i] - lr * g[i];
            w[i] += v[i];
        }
    }
}

void fill_zero(real* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] = 0;
}

}  // namespace mat
