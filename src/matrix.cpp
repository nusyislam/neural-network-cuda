#include "matrix.h"

#include <algorithm>
#include <cmath>

namespace mat {

void matmul(const real* A, const real* B, real* C, std::size_t M, std::size_t K, std::size_t N) {
    // i-k-j loop order: the inner loop walks rows of B and C contiguously.
    for (std::size_t i = 0; i < M; ++i) {
        real* c = C + i * N;
        for (std::size_t j = 0; j < N; ++j) c[j] = 0;
        for (std::size_t k = 0; k < K; ++k) {
            const real a = A[i * K + k];
            const real* b = B + k * N;
            for (std::size_t j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}

void matmul_a_bt(const real* A, const real* B, real* C, std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t i = 0; i < M; ++i) {
        const real* a = A + i * N;
        for (std::size_t k = 0; k < K; ++k) {
            const real* b = B + k * N;
            real s = 0;
            for (std::size_t j = 0; j < N; ++j) s += a[j] * b[j];
            C[i * K + k] = s;
        }
    }
}

void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N) {
    for (std::size_t i = 0; i < K * N; ++i) G[i] = 0;
    for (std::size_t r = 0; r < M; ++r) {
        const real* x = X + r * K;
        const real* d = D + r * N;
        for (std::size_t k = 0; k < K; ++k) {
            const real xk = x[k];
            real* g = G + k * N;
            for (std::size_t j = 0; j < N; ++j) g[j] += xk * d[j];
        }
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

void activation_backward(Activation f, const real* A, real* D, std::size_t n) {
    switch (f) {
        case Activation::Sigmoid:
            for (std::size_t i = 0; i < n; ++i) D[i] *= A[i] * (real(1) - A[i]);
            break;
        case Activation::Tanh:
            for (std::size_t i = 0; i < n; ++i) D[i] *= real(1) - A[i] * A[i];
            break;
        case Activation::Relu:
            for (std::size_t i = 0; i < n; ++i) D[i] = A[i] > 0 ? D[i] : real(0);
            break;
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
