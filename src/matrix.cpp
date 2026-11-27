// No floating-point contraction anywhere in this file: every fused multiply-add is an
// explicit std::fma, every other multiply and add is rounded separately. The results
// therefore follow from the source alone (not from the compiler's or the target's
// choices), which is what lets ./fnn_cuda --exact reproduce them bit for bit. Each
// explicit fma below sits exactly where GCC -O3 -march=native contracted the
// v0-baseline code on x86-64, so results are unchanged (scripts/verify_baseline.py).
#pragma GCC optimize("fp-contract=off")

#include "matrix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <vector>

#include "fmath.h"

namespace mat {

// ---------------------------------------------------------------------------
// Backend: host memory, no device
// ---------------------------------------------------------------------------

bool is_gpu() { return false; }
double init(int, bool, DeviceInfo* info) {
    if (info) *info = DeviceInfo{};
    return 0;
}
void synchronize() {}
std::size_t peak_device_bytes() { return 0; }

Timer::Timer() : impl_(new std::chrono::steady_clock::time_point(std::chrono::steady_clock::now())) {}
Timer::~Timer() { delete static_cast<std::chrono::steady_clock::time_point*>(impl_); }
void Timer::start() { *static_cast<std::chrono::steady_clock::time_point*>(impl_) = std::chrono::steady_clock::now(); }
double Timer::stop_ms() {
    auto t0 = *static_cast<std::chrono::steady_clock::time_point*>(impl_);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void* alloc_bytes(std::size_t bytes) {
    void* p = std::calloc(bytes ? bytes : 1, 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void release(void* p) { std::free(p); }
void to_device(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
void to_host(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
void copy(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }

// --kernel-timing: per-operation wall time and flop counts.
namespace {
struct OpStat {
    long calls = 0;
    double ms = 0, flop = 0;
};
bool g_timing = false;
std::map<std::string, OpStat> g_ops;
struct OpTimer {
    const char* name;
    double flop;
    std::chrono::steady_clock::time_point t0;
    OpTimer(const char* n, double f) : name(n), flop(f) {
        if (g_timing) t0 = std::chrono::steady_clock::now();
    }
    ~OpTimer() {
        if (!g_timing) return;
        OpStat& s = g_ops[name];
        ++s.calls;
        s.flop += flop;
        s.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};
}  // namespace

void set_kernel_timing(bool on) { g_timing = on; }
void kernel_reset() { g_ops.clear(); }
void kernel_report(std::FILE* out) {
    for (const auto& kv : g_ops)
        std::fprintf(out, "KERNEL op=%s calls=%ld ms=%.3f gflop=%.4f gflops=%.2f\n", kv.first.c_str(), kv.second.calls,
                     kv.second.ms, kv.second.flop / 1e9, kv.second.ms > 0 ? kv.second.flop / 1e6 / kv.second.ms : 0.0);
}

// ---------------------------------------------------------------------------
// Data movement
// ---------------------------------------------------------------------------

void gather_rows(const real* X, const int* idx, real* out, std::size_t B, std::size_t d) {
    OpTimer t("gather", 0);
    for (std::size_t r = 0; r < B; ++r) std::memcpy(out + r * d, X + static_cast<std::size_t>(idx[r]) * d, d * sizeof(real));
}
void gather_labels(const int* y, const int* idx, int* out, std::size_t B) {
    OpTimer t("gather", 0);
    for (std::size_t r = 0; r < B; ++r) out[r] = y[idx[r]];
}
void make_targets(const int* y, real* T, std::size_t B, std::size_t K) {
    OpTimer t("targets", 0);
    std::memset(T, 0, B * K * sizeof(real));
    for (std::size_t r = 0; r < B; ++r) {
        if (K == 1)
            T[r] = static_cast<real>(y[r]);
        else
            T[r * K + static_cast<std::size_t>(y[r])] = 1;
    }
}
void argmax_rows(const real* A, int* out, std::size_t B, std::size_t K) {
    OpTimer t("argmax", 0);
    for (std::size_t r = 0; r < B; ++r) {
        const real* a = A + r * K;
        if (K == 1) {
            out[r] = a[0] >= real(0.5) ? 1 : 0;
        } else {
            std::size_t best = 0;
            for (std::size_t j = 1; j < K; ++j)
                if (a[j] > a[best]) best = j;
            out[r] = static_cast<int>(best);
        }
    }
}
std::size_t count_equal(const int* a, const int* b, std::size_t n) {
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i) k += a[i] == b[i];
    return k;
}

namespace {
// exp and tanh: in the float build, the explicit ports of glibc's expf/tanhf in
// fmath.h (bit-identical to the dev machine's libm on all 2^32 inputs); in the
// double build (./fnn_f64, gradient checking) the host libm.
inline float fexp(float x) { return fmath::expf(x); }
inline float ftanh(float x) { return fmath::tanhf(x); }
inline double fexp(double x) { return std::exp(x); }
inline double ftanh(double x) { return std::tanh(x); }
}  // namespace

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
// they are explicit (std::fma, and no contraction in this file), so they no longer
// depend on what the vectorizer decides.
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
    OpTimer t("matmul", 2.0 * M * K * N);
    gemm_fma(A, K, 1, B, C, M, K, N);
}

void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N) {
    OpTimer t("matmul_at_b", 2.0 * M * K * N);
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
    OpTimer t("matmul_a_bt", 2.0 * M * K * N);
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
    OpTimer t("column_sum", 1.0 * M * N);
    for (std::size_t j = 0; j < N; ++j) g[j] = 0;
    for (std::size_t r = 0; r < M; ++r)
        for (std::size_t j = 0; j < N; ++j) g[j] += D[r * N + j];
}

void add_bias(real* Z, const real* b, std::size_t M, std::size_t N) {
    OpTimer t("bias_add", 1.0 * M * N);
    for (std::size_t r = 0; r < M; ++r)
        for (std::size_t j = 0; j < N; ++j) Z[r * N + j] += b[j];
}

static inline real sigmoid(real z) {
    // Stable for large |z|.
    if (z >= 0) return real(1) / (real(1) + fexp(-z));
    const real e = fexp(z);
    return e / (real(1) + e);
}

void activation_forward(Activation f, const real* Z, real* A, std::size_t n) {
    OpTimer t("activation_fwd", 1.0 * n);
    switch (f) {
        case Activation::Sigmoid:
            for (std::size_t i = 0; i < n; ++i) A[i] = sigmoid(Z[i]);
            break;
        case Activation::Tanh:
            for (std::size_t i = 0; i < n; ++i) A[i] = ftanh(Z[i]);
            break;
        case Activation::Relu:
            for (std::size_t i = 0; i < n; ++i) A[i] = Z[i] > 0 ? Z[i] : real(0);
            break;
    }
}

// Element-wise loops with __restrict (A and D never overlap), so the compiler can
// vectorize without runtime alias checks.
namespace {
void sigmoid_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] = D[i] * (A[i] * (real(1) - A[i]));
}
void tanh_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] = D[i] * std::fma(-A[i], A[i], real(1));  // 1 - A^2, fused
}
void relu_backward(const real* __restrict A, real* __restrict D, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) D[i] = A[i] > 0 ? D[i] : real(0);
}
}  // namespace

void activation_backward(Activation f, const real* A, real* D, std::size_t n) {
    OpTimer t("activation_bwd", 2.0 * n);
    switch (f) {
        case Activation::Sigmoid: sigmoid_backward(A, D, n); break;
        case Activation::Tanh: tanh_backward(A, D, n); break;
        case Activation::Relu: relu_backward(A, D, n); break;
    }
}

void softmax_rows(const real* Z, real* A, std::size_t M, std::size_t N) {
    OpTimer t("softmax", 3.0 * M * N);
    for (std::size_t r = 0; r < M; ++r) {
        const real* z = Z + r * N;
        real* a = A + r * N;
        real mx = z[0];
        for (std::size_t j = 1; j < N; ++j) mx = std::max(mx, z[j]);
        real s = 0;
        for (std::size_t j = 0; j < N; ++j) {
            a[j] = fexp(z[j] - mx);
            s += a[j];
        }
        for (std::size_t j = 0; j < N; ++j) a[j] /= s;
    }
}

void scaled_difference(const real* A, const real* T, real* D, std::size_t n, real scale) {
    OpTimer t("output_error", 2.0 * n);
    for (std::size_t i = 0; i < n; ++i) D[i] = scale * (A[i] - T[i]);
}

double cross_entropy_sum(const real* A, const real* T, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    double s = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (T[i] != 0) s = std::fma(-static_cast<double>(T[i]), std::log(std::max(static_cast<double>(A[i]), 1e-300)), s);
    return s;
}

double squared_error_sum(const real* A, const real* T, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double e = static_cast<double>(T[i]) - static_cast<double>(A[i]);
        s = std::fma(e, e, s);
    }
    return 0.5 * s;
}

double sum_squares(const real* x, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) s = std::fma(static_cast<double>(x[i]), static_cast<double>(x[i]), s);
    return s;
}

void axpy(real a, const real* x, real* y, std::size_t n) {
    OpTimer t("l2_grad", 2.0 * n);
    for (std::size_t i = 0; i < n; ++i) y[i] = std::fma(a, x[i], y[i]);
}

void sgd_update(real* w, const real* g, real* v, std::size_t n, real lr, real momentum) {
    OpTimer t("sgd_update", 3.0 * n);
    if (momentum == 0) {
        for (std::size_t i = 0; i < n; ++i) w[i] = std::fma(-lr, g[i], w[i]);  // w - lr*g, fused
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = std::fma(momentum, v[i], -(lr * g[i]));  // momentum*v fused, lr*g rounded
            w[i] = w[i] + v[i];
        }
    }
}

void fill_zero(real* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] = 0;
}

}  // namespace mat
