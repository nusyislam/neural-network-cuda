// matrix.h - every numerically heavy operation of the network, and the memory it runs on.
//
// All matrices are flat, row-major arrays of `real`. A matrix with `rows` rows and
// `cols` columns stores element (r, c) at p[r * cols + c].
//
// There are two implementations of this interface:
//   src/matrix.cpp       ./fnn, ./fnn_debug, ./fnn_f64: host memory, CPU loops
//   src/matrix_cuda.cu   ./fnn_cuda: device memory, CUDA kernels
// The network and training code (network.cpp, main.cpp) only ever touch numbers
// through these functions, so it is the same code in both builds. Every pointer passed
// to a mat:: function points into "backend memory" (mat::alloc / Buffer): host memory
// for the CPU build, device memory for the CUDA build. Host code reads or writes
// backend memory only through to_host / to_device (or Buffer's helpers).
//
// Arithmetic contract (what each output is, operation by operation) is documented
// at each function. ./fnn_cuda --exact implements exactly these operations, so its
// results are bit-identical to ./fnn; see GPU_DESIGN.md.
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#ifdef FNN_DOUBLE
using real = double;
#else
using real = float;
#endif

enum class Activation { Sigmoid, Tanh, Relu };

namespace mat {

// ---------------------------------------------------------------------------
// Backend and device
// ---------------------------------------------------------------------------

struct DeviceInfo {
    std::string name = "cpu";
    int device = -1;           // CUDA device index, -1 for the CPU build
    int cc_major = 0, cc_minor = 0, sms = 0;
    double clock_mhz = 0;      // SM clock
    double peak_gflops = 0;    // theoretical FP32 peak (2 x cores x clock)
    std::size_t mem_total = 0; // bytes
    bool integrated = false;   // shares RAM with the host (Jetson)
};

bool is_gpu();  // true only in ./fnn_cuda

// Selects and initializes the device (CUDA context creation) and the arithmetic mode:
// exact = bit-identical to the CPU build (see GPU_DESIGN.md), else fast. Returns the
// time it took in ms. The CPU build ignores both and returns 0.
double init(int device, bool exact, DeviceInfo* info);

// Waits for all queued device work (no-op on the CPU).
void synchronize();

// Peak bytes of device memory in use by this process since init(), measured with
// cudaMemGetInfo after every allocation (0 on the CPU).
std::size_t peak_device_bytes();

// Wall-clock timer that also waits for queued device work: on the GPU it brackets the
// interval with cudaEvents; on the CPU it is std::chrono::steady_clock.
class Timer {
public:
    Timer();
    ~Timer();
    void start();
    double stop_ms();  // elapsed since start(); synchronizes
private:
    void* impl_;
};

// Per-operation timing ("--kernel-timing"). When on, every mat:: operation below is
// timed individually (synchronously) and counted with its floating-point operations.
void set_kernel_timing(bool on);
void kernel_report(std::FILE* out);  // "KERNEL op=... calls=... ms=... gflop=... gflops=..." lines
void kernel_reset();

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

void* alloc_bytes(std::size_t bytes);  // zero-filled backend memory
void release(void* p);
void to_device(void* dst, const void* src, std::size_t bytes);  // host -> backend
void to_host(void* dst, const void* src, std::size_t bytes);    // backend -> host
void copy(void* dst, const void* src, std::size_t bytes);       // backend -> backend

// Owning array in backend memory.
template <class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t n) { resize(n); }
    ~Buffer() { release(p_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    Buffer& operator=(Buffer&& o) noexcept {
        std::swap(p_, o.p_);
        std::swap(n_, o.n_);
        return *this;
    }
    void resize(std::size_t n) {  // discards the contents; new contents are zero
        release(p_);
        p_ = n ? static_cast<T*>(alloc_bytes(n * sizeof(T))) : nullptr;
        n_ = n;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    std::size_t size() const { return n_; }
    std::vector<T> host() const {
        std::vector<T> h(n_);
        if (n_) to_host(h.data(), p_, n_ * sizeof(T));
        return h;
    }
    void upload(const std::vector<T>& h) {
        if (h.size() != n_) resize(h.size());
        if (n_) to_device(p_, h.data(), n_ * sizeof(T));
    }
    void copy_from(const Buffer& o) {
        if (o.n_ != n_) resize(o.n_);
        if (n_) copy(p_, o.p_, n_ * sizeof(T));
    }

private:
    T* p_ = nullptr;
    std::size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// Data movement (all on the backend)
// ---------------------------------------------------------------------------

// out[r, :] = X[idx[r], :] for r < B; X has d columns (mini-batch gather).
void gather_rows(const real* X, const int* idx, real* out, std::size_t B, std::size_t d);
// out[r] = y[idx[r]]
void gather_labels(const int* y, const int* idx, int* out, std::size_t B);
// Target matrix from class ids: one-hot T[B x K], or for K == 1 a single 0/1 column.
void make_targets(const int* y, real* T, std::size_t B, std::size_t K);
// out[r] = predicted class of row r of A[B x K]: the first index of the maximum, or for
// K == 1, 1 if A[r] >= 0.5 else 0.
void argmax_rows(const real* A, int* out, std::size_t B, std::size_t K);
// Number of i < n with a[i] == b[i].
std::size_t count_equal(const int* a, const int* b, std::size_t n);

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

// C[M x N] = A[M x K] * B[K x N]
// Each output: c = 0; for k ascending: c = fma(A[i,k], B[k,j], c).
void matmul(const real* A, const real* B, real* C, std::size_t M, std::size_t K, std::size_t N);

// C[M x K] = A[M x N] * B^T   where B is [K x N]
// (backpropagates error terms through a weight matrix)
// Each output: c = 0; for j ascending: c = c + (A[i,j] * B[k,j])  (two roundings, no fma).
void matmul_a_bt(const real* A, const real* B, real* C, std::size_t M, std::size_t N, std::size_t K);

// G[K x N] = sum over the M rows r of outer(X[r, :], D[r, :]) = X^T * D
// X is [M x K] (layer inputs), D is [M x N] (error terms). This is the
// weight gradient; with M == 1 it is literally one outer product.
// Each output: g = 0; for r ascending: g = fma(X[r,k], D[r,j], g).
void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N);

// g[N] = column sums of D[M x N] (bias gradient): g = 0; for r ascending: g = g + D[r,j].
void column_sum(const real* D, real* g, std::size_t M, std::size_t N);

// Z[M x N] += b[N] broadcast over rows
void add_bias(real* Z, const real* b, std::size_t M, std::size_t N);

// A[i] = f(Z[i]) for n elements (A may alias Z)
//   sigmoid: z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z));  tanh: tanh(z);  relu: z > 0 ? z : 0
// exp and tanh are fmath::expf / fmath::tanhf in the float build (fmath.h).
void activation_forward(Activation f, const real* Z, real* A, std::size_t n);

// D[i] *= f'(z_i), where the derivative is expressed through the activation
// output A[i] = f(z_i):  sigmoid: D * (A * (1 - A)), tanh: D * fma(-A, A, 1),
// relu: A > 0 ? D : 0
void activation_backward(Activation f, const real* A, real* D, std::size_t n);

// A[M x N] = row-wise numerically stable softmax of Z[M x N] (A may alias Z):
// m = max_j z_j; a_j = exp(z_j - m); s = sum of a_j in j order; a_j = a_j / s.
void softmax_rows(const real* Z, real* A, std::size_t M, std::size_t N);

// D[i] = scale * (A[i] - T[i])   (output error: prediction minus target)
void scaled_difference(const real* A, const real* T, real* D, std::size_t n, real scale);

// Loss sums over n elements (outputs A, targets T):
//   cross_entropy_sum = -sum T log A      (A are softmax probabilities)
//   squared_error_sum = 1/2 sum (T - A)^2
// Accumulated in double so the float build reports loss accurately. These are only
// reported and used for early stopping; they never feed back into the weights.
double cross_entropy_sum(const real* A, const real* T, std::size_t n);
double squared_error_sum(const real* A, const real* T, std::size_t n);

// sum x[i]^2, accumulated in double
double sum_squares(const real* x, std::size_t n);

// y[i] = fma(a, x[i], y[i])  (adds the L2 term l2 * W to a weight gradient)
void axpy(real a, const real* x, real* y, std::size_t n);

// Gradient-descent parameter update with optional momentum:
//   momentum == 0:  w = fma(-lr, g, w)                       (v is not touched; may be null)
//   otherwise:      v = fma(momentum, v, -(lr * g));  w = w + v
void sgd_update(real* w, const real* g, real* v, std::size_t n, real lr, real momentum);

// y[i] = 0
void fill_zero(real* y, std::size_t n);

}  // namespace mat
