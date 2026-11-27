// matrix_cuda.cu - the mat:: interface (matrix.h) on an NVIDIA GPU, for ./fnn_cuda.
//
// All "backend memory" is device memory. The training code (network.cpp, main.cpp) is
// the same as for ./fnn; it uploads the encoded data once, gathers every mini-batch on
// the device from uploaded row indices, and copies back only scalars (losses, correct
// counts) and the final test predictions.
//
// Two arithmetic modes (mat::init(..., exact)):
//   exact  every output is computed with exactly the CPU build's operations, in the same
//          order: explicit __fmaf_rn where matrix.cpp uses std::fma, __fmul_rn/__fadd_rn
//          where it rounds separately, and fmath::expf/tanhf (fmath.h) for exp and tanh.
//          Reductions that the CPU does sequentially are sequential here too. The file is
//          compiled with -fmad=false -ftz=false -prec-div=true, so nothing is contracted or
//          flushed behind our back. Result: weights bit-identical to ./fnn.
//   fast   CUDA's expf/tanhf (<= 2 ulp), a fused multiply-add in A*B^T, and parallel tree
//          reductions for the loss sums. Matches ./fnn to a small tolerance.
// Kernels and launch configurations are described in GPU_DESIGN.md.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include "fmath.h"
#include "gemm_kernel.cuh"
#include "matrix.h"

#define CK(call) check_cuda((call), #call, __FILE__, __LINE__)

namespace {

void check_cuda(cudaError_t e, const char* what, const char* file, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e) + " in " + what + " (" + file + ":" +
                                 std::to_string(line) + ")");
}

bool g_exact = false;
bool g_inited = false;
std::size_t g_free0 = 0, g_peak = 0;
double* g_dsum = nullptr;                 // device scratch: one double
unsigned long long* g_icount = nullptr;  // device scratch: one counter

void track_memory() {
    std::size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (g_free0 > free_b) g_peak = std::max(g_peak, g_free0 - free_b);
}

constexpr int kThreads = 256;
inline int blocks_for(std::size_t n) {
    return static_cast<int>(std::min<std::size_t>((n + kThreads - 1) / kThreads, 65535 * 8));
}
inline void after_launch() { CK(cudaGetLastError()); }

// ---- per-operation timing (--kernel-timing) ----
struct OpStat {
    long calls = 0;
    double ms = 0, flop = 0;
};
bool g_timing = false;
std::map<std::string, OpStat> g_ops;
cudaEvent_t g_ev0, g_ev1;

struct OpTimer {
    const char* name;
    double flop;
    OpTimer(const char* n, double f) : name(n), flop(f) {
        if (g_timing) CK(cudaEventRecord(g_ev0));
    }
    ~OpTimer() {
        if (!g_timing) return;
        cudaEventRecord(g_ev1);
        cudaEventSynchronize(g_ev1);
        float ms = 0;
        cudaEventElapsedTime(&ms, g_ev0, g_ev1);
        OpStat& s = g_ops[name];
        ++s.calls;
        s.ms += ms;
        s.flop += flop;
    }
};

// ---------------------------------------------------------------------------
// Element-wise and small kernels (grid-stride loops, 256 threads per block)
// ---------------------------------------------------------------------------

#define GRID_STRIDE(i, n) for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < (long)(n); i += (long)blockDim.x * gridDim.x)

__global__ void k_gather_rows(const float* X, const int* idx, float* out, long B, long d) {
    GRID_STRIDE(e, B * d) {
        const long r = e / d, c = e % d;
        out[e] = X[static_cast<long>(idx[r]) * d + c];
    }
}
__global__ void k_gather_labels(const int* y, const int* idx, int* out, long B) {
    GRID_STRIDE(r, B) out[r] = y[idx[r]];
}
__global__ void k_make_targets(const int* y, float* T, long B, long K) {
    GRID_STRIDE(e, B * K) {
        const long r = e / K, j = e % K;
        T[e] = K == 1 ? static_cast<float>(y[r]) : (y[r] == j ? 1.0f : 0.0f);
    }
}
__global__ void k_argmax(const float* A, int* out, long B, long K) {
    GRID_STRIDE(r, B) {
        const float* a = A + r * K;
        if (K == 1) {
            out[r] = a[0] >= 0.5f ? 1 : 0;
        } else {
            long best = 0;
            for (long j = 1; j < K; ++j)
                if (a[j] > a[best]) best = j;
            out[r] = static_cast<int>(best);
        }
    }
}
__global__ void k_count_equal(const int* a, const int* b, long n, unsigned long long* out) {
    __shared__ unsigned int s[kThreads];
    unsigned int c = 0;
    GRID_STRIDE(i, n) c += a[i] == b[i];
    s[threadIdx.x] = c;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, static_cast<unsigned long long>(s[0]));
}

__global__ void k_add_bias(float* Z, const float* b, long M, long N) {
    GRID_STRIDE(e, M * N) Z[e] = __fadd_rn(Z[e], b[e % N]);
}

// sigmoid as in matrix.cpp: z >= 0 ? 1 / (1 + exp(-z)) : e / (1 + e), e = exp(z)
template <bool EXACT>
__device__ __forceinline__ float dev_exp(float x) {
    if (EXACT) return fmath::expf(x);
    return ::expf(x);
}
template <bool EXACT>
__device__ __forceinline__ float dev_tanh(float x) {
    if (EXACT) return fmath::tanhf(x);
    return ::tanhf(x);
}

template <bool EXACT>
__global__ void k_act_fwd(int f, const float* Z, float* A, long n) {
    GRID_STRIDE(i, n) {
        const float z = Z[i];
        float a;
        if (f == 0) {  // sigmoid
            if (z >= 0) {
                a = __fdiv_rn(1.0f, __fadd_rn(1.0f, dev_exp<EXACT>(-z)));
            } else {
                const float e = dev_exp<EXACT>(z);
                a = __fdiv_rn(e, __fadd_rn(1.0f, e));
            }
        } else if (f == 1) {  // tanh
            a = dev_tanh<EXACT>(z);
        } else {  // relu
            a = z > 0 ? z : 0.0f;
        }
        A[i] = a;
    }
}

__global__ void k_act_bwd(int f, const float* A, float* D, long n) {
    GRID_STRIDE(i, n) {
        const float a = A[i], d = D[i];
        if (f == 0)
            D[i] = __fmul_rn(d, __fmul_rn(a, __fsub_rn(1.0f, a)));  // D * (A * (1 - A))
        else if (f == 1)
            D[i] = __fmul_rn(d, __fmaf_rn(-a, a, 1.0f));  // D * fma(-A, A, 1)
        else
            D[i] = a > 0 ? d : 0.0f;
    }
}

// One thread per row; the row is processed in exactly the CPU's order.
template <bool EXACT>
__global__ void k_softmax(const float* Z, float* A, long M, long N) {
    GRID_STRIDE(r, M) {
        const float* z = Z + r * N;
        float* a = A + r * N;
        float mx = z[0];
        for (long j = 1; j < N; ++j) mx = (mx < z[j]) ? z[j] : mx;  // std::max(mx, z[j])
        float s = 0.0f;
        for (long j = 0; j < N; ++j) {
            a[j] = dev_exp<EXACT>(__fsub_rn(z[j], mx));
            s = __fadd_rn(s, a[j]);
        }
        for (long j = 0; j < N; ++j) a[j] = __fdiv_rn(a[j], s);
    }
}

__global__ void k_scaled_difference(const float* A, const float* T, float* D, long n, float scale) {
    GRID_STRIDE(i, n) D[i] = __fmul_rn(scale, __fsub_rn(A[i], T[i]));
}

// One thread per column, rows in ascending order (the CPU's order).
__global__ void k_column_sum(const float* D, float* g, long M, long N) {
    GRID_STRIDE(j, N) {
        float s = 0.0f;
        for (long r = 0; r < M; ++r) s = __fadd_rn(s, D[r * N + j]);
        g[j] = s;
    }
}

__global__ void k_axpy(float a, const float* x, float* y, long n) {
    GRID_STRIDE(i, n) y[i] = __fmaf_rn(a, x[i], y[i]);
}

__global__ void k_sgd(float* w, const float* g, float* v, long n, float lr, float momentum) {
    GRID_STRIDE(i, n) {
        if (momentum == 0.0f) {
            w[i] = __fmaf_rn(-lr, g[i], w[i]);
        } else {
            const float vi = __fmaf_rn(momentum, v[i], -__fmul_rn(lr, g[i]));
            v[i] = vi;
            w[i] = __fadd_rn(w[i], vi);
        }
    }
}

// ---- loss sums in double ----
// kind 0: -sum T log(max(A, 1e-300)) over T != 0;  1: sum (T - A)^2;  2: sum x^2 (A = x)
__device__ __forceinline__ double loss_term(int kind, const float* A, const float* T, long i, double s) {
    if (kind == 0) {
        if (T[i] != 0.0f) s = __fma_rn(-static_cast<double>(T[i]), log(fmax(static_cast<double>(A[i]), 1e-300)), s);
        return s;
    }
    const double e = kind == 1 ? __dsub_rn(static_cast<double>(T[i]), static_cast<double>(A[i])) : static_cast<double>(A[i]);
    return __fma_rn(e, e, s);
}
// exact: one thread, ascending order (the CPU's order)
__global__ void k_loss_seq(int kind, const float* A, const float* T, long n, double* out) {
    double s = 0.0;
    for (long i = 0; i < n; ++i) s = loss_term(kind, A, T, i, s);
    *out = s;
}
// fast: per-thread partial sums, block tree reduction, one atomicAdd per block
__global__ void k_loss_par(int kind, const float* A, const float* T, long n, double* out) {
    __shared__ double s[kThreads];
    double acc = 0.0;
    GRID_STRIDE(i, n) acc = loss_term(kind, A, T, i, acc);
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

double loss_sum(int kind, const float* A, const float* T, std::size_t n) {
    CK(cudaMemsetAsync(g_dsum, 0, sizeof(double)));
    if (n) {
        if (g_exact)
            k_loss_seq<<<1, 1>>>(kind, A, T, static_cast<long>(n), g_dsum);
        else
            k_loss_par<<<std::min(blocks_for(n), 1024), kThreads>>>(kind, A, T, static_cast<long>(n), g_dsum);
        after_launch();
    }
    double h = 0;
    CK(cudaMemcpy(&h, g_dsum, sizeof h, cudaMemcpyDeviceToHost));
    return h;
}

int cores_per_sm(int major, int minor) {
    if (major == 7) return 64;
    if (major == 8) return minor == 0 ? 64 : 128;
    if (major == 6) return minor == 0 ? 64 : 128;
    return 128;  // 9.x, 10.x, 12.x
}

}  // namespace

namespace mat {

bool is_gpu() { return true; }

double init(int device, bool exact, DeviceInfo* info) {
    const auto t0 = std::chrono::steady_clock::now();
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    if (device < 0 || device >= n)
        throw std::runtime_error("--device " + std::to_string(device) + ": " + std::to_string(n) + " CUDA device(s) present");
    CK(cudaSetDevice(device));
    CK(cudaFree(nullptr));  // creates the context
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_exact = exact;
    std::size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    g_free0 = free_b;
    g_peak = 0;
    CK(cudaEventCreate(&g_ev0));
    CK(cudaEventCreate(&g_ev1));
    g_dsum = static_cast<double*>(alloc_bytes(sizeof(double)));
    g_icount = static_cast<unsigned long long*>(alloc_bytes(sizeof(unsigned long long)));
    g_inited = true;
    if (info) {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, device));
        int clock_khz = 0, integrated = 0;
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device);
        info->name = p.name;
        info->device = device;
        info->cc_major = p.major;
        info->cc_minor = p.minor;
        info->sms = p.multiProcessorCount;
        info->clock_mhz = clock_khz / 1000.0;
        info->peak_gflops = 2.0 * cores_per_sm(p.major, p.minor) * p.multiProcessorCount * info->clock_mhz / 1000.0;
        info->mem_total = total_b;
        info->integrated = integrated != 0;
    }
    return ms;
}

void synchronize() { CK(cudaDeviceSynchronize()); }
std::size_t peak_device_bytes() { return g_peak; }

Timer::Timer() : impl_(new cudaEvent_t[2]) {
    auto* e = static_cast<cudaEvent_t*>(impl_);
    CK(cudaEventCreate(&e[0]));
    CK(cudaEventCreate(&e[1]));
    start();
}
Timer::~Timer() {
    auto* e = static_cast<cudaEvent_t*>(impl_);
    cudaEventDestroy(e[0]);
    cudaEventDestroy(e[1]);
    delete[] e;
}
void Timer::start() { CK(cudaEventRecord(static_cast<cudaEvent_t*>(impl_)[0])); }
double Timer::stop_ms() {
    auto* e = static_cast<cudaEvent_t*>(impl_);
    CK(cudaEventRecord(e[1]));
    CK(cudaEventSynchronize(e[1]));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e[0], e[1]));
    return ms;
}

void set_kernel_timing(bool on) { g_timing = on; }
void kernel_reset() { g_ops.clear(); }
void kernel_report(std::FILE* out) {
    for (const auto& kv : g_ops)
        std::fprintf(out, "KERNEL op=%s calls=%ld ms=%.3f gflop=%.4f gflops=%.2f\n", kv.first.c_str(), kv.second.calls,
                     kv.second.ms, kv.second.flop / 1e9, kv.second.ms > 0 ? kv.second.flop / 1e6 / kv.second.ms : 0.0);
}

// ---- memory ----
void* alloc_bytes(std::size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes ? bytes : 1));
    CK(cudaMemset(p, 0, bytes ? bytes : 1));
    if (g_inited || g_free0) track_memory();
    return p;
}
void release(void* p) {
    if (p) cudaFree(p);
}
void to_device(void* dst, const void* src, std::size_t bytes) {
    if (bytes) CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}
void to_host(void* dst, const void* src, std::size_t bytes) {
    if (bytes) CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
void copy(void* dst, const void* src, std::size_t bytes) {
    if (bytes) CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

// ---- data movement ----
void gather_rows(const real* X, const int* idx, real* out, std::size_t B, std::size_t d) {
    OpTimer t("gather", 0);
    k_gather_rows<<<blocks_for(B * d), kThreads>>>(X, idx, out, static_cast<long>(B), static_cast<long>(d));
    after_launch();
}
void gather_labels(const int* y, const int* idx, int* out, std::size_t B) {
    OpTimer t("gather", 0);
    k_gather_labels<<<blocks_for(B), kThreads>>>(y, idx, out, static_cast<long>(B));
    after_launch();
}
void make_targets(const int* y, real* T, std::size_t B, std::size_t K) {
    OpTimer t("targets", 0);
    k_make_targets<<<blocks_for(B * K), kThreads>>>(y, T, static_cast<long>(B), static_cast<long>(K));
    after_launch();
}
void argmax_rows(const real* A, int* out, std::size_t B, std::size_t K) {
    OpTimer t("argmax", 0);
    k_argmax<<<blocks_for(B), kThreads>>>(A, out, static_cast<long>(B), static_cast<long>(K));
    after_launch();
}
std::size_t count_equal(const int* a, const int* b, std::size_t n) {
    CK(cudaMemsetAsync(g_icount, 0, sizeof *g_icount));
    if (n) {
        k_count_equal<<<std::min(blocks_for(n), 1024), kThreads>>>(a, b, static_cast<long>(n), g_icount);
        after_launch();
    }
    unsigned long long h = 0;
    CK(cudaMemcpy(&h, g_icount, sizeof h, cudaMemcpyDeviceToHost));
    return static_cast<std::size_t>(h);
}

// ---- arithmetic ----
void matmul(const real* A, const real* B, real* C, std::size_t M, std::size_t K, std::size_t N) {
    OpTimer t("matmul", 2.0 * M * K * N);
    gemm::launch<true>(A, static_cast<long>(K), 1, B, static_cast<long>(N), 1, C, static_cast<int>(M), static_cast<int>(K),
                       static_cast<int>(N));
    after_launch();
}
void outer_product_accumulate(const real* X, const real* D, real* G, std::size_t M, std::size_t K, std::size_t N) {
    OpTimer t("matmul_at_b", 2.0 * M * K * N);
    gemm::launch<true>(X, 1, static_cast<long>(K), D, static_cast<long>(N), 1, G, static_cast<int>(K), static_cast<int>(M),
                       static_cast<int>(N));
    after_launch();
}
void matmul_a_bt(const real* A, const real* B, real* C, std::size_t M, std::size_t N, std::size_t K) {
    OpTimer t("matmul_a_bt", 2.0 * M * K * N);
    // exact: products rounded separately (as on the CPU); fast: fused multiply-add
    if (g_exact)
        gemm::launch<false>(A, static_cast<long>(N), 1, B, 1, static_cast<long>(N), C, static_cast<int>(M),
                            static_cast<int>(N), static_cast<int>(K));
    else
        gemm::launch<true>(A, static_cast<long>(N), 1, B, 1, static_cast<long>(N), C, static_cast<int>(M),
                           static_cast<int>(N), static_cast<int>(K));
    after_launch();
}
void column_sum(const real* D, real* g, std::size_t M, std::size_t N) {
    OpTimer t("column_sum", 1.0 * M * N);
    k_column_sum<<<blocks_for(N), kThreads>>>(D, g, static_cast<long>(M), static_cast<long>(N));
    after_launch();
}
void add_bias(real* Z, const real* b, std::size_t M, std::size_t N) {
    OpTimer t("bias_add", 1.0 * M * N);
    k_add_bias<<<blocks_for(M * N), kThreads>>>(Z, b, static_cast<long>(M), static_cast<long>(N));
    after_launch();
}
void activation_forward(Activation f, const real* Z, real* A, std::size_t n) {
    OpTimer t("activation_fwd", 1.0 * n);
    const int fi = f == Activation::Sigmoid ? 0 : f == Activation::Tanh ? 1 : 2;
    if (g_exact)
        k_act_fwd<true><<<blocks_for(n), kThreads>>>(fi, Z, A, static_cast<long>(n));
    else
        k_act_fwd<false><<<blocks_for(n), kThreads>>>(fi, Z, A, static_cast<long>(n));
    after_launch();
}
void activation_backward(Activation f, const real* A, real* D, std::size_t n) {
    OpTimer t("activation_bwd", 2.0 * n);
    const int fi = f == Activation::Sigmoid ? 0 : f == Activation::Tanh ? 1 : 2;
    k_act_bwd<<<blocks_for(n), kThreads>>>(fi, A, D, static_cast<long>(n));
    after_launch();
}
void softmax_rows(const real* Z, real* A, std::size_t M, std::size_t N) {
    OpTimer t("softmax", 3.0 * M * N);
    if (g_exact)
        k_softmax<true><<<blocks_for(M), kThreads>>>(Z, A, static_cast<long>(M), static_cast<long>(N));
    else
        k_softmax<false><<<blocks_for(M), kThreads>>>(Z, A, static_cast<long>(M), static_cast<long>(N));
    after_launch();
}
void scaled_difference(const real* A, const real* T, real* D, std::size_t n, real scale) {
    OpTimer t("output_error", 2.0 * n);
    k_scaled_difference<<<blocks_for(n), kThreads>>>(A, T, D, static_cast<long>(n), scale);
    after_launch();
}
double cross_entropy_sum(const real* A, const real* T, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    return loss_sum(0, A, T, n);
}
double squared_error_sum(const real* A, const real* T, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    return 0.5 * loss_sum(1, A, T, n);
}
double sum_squares(const real* x, std::size_t n) {
    OpTimer t("loss", 2.0 * n);
    return loss_sum(2, x, x, n);
}
void axpy(real a, const real* x, real* y, std::size_t n) {
    OpTimer t("l2_grad", 2.0 * n);
    k_axpy<<<blocks_for(n), kThreads>>>(a, x, y, static_cast<long>(n));
    after_launch();
}
void sgd_update(real* w, const real* g, real* v, std::size_t n, real lr, real momentum) {
    OpTimer t("sgd_update", 3.0 * n);
    k_sgd<<<blocks_for(n), kThreads>>>(w, g, v, static_cast<long>(n), lr, momentum);
    after_launch();
}
void fill_zero(real* y, std::size_t n) {
    if (n) CK(cudaMemsetAsync(y, 0, n * sizeof(real)));
}

}  // namespace mat
