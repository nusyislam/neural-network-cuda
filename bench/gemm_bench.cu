// gemm_bench.cu - reference micro-benchmark: fnn_cuda's tiled GEMM (src/gemm_kernel.cuh)
// vs cuBLAS SGEMM on the same shapes. cuBLAS is linked into this tool only, never into
// ./fnn_cuda.
//
// Shapes: the three products of one training step of the tuned covertype network
// (3 x 128 tanh, batch 128, 54 inputs, 7 classes) and square matrices for the
// large-problem limit. Each shape is timed over enough repetitions (cudaEvents) to
// take >= 50 ms; the output also checks that both give the same result.
//   usage: gemm_bench          prints one "GEMM ..." line per (shape, implementation)
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/gemm_kernel.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS %s: %d\n", #x, (int)s); std::exit(1); } } while (0)

struct Shape {
    std::string name;
    int M, K, N;  // C[M x N] = A[M x K] B[K x N], all row-major
};

template <class F>
double time_ms(F f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    f();  // warm-up
    CK(cudaDeviceSynchronize());
    int reps = 1;
    float ms = 0;
    for (;;) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms, a, b));
        if (ms >= 50 || reps >= (1 << 20)) break;
        reps *= 4;
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    const int cores = (p.major == 7 || (p.major == 8 && p.minor == 0)) ? 64 : 128;
    const double peak = 2.0 * cores * p.multiProcessorCount * clock_khz / 1e6;  // GFLOP/s
    std::printf("DEVICE name=\"%s\" cc=%d.%d sms=%d clock_mhz=%.0f peak_gflops=%.0f\n", p.name, p.major, p.minor,
                p.multiProcessorCount, clock_khz / 1000.0, peak);

    const std::vector<Shape> shapes = {
        {"fwd_in_54x128_b128", 128, 54, 128},    {"fwd_hid_128x128_b128", 128, 128, 128},
        {"fwd_out_128x7_b128", 128, 128, 7},     {"grad_54x128_b128", 54, 128, 128},
        {"grad_128x128_b128", 128, 128, 128},    {"backprop_128x128_b128", 128, 128, 128},
        {"square_512", 512, 512, 512},           {"square_1024", 1024, 1024, 1024},
        {"square_2048", 2048, 2048, 2048},       {"square_4096", 4096, 4096, 4096},
    };
    cublasHandle_t h;
    CB(cublasCreate(&h));
    for (const Shape& s : shapes) {
        std::vector<float> A(static_cast<size_t>(s.M) * s.K), B(static_cast<size_t>(s.K) * s.N);
        srand(1);
        for (float& x : A) x = (rand() / (float)RAND_MAX) - 0.5f;
        for (float& x : B) x = (rand() / (float)RAND_MAX) - 0.5f;
        float *dA, *dB, *dC1, *dC2;
        CK(cudaMalloc(&dA, A.size() * 4));
        CK(cudaMalloc(&dB, B.size() * 4));
        CK(cudaMalloc(&dC1, static_cast<size_t>(s.M) * s.N * 4));
        CK(cudaMalloc(&dC2, static_cast<size_t>(s.M) * s.N * 4));
        CK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
        const double flop = 2.0 * s.M * s.K * s.N;
        const double t_mine = time_ms([&] { gemm::launch<true>(dA, s.K, 1, dB, s.N, 1, dC1, s.M, s.K, s.N); });
        const float one = 1, zero = 0;
        // Row-major C = A B is column-major C^T = B^T A^T: pass B first.
        const double t_cublas = time_ms([&] {
            cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, s.N, s.M, s.K, &one, dB, s.N, dA, s.K, &zero, dC2, s.N);
        });
        std::vector<float> C1(static_cast<size_t>(s.M) * s.N), C2(C1.size());
        CK(cudaMemcpy(C1.data(), dC1, C1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C2.data(), dC2, C2.size() * 4, cudaMemcpyDeviceToHost));
        double maxdiff = 0;
        for (size_t i = 0; i < C1.size(); ++i) maxdiff = std::max(maxdiff, (double)std::fabs(C1[i] - C2[i]));
        for (int impl = 0; impl < 2; ++impl) {
            const double t = impl ? t_cublas : t_mine;
            std::printf("GEMM shape=%s M=%d K=%d N=%d impl=%s ms=%.5f gflops=%.1f pct_peak=%.1f max_abs_diff=%.2e\n",
                        s.name.c_str(), s.M, s.K, s.N, impl ? "cublas" : "fnn_tiled", t, flop / t / 1e6,
                        100.0 * flop / t / 1e6 / peak, maxdiff);
        }
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC1);
        cudaFree(dC2);
    }
    cublasDestroy(h);
    return 0;
}
