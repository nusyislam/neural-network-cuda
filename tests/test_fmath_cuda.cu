// Exhaustive check of src/fmath.h on the GPU: for every one of the 2^32 float inputs,
// compares the device's fmath::expf / fmath::tanhf (used by ./fnn_cuda --exact) with
// the host's (used by ./fnn), and reports CUDA's own expf / tanhf (used by the fast
// mode) against the host's as well. Two NaNs count as equal.
//   usage: test_fmath_cuda [stride]    (stride > 1 checks every stride-th input only)
// Exit status 1 if the exact-mode functions differ anywhere.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "../src/fmath.h"

__global__ void k_eval(uint64_t lo, uint64_t stride, long n, int which, float* out) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)blockDim.x * gridDim.x) {
        const uint32_t u = static_cast<uint32_t>(lo + static_cast<uint64_t>(i) * stride);
        const float x = __uint_as_float(u);
        float r;
        switch (which) {
            case 0: r = fmath::expf(x); break;
            case 1: r = fmath::tanhf(x); break;
            case 2: r = ::expf(x); break;
            default: r = ::tanhf(x); break;
        }
        out[i] = r;
    }
}

static uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

int main(int argc, char** argv) {
    const uint64_t stride = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
    const uint64_t total = (uint64_t(1) << 32) / stride;
    const long chunk = 1L << 26;
    float* d = nullptr;
    if (cudaMalloc(&d, chunk * sizeof(float)) != cudaSuccess) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::vector<float> h(chunk);
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    const char* names[] = {"expf (exact: device fmath vs host fmath)", "tanhf (exact: device fmath vs host fmath)",
                           "expf (fast: CUDA expf vs host fmath)", "tanhf (fast: CUDA tanhf vs host fmath)"};
    int bad = 0;
    for (int which = 0; which < 4; ++which) {
        unsigned long long ndiff = 0;
        long long maxulp = 0;
        for (uint64_t c0 = 0; c0 < total; c0 += chunk) {
            const long n = static_cast<long>(std::min<uint64_t>(chunk, total - c0));
            k_eval<<<4096, 256>>>(c0 * stride, stride, n, which, d);
            cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<unsigned long long> nd(nt, 0);
            std::vector<long long> mu(nt, 0);
            std::vector<std::thread> th;
            for (unsigned t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    for (long i = n * t / nt; i < n * (t + 1) / nt; ++i) {
                        const uint32_t u = static_cast<uint32_t>((c0 + i) * stride);
                        float x;
                        std::memcpy(&x, &u, 4);
                        const float ref = (which % 2 == 0) ? fmath::expf(x) : fmath::tanhf(x);
                        const float g = h[i];
                        if (bits(g) == bits(ref) || (std::isnan(g) && std::isnan(ref))) continue;
                        ++nd[t];
                        const long long dd = std::llabs((long long)(int32_t)bits(g) - (long long)(int32_t)bits(ref));
                        mu[t] = std::max(mu[t], dd);
                    }
                });
            for (auto& x : th) x.join();
            for (unsigned t = 0; t < nt; ++t) {
                ndiff += nd[t];
                maxulp = std::max(maxulp, mu[t]);
            }
        }
        std::printf("FMATH_CUDA %-44s inputs=%llu differing=%llu max_ulp=%lld\n", names[which], (unsigned long long)total,
                    ndiff, maxulp);
        if (which < 2 && ndiff) bad = 1;
    }
    cudaFree(d);
    return bad;
}
