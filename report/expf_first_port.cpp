// Reproduces the first port of glibc's expf from the GPU work: identical to
// src/fmath.h's fmath::expf except that the reduction step was NOT fused, i.e.
//   z = InvLn2N * x (rounded); kd = z + SHIFT; r = z - kd
// instead of kd = fma(InvLn2N, x, SHIFT); r = fma(InvLn2N, x, -kd).
// Compares this variant and the final port with the host libm on all 2^32 inputs.
//   build: g++ -std=c++17 -O2 -march=native -pthread report/expf_first_port.cpp
#pragma GCC optimize("fp-contract=off")
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "../src/fmath.h"

static float expf_first(float x) {
    using namespace fmath;
    constexpr double InvLn2N = 0x1.71547652b82fep+0 * 32;
    constexpr double SHIFT = 0x1.8p+52;
    constexpr double C0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32;
    constexpr double C1 = 0x1.ebfce50fac4f3p-3 / 32 / 32;
    constexpr double C2 = 0x1.62e42ff0c52d6p-1 / 32;
    const double xd = x;
    const uint32_t abstop = (asuint(x) >> 20) & 0x7ff;
    if (abstop >= (asuint(88.0f) >> 20)) {
        if (asuint(x) == asuint(-__builtin_inff())) return 0.0f;
        if (abstop >= (asuint(__builtin_inff()) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return __builtin_inff();
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double z0 = InvLn2N * xd;  // rounded product (not fused)
    double kd = z0 + SHIFT;
    const uint64_t ki = asuint64(kd);
    kd = kd - SHIFT;
    const double r = z0 - kd;
    uint64_t t = expf_tab(ki % 32);
    t += ki << (52 - 5);
    const double s = asdouble(t);
    const double z = fma_d(C0, r, C1);
    const double r2 = r * r;
    double y = fma_d(C2, r, 1.0);
    y = fma_d(z, r2, y);
    y = y * s;
    return static_cast<float>(y);
}

static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

template <class F>
static void sweep(const char* name, F f) {
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<unsigned long long> nd(nt);
    std::vector<uint32_t> first(nt, 0);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for (uint64_t u = (1ULL << 32) * t / nt; u < (1ULL << 32) * (t + 1) / nt; ++u) {
                float x; uint32_t ux = uint32_t(u); std::memcpy(&x, &ux, 4);
                const float a = f(x), b = ::expf(x);
                if (bits(a) == bits(b) || (std::isnan(a) && std::isnan(b))) continue;
                if (!nd[t]) first[t] = ux;
                ++nd[t];
            }
        });
    for (auto& x : th) x.join();
    unsigned long long n = 0;
    std::printf("%s: inputs differing from libm expf:", name);
    for (unsigned t = 0; t < nt; ++t) {
        n += nd[t];
        if (nd[t]) { float x; std::memcpy(&x, &first[t], 4); std::printf(" [%a]", x); }
    }
    std::printf("  total %llu of 4294967296\n", n);
}

int main() {
    sweep("first port (reduction unfused)", expf_first);
    sweep("final port (src/fmath.h)      ", [](float x) { return fmath::expf(x); });
}
