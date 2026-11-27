// fmath.h - expf and tanhf with a fixed, explicit sequence of IEEE operations,
// usable on the host (./fnn) and in CUDA kernels (./fnn_cuda --exact).
//
// Why: the network's float results depend on exp and tanh. A CUDA kernel calling
// CUDA's expf/tanhf (up to 2 ulp error) cannot reproduce the CPU's libm bit for bit,
// and libm itself differs between glibc versions and architectures (the Jetson's
// glibc 2.39 tanhf is not the x86 dev machine's 2.43 one). So both builds use these
// ports, written so every operation and every fused multiply-add is explicit.
//
//   fnn_expf  = glibc's expf (sysdeps/ieee754/flt-32/e_expf.c, table + degree-3
//               polynomial in double; the x86-64 FMA variant that glibc dispatches to
//               on this machine), ULP error 0.502.
//   fnn_tanhf = glibc 2.43's tanhf, the correctly rounded CORE-MATH version
//               (sysdeps/ieee754/flt-32/s_tanhf.c), rational approximation in double.
//
// tests/test_fmath.cpp (part of `make test`) checks both against the host's libm on
// all 2^32 float inputs and reports any difference; on the dev machine (glibc 2.43,
// x86-64 with FMA) they are identical, so ./fnn's results are unchanged.
//
// Every operation is a single IEEE operation: FNN_FMA is a fused multiply-add,
// a * b and a + b are separate, rounded operations. Files including this header must
// be compiled without floating-point contraction (matrix.cpp uses
// #pragma GCC optimize("fp-contract=off"); the CUDA build uses -fmad=false).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define FNN_HD __host__ __device__ __forceinline__
#else
#include <cmath>
#define FNN_HD inline
#endif

namespace fmath {

#if defined(__CUDA_ARCH__)
FNN_HD double fma_d(double a, double b, double c) { return __fma_rn(a, b, c); }
FNN_HD float fma_f(float a, float b, float c) { return __fmaf_rn(a, b, c); }
FNN_HD uint32_t asuint(float x) { return __float_as_uint(x); }
FNN_HD uint64_t asuint64(double x) { return static_cast<uint64_t>(__double_as_longlong(x)); }
FNN_HD double asdouble(uint64_t u) { return __longlong_as_double(static_cast<long long>(u)); }
FNN_HD float copysign_f(float a, float b) { return copysignf(a, b); }
FNN_HD float fabs_f(float a) { return fabsf(a); }
#else
FNN_HD double fma_d(double a, double b, double c) { return std::fma(a, b, c); }
FNN_HD float fma_f(float a, float b, float c) { return std::fma(a, b, c); }
FNN_HD uint32_t asuint(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
FNN_HD uint64_t asuint64(double x) { uint64_t u; std::memcpy(&u, &x, 8); return u; }
FNN_HD double asdouble(uint64_t u) { double x; std::memcpy(&x, &u, 8); return x; }
FNN_HD float copysign_f(float a, float b) { return std::copysign(a, b); }
FNN_HD float fabs_f(float a) { return std::fabs(a); }
#endif

// glibc's __exp2f_data (e_exp2f_data.c), N = 32 table entries:
// tab[i] = uint(2^(i/N)) - (i << 52-5)
#define FNN_EXPF_TAB                                                                            \
    {0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL, \
     0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL, \
     0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL, \
     0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL, \
     0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL, \
     0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL, \
     0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL, \
     0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL}
#if defined(__CUDACC__)
__device__ __constant__ static const uint64_t kExpTabDev[32] = FNN_EXPF_TAB;
#endif
static const uint64_t kExpTabHost[32] = FNN_EXPF_TAB;

FNN_HD uint64_t expf_tab(uint64_t i) {
#if defined(__CUDA_ARCH__)
    return kExpTabDev[i];
#else
    return kExpTabHost[i];
#endif
}

// glibc expf, FMA variant (__expf_fma). Fused: the three polynomial multiply-adds and
// the reduction step (InvLn2N * x is fused into both of its uses); everything else is
// separately rounded. Verified by tests/test_fmath.cpp.
FNN_HD float expf(float x) {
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
        if (x > 0x1.62e42ep6f) return __builtin_inff();  // overflow
        if (x < -0x1.9fe368p6f) return 0.0f;            // underflow
    }
    // z = InvLn2N * xd feeds only an add and a subtract, and GCC fuses it into both
    // (kd = z + SHIFT, r = z - kd), as in glibc's FMA build: verified exhaustively.
    double kd = fma_d(InvLn2N, xd, SHIFT);
    const uint64_t ki = asuint64(kd);
    kd = kd - SHIFT;
    const double r = fma_d(InvLn2N, xd, -kd);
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

// glibc 2.43 tanhf (CORE-MATH, correctly rounded). The two float fmaf calls are
// explicit in the source; the double polynomial is evaluated with fused
// multiply-adds as glibc's x86-64 build does (verified by test_fmath).
FNN_HD float tanhf(float x) {
    const double z = x;
    const uint32_t ux = asuint(x);
    const int e = (ux >> 23) & 0xff;
    if (e == 0xff) {
        if (ux << 9) return x + x;  // nan
        return (ux >> 31) ? -1.0f : 1.0f;
    }
    if (e < 115) {
        if (e < 102) {
            if ((ux << 1) == 0) return x;
            return fma_f(-x, fabs_f(x), x);
        }
        const float x2 = x * x;
        return fma_f(x, -0x1.555556p-2f * x2, x);
    }
    if ((ux << 1) > (0x41102cb3u << 1)) return copysign_f(1.0f, x) - copysign_f(0x1p-25f, x);
    const double z2 = z * z;
    const double z4 = z2 * z2;
    const double z8 = z4 * z4;
    constexpr double cn0 = 0x1p+0, cn1 = 0x1.30877b8b72d33p-3, cn2 = 0x1.694aa09ae9e5ep-8, cn3 = 0x1.4101377abb729p-14,
                     cn4 = 0x1.e0392b1db0018p-22, cn5 = 0x1.2533756e546f7p-30, cn6 = 0x1.d62e5abe6ae8ap-41,
                     cn7 = 0x1.b06be534182dep-54;
    constexpr double cd0 = 0x1p+0, cd1 = 0x1.ed99131b0ebeap-2, cd2 = 0x1.0d27ed6c95a69p-5, cd3 = 0x1.7cbdaca0e9fccp-11,
                     cd4 = 0x1.b4e60b892578ep-18, cd5 = 0x1.a6f707c5c71abp-26, cd6 = 0x1.35a8b6e2cd94cp-35,
                     cd7 = 0x1.ca8230677aa01p-47;
    double n0 = fma_d(z2, cn1, cn0);
    double n2 = fma_d(z2, cn3, cn2);
    double n4 = fma_d(z2, cn5, cn4);
    double n6 = fma_d(z2, cn7, cn6);
    n0 = fma_d(z4, n2, n0);
    n4 = fma_d(z4, n6, n4);
    n0 = fma_d(z8, n4, n0);
    double d0 = fma_d(z2, cd1, cd0);
    double d2 = fma_d(z2, cd3, cd2);
    double d4 = fma_d(z2, cd5, cd4);
    double d6 = fma_d(z2, cd7, cd6);
    d0 = fma_d(z4, d2, d0);
    d4 = fma_d(z4, d6, d4);
    d0 = fma_d(z8, d4, d0);
    const double r = z * n0 / d0;
    return static_cast<float>(r);
}

}  // namespace fmath
