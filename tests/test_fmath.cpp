// Exhaustive check of src/fmath.h against the host libm: every one of the 2^32 float
// inputs, for expf and tanhf. Prints the number of results whose bits differ (two
// NaNs count as equal) and the largest difference in ulps.
//   usage: test_fmath [--strict] [threads]
// fnn uses fmath.h, not libm, on every machine, so a difference from this host's libm is
// informational (e.g. the Jetson's glibc 2.39 tanhf is not correctly rounded, 2.43's is):
// CPU and GPU builds still agree. With --strict (the dev machine, glibc 2.43 on x86-64),
// any difference is an error, because fmath.h was written to equal that libm exactly.
#pragma GCC optimize("fp-contract=off")
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "../src/fmath.h"

static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

struct Stat { uint64_t diff = 0; int64_t max_ulp = 0; uint32_t first = 0; };

template <class F, class G>
static Stat sweep(F mine, G ref, unsigned nthreads) {
    std::vector<Stat> st(nthreads);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nthreads; ++t)
        th.emplace_back([&, t] {
            const uint64_t lo = (uint64_t(1) << 32) * t / nthreads, hi = (uint64_t(1) << 32) * (t + 1) / nthreads;
            for (uint64_t u = lo; u < hi; ++u) {
                float x; uint32_t ux = uint32_t(u); std::memcpy(&x, &ux, 4);
                const float a = mine(x), b = ref(x);
                if (bits(a) == bits(b) || (std::isnan(a) && std::isnan(b))) continue;
                Stat& s = st[t];
                if (!s.diff) s.first = ux;
                ++s.diff;
                const int64_t d = std::llabs(int64_t(int32_t(bits(a))) - int64_t(int32_t(bits(b))));
                if (d > s.max_ulp) s.max_ulp = d;
            }
        });
    for (auto& t : th) t.join();
    Stat r;
    for (auto& s : st) { if (s.diff && !r.diff) r.first = s.first; r.diff += s.diff; if (s.max_ulp > r.max_ulp) r.max_ulp = s.max_ulp; }
    return r;
}

int main(int argc, char** argv) {
    bool strict = false;
    unsigned n = std::thread::hardware_concurrency();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--strict") == 0) strict = true;
        else n = unsigned(std::atoi(argv[i]));
    }
    if (!n) n = 4;
    int bad = 0;
    auto report = [&](const char* name, Stat s) {
        float x; std::memcpy(&x, &s.first, 4);
        std::printf("FMATH %-6s inputs=4294967296 differing=%llu max_ulp=%lld%s\n", name, (unsigned long long)s.diff,
                    (long long)s.max_ulp, s.diff ? "" : "  (bit-identical to libm)");
        if (s.diff) std::printf("       first differing input: %a\n", x);
        bad |= s.diff != 0;
    };
    report("expf", sweep([](float x) { return fmath::expf(x); }, [](float x) { return ::expf(x); }, n));
    report("tanhf", sweep([](float x) { return fmath::tanhf(x); }, [](float x) { return ::tanhf(x); }, n));
    if (bad && !strict)
        std::printf("note: fmath.h differs from this host's libm; fnn uses fmath.h on every machine, so ./fnn and\n"
                    "      ./fnn_cuda --exact still agree (only the comparison with this libm is affected).\n");
    return strict ? bad : 0;
}
