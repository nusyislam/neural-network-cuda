// Exhaustive check of src/fmath.h against the host libm: every one of the 2^32 float
// inputs, for expf and tanhf. Prints the number of results whose bits differ (two
// NaNs count as equal) and the largest difference in ulps. Exit status 1 if any differ.
//   usage: test_fmath [threads]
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
    unsigned n = argc > 1 ? unsigned(std::atoi(argv[1])) : std::thread::hardware_concurrency();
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
    return bad;
}
