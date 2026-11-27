#include "gradcheck.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "network.h"

namespace {

const char* act_name(Activation a) {
    switch (a) {
        case Activation::Sigmoid: return "sigmoid";
        case Activation::Tanh: return "tanh";
        case Activation::Relu: return "relu";
    }
    return "?";
}

std::string shape_str(const std::vector<std::size_t>& s) {
    std::string r;
    for (std::size_t i = 0; i < s.size(); ++i) r += (i ? "-" : "") + std::to_string(s[i]);
    return r;
}

double rand_sym(std::mt19937_64& rng, double a) {
    return a * (2.0 * (static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0)) - 1.0);
}

// Smallest |pre-activation| over the hidden ReLU units for one input row.
double relu_margin(Network& net, const real* x, std::size_t d) {
    mat::Buffer<real> xb;
    xb.upload(std::vector<real>(x, x + d));
    net.forward(xb.data(), 1);
    double m = INFINITY;
    const auto& Ls = net.layers();
    for (std::size_t l = 0; l + 1 < Ls.size(); ++l)
        if (Ls[l].act == Activation::Relu) {
            const std::vector<real> Z = Ls[l].Z.host();
            for (std::size_t j = 0; j < Ls[l].n_out; ++j) m = std::min(m, std::fabs(static_cast<double>(Z[j])));
        }
    return m;
}

// Sign pattern of all hidden ReLU pre-activations for the current batch (ReLU kink detector).
std::vector<bool> hidden_signs(const Network& net, std::size_t B) {
    std::vector<bool> s;
    const auto& Ls = net.layers();
    for (std::size_t l = 0; l + 1 < Ls.size(); ++l)
        if (Ls[l].act == Activation::Relu) {
            const std::vector<real> Z = Ls[l].Z.host();
            for (std::size_t i = 0; i < B * Ls[l].n_out; ++i) s.push_back(Z[i] > 0);
        }
    return s;
}

// Returns the max relative error against the 4th-order stencil; worst2 receives it for the plain 2-point stencil.
// X and T are backend memory; parameters are perturbed one at a time with single-element
// uploads, so this also works for a device backend.
double check_one(Network& net, const mat::Buffer<real>& X, const mat::Buffer<real>& T, std::size_t B, real l2,
                 std::size_t& n_checked, double& worst2, int& kinks) {
    worst2 = 0;
    kinks = 0;
    net.forward(X.data(), B);
    net.backward(X.data(), T.data(), B, l2);

    double worst = 0;
    const std::vector<bool> signs0 = hidden_signs(net, B);
    // Loss with one parameter temporarily set to p0 + delta.
    auto set = [](real* p, double v) {
        const real x = static_cast<real>(v);
        mat::to_device(p, &x, sizeof x);
    };
    auto loss_at = [&](real* p, double p0, double delta) {
        set(p, p0 + delta);
        net.forward(X.data(), B);
        if (hidden_signs(net, B) != signs0) ++kinks;
        return net.loss(T.data(), B, l2);
    };
    for (Layer& L : net.layers()) {
        // Copy the analytic gradients so nothing below can disturb them.
        const std::vector<real> gW = L.dW.host(), gb = L.db.host(), W0 = L.W.host(), b0 = L.b.host();
        auto probe = [&](real* p, real value, real analytic) {
            const double p0 = static_cast<double>(value);
            // Plain central difference (L(p+h) - L(p-h)) / 2h, h = 1e-5.
            const double h2 = 1e-5;
            double fd2 = (loss_at(p, p0, h2) - loss_at(p, p0, -h2)) / (2 * h2);
            // Fourth-order central difference with h = 1e-3:
            //   [8(L(p+h) - L(p-h)) - (L(p+2h) - L(p-2h))] / 12h
            // Truncation error O(h^4) lets h be larger, so round-off in the loss
            // (~1e-16 * L / h) is ~100x smaller than for the plain stencil.
            const double h4 = 1e-3;
            double fd4 = (8 * (loss_at(p, p0, h4) - loss_at(p, p0, -h4)) - (loss_at(p, p0, 2 * h4) - loss_at(p, p0, -2 * h4))) /
                         (12 * h4);
            set(p, p0);
            const double a = static_cast<double>(analytic);
            // Relative error with a small floor so gradients that are ~0 in both
            // computations do not divide by zero.
            auto rel = [&](double n) { return std::fabs(a - n) / std::max({std::fabs(a), std::fabs(n), 1e-7}); };
            worst2 = std::max(worst2, rel(fd2));
            worst = std::max(worst, rel(fd4));
            ++n_checked;
        };
        for (std::size_t i = 0; i < L.W.size(); ++i) probe(L.W.data() + i, W0[i], gW[i]);
        for (std::size_t i = 0; i < L.b.size(); ++i) probe(L.b.data() + i, b0[i], gb[i]);
    }
    return worst;
}

}  // namespace

int run_gradcheck(std::uint64_t seed, double tol) {
    if (sizeof(real) != sizeof(double))
        std::printf("WARNING: this binary uses float; finite differences need double. Use ./fnn_f64 gradcheck.\n");

    // Layer shapes {inputs, hidden..., classes}. For --output sigmoid with 2 classes
    // the network has a single output unit.
    const std::vector<std::vector<std::size_t>> shapes = {
        {2, 3, 2}, {4, 5, 3}, {3, 6, 4, 5}, {5, 4, 3, 3, 2}, {6, 8, 2}};
    const Activation acts[] = {Activation::Sigmoid, Activation::Tanh, Activation::Relu};
    const OutputMode outs[] = {OutputMode::Softmax, OutputMode::Sigmoid};
    const real l2s[] = {0, real(0.05)};
    const std::size_t B = 7;

    std::mt19937_64 rng(seed);
    double overall = 0;
    std::size_t total_params = 0;
    int n_cfg = 0, n_fail = 0;
    double overall2 = 0;
    long total_kinks = 0;
    std::printf("max relative error |backprop - FD| / max(|backprop|, |FD|, 1e-7) over all weights and biases;\n"
                "fd4: 4th-order central difference (h=1e-3, pass/fail), fd2: plain central difference (h=1e-5, for reference)\n");
    std::printf("%-12s %-8s %-8s %-5s %7s %12s %12s %s\n", "shape", "hidden", "output", "l2", "params", "fd4_rel_err",
                "fd2_rel_err", "status");
    for (const auto& shape : shapes) {
        const std::size_t K = shape.back();
        for (OutputMode om : outs) {
            std::vector<std::size_t> sizes = shape;
            if (om == OutputMode::Sigmoid && K == 2) sizes.back() = 1;
            for (Activation act : acts) {
                for (real l2 : l2s) {
                    Network net(sizes, act, om);
                    net.init_weights(InitMode::Xavier, rng);
                    for (Layer& L : net.layers()) {  // non-zero biases so they are exercised too
                        std::vector<real> b(L.b.size());
                        for (real& x : b) x = static_cast<real>(rand_sym(rng, 0.5));
                        L.b.upload(b);
                    }
                    // Random inputs. ReLU is not differentiable at 0, and a finite difference
                    // that straddles the kink is meaningless, so for ReLU networks each row
                    // is redrawn until every hidden pre-activation is at least 0.05 from 0
                    // (perturbations of 2e-3 cannot then cross it; verified per probe below).
                    const std::size_t d = sizes.front();
                    std::vector<real> X(B * d);
                    for (std::size_t r = 0; r < B; ++r) {
                        for (int tries = 0;; ++tries) {
                            for (std::size_t k = 0; k < d; ++k) X[r * d + k] = static_cast<real>(rand_sym(rng, 1.5));
                            if (act != Activation::Relu || tries >= 10000 || relu_margin(net, X.data() + r * d, d) >= 0.05) break;
                        }
                    }
                    std::vector<int> y(B);
                    for (std::size_t r = 0; r < B; ++r) y[r] = static_cast<int>(rng() % K);
                    mat::Buffer<int> yb;
                    yb.upload(y);
                    mat::Buffer<real> Xb, T(B * net.n_outputs());
                    Xb.upload(X);
                    net.make_targets(yb.data(), B, T.data());

                    std::size_t n_checked = 0;
                    double err2 = 0;
                    int kinks = 0;
                    double err = check_one(net, Xb, T, B, l2, n_checked, err2, kinks);
                    total_kinks += kinks;
                    overall2 = std::max(overall2, err2);
                    total_params += n_checked;
                    overall = std::max(overall, err);
                    bool ok = err < tol && kinks == 0;  // a kink crossing invalidates the comparison
                    ++n_cfg;
                    if (!ok) ++n_fail;
                    std::printf("%-12s %-8s %-8s %-5g %7zu %12.3e %12.3e %s\n", shape_str(sizes).c_str(), act_name(act),
                                om == OutputMode::Softmax ? "softmax" : "sigmoid", static_cast<double>(l2), n_checked, err,
                                err2, ok ? "ok" : "FAIL");
                    if (kinks) std::printf("  note: %d finite-difference evaluations crossed a ReLU kink\n", kinks);
                }
            }
        }
    }
    std::printf("GRADCHECK configs=%d failed=%d params_checked=%zu max_rel_err=%.3e (fd2: %.3e) relu_kink_crossings=%ld tol=%.0e %s\n",
                n_cfg, n_fail, total_params, overall, overall2, total_kinks, tol, n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
