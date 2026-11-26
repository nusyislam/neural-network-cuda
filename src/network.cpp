#include "network.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Construction and initialization
// ---------------------------------------------------------------------------

Network::Network(const std::vector<std::size_t>& sizes, Activation hidden, OutputMode out) : out_mode_(out) {
    if (sizes.size() < 3) throw std::runtime_error("network needs an input layer, at least one hidden layer and an output layer");
    for (std::size_t l = 0; l + 1 < sizes.size(); ++l) {
        if (sizes[l] == 0 || sizes[l + 1] == 0) throw std::runtime_error("layer sizes must be positive");
        Layer L;
        L.n_in = sizes[l];
        L.n_out = sizes[l + 1];
        bool is_output = (l + 2 == sizes.size());
        L.act = is_output ? Activation::Sigmoid : hidden;  // output act only used in Sigmoid mode
        L.W.assign(L.n_in * L.n_out, 0);
        L.b.assign(L.n_out, 0);
        L.dW.assign(L.W.size(), 0);
        L.db.assign(L.b.size(), 0);
        L.vW.assign(L.W.size(), 0);
        L.vb.assign(L.b.size(), 0);
        layers_.push_back(std::move(L));
    }
}

namespace {
// Portable random numbers (identical on every compiler/standard library).
double uniform01(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); }
double uniform(std::mt19937_64& rng, double a, double b) { return a + (b - a) * uniform01(rng); }
double normal(std::mt19937_64& rng) {  // Box-Muller
    double u1 = uniform01(rng), u2 = uniform01(rng);
    if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}
}  // namespace

void Network::init_weights(InitMode mode, std::mt19937_64& rng) {
    for (Layer& L : layers_) {
        double fan_in = static_cast<double>(L.n_in), fan_out = static_cast<double>(L.n_out);
        switch (mode) {
            case InitMode::Uniform:
                // Textbook style: small random numbers in [-0.5, 0.5] for weights and biases.
                for (real& w : L.W) w = static_cast<real>(uniform(rng, -0.5, 0.5));
                for (real& b : L.b) b = static_cast<real>(uniform(rng, -0.5, 0.5));
                break;
            case InitMode::Xavier: {
                double r = std::sqrt(6.0 / (fan_in + fan_out));  // Glorot uniform
                for (real& w : L.W) w = static_cast<real>(uniform(rng, -r, r));
                for (real& b : L.b) b = 0;
                break;
            }
            case InitMode::He: {
                double s = std::sqrt(2.0 / fan_in);  // He normal
                for (real& w : L.W) w = static_cast<real>(s * normal(rng));
                for (real& b : L.b) b = 0;
                break;
            }
        }
        mat::fill_zero(L.vW.data(), L.vW.size());
        mat::fill_zero(L.vb.data(), L.vb.size());
    }
}

void Network::ensure_batch(std::size_t B) {
    if (B <= batch_cap_) return;
    for (Layer& L : layers_) {
        L.Z.assign(B * L.n_out, 0);
        L.A.assign(B * L.n_out, 0);
        L.D.assign(B * L.n_out, 0);
    }
    batch_cap_ = B;
}

std::size_t Network::param_count() const {
    std::size_t n = 0;
    for (const Layer& L : layers_) n += L.W.size() + L.b.size();
    return n;
}

// ---------------------------------------------------------------------------
// Forward pass
//   I_j = sum_i w_ij O_i + theta_j       (matmul + add_bias)
//   O_j = f(I_j)                         (activation_forward or softmax)
// ---------------------------------------------------------------------------

const real* Network::forward(const real* X, std::size_t B) {
    ensure_batch(B);
    const real* input = X;  // outputs O_i of the previous layer, [B x n_in]
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        Layer& L = layers_[l];
        bool is_output = (l + 1 == layers_.size());
        mat::matmul(input, L.W.data(), L.Z.data(), B, L.n_in, L.n_out);
        mat::add_bias(L.Z.data(), L.b.data(), B, L.n_out);
        if (is_output && out_mode_ == OutputMode::Softmax) {
            mat::softmax_rows(L.Z.data(), L.A.data(), B, L.n_out);
        } else {
            mat::activation_forward(L.act, L.Z.data(), L.A.data(), B * L.n_out);
        }
        input = L.A.data();
    }
    return layers_.back().A.data();
}

double Network::loss(const real* T, std::size_t B, real l2) const {
    const Layer& out = layers_.back();
    std::size_t n = B * out.n_out;
    double s = out_mode_ == OutputMode::Softmax ? mat::cross_entropy_sum(out.A.data(), T, n)
                                                : mat::squared_error_sum(out.A.data(), T, n);
    s /= static_cast<double>(B);
    if (l2 != 0) {
        double w2 = 0;
        for (const Layer& L : layers_) w2 += mat::sum_squares(L.W.data(), L.W.size());
        s += 0.5 * static_cast<double>(l2) * w2;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Backward pass
//
// The batch loss is the mean over the B tuples of the per-tuple error E,
// plus (l2/2) * sum of squared weights (biases are not regularized):
//   softmax output:  E = -sum_j T_j log O_j
//   sigmoid output:  E = 1/2 sum_j (T_j - O_j)^2     (Han/Kamber)
//
// We store D_j = dE/dI_j / B. In the textbook's notation Err_j = -dE/dI_j,
// so for B = 1, D_j = -Err_j, and the update w_ij -= lr * dE/dw_ij becomes
// the textbook's w_ij += l * Err_j * O_i.
// ---------------------------------------------------------------------------

void Network::backward(const real* X, const real* T, std::size_t B, real l2) {
    const std::size_t nl = layers_.size();
    const real inv_B = real(1) / static_cast<real>(B);

    // Step 1: error terms of the output units.
    Layer& out = layers_.back();
    const std::size_t n_out_elems = B * out.n_out;
    // Both modes start from (O_j - T_j) / B ...
    mat::scaled_difference(out.A.data(), T, out.D.data(), n_out_elems, inv_B);
    if (out_mode_ == OutputMode::Sigmoid) {
        // ... sigmoid + squared error multiplies by O_j (1 - O_j):
        //     Err_j = O_j (1 - O_j) (T_j - O_j)
        mat::activation_backward(Activation::Sigmoid, out.A.data(), out.D.data(), n_out_elems);
    }
    // (softmax + cross-entropy: dE/dI_j = O_j - T_j exactly, nothing more to do)

    // Step 2: error terms of the hidden units, from the output back to the first
    // hidden layer:  Err_j = f'(I_j) * sum_k Err_k w_jk.
    // No weight has been changed yet, so w_jk here are the weights that were used
    // in the forward pass (the weights from BEFORE this step's update).
    for (std::size_t l = nl - 1; l-- > 0;) {
        Layer& L = layers_[l];
        const Layer& next = layers_[l + 1];
        mat::matmul_a_bt(next.D.data(), next.W.data(), L.D.data(), B, next.n_out, next.n_in);
        mat::activation_backward(L.act, L.A.data(), L.D.data(), B * L.n_out);
    }

    // Step 3: gradients. dE/dw_ij = sum over the batch of O_i * D_j (an outer
    // product per tuple), dE/dtheta_j = sum of D_j; plus l2 * w_ij for weights.
    for (std::size_t l = 0; l < nl; ++l) {
        Layer& L = layers_[l];
        const real* input = l == 0 ? X : layers_[l - 1].A.data();
        mat::outer_product_accumulate(input, L.D.data(), L.dW.data(), B, L.n_in, L.n_out);
        mat::column_sum(L.D.data(), L.db.data(), B, L.n_out);
        if (l2 != 0) mat::axpy(l2, L.W.data(), L.dW.data(), L.W.size());
    }
}

// Step 4: update all weights and biases (only after every gradient is known).
void Network::update(real lr, real momentum) {
    for (Layer& L : layers_) {
        mat::sgd_update(L.W.data(), L.dW.data(), L.vW.data(), L.W.size(), lr, momentum);
        mat::sgd_update(L.b.data(), L.db.data(), L.vb.data(), L.b.size(), lr, momentum);
    }
}

double Network::train_step(const real* X, const real* T, std::size_t B, real lr, real momentum, real l2) {
    forward(X, B);
    double batch_loss = loss(T, B, l2);
    backward(X, T, B, l2);
    update(lr, momentum);
    return batch_loss;
}

// ---------------------------------------------------------------------------
// Targets and predictions
// ---------------------------------------------------------------------------

void Network::make_targets(const int* y, std::size_t B, std::vector<real>& T) const {
    const std::size_t K = n_outputs();
    T.assign(B * K, 0);
    for (std::size_t r = 0; r < B; ++r) {
        if (K == 1)
            T[r] = static_cast<real>(y[r]);  // binary, single sigmoid unit: target 0 or 1
        else
            T[r * K + static_cast<std::size_t>(y[r])] = 1;
    }
}

void Network::predict_classes(std::size_t B, int* out) const {
    const Layer& L = layers_.back();
    const std::size_t K = L.n_out;
    for (std::size_t r = 0; r < B; ++r) {
        const real* a = L.A.data() + r * K;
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

// ---------------------------------------------------------------------------
// Weight files
// ---------------------------------------------------------------------------

void Network::save_weights(const std::string& path) const {
    FILE* f = path == "-" ? stdout : std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write '" + path + "'");
    const int prec = sizeof(real) == 4 ? 9 : 17;  // enough digits to round-trip exactly
    std::fprintf(f, "# fnn weights. sizes:");
    std::fprintf(f, " %zu", layers_.front().n_in);
    for (const Layer& L : layers_) std::fprintf(f, " %zu", L.n_out);
    std::fprintf(f, "\n# per layer: 'layer <l> <n_in> <n_out>', n_in rows of w_ij (row i = from-unit i), then 1 row of biases theta_j\n");
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const Layer& L = layers_[l];
        std::fprintf(f, "layer %zu %zu %zu\n", l, L.n_in, L.n_out);
        for (std::size_t i = 0; i < L.n_in; ++i) {
            for (std::size_t j = 0; j < L.n_out; ++j)
                std::fprintf(f, "%s%.*g", j ? " " : "", prec, static_cast<double>(L.W[i * L.n_out + j]));
            std::fprintf(f, "\n");
        }
        for (std::size_t j = 0; j < L.n_out; ++j) std::fprintf(f, "%s%.*g", j ? " " : "", prec, static_cast<double>(L.b[j]));
        std::fprintf(f, "\n");
    }
    if (f == stdout)
        std::fflush(f);
    else
        std::fclose(f);
}

void Network::load_weights(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open weight file '" + path + "'");
    // Collect all non-comment tokens.
    std::vector<std::string> tok;
    std::string line;
    while (std::getline(in, line)) {
        std::size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream ss(line);
        std::string t;
        while (ss >> t) tok.push_back(t);
    }
    std::size_t p = 0;
    auto next = [&](const char* what) -> const std::string& {
        if (p >= tok.size()) throw std::runtime_error("weight file '" + path + "' ended early (expected " + what + ")");
        return tok[p++];
    };
    auto num = [&](const char* what) -> double {
        const std::string& s = next(what);
        char* end = nullptr;
        double v = std::strtod(s.c_str(), &end);
        if (end != s.c_str() + s.size()) throw std::runtime_error("weight file '" + path + "': bad number '" + s + "'");
        return v;
    };
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        Layer& L = layers_[l];
        if (next("'layer'") != "layer") throw std::runtime_error("weight file '" + path + "': expected 'layer'");
        std::size_t li = static_cast<std::size_t>(num("layer index"));
        std::size_t ni = static_cast<std::size_t>(num("n_in"));
        std::size_t no = static_cast<std::size_t>(num("n_out"));
        if (li != l || ni != L.n_in || no != L.n_out) {
            std::ostringstream m;
            m << "weight file '" << path << "': layer " << li << " is " << ni << "x" << no << ", but the network's layer " << l
              << " is " << L.n_in << "x" << L.n_out << " (check --hidden and the data's feature/class count)";
            throw std::runtime_error(m.str());
        }
        for (real& w : L.W) w = static_cast<real>(num("weight"));
        for (real& b : L.b) b = static_cast<real>(num("bias"));
        mat::fill_zero(L.vW.data(), L.vW.size());
        mat::fill_zero(L.vb.data(), L.vb.size());
    }
    if (p != tok.size()) throw std::runtime_error("weight file '" + path + "' has more layers/values than the network");
}
