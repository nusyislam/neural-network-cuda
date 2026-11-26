// network.h - feedforward network trained with backpropagation.
//
// Notation follows Han, Kamber & Pei (Section 9.2):
//   I_j   net input of unit j          (Z below)
//   O_j   output of unit j             (A below)
//   Err_j error term of unit j         (Err_j = -dE/dI_j; we store D = dE/dI = -Err)
//   w_ij  weight from unit i (layer l) to unit j (layer l+1)
//   theta_j bias of unit j
//
// Layer l's weights are a flat row-major [n_in x n_out] array, so
// W[i * n_out + j] is w_ij. All heavy work goes through mat:: (matrix.h).
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "matrix.h"

enum class OutputMode { Softmax, Sigmoid };
enum class InitMode { Uniform, Xavier, He };

struct Layer {
    std::size_t n_in = 0, n_out = 0;
    Activation act = Activation::Sigmoid;  // unused for a softmax output layer
    std::vector<real> W, b;                // weights [n_in x n_out], biases [n_out]
    std::vector<real> dW, db;              // gradients of the batch loss
    std::vector<real> vW, vb;              // momentum velocities
    // Per-batch buffers, sized [batch x n_out]:
    std::vector<real> Z;  // net inputs I_j
    std::vector<real> A;  // outputs O_j
    std::vector<real> D;  // dE/dI_j (= -Err_j), "delta"
};

class Network {
public:
    // sizes = {n_inputs, hidden..., n_outputs}
    Network(const std::vector<std::size_t>& sizes, Activation hidden, OutputMode out);

    void init_weights(InitMode mode, std::mt19937_64& rng);

    // Forward pass on a batch X [B x n_inputs]; returns the output activations [B x n_out].
    const real* forward(const real* X, std::size_t B);

    // Mean loss over the batch for the current outputs (call after forward),
    // plus (l2/2) * sum of squared weights. T is the target matrix [B x n_out].
    double loss(const real* T, std::size_t B, real l2) const;

    // Backward pass (call after forward with the same X): fills dW, db of every
    // layer with the gradient of loss(T, B, l2). Does not change any weights.
    void backward(const real* X, const real* T, std::size_t B, real l2);

    // Applies the gradients computed by backward() to every layer.
    void update(real lr, real momentum);

    // One training step = forward + backward + update.
    double train_step(const real* X, const real* T, std::size_t B, real lr, real momentum, real l2);

    // Builds the target matrix for integer labels (one-hot, or a single 0/1 column
    // for a binary problem with a single sigmoid output unit).
    void make_targets(const int* y, std::size_t B, std::vector<real>& T) const;

    // Predicted class for each row of the current outputs (call after forward).
    void predict_classes(std::size_t B, int* out) const;

    std::size_t n_inputs() const { return layers_.front().n_in; }
    std::size_t n_outputs() const { return layers_.back().n_out; }
    std::size_t param_count() const;
    OutputMode output_mode() const { return out_mode_; }

    std::vector<Layer>& layers() { return layers_; }
    const std::vector<Layer>& layers() const { return layers_; }

    // Text weight file format (see README):  "layer <l> <n_in> <n_out>", then
    // n_in rows of n_out weights, then one row of n_out biases. '#' lines are comments.
    void save_weights(const std::string& path) const;  // "-" = stdout
    void load_weights(const std::string& path);

private:
    void ensure_batch(std::size_t B);

    std::vector<Layer> layers_;
    OutputMode out_mode_;
    std::size_t batch_cap_ = 0;
};
