// main.cpp - command-line interface.
//
//   fnn train --train X.csv --test Y.csv [options]
//   fnn gradcheck [--seed N] [--tol T]
//
// Run `fnn --help` for the option list.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "data.h"
#include "gradcheck.h"
#include "network.h"

namespace {

const char* USAGE =
    "usage:\n"
    "  fnn train --train X.csv --test Y.csv [options]\n"
    "  fnn train --train D.csv --folds D.folds.csv --fold K [options]   (test on fold K, train on the rest)\n"
    "  fnn gradcheck [--seed N] [--tol T]\n"
    "\n"
    "data:\n"
    "  --categorical a,b       treat these attribute columns as categorical (default: inferred)\n"
    "  --scale zscore|none     standardize continuous columns with training mean/std [zscore]\n"
    "  --classes a,b,...       class labels in index order (default: sorted distinct labels)\n"
    "  --folds FILE --fold K   dtree-style folds file (row_index,fold) for --train\n"
    "  --dump-encoded PREFIX   write PREFIX.{train,val,test}.csv with the encoded inputs and class id\n"
    "network:\n"
    "  --hidden 32,16          hidden layer sizes (at least one)        [default 8]\n"
    "  --activation F          sigmoid | tanh | relu (hidden layers)   [sigmoid]\n"
    "  --output M              softmax (+cross-entropy) | sigmoid (+squared error) [softmax]\n"
    "  --init I                uniform (textbook, [-0.5,0.5]) | xavier | he [uniform]\n"
    "  --seed N                random seed                              [1]\n"
    "  --load-weights FILE     start from these weights instead of random init\n"
    "training:\n"
    "  --lr R                  learning rate                            [0.1]\n"
    "  --epochs N              maximum epochs (0 = no training)         [100]\n"
    "  --batch N               mini-batch size; 1 = case updating, 0 = full batch (epoch updating) [1]\n"
    "  --momentum M            momentum coefficient                     [0]\n"
    "  --l2 L                  L2 penalty (l2/2)*sum w^2 on weights     [0]\n"
    "  --val-frac F            hold out fraction F of training data for early stopping [0]\n"
    "  --patience N            epochs without val-loss improvement before stopping; 0 = never stop\n"
    "                          early and keep the last weights [10]\n"
    "output:\n"
    "  --log-every N           print epoch loss/accuracy to stderr every N epochs (0 = never) [1]\n"
    "  --dump-weights FILE     write final weights ('-' = stdout)\n"
    "  --dump-epochs PREFIX    write PREFIX.epoch<E>.weights (E=0 is the start) and\n"
    "                          PREFIX.epoch<E>.order (row order used in epoch E)\n"
    "  --trace                 print O_j and Err_j of every unit for the first training step\n";

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "fnn: error: %s\n", msg.c_str());
    std::exit(2);
}

struct Options {
    std::string train_path, test_path, load_weights, dump_weights, dump_epochs, folds_path, dump_encoded;
    std::vector<std::string> categorical, classes;
    bool standardize = true;
    long fold = -1;
    std::vector<std::size_t> hidden = {8};
    Activation act = Activation::Sigmoid;
    OutputMode out = OutputMode::Softmax;
    InitMode init = InitMode::Uniform;
    std::uint64_t seed = 1;
    double lr = 0.1, momentum = 0, l2 = 0, val_frac = 0, tol = 1e-6;
    long epochs = 100, batch = 1, patience = 10, log_every = 1;
    bool trace = false;
};

double to_double(const std::string& flag, const std::string& v) {
    char* end = nullptr;
    double d = std::strtod(v.c_str(), &end);
    if (v.empty() || end != v.c_str() + v.size() || !std::isfinite(d)) die("bad value '" + v + "' for " + flag);
    return d;
}

long to_long(const std::string& flag, const std::string& v) {
    char* end = nullptr;
    long n = std::strtol(v.c_str(), &end, 10);
    if (v.empty() || end != v.c_str() + v.size() || n < 0) die("bad value '" + v + "' for " + flag + " (need a non-negative integer)");
    return n;
}

std::vector<std::string> split_list(const std::string& v) {
    std::vector<std::string> out;
    std::size_t p = 0;
    while (p <= v.size()) {
        std::size_t q = v.find(',', p);
        if (q == std::string::npos) q = v.size();
        if (q > p) out.push_back(v.substr(p, q - p));
        p = q + 1;
    }
    return out;
}

Options parse(int argc, char** argv, int start) {
    Options o;
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--trace") {
            o.trace = true;
            continue;
        }
        if (a == "-h" || a == "--help") {
            std::fputs(USAGE, stdout);
            std::exit(0);
        }
        if (i + 1 >= argc) die("missing value for " + a);
        std::string v = argv[++i];
        if (a == "--train") o.train_path = v;
        else if (a == "--test") o.test_path = v;
        else if (a == "--hidden") {
            o.hidden.clear();
            std::size_t p = 0;
            while (p <= v.size()) {
                std::size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                long n = to_long("--hidden", v.substr(p, q - p));
                if (n == 0) die("--hidden sizes must be positive");
                o.hidden.push_back(static_cast<std::size_t>(n));
                p = q + 1;
            }
            if (o.hidden.empty()) die("--hidden needs at least one layer");
        } else if (a == "--activation") {
            if (v == "sigmoid") o.act = Activation::Sigmoid;
            else if (v == "tanh") o.act = Activation::Tanh;
            else if (v == "relu") o.act = Activation::Relu;
            else die("--activation must be sigmoid, tanh or relu");
        } else if (a == "--output") {
            if (v == "softmax") o.out = OutputMode::Softmax;
            else if (v == "sigmoid") o.out = OutputMode::Sigmoid;
            else die("--output must be softmax or sigmoid");
        } else if (a == "--init") {
            if (v == "uniform") o.init = InitMode::Uniform;
            else if (v == "xavier") o.init = InitMode::Xavier;
            else if (v == "he") o.init = InitMode::He;
            else die("--init must be uniform, xavier or he");
        } else if (a == "--seed") o.seed = static_cast<std::uint64_t>(to_long(a, v));
        else if (a == "--lr") o.lr = to_double(a, v);
        else if (a == "--epochs") o.epochs = to_long(a, v);
        else if (a == "--batch") o.batch = to_long(a, v);
        else if (a == "--momentum") o.momentum = to_double(a, v);
        else if (a == "--l2") o.l2 = to_double(a, v);
        else if (a == "--val-frac") o.val_frac = to_double(a, v);
        else if (a == "--patience") o.patience = to_long(a, v);
        else if (a == "--log-every") o.log_every = to_long(a, v);
        else if (a == "--dump-weights") o.dump_weights = v;
        else if (a == "--dump-epochs") o.dump_epochs = v;
        else if (a == "--load-weights") o.load_weights = v;
        else if (a == "--tol") o.tol = to_double(a, v);
        else if (a == "--categorical") o.categorical = split_list(v);
        else if (a == "--classes") o.classes = split_list(v);
        else if (a == "--folds") o.folds_path = v;
        else if (a == "--fold") o.fold = to_long(a, v);
        else if (a == "--dump-encoded") o.dump_encoded = v;
        else if (a == "--scale") {
            if (v == "zscore") o.standardize = true;
            else if (v == "none") o.standardize = false;
            else die("--scale must be zscore or none");
        }
        else die("unknown option " + a + " (see --help)");
    }
    if (o.val_frac < 0 || o.val_frac >= 1) die("--val-frac must be in [0, 1)");
    if (o.momentum < 0 || o.momentum >= 1) die("--momentum must be in [0, 1)");
    return o;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Peak resident set size of this process: VmHWM from /proc/self/status. (Not
// getrusage's ru_maxrss: Linux carries that over from the parent across
// fork+exec, so a run started from a large Python driver reports the driver's size.)
long peak_rss_kb() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
    std::fclose(f);
    return kb;
}

// Fisher-Yates shuffle with our own index draw, so the order is the same on every platform.
void shuffle(std::vector<std::size_t>& p, std::mt19937_64& rng) {
    for (std::size_t i = p.size(); i > 1; --i) {
        std::size_t j = static_cast<std::size_t>(rng() % i);
        std::swap(p[i - 1], p[j]);
    }
}

// Copies the rows idx[0..B) of `ds` into a contiguous batch.
void gather(const Dataset& ds, const std::size_t* idx, std::size_t B, std::vector<real>& X, std::vector<int>& y) {
    X.resize(B * ds.d);
    y.resize(B);
    for (std::size_t r = 0; r < B; ++r) {
        std::copy(ds.X.begin() + idx[r] * ds.d, ds.X.begin() + (idx[r] + 1) * ds.d, X.begin() + r * ds.d);
        y[r] = ds.y[idx[r]];
    }
}

// Predicts every row (in chunks) and returns the predicted classes; also the mean loss.
std::vector<int> predict_all(Network& net, const Dataset& ds, real l2, double* mean_loss) {
    const std::size_t chunk = 1024;
    std::vector<int> pred(ds.n);
    std::vector<real> T;
    double loss_sum = 0;
    for (std::size_t s = 0; s < ds.n; s += chunk) {
        std::size_t B = std::min(chunk, ds.n - s);
        net.forward(ds.X.data() + s * ds.d, B);
        if (mean_loss) {
            net.make_targets(ds.y.data() + s, B, T);
            loss_sum += net.loss(T.data(), B, 0) * static_cast<double>(B);
        }
        net.predict_classes(B, pred.data() + s);
    }
    if (mean_loss) {
        *mean_loss = loss_sum / static_cast<double>(ds.n);
        if (l2 != 0) {
            double w2 = 0;
            for (const Layer& L : net.layers()) w2 += mat::sum_squares(L.W.data(), L.W.size());
            *mean_loss += 0.5 * l2 * w2;
        }
    }
    return pred;
}

double accuracy(const std::vector<int>& pred, const std::vector<int>& y) {
    std::size_t ok = 0;
    for (std::size_t i = 0; i < y.size(); ++i) ok += pred[i] == y[i];
    return y.empty() ? 0.0 : static_cast<double>(ok) / static_cast<double>(y.size());
}

// Macro-F1 over the classes that occur in the true or the predicted labels.
double macro_f1(const std::vector<int>& pred, const std::vector<int>& y, std::size_t K) {
    std::vector<double> tp(K, 0), fp(K, 0), fn(K, 0);
    for (std::size_t i = 0; i < y.size(); ++i) {
        if (pred[i] == y[i]) tp[y[i]] += 1;
        else {
            fp[pred[i]] += 1;
            fn[y[i]] += 1;
        }
    }
    double sum = 0;
    int n = 0;
    for (std::size_t k = 0; k < K; ++k) {
        if (tp[k] + fp[k] + fn[k] == 0) continue;
        sum += 2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]);
        ++n;
    }
    return n ? sum / n : 0.0;
}

void dump_encoded(const std::string& path, const Encoder& enc, const Dataset& ds) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write '" + path + "'");
    for (const std::string& name : enc.feature_names()) std::fprintf(f, "%s,", name.c_str());
    std::fprintf(f, "class_id\n");
    for (std::size_t r = 0; r < ds.n; ++r) {
        for (std::size_t j = 0; j < ds.d; ++j) std::fprintf(f, "%.9g,", static_cast<double>(ds.X[r * ds.d + j]));
        std::fprintf(f, "%d\n", ds.y[r]);
    }
    std::fclose(f);
}

void write_order(const std::string& path, const std::vector<std::size_t>& order) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write '" + path + "'");
    for (std::size_t i : order) std::fprintf(f, "%zu\n", i);
    std::fclose(f);
}

int cmd_train(const Options& o) {
    if (o.train_path.empty()) die("train needs --train");
    const bool use_folds = !o.folds_path.empty();
    if (use_folds == !o.test_path.empty()) die("give either --test or --folds/--fold");
    if (use_folds != (o.fold >= 0)) die("--folds and --fold go together");

    // ---- load and encode ----
    // Rows are chosen first (folds, validation split); the encoding is then fitted
    // on the training rows only and applied unchanged to validation and test rows.
    auto t_load = std::chrono::steady_clock::now();
    Dataset train, val, test;
    Encoder enc;
    std::vector<std::string> classes;
    try {
        RawTable ttab = load_table(o.train_path);
        RawTable te_tab;
        std::vector<std::size_t> train_rows, test_rows;
        if (use_folds) {
            std::vector<int> fold = load_folds(o.folds_path, ttab.n);
            for (std::size_t r = 0; r < ttab.n; ++r) (fold[r] == o.fold ? test_rows : train_rows).push_back(r);
            if (test_rows.empty()) die("fold " + std::to_string(o.fold) + " has no rows in " + o.folds_path);
            if (train_rows.empty()) die("no training rows outside fold " + std::to_string(o.fold));
        } else {
            for (std::size_t r = 0; r < ttab.n; ++r) train_rows.push_back(r);
            te_tab = load_table(o.test_path);
            for (std::size_t r = 0; r < te_tab.n; ++r) test_rows.push_back(r);
        }
        std::vector<std::size_t> val_rows;
        if (o.val_frac > 0) {
            // Random validation rows (seeded); the remaining training rows keep file order.
            std::mt19937_64 split_rng(o.seed ^ 0x5bd1e995ULL);
            std::vector<std::size_t> perm = train_rows;
            shuffle(perm, split_rng);
            std::size_t nv = std::min<std::size_t>(static_cast<std::size_t>(std::llround(o.val_frac * static_cast<double>(perm.size()))),
                                                   perm.size() - 1);
            if (nv == 0) die("--val-frac too small: validation set would be empty");
            val_rows.assign(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(nv));
            std::sort(val_rows.begin(), val_rows.end());
            std::vector<std::size_t> rest(perm.begin() + static_cast<std::ptrdiff_t>(nv), perm.end());
            std::sort(rest.begin(), rest.end());
            train_rows.swap(rest);
        }
        enc.fit(ttab, train_rows, o.categorical, o.standardize);
        train = enc.transform(ttab, train_rows);
        if (!val_rows.empty()) val = enc.transform(ttab, val_rows);
        test = use_folds ? enc.transform(ttab, test_rows) : enc.transform(te_tab, test_rows);
        classes = encode_labels({&train, &val, &test}, o.classes);
    } catch (const std::exception& e) {
        die(e.what());
    }
    const std::size_t K = classes.size();
    std::fprintf(stderr, "fnn: encoding: input_dim=%zu categorical=%zu continuous=%zu classes=%zu (train %zu, val %zu, test %zu rows)\n",
                 enc.input_dim(), enc.n_categorical(), enc.n_continuous(), K, train.n, val.n, test.n);
    if (!o.dump_encoded.empty()) {
        dump_encoded(o.dump_encoded + ".train.csv", enc, train);
        if (val.n) dump_encoded(o.dump_encoded + ".val.csv", enc, val);
        dump_encoded(o.dump_encoded + ".test.csv", enc, test);
    }
    double load_ms = ms_since(t_load);

    // ---- build network ----
    std::vector<std::size_t> sizes;
    sizes.push_back(train.d);
    sizes.insert(sizes.end(), o.hidden.begin(), o.hidden.end());
    // Binary problem with sigmoid output: a single output unit (target 0/1).
    sizes.push_back(o.out == OutputMode::Sigmoid && K == 2 ? 1 : K);
    Network net(sizes, o.act, o.out);
    std::mt19937_64 init_rng(o.seed);
    net.init_weights(o.init, init_rng);
    if (!o.load_weights.empty()) {
        try {
            net.load_weights(o.load_weights);
        } catch (const std::exception& e) {
            die(e.what());
        }
    }
    if (!o.dump_epochs.empty()) net.save_weights(o.dump_epochs + ".epoch0.weights");

    if (o.log_every > 0) {
        std::fprintf(stderr, "fnn: %zu train rows%s, %zu test rows, %zu features, %zu classes, layers", train.n,
                     val.n ? (" (+" + std::to_string(val.n) + " validation)").c_str() : "", test.n, train.d, K);
        for (std::size_t s : sizes) std::fprintf(stderr, " %zu", s);
        std::fprintf(stderr, ", %zu parameters\n", net.param_count());
    }

    // ---- train ----
    const real lr = static_cast<real>(o.lr), mom = static_cast<real>(o.momentum), l2 = static_cast<real>(o.l2);
    const std::size_t B_max = (o.batch == 0 || static_cast<std::size_t>(o.batch) > train.n) ? train.n : static_cast<std::size_t>(o.batch);
    std::mt19937_64 shuffle_rng(o.seed + 0x9e3779b97f4a7c15ULL);
    std::vector<std::size_t> order(train.n);
    for (std::size_t i = 0; i < train.n; ++i) order[i] = i;
    std::vector<real> Xb, Tb;
    std::vector<int> yb;

    double best_val = INFINITY;
    long since_best = 0, epochs_run = 0;
    std::vector<std::pair<std::vector<real>, std::vector<real>>> best_W;  // weights/biases at the best val loss
    double log_ms = 0;
    bool traced = false, diverged = false;
    // Validation loss before training: the reference for divergence detection (not timed).
    double val_loss0 = NAN;
    if (val.n) predict_all(net, val, l2, &val_loss0);

    auto t_train = std::chrono::steady_clock::now();
    for (long epoch = 1; epoch <= o.epochs; ++epoch) {
        shuffle(order, shuffle_rng);
        if (!o.dump_epochs.empty()) write_order(o.dump_epochs + ".epoch" + std::to_string(epoch) + ".order", order);

        for (std::size_t s = 0; s < train.n; s += B_max) {
            const std::size_t B = std::min(B_max, train.n - s);
            gather(train, order.data() + s, B, Xb, yb);
            net.make_targets(yb.data(), B, Tb);

            // forward pass, backward pass (error terms + gradients), update
            net.forward(Xb.data(), B);
            net.backward(Xb.data(), Tb.data(), B, l2);

            if (o.trace && !traced) {
                // Err_j = -dE/dI_j = -D_j * B (D is averaged over the batch).
                std::printf("TRACE first step: batch of %zu, row %zu of the training file\n", B, order[s] + 1);
                for (std::size_t l = 0; l < net.layers().size(); ++l) {
                    const Layer& L = net.layers()[l];
                    for (std::size_t j = 0; j < L.n_out; ++j)
                        std::printf("TRACE layer=%zu unit=%zu O=%.9g Err=%.9g\n", l + 1, j, static_cast<double>(L.A[j]),
                                    -static_cast<double>(L.D[j]) * static_cast<double>(B));
                }
                traced = true;
            }
            net.update(lr, mom);
        }
        epochs_run = epoch;
        if (!o.dump_epochs.empty()) net.save_weights(o.dump_epochs + ".epoch" + std::to_string(epoch) + ".weights");

        double val_loss = NAN, val_acc = NAN;
        if (val.n) {
            std::vector<int> vp = predict_all(net, val, l2, &val_loss);
            val_acc = accuracy(vp, val.y);
        }
        if (o.log_every > 0 && (epoch % o.log_every == 0 || epoch == 1 || epoch == o.epochs)) {
            // Loss and accuracy on the whole training set with the weights at the end of this epoch.
            // This evaluation is only for the log, so its time is excluded from train_ms.
            auto t_log = std::chrono::steady_clock::now();
            double train_loss = 0;
            std::vector<int> tp = predict_all(net, train, l2, &train_loss);
            const double train_acc = accuracy(tp, train.y);
            if (val.n)
                std::fprintf(stderr, "epoch %5ld  loss %.6f  train_acc %.4f  val_loss %.6f  val_acc %.4f\n", epoch, train_loss,
                             train_acc, val_loss, val_acc);
            else
                std::fprintf(stderr, "epoch %5ld  loss %.6f  train_acc %.4f\n", epoch, train_loss, train_acc);
            log_ms += ms_since(t_log);
        }
        // Divergence: validation loss NaN/inf or more than 10x its value before training.
        if (val.n && (!std::isfinite(val_loss) || val_loss > 10 * val_loss0)) {
            std::fprintf(stderr, "diverged at epoch %ld (val_loss %g, before training %g)\n", epoch, val_loss, val_loss0);
            diverged = true;
            break;
        }
        if (val.n && o.patience > 0) {
            if (val_loss < best_val) {
                best_val = val_loss;
                since_best = 0;
                best_W.clear();
                for (const Layer& L : net.layers()) best_W.push_back({L.W, L.b});
            } else if (++since_best >= o.patience) {
                std::fprintf(stderr, "early stop at epoch %ld (best val_loss %.6f, %ld epochs ago)\n", epoch, best_val, since_best);
                break;
            }
        }
    }
    if (val.n && o.patience > 0 && !best_W.empty())  // restore the weights with the lowest validation loss
        for (std::size_t l = 0; l < net.layers().size(); ++l) {
            net.layers()[l].W = best_W[l].first;
            net.layers()[l].b = best_W[l].second;
        }
    double train_ms = ms_since(t_train) - log_ms;

    // ---- predict ----
    auto t_pred = std::chrono::steady_clock::now();
    std::vector<int> pred = predict_all(net, test, 0, nullptr);
    double predict_ms = ms_since(t_pred);

    if (!o.dump_weights.empty()) net.save_weights(o.dump_weights);
    // Accuracy on the training rows (excluding validation rows), final weights; not timed.
    const double train_acc = accuracy(predict_all(net, train, 0, nullptr), train.y);
    // Validation accuracy/loss of the final (restored) weights, for model selection; not timed.
    char val_buf[96] = "val_acc=NA val_loss=NA";
    if (val.n) {
        double vl = 0;
        std::vector<int> vp = predict_all(net, val, l2, &vl);
        std::snprintf(val_buf, sizeof val_buf, "val_acc=%.6f val_loss=%.6f", accuracy(vp, val.y), vl);
    }

    std::printf("SUMMARY train_acc=%.6f %s test_acc=%.6f macro_f1=%.6f epochs=%ld diverged=%d params=%zu load_ms=%.3f train_ms=%.3f predict_ms=%.3f peak_rss_kb=%ld\n",
                train_acc, val_buf, accuracy(pred, test.y), macro_f1(pred, test.y, K), epochs_run, diverged ? 1 : 0, net.param_count(), load_ms, train_ms, predict_ms,
                peak_rss_kb());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fputs(USAGE, stderr);
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        std::fputs(USAGE, stdout);
        return 0;
    }
    Options o = parse(argc, argv, 2);
    try {
        if (cmd == "train") return cmd_train(o);
        if (cmd == "gradcheck") return run_gradcheck(o.seed, o.tol);
    } catch (const std::exception& e) {
        die(e.what());
    }
    die("unknown command '" + cmd + "' (expected train or gradcheck)");
}
