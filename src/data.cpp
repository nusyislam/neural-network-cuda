#include "data.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s) {
    std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void split_csv_line(const std::string& line, std::vector<std::string>& out) {
    // Comma separated; a comma inside double quotes does not split; quotes are dropped.
    out.clear();
    std::string cur;
    bool quoted = false;
    for (char c : line) {
        if (c == '"') {
            quoted = !quoted;
        } else if (c == ',' && !quoted) {
            out.push_back(trim(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    out.push_back(trim(cur));
}

bool parse_nonneg_int(const std::string& s, long& v) {
    if (s.empty() || s.size() > 9) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    v = std::strtol(s.c_str(), nullptr, 10);
    return true;
}

}  // namespace

bool parse_number(const std::string& s, double& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtod(s.c_str(), &end);
    return errno == 0 && end == s.c_str() + s.size() && std::isfinite(v);
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

RawTable load_table(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open '" + path + "'");
    RawTable t;
    t.path = path;

    std::string line;
    std::size_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (!trim(line).empty()) break;
    }
    if (trim(line).empty()) throw std::runtime_error("'" + path + "' is empty");
    split_csv_line(line, t.header);
    const std::size_t nc = t.header.size();
    if (nc < 2) throw std::runtime_error("'" + path + "': need at least one attribute column and a label column");
    {
        std::set<std::string> seen;
        for (const std::string& h : t.header)
            if (!seen.insert(h).second) throw std::runtime_error("'" + path + "': duplicate column name '" + h + "'");
    }

    // Rows are appended row-major first, then transposed to column-major.
    std::vector<std::unordered_map<std::string, std::int32_t>> lookup(nc);
    t.dict.assign(nc, {});
    std::vector<std::int32_t> rowmajor;
    std::vector<std::string> f;
    while (std::getline(in, line)) {
        ++lineno;
        if (trim(line).empty()) continue;
        split_csv_line(line, f);
        if (f.size() != nc) {
            std::ostringstream m;
            m << path << ":" << lineno << ": expected " << nc << " fields, found " << f.size();
            throw std::runtime_error(m.str());
        }
        if (f.back().empty()) {
            std::ostringstream m;
            m << path << ":" << lineno << ": empty class label";
            throw std::runtime_error(m.str());
        }
        for (std::size_t c = 0; c < nc; ++c) {
            auto it = lookup[c].find(f[c]);
            if (it == lookup[c].end()) {
                it = lookup[c].emplace(f[c], static_cast<std::int32_t>(t.dict[c].size())).first;
                t.dict[c].push_back(f[c]);
            }
            rowmajor.push_back(it->second);
        }
        ++t.n;
    }
    if (t.n == 0) throw std::runtime_error("'" + path + "' has a header but no data rows");
    t.codes.resize(rowmajor.size());
    for (std::size_t r = 0; r < t.n; ++r)
        for (std::size_t c = 0; c < nc; ++c) t.codes[c * t.n + r] = rowmajor[r * nc + c];
    return t;
}

std::vector<int> load_folds(const std::string& path, std::size_t expected_rows) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open folds file '" + path + "'");
    std::string line;
    std::getline(in, line);
    if (trim(line) != "row_index,fold") throw std::runtime_error("'" + path + "': expected header 'row_index,fold'");
    std::vector<int> fold;
    std::vector<std::string> f;
    std::size_t lineno = 1;
    while (std::getline(in, line)) {
        ++lineno;
        if (trim(line).empty()) continue;
        split_csv_line(line, f);
        long ri, k;
        if (f.size() != 2 || !parse_nonneg_int(f[0], ri) || !parse_nonneg_int(f[1], k) ||
            static_cast<std::size_t>(ri) != fold.size()) {
            std::ostringstream m;
            m << path << ":" << lineno << ": expected 'row_index,fold' with row_index " << fold.size();
            throw std::runtime_error(m.str());
        }
        fold.push_back(static_cast<int>(k));
    }
    if (fold.size() != expected_rows) {
        std::ostringstream m;
        m << "'" << path << "' has " << fold.size() << " rows but the data file has " << expected_rows;
        throw std::runtime_error(m.str());
    }
    return fold;
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

void Encoder::fit(const RawTable& t, const std::vector<std::size_t>& rows, const std::vector<std::string>& force_categorical,
                  bool standardize) {
    if (rows.empty()) throw std::runtime_error("no training rows to fit the encoding on");
    cols_.clear();
    dim_ = 0;
    std::set<std::string> forced(force_categorical.begin(), force_categorical.end());
    for (const std::string& name : forced)
        if (std::find(t.header.begin(), t.header.end() - 1, name) == t.header.end() - 1)
            throw std::runtime_error("--categorical: no attribute column named '" + name + "'");

    for (std::size_t c = 0; c + 1 < t.ncols(); ++c) {
        ColumnEncoding ce;
        ce.name = t.header[c];
        ce.offset = dim_;

        // Which dictionary entries occur in the training rows, and how often.
        const std::vector<std::string>& dict = t.dict[c];
        std::vector<std::size_t> count(dict.size(), 0);
        for (std::size_t r : rows) ++count[t.codes[c * t.n + r]];

        // Type inference over the values present in the training rows.
        std::vector<double> value(dict.size(), NAN);
        bool continuous = !forced.count(ce.name);
        for (std::size_t id = 0; id < dict.size() && continuous; ++id) {
            if (!count[id] || is_missing(dict[id])) continue;
            if (!parse_number(dict[id], value[id])) continuous = false;
        }
        ce.categorical = !continuous;

        if (ce.categorical) {
            for (std::size_t id = 0; id < dict.size(); ++id)
                if (count[id]) ce.categories.push_back(dict[id]);
            std::sort(ce.categories.begin(), ce.categories.end());
            for (std::size_t k = 0; k < ce.categories.size(); ++k) ce.index.emplace(ce.categories[k], static_cast<int>(k));
            dim_ += ce.categories.size();
        } else {
            if (standardize) {
                // Two-pass mean and population variance in double, weighted by counts.
                double sum = 0, n = 0;
                for (std::size_t id = 0; id < dict.size(); ++id)
                    if (count[id] && !std::isnan(value[id])) {
                        sum += value[id] * static_cast<double>(count[id]);
                        n += static_cast<double>(count[id]);
                    }
                ce.mean = n > 0 ? sum / n : 0.0;
                double ss = 0;
                for (std::size_t id = 0; id < dict.size(); ++id)
                    if (count[id] && !std::isnan(value[id])) {
                        double e = value[id] - ce.mean;
                        ss += e * e * static_cast<double>(count[id]);
                    }
                double sd = n > 0 ? std::sqrt(ss / n) : 0.0;
                ce.scale = sd > 0 ? sd : 1.0;  // constant column: guard against division by zero
            }
            dim_ += 1;
        }
        cols_.push_back(std::move(ce));
    }
}

std::size_t Encoder::n_categorical() const {
    std::size_t k = 0;
    for (const ColumnEncoding& c : cols_) k += c.categorical;
    return k;
}

std::vector<std::string> Encoder::feature_names() const {
    std::vector<std::string> names;
    for (const ColumnEncoding& c : cols_) {
        if (c.categorical)
            for (const std::string& v : c.categories) names.push_back(c.name + "=" + v);
        else
            names.push_back(c.name);
    }
    return names;
}

Dataset Encoder::transform(const RawTable& t, const std::vector<std::size_t>& rows) const {
    Dataset ds;
    ds.n = rows.size();
    ds.d = dim_;
    ds.X.assign(ds.n * ds.d, 0);
    ds.raw_labels.reserve(ds.n);

    for (const ColumnEncoding& ce : cols_) {
        auto pos = std::find(t.header.begin(), t.header.end() - 1, ce.name);
        if (pos == t.header.end() - 1)
            throw std::runtime_error("'" + t.path + "' has no attribute column '" + ce.name + "' (present in training data)");
        const std::size_t c = static_cast<std::size_t>(pos - t.header.begin());
        const std::vector<std::string>& dict = t.dict[c];

        // Encode each distinct cell string once, then copy per row.
        if (ce.categorical) {
            std::vector<int> slot(dict.size(), -1);  // -1: not a training category -> all zeros
            for (std::size_t id = 0; id < dict.size(); ++id) {
                auto it = ce.index.find(dict[id]);
                if (it != ce.index.end()) slot[id] = it->second;
            }
            for (std::size_t i = 0; i < rows.size(); ++i) {
                int s = slot[t.codes[c * t.n + rows[i]]];
                if (s >= 0) ds.X[i * ds.d + ce.offset + static_cast<std::size_t>(s)] = 1;
            }
        } else {
            std::vector<real> enc(dict.size(), 0);  // missing / non-numeric -> 0 (= training mean)
            for (std::size_t id = 0; id < dict.size(); ++id) {
                double v;
                if (!is_missing(dict[id]) && parse_number(dict[id], v)) enc[id] = static_cast<real>((v - ce.mean) / ce.scale);
            }
            for (std::size_t i = 0; i < rows.size(); ++i) ds.X[i * ds.d + ce.offset] = enc[t.codes[c * t.n + rows[i]]];
        }
    }
    const std::size_t lc = t.ncols() - 1;
    for (std::size_t r : rows) ds.raw_labels.push_back(t.cell(lc, r));
    return ds;
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------

std::vector<std::string> encode_labels(std::vector<Dataset*> sets, const std::vector<std::string>& explicit_classes) {
    std::vector<std::string> names;
    if (!explicit_classes.empty()) {
        names = explicit_classes;
    } else {
        std::set<std::string> uniq;
        for (Dataset* ds : sets) uniq.insert(ds->raw_labels.begin(), ds->raw_labels.end());
        names.assign(uniq.begin(), uniq.end());  // lexicographic
        bool all_int = true;
        for (const std::string& s : names) {
            long v;
            if (!parse_nonneg_int(s, v)) all_int = false;
        }
        if (all_int)  // numeric order, so "10" comes after "9"
            std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
                return std::strtol(a.c_str(), nullptr, 10) < std::strtol(b.c_str(), nullptr, 10);
            });
        if (names.size() < 2)
            throw std::runtime_error("the data contain only one class ('" + names[0] +
                                     "'); list all classes with --classes, e.g. --classes 0,1");
    }
    std::map<std::string, int> code;
    for (std::size_t k = 0; k < names.size(); ++k)
        if (!code.emplace(names[k], static_cast<int>(k)).second) throw std::runtime_error("--classes lists '" + names[k] + "' twice");
    for (Dataset* ds : sets) {
        ds->y.clear();
        for (const std::string& s : ds->raw_labels) {
            auto it = code.find(s);
            if (it == code.end()) throw std::runtime_error("class label '" + s + "' is not in --classes");
            ds->y.push_back(it->second);
        }
    }
    return names;
}
