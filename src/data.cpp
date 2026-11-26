#include "data.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s) {
    std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    // Simple CSV: comma separated, optional double quotes around a field.
    std::vector<std::string> out;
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
    return out;
}

bool parse_number(const std::string& s, double& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtod(s.c_str(), &end);
    return errno == 0 && end == s.c_str() + s.size() && std::isfinite(v);
}

bool parse_nonneg_int(const std::string& s, long& v) {
    if (s.empty()) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    if (s.size() > 9) return false;
    v = std::strtol(s.c_str(), nullptr, 10);
    return true;
}

}  // namespace

Dataset load_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open '" + path + "'");

    Dataset ds;
    std::string line;
    std::size_t lineno = 0;
    std::size_t ncols = 0;

    // Header row.
    while (std::getline(in, line)) {
        ++lineno;
        if (!trim(line).empty()) break;
    }
    if (trim(line).empty()) throw std::runtime_error("'" + path + "' is empty");
    std::vector<std::string> header = split_csv_line(line);
    ncols = header.size();
    if (ncols < 2) throw std::runtime_error("'" + path + "': need at least one feature column and a label column");
    ds.d = ncols - 1;
    ds.feature_names.assign(header.begin(), header.end() - 1);

    while (std::getline(in, line)) {
        ++lineno;
        if (trim(line).empty()) continue;
        std::vector<std::string> f = split_csv_line(line);
        if (f.size() != ncols) {
            std::ostringstream m;
            m << path << ":" << lineno << ": expected " << ncols << " fields, found " << f.size();
            throw std::runtime_error(m.str());
        }
        for (std::size_t j = 0; j < ds.d; ++j) {
            double v;
            if (!parse_number(f[j], v)) {
                std::ostringstream m;
                m << path << ":" << lineno << ": non-numeric value '" << f[j] << "' in feature column "
                  << (j + 1) << " ('" << header[j]
                  << "'). Only numeric features are supported; encode categorical attributes first.";
                throw std::runtime_error(m.str());
            }
            ds.X.push_back(static_cast<real>(v));
        }
        if (f.back().empty()) {
            std::ostringstream m;
            m << path << ":" << lineno << ": empty class label";
            throw std::runtime_error(m.str());
        }
        ds.raw_labels.push_back(f.back());
        ++ds.n;
    }
    if (ds.n == 0) throw std::runtime_error("'" + path + "' has a header but no data rows");
    return ds;
}

std::vector<std::string> encode_labels(std::vector<Dataset*> sets) {
    bool all_int = true;
    long maxv = 0;
    std::map<std::string, int> uniq;
    for (Dataset* ds : sets) {
        for (const std::string& s : ds->raw_labels) {
            long v;
            if (parse_nonneg_int(s, v))
                maxv = std::max(maxv, v);
            else
                all_int = false;
            uniq.emplace(s, 0);
        }
    }

    std::vector<std::string> names;
    if (all_int) {
        long k = std::max(maxv + 1, 2L);
        for (long i = 0; i < k; ++i) names.push_back(std::to_string(i));
        for (Dataset* ds : sets) {
            ds->y.clear();
            for (const std::string& s : ds->raw_labels) ds->y.push_back(static_cast<int>(std::strtol(s.c_str(), nullptr, 10)));
        }
    } else {
        int code = 0;
        for (auto& kv : uniq) {  // std::map iterates in sorted order
            kv.second = code++;
            names.push_back(kv.first);
        }
        if (names.size() < 2) names.push_back("<none>");
        for (Dataset* ds : sets) {
            ds->y.clear();
            for (const std::string& s : ds->raw_labels) ds->y.push_back(uniq[s]);
        }
    }
    return names;
}

Dataset split_off(Dataset& src, const std::vector<std::size_t>& perm, double frac) {
    std::size_t nv = static_cast<std::size_t>(std::llround(frac * static_cast<double>(src.n)));
    nv = std::min(nv, src.n - 1);  // keep at least one training row
    Dataset val, rest;
    val.d = rest.d = src.d;
    val.feature_names = rest.feature_names = src.feature_names;
    for (std::size_t k = 0; k < src.n; ++k) {
        std::size_t i = perm[k];
        Dataset& dst = k < nv ? val : rest;
        dst.X.insert(dst.X.end(), src.X.begin() + i * src.d, src.X.begin() + (i + 1) * src.d);
        dst.raw_labels.push_back(src.raw_labels[i]);
        if (!src.y.empty()) dst.y.push_back(src.y[i]);
        ++dst.n;
    }
    src = std::move(rest);
    return val;
}
