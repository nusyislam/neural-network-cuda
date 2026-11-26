// data.h - CSV loading and label encoding.
#pragma once

#include <string>
#include <vector>

#include "matrix.h"

struct Dataset {
    std::size_t n = 0;                   // number of rows (tuples)
    std::size_t d = 0;                   // number of features
    std::vector<real> X;                 // n x d, row-major
    std::vector<std::string> raw_labels; // label text, one per row
    std::vector<int> y;                  // integer-encoded labels (after encode_labels)
    std::vector<std::string> feature_names;
};

// Reads a CSV with a header row. All columns except the last must be numeric;
// a non-numeric feature value is a fatal error naming file, line and column.
// The last column is the class label (kept as text until encode_labels).
Dataset load_csv(const std::string& path);

// Integer-encodes the class labels of all given datasets with one shared
// mapping, so train and test agree. Returns the class names (index = code).
//  - If every label is a non-negative integer, the label is used directly as
//    its code and the number of classes is max+1 (at least 2). This keeps
//    "1" meaning class 1 even when a file contains only that class, as in
//    the one-tuple textbook example.
//  - Otherwise labels are sorted lexicographically and numbered 0..K-1.
std::vector<std::string> encode_labels(std::vector<Dataset*> sets);

// Moves a random `frac` of the rows of `src` into a new dataset (validation
// split). `perm` is a permutation of 0..n-1; the first round(frac*n) rows of
// it go to the returned set, the rest stay in `src`.
Dataset split_off(Dataset& src, const std::vector<std::size_t>& perm, double frac);
