// data.h - CSV loading, feature encoding and label encoding.
//
// Pipeline (see main.cpp):
//   RawTable t = load_table(path);          // every cell kept as a per-column dictionary id
//   Encoder enc; enc.fit(t, train_rows, …); // types, categories, mean/std from training rows only
//   Dataset d = enc.transform(t, rows);     // dense float matrix [rows x input_dim]
//   encode_labels({&train, &test, …});      // integer class ids shared by all sets
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "matrix.h"

// A CSV file as read, before any interpretation. Each cell is stored as an id
// into its column's dictionary of distinct cell strings, so memory is 4 bytes
// per cell plus the distinct values (which are few for these datasets).
struct RawTable {
    std::string path;
    std::vector<std::string> header;
    std::size_t n = 0;                            // data rows
    std::vector<std::int32_t> codes;              // column-major: codes[c * n + r]
    std::vector<std::vector<std::string>> dict;   // dict[c][id] = cell text (whitespace-trimmed)

    std::size_t ncols() const { return header.size(); }
    const std::string& cell(std::size_t c, std::size_t r) const { return dict[c][codes[c * n + r]]; }
};

// Reads a CSV with a header row. Fields are whitespace-trimmed; an optional pair of
// double quotes around a field is removed. The class label is the last column.
RawTable load_table(const std::string& path);

// Reads a dtree-style folds file ("row_index,fold", one line per data row of the
// matching <name>.csv, row_index 0-based and in order). Returns fold[r].
std::vector<int> load_folds(const std::string& path, std::size_t expected_rows);

struct Dataset {
    std::size_t n = 0;                   // number of rows (tuples)
    std::size_t d = 0;                   // number of (encoded) features
    std::vector<real> X;                 // n x d, row-major
    std::vector<std::string> raw_labels; // label text, one per row
    std::vector<int> y;                  // integer-encoded labels (after encode_labels)
};

// How one raw attribute column is turned into network inputs.
struct ColumnEncoding {
    std::string name;
    bool categorical = false;
    std::size_t offset = 0;              // first input index of this column
    // continuous: x -> (x - mean) / scale; missing ("?" or empty) -> 0, i.e. the training mean
    double mean = 0, scale = 1;
    // categorical: one input per training category, in sorted order; unseen -> all zeros
    std::vector<std::string> categories;
    std::unordered_map<std::string, int> index;
};

class Encoder {
public:
    // Fits the encoding on the given rows of `t` (the training rows only):
    //  - type inference as in dtree: a column is continuous if every non-missing
    //    value (missing = "?" or empty) parses fully as a finite number, otherwise
    //    categorical. Columns named in `force_categorical` are categorical.
    //  - categorical: categories are the distinct values in these rows, sorted;
    //    "?" is an ordinary category.
    //  - continuous: mean and population std (ddof 0) of the non-missing values;
    //    std == 0 is replaced by 1 (as sklearn's StandardScaler does). With
    //    standardize == false, mean = 0 and scale = 1 (values passed through).
    void fit(const RawTable& t, const std::vector<std::size_t>& rows, const std::vector<std::string>& force_categorical,
             bool standardize);

    // Encodes the given rows of `t` (which may be a different file than the one
    // fitted on; columns are matched by header name). A categorical value not seen
    // in training gives an all-zero block; a continuous cell that is missing or not
    // a number gives 0 (the training mean).
    Dataset transform(const RawTable& t, const std::vector<std::size_t>& rows) const;

    std::size_t input_dim() const { return dim_; }
    std::size_t n_categorical() const;
    std::size_t n_continuous() const { return cols_.size() - n_categorical(); }
    const std::vector<ColumnEncoding>& columns() const { return cols_; }
    std::vector<std::string> feature_names() const;  // "col" or "col=value" per input

private:
    std::vector<ColumnEncoding> cols_;
    std::size_t dim_ = 0;
};

// Integer-encodes the class labels of all given datasets with one shared
// mapping, so train and test agree. Returns the class names (index = code).
//  - With `explicit_classes` (--classes), class k is explicit_classes[k]; any
//    other label is an error. Needed when a file holds a single class, as in
//    the one-tuple textbook example (--classes 0,1).
//  - Otherwise the distinct labels are sorted (numerically if they are all
//    non-negative integers, else lexicographically) and numbered 0..K-1.
//    With two classes, the second one is the "positive" class 1.
std::vector<std::string> encode_labels(std::vector<Dataset*> sets, const std::vector<std::string>& explicit_classes);

// Parses a whole field as a finite number (the type-inference rule).
bool parse_number(const std::string& s, double& v);
inline bool is_missing(const std::string& s) { return s.empty() || s == "?"; }
