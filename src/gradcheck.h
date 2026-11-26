// gradcheck.h - compares backprop gradients with central finite differences.
#pragma once

#include <cstdint>

// Runs the built-in suite of small random networks (several layer shapes,
// all hidden activations, both output modes, with and without L2) and prints
// one line per configuration plus an overall max relative error.
// Returns 0 if every configuration is below `tol`, 1 otherwise.
int run_gradcheck(std::uint64_t seed, double tol);
