CXX      ?= g++
CXXSTD   := -std=c++17 -Wall -Wextra -Wpedantic
SRCS     := src/matrix.cpp src/network.cpp src/data.cpp src/gradcheck.cpp src/main.cpp
HDRS     := $(wildcard src/*.h)
PYTHON   := .venv/bin/python

FLAGS_fnn       := -O2 -march=native
FLAGS_fnn_f64   := -O2 -march=native -DFNN_DOUBLE
FLAGS_fnn_debug := -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined

.PHONY: all clean test test-quick data venv

all: fnn fnn_debug fnn_f64

fnn fnn_debug fnn_f64: %: $(SRCS) $(HDRS)
	$(CXX) $(CXXSTD) $(FLAGS_$@) $(SRCS) -o $@ -lm

# Python environment for the data generator and the NumPy reference.
$(PYTHON):
	python3 -m venv .venv
	$(PYTHON) -m pip install -q -r requirements.txt

venv: $(PYTHON)

data: $(PYTHON)
	$(PYTHON) scripts/make_datasets.py data/examples

# Full validation suite on ./fnn and ./fnn_debug (sanitizers); gradient check on ./fnn_f64.
test: all $(PYTHON)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  $(PYTHON) tests/run_tests.py --bins ./fnn ./fnn_debug --f64 ./fnn_f64 --python $(PYTHON)

clean:
	rm -f fnn fnn_debug fnn_f64
	rm -rf tests/out
