CXX      ?= g++
CXXSTD   := -std=c++17 -Wall -Wextra -Wpedantic
SRCS     := src/matrix.cpp src/network.cpp src/data.cpp src/gradcheck.cpp src/main.cpp
HDRS     := $(wildcard src/*.h)
PYTHON   := .venv/bin/python
VENV_OK  := .venv/.installed

FLAGS_fnn       := -O3 -march=native
FLAGS_fnn_f64   := -O3 -march=native -DFNN_DOUBLE
FLAGS_fnn_debug := -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined

.PHONY: all clean test data examples venv verify-data verify-baseline sweeps bench compare plots

all: fnn fnn_debug fnn_f64

fnn fnn_debug fnn_f64: %: $(SRCS) $(HDRS)
	$(CXX) $(CXXSTD) $(FLAGS_$@) $(SRCS) -o $@ -lm

# Python environment for the data generator and the NumPy reference.
# requirements.txt pins the versions used by ~/dtree, so make_splits.py
# reproduces its splits exactly.
$(VENV_OK): requirements.txt
	test -x $(PYTHON) || python3 -m venv .venv
	$(PYTHON) -m pip install -q -r requirements.txt
	touch $@

venv: $(VENV_OK)

# UCI benchmark data: download into data/raw/, preprocess and split into data/processed/.
data: $(VENV_OK)
	bash scripts/download_data.sh
	$(PYTHON) scripts/preprocess.py
	$(PYTHON) scripts/make_splits.py

# Checksum comparison of data/processed/ with ~/dtree's (or DTREE=path).
DTREE ?= $(HOME)/dtree
verify-data:
	bash scripts/verify_data.sh $(DTREE)

# Byte-identity of trained weights vs the v0-baseline tag, plus before/after timing.
verify-baseline: fnn $(VENV_OK)
	$(PYTHON) scripts/verify_baseline.py

# Experiments (all serial, single-threaded, resumable; see README "Experiments").
sweeps: fnn $(VENV_OK)
	$(PYTHON) scripts/run_sweeps.py
	$(PYTHON) scripts/run_tuning.py

bench: fnn $(VENV_OK)
	$(PYTHON) scripts/run_bench.py

compare: fnn $(VENV_OK)
	$(PYTHON) scripts/compare_classifiers.py

plots: $(VENV_OK)
	$(PYTHON) scripts/plot.py

# Small validation datasets in data/examples/ (committed; fixed seeds).
examples: $(VENV_OK)
	$(PYTHON) scripts/make_datasets.py data/examples

# Full validation suite on ./fnn and ./fnn_debug (sanitizers); gradient check on ./fnn_f64.
test: all $(VENV_OK)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  $(PYTHON) tests/run_tests.py --bins ./fnn ./fnn_debug --f64 ./fnn_f64 --python $(PYTHON)

clean:
	rm -f fnn fnn_debug fnn_f64
	rm -rf tests/out
