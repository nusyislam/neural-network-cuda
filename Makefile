CXX      ?= g++
CXXSTD   := -std=c++17 -Wall -Wextra -Wpedantic
SRCS     := src/matrix.cpp src/network.cpp src/data.cpp src/gradcheck.cpp src/main.cpp
HDRS     := $(wildcard src/*.h)
PYTHON   := .venv/bin/python
VENV_OK  := .venv/.installed

FLAGS_fnn       := -O3 -march=native
FLAGS_fnn_f64   := -O3 -march=native -DFNN_DOUBLE
FLAGS_fnn_debug := -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined

.PHONY: all clean test data examples venv verify-data verify-baseline sweeps bench compare plots \
        cuda test-cuda test-offline bench-gpu bench-gpu-quick lab-bundle report report-evidence

all: fnn fnn_debug fnn_f64

fnn fnn_debug fnn_f64: %: $(SRCS) $(HDRS)
	$(CXX) $(CXXSTD) $(FLAGS_$@) $(SRCS) -o $@ -lm

# Exhaustive check of src/fmath.h (expf, tanhf ports) against this host's libm.
tests/test_fmath: tests/test_fmath.cpp src/fmath.h
	$(CXX) -std=c++17 -O2 -march=native -pthread tests/test_fmath.cpp -o $@

# ---- CUDA build (./fnn_cuda). Only the CUDA targets evaluate any of this, so the CPU
# build and `make test` never need nvcc. ----
NVCC      ?= $(firstword $(shell command -v nvcc 2>/dev/null) $(wildcard /usr/local/cuda/bin/nvcc))
# Host compiler nvcc accepts (nvcc 12.4 rejects g++ > 13); override with NVCC_HOST=g++-13.
NVCC_HOST ?= $(shell scripts/find_nvcc_host.sh $(NVCC))
CUDA_HOME ?= $(abspath $(dir $(NVCC))..)
CUDA_LIBDIRS = $(wildcard $(CUDA_HOME)/lib64 $(CUDA_HOME)/targets/*/lib)
comma := ,
# SASS for the RTX 4070 (sm_89) and Jetson Orin (sm_87), plus PTX for newer GPUs.
CUDA_GENCODE ?= -gencode arch=compute_87,code=sm_87 -gencode arch=compute_89,code=sm_89 \
                -gencode arch=compute_89,code=compute_89
# -fmad=false -ftz=false -prec-div=true -prec-sqrt=true: no contraction, no denormal
# flushing, IEEE division; required for --exact (see GPU_DESIGN.md).
NVCCFLAGS = -std=c++17 -O3 -fmad=false -ftz=false -prec-div=true -prec-sqrt=true -Xcompiler -O2 $(CUDA_GENCODE)
CUDA_OBJ  := build/cuda
HOST_SRCS := src/network.cpp src/data.cpp src/gradcheck.cpp src/main.cpp

cuda: fnn_cuda

# Reference micro-benchmark only: the tiled GEMM vs cuBLAS (cuBLAS is not used by fnn_cuda).
bench/gemm_bench: bench/gemm_bench.cu src/gemm_kernel.cuh
	$(NVCC) $(NVCCFLAGS) -ccbin $(NVCC_HOST) bench/gemm_bench.cu -o $@ -lcublas

tests/test_fmath_cuda: tests/test_fmath_cuda.cu src/fmath.h
	$(NVCC) $(NVCCFLAGS) -ccbin $(NVCC_HOST) -Xcompiler -march=native,-pthread tests/test_fmath_cuda.cu -o $@

# GPU benchmarks (Python standard library only): results/gpu_*_<hostname>.csv
bench-gpu: fnn fnn_cuda bench/gemm_bench
	python3 scripts/run_gpu_bench.py

bench-gpu-quick: fnn fnn_cuda bench/gemm_bench
	python3 scripts/run_gpu_bench.py --quick

# GPU tests: Python standard library only (no venv needed on the lab machines).
test-cuda:
	@if [ -z "$(NVCC)" ]; then echo "SKIP test-cuda: nvcc not found (export PATH=/usr/local/cuda/bin:\$$PATH)"; exit 0; fi; \
	$(MAKE) --no-print-directory fnn fnn_cuda tests/test_fmath_cuda && python3 tests/test_cuda.py

fnn_cuda: $(HOST_SRCS) $(HDRS) src/matrix_cuda.cu src/gemm_kernel.cuh
	@test -n "$(NVCC)" || { echo "error: nvcc not found (export PATH=/usr/local/cuda/bin:$$PATH)" >&2; exit 1; }
	@test -n "$(NVCC_HOST)" || { echo "error: no host compiler accepted by $(NVCC); set NVCC_HOST=g++-N" >&2; exit 1; }
	@echo "nvcc: $$($(NVCC) --version | grep -o 'release [0-9.]*'); host compiler for nvcc: $(NVCC_HOST) ($$($(NVCC_HOST) -dumpfullversion)); C++ parts and link: $(CXX) ($$($(CXX) -dumpfullversion))"
	@mkdir -p $(CUDA_OBJ)
	$(NVCC) $(NVCCFLAGS) -ccbin $(NVCC_HOST) -c src/matrix_cuda.cu -o $(CUDA_OBJ)/matrix_cuda.o
	$(CXX) $(CXXSTD) $(FLAGS_fnn) $(HOST_SRCS) $(CUDA_OBJ)/matrix_cuda.o -o $@ \
	  $(addprefix -L,$(CUDA_LIBDIRS)) $(addprefix -Wl$(comma)-rpath$(comma),$(CUDA_LIBDIRS)) -lcudart -lm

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
	$(PYTHON) scripts/verify_baseline.py --write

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

# Report: report/report.docx from report/report.md (pandoc; see report/build.sh).
# report-evidence reruns the tests the report quotes into report/evidence/.
report:
	bash report/build.sh docx

report-evidence: all $(VENV_OK)
	bash report/make_evidence.sh

# Small validation datasets in data/examples/ (committed; fixed seeds).
examples: $(VENV_OK)
	$(PYTHON) scripts/make_datasets.py data/examples

# Full validation suite on ./fnn and ./fnn_debug (sanitizers); gradient check on ./fnn_f64.
test: all tests/test_fmath $(VENV_OK)
	tests/test_fmath
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  $(PYTHON) tests/run_tests.py --bins ./fnn ./fnn_debug --f64 ./fnn_f64 --python $(PYTHON)

# The same suite without the .venv (lab machines: no internet, no pip). The NumPy check
# is skipped if the system python3 has no NumPy.
test-offline: all tests/test_fmath
	tests/test_fmath
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  python3 tests/run_tests.py --bins ./fnn ./fnn_debug --f64 ./fnn_f64 --python python3

# For the lab (see LAB_RUN.md): the repository as a git bundle, plus the processed
# train/test CSVs that make test-cuda and the GPU benchmark use (no raw data, no folds).
LAB_DATASETS := mushroom chess connect4 adult covertype_50k covertype_200k covertype
lab-bundle:
	git bundle create fnn.bundle --all
	git archive --format=tar.gz -o fnn_src.tgz HEAD
	tar czf fnn_data.tgz $(foreach d,$(LAB_DATASETS),data/processed/$(d).train.csv data/processed/$(d).test.csv)
	@ls -la fnn.bundle fnn_src.tgz fnn_data.tgz
	@echo "copy fnn.bundle, fnn_src.tgz and fnn_data.tgz to the USB stick; see LAB_RUN.md"

clean:
	rm -f fnn fnn_debug fnn_f64 fnn_cuda tests/test_fmath bench/gemm_bench $(CUDA_OBJ)/*.o
	rm -rf tests/out
