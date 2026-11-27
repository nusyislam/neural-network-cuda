#!/usr/bin/env bash
# Regenerate report/evidence/: outputs of the committed binaries and scripts that the
# report quotes (test suites, gradient check, identity check), plus derived.md, the
# aggregates (means over folds, medians over reps) computed from results/*.csv.
#   usage: report/make_evidence.sh [--no-gpu] [--perf]
#   --perf also reruns the performance measurements (report/rerun_measurements.sh, ~10 min):
#   gprof at v0-baseline, -O2 vs -O3, denormals, epoch times vs scikit-learn, the first expf
#   port, dead ReLU units, v0 FMA disassembly, and the gradient check before the FMA change.
set -uo pipefail
cd "$(dirname "$0")/.."
E=report/evidence
mkdir -p "$E"
make -s all tests/test_fmath >/dev/null
{ echo "# $(date -Is)  $(git rev-parse --short HEAD)"; tests/test_fmath --strict; } > "$E/test_fmath.txt" 2>&1
{ echo "# make test, $(date -Is), $(git rev-parse --short HEAD)"; make test 2>&1; } > "$E/make_test.txt"
{ echo "# ./fnn_f64 gradcheck --seed 1"; ./fnn_f64 gradcheck --seed 1; } > "$E/gradcheck.txt" 2>&1
{ echo "# scripts/verify_data.sh (sha256 of data/processed vs ~/dtree)"; bash scripts/verify_data.sh; } > "$E/verify_data.txt" 2>&1
{ echo "# scripts/verify_baseline.py --timing ''"; .venv/bin/python scripts/verify_baseline.py --timing ""; } > "$E/verify_baseline.txt" 2>&1
if [[ " $* " != *" --no-gpu "* ]]; then
  { echo "# make test-cuda, $(date -Is), $(git rev-parse --short HEAD)"; make test-cuda 2>&1; } > "$E/test_cuda.txt"
fi
.venv/bin/python report/derive_numbers.py > "$E/derived.md"
python3 report/per_class.py > "$E/per_class.txt"
if [[ " $* " == *" --perf "* ]]; then bash report/rerun_measurements.sh; fi
ls -la "$E"
