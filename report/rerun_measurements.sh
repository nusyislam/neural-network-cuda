#!/usr/bin/env bash
# Reruns the performance measurements the report quotes, saving raw output in
# report/evidence/. Builds go to a temporary directory and a temporary git worktree of
# the v0-baseline tag; the main build (./fnn etc.) is only run, never rebuilt.
# Runs are serial (timings). About 10 minutes.
#   usage: report/rerun_measurements.sh        (called by report/make_evidence.sh --perf)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
E=report/evidence
T=$(mktemp -d)
cleanup() { git worktree remove --force "$T/v0" 2>/dev/null || true; rm -rf "$T"; }
trap cleanup EXIT
P=data/processed
SANITY=(--hidden 64 --activation relu --init he --output softmax --lr 0.01 --momentum 0.9 --batch 32 --l2 0
        --epochs 50 --val-frac 0.1 --patience 5 --seed 1 --log-every 0)
C200=(--train $P/covertype_200k.train.csv --test $P/covertype_200k.test.csv)
SRCS="src/matrix.cpp src/network.cpp src/data.cpp src/gradcheck.cpp src/main.cpp"
summary() { grep '^SUMMARY' | tr ' ' '\n' | grep -E "^($1)=" | tr '\n' ' '; }

# ---- 1. gprof at v0-baseline and now (covertype_200k, sanity config) ----
git worktree add -q --detach "$T/v0" v0-baseline
( cd "$T/v0" && g++ -std=c++17 -O2 -march=native -pg $SRCS -o "$T/fnn_v0_pg" -lm )
g++ -std=c++17 -O3 -march=native -pg $SRCS -o "$T/fnn_now_pg" -lm
{
  echo "# gprof flat profile, v0-baseline tag ($(git rev-parse --short v0-baseline)), built -O2 -march=native -pg"
  echo "# run: fnn train covertype_200k, sanity config (1x64 relu, batch 32, <=50 epochs, val-frac 0.1, patience 5, seed 1)"
  ( cd "$T" && "$T/fnn_v0_pg" train --train "$ROOT/$P/covertype_200k.train.csv" --test "$ROOT/$P/covertype_200k.test.csv" "${SANITY[@]}" 2>/dev/null | grep SUMMARY )
  gprof -b -p "$T/fnn_v0_pg" "$T/gmon.out" | head -20
} > $E/gprof_v0_baseline.txt
rm -f "$T/gmon.out"
{
  echo "# gprof flat profile, current source ($(git rev-parse --short HEAD)), built -O3 -march=native -pg"
  echo "# same run as gprof_v0_baseline.txt"
  ( cd "$T" && "$T/fnn_now_pg" train --train "$ROOT/$P/covertype_200k.train.csv" --test "$ROOT/$P/covertype_200k.test.csv" "${SANITY[@]}" 2>/dev/null | grep SUMMARY )
  gprof -b -p "$T/fnn_now_pg" "$T/gmon.out" | head -20
} > $E/gprof_current.txt

# FLOP counts of the same run (identical work: results are byte-identical), from --kernel-timing
{
  echo "# ./fnn (current, -O3) --kernel-timing on the same run; gflop = 2 x multiply-adds"
  ./fnn train "${C200[@]}" "${SANITY[@]}" --kernel-timing | grep -E '^(KERNEL|SUMMARY)'
} > $E/kernel_timing_cpu_covertype200k_sanity.txt

# ---- 2. -O2 vs -O3 on the current source (3 alternating runs each) ----
g++ -std=c++17 -O2 -march=native $SRCS -o "$T/fnn_O2" -lm
{
  echo "# current source, -O2 vs -O3 (./fnn), covertype_200k sanity config, 3 alternating runs"
  for r in 1 2 3; do
    for b in "$T/fnn_O2" ./fnn; do
      tag=$([ "$b" = ./fnn ] && echo O3 || echo O2)
      echo "$tag rep $r $($b train "${C200[@]}" "${SANITY[@]}" --dump-weights "$T/w_$tag.txt" 2>/dev/null | summary 'train_ms|epochs|test_acc')"
    done
  done
  cmp -s "$T/w_O2.txt" "$T/w_O3.txt" && echo "weights -O2 vs -O3: byte-identical" || echo "weights -O2 vs -O3: DIFFER"
} > $E/O2_vs_O3.txt

# ---- 3. denormals: batch 1, momentum 0.9 vs 0, with and without flush-to-zero ----
cat > "$T/ftz.c" <<'C'
#include <xmmintrin.h>
#include <pmmintrin.h>
__attribute__((constructor)) static void ftz(void) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON); }
C
gcc -O2 -shared -fPIC "$T/ftz.c" -o "$T/ftz.so"
{
  echo "# batch 1, 1x64 relu, he, lr 0.01, 2 epochs, val-frac 0.1, seed 1; FTZ/DAZ via LD_PRELOAD=ftz.so"
  echo "# 3 alternating reps each; weights of the FTZ and normal runs compared byte for byte"
  for d in connect4 adult; do
    for m in 0.9 0; do
      A=(train --train $P/$d.train.csv --test $P/$d.test.csv --hidden 64 --activation relu --init he --lr 0.01
         --momentum $m --batch 1 --epochs 2 --val-frac 0.1 --patience 5 --seed 1 --log-every 0)
      for r in 1 2 3; do
        echo "$d momentum=$m rep $r normal $(./fnn "${A[@]}" --dump-weights "$T/wn.txt" 2>/dev/null | summary 'train_ms|test_acc')"
        echo "$d momentum=$m rep $r ftz    $(LD_PRELOAD="$T/ftz.so" ./fnn "${A[@]}" --dump-weights "$T/wf.txt" 2>/dev/null | summary 'train_ms|test_acc')"
      done
      cmp -s "$T/wn.txt" "$T/wf.txt" && echo "$d momentum=$m weights normal vs ftz: byte-identical" \
                                     || echo "$d momentum=$m weights normal vs ftz: DIFFER"
    done
  done
} > $E/denormal_ftz.txt

# ---- 4. per-epoch time: fnn tanh vs relu vs sklearn, tuned covertype architecture ----
.venv/bin/python report/time_epochs.py 3 3 > $E/epoch_time_fnn_vs_sklearn.txt

# ---- 5. the first expf port (reduction step not fused) vs libm, all 2^32 inputs ----
g++ -std=c++17 -O2 -march=native -pthread report/expf_first_port.cpp -o "$T/expf_first"
{ echo "# report/expf_first_port.cpp"; "$T/expf_first"; } > $E/expf_first_port.txt

# ---- 6. dead ReLU units on connect4 at lr 0.3 vs 0.01 ----
.venv/bin/python report/dead_relu.py > $E/dead_relu_connect4.txt
ls -la $E

# ---- 7. which v0-baseline kernels use fused multiply-add instructions (objdump) ----
git worktree add -q --detach "$T/v0b" v0-baseline
( cd "$T/v0b" && g++ -std=c++17 -O2 -march=native $SRCS -o "$T/fnn_v0" -lm )
{
  echo "# v0-baseline built as it was (-O2 -march=native); FP instructions inside each mat:: function body (objdump -d; function header lines only)"
  for f in matmul outer_product_accumulate matmul_a_bt sgd_update axpy activation_backward; do
    printf '%-26s ' "$f"
    objdump -d --no-show-raw-insn -C "$T/fnn_v0" | awk -v f="<mat::$f(" 'index($0,f)>0 && $0 ~ /^[0-9a-f]+ </{p=1;next} p&&/^$/{p=0} p' \
      | grep -oE 'v(fmadd|fmsub|fnmadd|fnmsub)[0-9a-z]*|v(mul|add|sub)[sp][sd]' | sort | uniq -c | tr '\n' ' '; echo
  done
} > $E/v0_fma_disassembly.txt
git worktree remove --force "$T/v0b"

# ---- 8. the gradient check before the explicit-FMA change (commit d4cff7d) ----
git worktree add -q --detach "$T/old" d4cff7d
( cd "$T/old" && g++ -std=c++17 -O3 -march=native -DFNN_DOUBLE $SRCS -o "$T/fnn_f64_old" -lm )
{ echo "# fnn_f64 gradcheck --seed 1 built from commit d4cff7d (before the explicit-FMA change)"; "$T/fnn_f64_old" gradcheck --seed 1 | tail -1; } \
  > $E/gradcheck_d4cff7d.txt
git worktree remove --force "$T/old"
