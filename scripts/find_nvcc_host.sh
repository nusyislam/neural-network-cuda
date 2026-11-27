#!/usr/bin/env bash
# Print the first host C++ compiler that the given nvcc accepts, by compiling a small
# C++17 probe. Versioned names come first: Ubuntu's packaged nvcc puts its own `g++`
# wrapper on PATH, and nvcc 12.4 rejects g++ newer than 13.
#   usage: find_nvcc_host.sh [nvcc]      (honours $NVCC_HOST if set)
NVCC=${1:-nvcc}
command -v "$NVCC" >/dev/null 2>&1 || exit 1
TMP=$(mktemp -d)
trap 'rm -f "$TMP"/p.cu "$TMP"/p.o; rmdir "$TMP"' EXIT
printf '#include <vector>\n__global__ void k(float* x) { x[threadIdx.x] = __fmaf_rn(x[0], 2.0f, 1.0f); }\nint main() { std::vector<int> v(3); return 0; }\n' > "$TMP/p.cu"
# Probe with the full path: a bare name could resolve to a different compiler inside nvcc.
for cc in ${NVCC_HOST:-} g++-15 g++-14 g++-13 g++-12 g++-11 g++; do
    path=$(command -v "$cc" 2>/dev/null) || continue
    if "$NVCC" -std=c++17 -ccbin "$path" -c "$TMP/p.cu" -o "$TMP/p.o" >/dev/null 2>&1; then
        echo "$path"
        exit 0
    fi
done
exit 1
