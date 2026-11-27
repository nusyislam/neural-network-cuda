// gemm_kernel.cuh - the shared-memory tiled matrix product used by ./fnn_cuda (and timed
// against cuBLAS by bench/gemm_bench.cu).
//
//   C[M x N] = sum_k A'(i, k) * B'(k, j),  k = 0 .. KK-1
//   A'(i, k) = A[i * sai + k * sak]        B'(k, j) = B[k * sbk + j * sbj]
//
// The strides express all three products backprop needs without transposing anything:
//   forward      C = A B      (A [M x K], B [K x N]):   sai = K, sak = 1,  sbk = N, sbj = 1
//   gradient     G = X^T D    (X [M x K], D [M x N]):   sai = 1, sak = K,  sbk = N, sbj = 1
//   backprop     C = A B^T    (A [M x N], B [K x N]):   sai = N, sak = 1,  sbk = 1, sbj = N
//
// Tiling: a block of 16 x 16 threads computes a 64 x 64 tile of C; each thread owns a
// 4 x 4 register tile (rows ty + 16m, columns tx + 16n). The reduction runs in chunks of
// BK = 16: the block stages a 64 x 16 slice of A' and a 16 x 64 slice of B' in shared
// memory (loads are mapped so consecutive threads read consecutive addresses, whichever
// operand dimension is contiguous), then every thread does 16 x 4 x 4 multiply-adds from
// shared memory and registers.
//
// Accumulation order: every output is accumulated over k = 0, 1, ..., KK-1 in ascending
// order, starting from 0, and the padding of the last chunk is never touched (kmax), so
//   FUSED = true:   c = fma(a_k, b_k, c)        (= the CPU's matmul and outer product)
//   FUSED = false:  c = c + (a_k * b_k)         (= the CPU's matmul_a_bt)
// give exactly the CPU's results.
#pragma once

namespace gemm {

constexpr int BM = 64, BN = 64, BK = 16, TPB = 16;  // tile sizes, threads per block side

template <bool FUSED>
__global__ void __launch_bounds__(TPB* TPB)
    tiled(const float* __restrict__ A, long sai, long sak, const float* __restrict__ B, long sbk, long sbj,
          float* __restrict__ C, int M, int KK, int N) {
    __shared__ float As[BK][BM + 4];  // As[k][i]
    __shared__ float Bs[BK][BN + 4];  // Bs[k][j]
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TPB + tx;
    const int i0 = blockIdx.y * BM, j0 = blockIdx.x * BN;
    float acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n] = 0.0f;

    for (int k0 = 0; k0 < KK; k0 += BK) {
        // Stage A'[i0.., k0..] (BM x BK) and B'[k0.., j0..] (BK x BN): 1024 elements each,
        // 4 per thread. Map the contiguous dimension to consecutive threads (coalescing).
#pragma unroll
        for (int e = tid; e < BM * BK; e += TPB * TPB) {
            int il, kl;
            if (sak == 1) { kl = e % BK; il = e / BK; }
            else          { il = e % BM; kl = e / BM; }
            const int i = i0 + il, k = k0 + kl;
            As[kl][il] = (i < M && k < KK) ? A[i * sai + k * sak] : 0.0f;
        }
#pragma unroll
        for (int e = tid; e < BK * BN; e += TPB * TPB) {
            int jl, kl;
            if (sbj == 1) { jl = e % BN; kl = e / BN; }
            else          { kl = e % BK; jl = e / BK; }
            const int j = j0 + jl, k = k0 + kl;
            Bs[kl][jl] = (j < N && k < KK) ? B[k * sbk + j * sbj] : 0.0f;
        }
        __syncthreads();
        const int kmax = min(BK, KK - k0);
        for (int kk = 0; kk < kmax; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) a[m] = As[kk][ty + TPB * m];
#pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = Bs[kk][tx + TPB * n];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n)
                    acc[m][n] = FUSED ? __fmaf_rn(a[m], b[n], acc[m][n]) : __fadd_rn(acc[m][n], __fmul_rn(a[m], b[n]));
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int i = i0 + ty + TPB * m;
        if (i >= M) continue;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int j = j0 + tx + TPB * n;
            if (j < N) C[static_cast<long>(i) * N + j] = acc[m][n];
        }
    }
}

// Host-side launcher on the default stream.
template <bool FUSED>
inline void launch(const float* A, long sai, long sak, const float* B, long sbk, long sbj, float* C, int M, int KK, int N,
                   cudaStream_t stream = 0) {
    if (M <= 0 || N <= 0) return;
    dim3 block(TPB, TPB), grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    tiled<FUSED><<<grid, block, 0, stream>>>(A, sai, sak, B, sbk, sbj, C, M, KK, N);
}

}  // namespace gemm
