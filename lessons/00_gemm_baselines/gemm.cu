// Lesson 00: GEMM baselines.
// target: A100
//
//   C[M,N] = A[M,K] * B[N,K]^T     (row-major, fp16 in, fp32 out)
//
// Kernel 1 is written for you. Kernels 2 and 3 are yours: replace the TODO bodies
// until `make modal L=00_gemm_baselines/gemm` prints "ok" for every row.
// Read lessons/00_gemm_baselines/README.md first.

#include "harness.cuh"

using harness::cdiv;

// ---------------------------------------------------------------------------
// Kernel 1 (worked example): one thread per output element, straight from global.
//
// Exercise before moving on: threads with consecutive threadIdx.x share a row
// and differ in col. Which of the two loads below is coalesced, and which
// touches a different 128-byte line for every thread in the warp? Check your
// answer with:  make modal-ncu L=00_gemm_baselines/gemm KERNEL=naive
// (look for "uncoalesced global accesses" in the advice it prints).
// ---------------------------------------------------------------------------
__global__ void gemm_naive(const half* A, const half* B, float* C, int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += __half2float(A[(size_t)row * K + k]) * __half2float(B[(size_t)col * K + k]);
  C[(size_t)row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// Kernel 2 (yours): shared-memory tiling.
//
// Each block computes a TILE x TILE tile of C with TILE x TILE threads.
// Loop over K in steps of TILE:
//   1. All threads cooperatively load A[tile_row, k0:k0+TILE] and
//      B[tile_col, k0:k0+TILE] into shared memory, one element each, with
//      consecutive threads reading consecutive k (coalesced for both A and B).
//   2. __syncthreads()
//   3. Each thread accumulates its dot product over the TILE values in smem.
//   4. __syncthreads()   (why is this one needed?)
// Assume M, N, K are multiples of TILE; the harness only uses such sizes.
//
// Things to notice afterwards: global loads fell by a factor of TILE. Now
// look at the smem reads in step 3: are they bank-conflicted? Padding the
// smem row by one element (TILE + 1) is the classic fix — try it and measure.
// ---------------------------------------------------------------------------
template <int TILE>
__global__ void gemm_smem(const half* A, const half* B, float* C, int M, int N, int K) {
  __shared__ half As[TILE][TILE];
  __shared__ half Bs[TILE][TILE];
  // TODO
}

// ---------------------------------------------------------------------------
// Kernel 3 (yours): register tiling (a.k.a. 2D blocktiling).
//
// Kernel 2 does 2 smem loads per FMA, so it is smem-bandwidth bound. Fix it by
// giving each thread a TM x TN micro-tile of C held in registers:
//   - Block tile of C: BM x BN, loop over K in steps of BK.
//   - Threads per block: (BM / TM) * (BN / TN).
//   - Each k step inside the smem tile: load TM values of A and TN values of B
//     from smem into registers, then do TM * TN FMAs (an outer product).
//   That is (TM + TN) smem loads for TM * TN FMAs instead of 2 per FMA.
// Every thread must help load the smem tiles: BM*BK + BN*BK elements spread
// over the thread count (use a strided loop).
//
// Stretch: store A transposed in smem (As[BK][BM]) so the TM loads are
// contiguous, and load 8 halves at a time with a 16-byte vector type.
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_regtile(const half* A, const half* B, float* C, int M, int N, int K) {
  __shared__ half As[BM][BK];
  __shared__ half Bs[BN][BK];
  // TODO
}

int main(int argc, char** argv) {
  int size = argc > 1 ? std::atoi(argv[1]) : 2048;
  int M = size, N = size, K = size;
  harness::print_device();
  printf("M = N = K = %d\n\n", size);

  harness::Problem p(M, N, K);
  harness::Cublas cublas;

  double ref = harness::run(p, "cuBLAS", [&] { cublas.gemm(p); });

  harness::run(p, "1 naive", [&] {
    dim3 block(16, 16), grid(cdiv(N, 16), cdiv(M, 16));
    gemm_naive<<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  harness::run(p, "2 smem tiled", [&] {
    constexpr int T = 32;
    dim3 block(T, T), grid(cdiv(N, T), cdiv(M, T));
    gemm_smem<T><<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  double best = harness::run(p, "3 register tiled", [&] {
    constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
    dim3 block((BM / TM) * (BN / TN)), grid(cdiv(N, BN), cdiv(M, BM));
    gemm_regtile<BM, BN, BK, TM, TN><<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  if (ref > 0 && best > 0) printf("\nregister tiled = %.0f%% of cuBLAS\n", 100 * best / ref);
  return 0;
}
