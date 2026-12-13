// Lesson 00: GEMM baselines.
// target: A100
//
//   C[M,N] = A[M,K] * B[N,K]^T     (row-major, fp16 in, fp32 out)
//
// Kernel 1 is the naive baseline, kernel 2 tiles through shared memory, kernel 3
// adds register tiling. Run with `make modal L=00_gemm_baselines/gemm`.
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
// Kernel 2: shared-memory tiling.
//
// Each block computes a TILE x TILE tile of C with TILE x TILE threads
// (ty = row inside the tile, tx = column inside the tile). Loop over K in
// steps of TILE:
//   1. Every thread loads one element of the A tile and one of the B tile.
//      tx walks along k, so a warp (32 consecutive tx) reads 64 contiguous
//      bytes of one row: coalesced for both A and B.
//   2. __syncthreads(): the tile must be complete before anyone reads it.
//   3. Each thread runs TILE FMAs out of shared memory.
//   4. __syncthreads(): nobody may overwrite the tile (step 1 of the next
//      iteration) while a slower warp is still reading it in step 3.
// Every element loaded from global is now used TILE times instead of once.
// Assumes M, N, K are multiples of TILE.
//
// Bank conflicts (PAD). Shared memory has 32 banks, each 4 bytes wide. In
// step 3 a warp reads As[ty][k] (same address for all 32 threads: a
// broadcast, free) and Bs[tx][k] (32 different rows). A row of 32 halves is
// 64 bytes = 16 banks, so rows tx and tx+2 start in the same bank: with
// PAD = 0 the warp's 32 reads land in 2 banks, a 16-way conflict. PAD = 2
// halves makes a row 68 bytes = 17 words; 17 is odd, so row tx starts in bank
// 17*tx mod 32, which differs for all 32 tx: conflict-free. (The textbook
// "+1" fix is for 4-byte floats; for 2-byte halves +1 still leaves pairs of
// rows in one bank.) main() runs both so you can measure the difference.
// ---------------------------------------------------------------------------
template <int TILE, int PAD>
__global__ void gemm_smem(const half* A, const half* B, float* C, int M, int N, int K) {
  __shared__ half As[TILE][TILE + PAD];
  __shared__ half Bs[TILE][TILE + PAD];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;  // row of C (and of A) this thread owns
  const int col = blockIdx.x * TILE + tx;  // column of C this thread owns
  // B rows of this block's tile start at blockIdx.x * TILE: thread (ty, tx)
  // loads B row blockIdx.x*TILE + ty, element k0 + tx.
  const half* A_tile = A + (size_t)(blockIdx.y * TILE + ty) * K + tx;
  const half* B_tile = B + (size_t)(blockIdx.x * TILE + ty) * K + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = A_tile[k0];
    Bs[ty][tx] = B_tile[k0];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k)
      acc += __half2float(As[ty][k]) * __half2float(Bs[tx][k]);
    __syncthreads();
  }
  C[(size_t)row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// Kernel 3: register tiling (a.k.a. 2D blocktiling).
//
// Kernel 2 does two smem loads per FMA, so shared-memory bandwidth caps it.
// Here each thread owns a TM x TN micro-tile of C in registers. Per k it
// loads TM values of A and TN values of B from smem into registers and does
// TM * TN FMAs: an outer product. With TM = TN = 8 that is 16 loads for 64
// FMAs instead of 128.
//
// Block: BM x BN tile of C, (BM/TM) * (BN/TN) threads, K in steps of BK.
//
// Global -> smem. Each tile is moved as 16-byte vectors (8 halves, one
// uint4) along k: pairs of threads read one full 32-byte sector of a row,
// so the loads are coalesced. The halves are converted to float once here,
// and stored *transposed*, As[k][m] and Bs[k][n], so that in the inner loop
// the values a thread needs for one k are contiguous and come in as float4.
//
// Which micro-tile each thread owns. Thread (ty, tx) does not own a dense
// 8x8 block. Its 8 columns are two groups of 4: tx*4 + {0..3} and
// tx*4 + 64 + {0..3} (rows likewise, with ty). A float4 smem load is served
// 8 threads at a time; with this layout those 8 threads read 128 contiguous
// bytes, which hits all 32 banks once. A dense 8-wide layout would put
// threads 32 bytes apart and cause 2-way conflicts. Bonus: the float4 stores
// of C are contiguous across a half-warp too.
//
// Assumes M % BM == N % BN == K % BK == 0 and K % 8 == 0.
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    gemm_regtile(const half* A, const half* B, float* C, int M, int N, int K) {
  constexpr int NT = (BM / TM) * (BN / TN);  // threads per block
  constexpr int VK = BK / 8;                 // 16-byte vectors per tile row
  static_assert(TM % 4 == 0 && TN % 4 == 0, "micro-tile is built from float4 groups");
  static_assert(BK % 8 == 0, "tiles are loaded 8 halves at a time");
  static_assert((BM * BK / 8) % NT == 0 && (BN * BK / 8) % NT == 0,
                "every thread loads the same number of vectors");

  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tx = tid % (BN / TN);  // column group of the micro-tile
  const int ty = tid / (BN / TN);  // row group of the micro-tile
  // distance between the 4-wide groups of one thread's rows / columns
  constexpr int MSTEP = 4 * (BM / TM), NSTEP = 4 * (BN / TN);

  const half* A_blk = A + (size_t)blockIdx.y * BM * K;
  const half* B_blk = B + (size_t)blockIdx.x * BN * K;

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // global -> smem, transposed and converted to float
#pragma unroll
    for (int v = tid; v < BM * VK; v += NT) {
      const int m = v / VK, kk = (v % VK) * 8;
      uint4 raw = *reinterpret_cast<const uint4*>(A_blk + (size_t)m * K + k0 + kk);
      const half* h = reinterpret_cast<const half*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) As[kk + i][m] = __half2float(h[i]);
    }
#pragma unroll
    for (int v = tid; v < BN * VK; v += NT) {
      const int n = v / VK, kk = (v % VK) * 8;
      uint4 raw = *reinterpret_cast<const uint4*>(B_blk + (size_t)n * K + k0 + kk);
      const half* h = reinterpret_cast<const half*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) Bs[kk + i][n] = __half2float(h[i]);
    }
    __syncthreads();

    // smem -> registers -> outer product
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int g = 0; g < TM / 4; ++g)
        *reinterpret_cast<float4*>(&a[g * 4]) =
            *reinterpret_cast<const float4*>(&As[k][g * MSTEP + ty * 4]);
#pragma unroll
      for (int g = 0; g < TN / 4; ++g)
        *reinterpret_cast<float4*>(&b[g * 4]) =
            *reinterpret_cast<const float4*>(&Bs[k][g * NSTEP + tx * 4]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }

  // registers -> global, 4 floats at a time
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = blockIdx.y * BM + (i / 4) * MSTEP + ty * 4 + i % 4;
#pragma unroll
    for (int g = 0; g < TN / 4; ++g) {
      const int n = blockIdx.x * BN + g * NSTEP + tx * 4;
      *reinterpret_cast<float4*>(&C[(size_t)m * N + n]) =
          make_float4(acc[i][g * 4], acc[i][g * 4 + 1], acc[i][g * 4 + 2], acc[i][g * 4 + 3]);
    }
  }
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
    gemm_smem<T, 0><<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  harness::run(p, "2b smem tiled, padded", [&] {
    constexpr int T = 32;
    dim3 block(T, T), grid(cdiv(N, T), cdiv(M, T));
    gemm_smem<T, 2><<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  double best = harness::run(p, "3 register tiled", [&] {
    constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
    dim3 block((BM / TM) * (BN / TN)), grid(cdiv(N, BN), cdiv(M, BM));
    gemm_regtile<BM, BN, BK, TM, TN><<<grid, block>>>(p.A, p.B, p.C, M, N, K);
  });

  if (ref > 0 && best > 0) printf("\nregister tiled = %.0f%% of cuBLAS\n", 100 * best / ref);
  return 0;
}
