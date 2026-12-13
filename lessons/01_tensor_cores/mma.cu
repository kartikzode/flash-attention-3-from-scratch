// Lesson 01: tensor cores, the synchronous way.
// target: A100
//
//   C[M,N] = A[M,K] * B[N,K]^T     (row-major, fp16 in, fp32 out)
//
// Kernel 1 (gemm_mma_direct): one warp, one 16x8 tile of C, fragments loaded straight from
//   global memory. Teaches the register layout of mma.sync and nothing else.
// Kernel 2 (gemm_mma_smem):   128x128 block tile, 8 warps of 64x32, shared memory, ldmatrix.
//   Run with three shared-memory layouts to see bank conflicts: plain, padded, XOR-swizzled.
//
// Read lessons/01_tensor_cores/README.md first. Run: make modal L=01_tensor_cores/mma

#include "harness.cuh"
#include "ptx.cuh"

using harness::cdiv;

// ---------------------------------------------------------------------------
// Kernel 1: fragment layout.
//
// mma.m16n8k16 is one instruction executed by all 32 lanes of a warp together. No lane holds a
// whole row or column: the 16x16 A tile, 16x8 B tile and 16x8 C tile are spread over the lanes
// in a fixed pattern. With g = lane / 4 ("group", 0..7) and t = lane % 4 ("thread in group"):
//
//   A (16x16, row-major), 4 registers, each a pair of halves in adjacent columns:
//     a[0] = A[g    ][2t, 2t+1]        a[2] = A[g    ][2t+8, 2t+9]
//     a[1] = A[g + 8][2t, 2t+1]        a[3] = A[g + 8][2t+8, 2t+9]
//   B (16x8, "col" = element (k, n) is B[n][k] in our [N][K] storage), 2 registers:
//     b[0] = B[k = 2t, 2t+1][n = g]    b[1] = B[k = 2t+8, 2t+9][n = g]
//   C (16x8 fp32), 4 registers:
//     c[0], c[1] = C[g    ][2t, 2t+1]
//     c[2], c[3] = C[g + 8][2t, 2t+1]
//
// Because our B is stored [N][K], the two k values of b[0] are adjacent in memory, so every
// register is a single aligned 32-bit load. That is the point of the K-major convention.
//
// One warp per block; blockIdx.x picks the 8-column tile, blockIdx.y the 16-row tile.
// ---------------------------------------------------------------------------
__global__ void gemm_mma_direct(const half* A, const half* B, float* C, int M, int N, int K) {
  const int lane = threadIdx.x;
  const int g = lane / 4, t = lane % 4;
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 8;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < K; k0 += 16) {
    uint32_t a[4], b[2];
    auto ld32 = [](const half* p) { return *reinterpret_cast<const uint32_t*>(p); };
    a[0] = ld32(&A[(size_t)(m0 + g) * K + k0 + 2 * t]);
    a[1] = ld32(&A[(size_t)(m0 + g + 8) * K + k0 + 2 * t]);
    a[2] = ld32(&A[(size_t)(m0 + g) * K + k0 + 2 * t + 8]);
    a[3] = ld32(&A[(size_t)(m0 + g + 8) * K + k0 + 2 * t + 8]);
    b[0] = ld32(&B[(size_t)(n0 + g) * K + k0 + 2 * t]);
    b[1] = ld32(&B[(size_t)(n0 + g) * K + k0 + 2 * t + 8]);
    ptx::mma_m16n8k16(acc, a, b);
  }
  *reinterpret_cast<float2*>(&C[(size_t)(m0 + g) * N + n0 + 2 * t]) = make_float2(acc[0], acc[1]);
  *reinterpret_cast<float2*>(&C[(size_t)(m0 + g + 8) * N + n0 + 2 * t]) =
      make_float2(acc[2], acc[3]);
}

// ---------------------------------------------------------------------------
// Kernel 2: shared memory + ldmatrix.
//
// Block tile BM x BN = 128 x 128, K in steps of BK = 32 halves (64 bytes per tile row).
// 8 warps in a 2 (M) x 4 (N) grid, so a warp owns a 64 x 32 piece of C: 4 x 4 mma tiles of 16x8,
// 16 tiles x 4 floats = 64 accumulator registers per lane, the same budget as lesson 00.
//
// A tile row is 4 chunks of 16 bytes (8 halves). Global -> smem moves whole chunks as uint4:
// no conversion (the tensor core eats fp16) and no transpose (ldmatrix delivers the layout the
// mma wants). Loads are plain synchronous ones: load into registers, store to smem, barrier.
// Lesson 02 replaces that with cp.async.
//
// ldmatrix reads 8 rows x 16 bytes per matrix. If those 8 rows are 64 bytes apart (plain layout),
// rows r and r+2 start in the same banks: a 4-way conflict. Layouts:
//   PLAIN   : row stride 64 B.                            conflicts
//   PAD     : row stride 80 B = 20 words; the 8 rows start in banks 0,20,8,28,16,4,24,12,
//             each 4 banks wide: all distinct.            conflict-free, 25% more smem
//   SWIZZLE : row stride 64 B, but the chunk index is XORed with (row >> 1) & 3. Rows 2j and
//             2j+1 use different bank halves ((row & 1) * 16), and the XOR spreads the 4 pairs
//             over the 4 chunk positions: 8 distinct 4-bank groups. No extra memory. This is the
//             idea behind TMA's 128B swizzle (lesson 05).
// ---------------------------------------------------------------------------
enum Layout { PLAIN, PAD, SWIZZLE };

template <Layout L>
struct TileLayout {
  static constexpr int ROW_HALVES = (L == PAD) ? 40 : 32;
  // offset in halves of the 16-byte chunk `chunk` (0..3) of tile row `row`
  __device__ static __forceinline__ int offset(int row, int chunk) {
    const int pc = (L == SWIZZLE) ? (chunk ^ ((row >> 1) & 3)) : chunk;
    return row * ROW_HALVES + pc * 8;
  }
};

template <Layout L>
__global__ void __launch_bounds__(256) gemm_mma_smem(const half* A, const half* B, float* C,
                                                     int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 32, NT = 256;
  using TL = TileLayout<L>;

  __shared__ __align__(16) half As[BM * TL::ROW_HALVES];
  __shared__ __align__(16) half Bs[BN * TL::ROW_HALVES];

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;  // 2 x 4 warps; warp tile 64 x 32
  const int g = lane / 4, t = lane % 4;

  const half* A_blk = A + (size_t)blockIdx.y * BM * K;
  const half* B_blk = B + (size_t)blockIdx.x * BN * K;

  float acc[4][4][4] = {};  // [m tile][n tile][4 fragment floats]

  for (int k0 = 0; k0 < K; k0 += BK) {
    // global -> smem: 128 rows x 4 chunks = 512 chunks per tile, 2 per thread, coalesced
#pragma unroll
    for (int i = 0; i < (BM * BK / 8) / NT; ++i) {
      const int v = tid + i * NT;
      const int row = v / 4, chunk = v % 4;
      *reinterpret_cast<uint4*>(&As[TL::offset(row, chunk)]) =
          *reinterpret_cast<const uint4*>(A_blk + (size_t)row * K + k0 + chunk * 8);
      *reinterpret_cast<uint4*>(&Bs[TL::offset(row, chunk)]) =
          *reinterpret_cast<const uint4*>(B_blk + (size_t)row * K + k0 + chunk * 8);
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      uint32_t a[4][4], b[4][2];
      // A: matrices are (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15),
      // (rows 8-15, k 8-15) = a[0..3]. Lane l addresses row (l % 8) + 8 * ((l / 8) & 1) and
      // k chunk 2*kk + (l / 16).
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int row = warp_m * 64 + mt * 16 + (lane % 8) + ((lane >> 3) & 1) * 8;
        ptx::ldmatrix_x4(a[mt], ptx::smem_addr(&As[TL::offset(row, kk * 2 + (lane >> 4))]));
      }
      // B (stored [n][k], which is what .col wants, so no .trans): one x4 covers two n tiles:
      // (n 0-7, k 0-7), (n 0-7, k 8-15), (n 8-15, k 0-7), (n 8-15, k 8-15) = b[2p][0], b[2p][1],
      // b[2p+1][0], b[2p+1][1]. Lane l addresses n row (l % 8) + 8 * (l / 16), chunk
      // 2*kk + ((l / 8) & 1).
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t r[4];
        const int row = warp_n * 32 + np * 16 + (lane % 8) + (lane >> 4) * 8;
        ptx::ldmatrix_x4(r, ptx::smem_addr(&Bs[TL::offset(row, kk * 2 + ((lane >> 3) & 1))]));
        b[2 * np][0] = r[0];
        b[2 * np][1] = r[1];
        b[2 * np + 1][0] = r[2];
        b[2 * np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) ptx::mma_m16n8k16(acc[mt][nt], a[mt], b[nt]);
    }
    __syncthreads();
  }

  // epilogue: each fragment is 2 floats at row g and 2 floats at row g + 8
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int row = blockIdx.y * BM + warp_m * 64 + mt * 16 + g;
      const int col = blockIdx.x * BN + warp_n * 32 + nt * 8 + 2 * t;
      *reinterpret_cast<float2*>(&C[(size_t)row * N + col]) =
          make_float2(acc[mt][nt][0], acc[mt][nt][1]);
      *reinterpret_cast<float2*>(&C[(size_t)(row + 8) * N + col]) =
          make_float2(acc[mt][nt][2], acc[mt][nt][3]);
    }
}

template <Layout L>
void launch_smem(harness::Problem& p) {
  dim3 grid(p.N / 128, p.M / 128);
  gemm_mma_smem<L><<<grid, 256>>>(p.A, p.B, p.C, p.M, p.N, p.K);
}

int main(int argc, char** argv) {
  int size = argc > 1 ? std::atoi(argv[1]) : 4096;
  if (size % 128 != 0) {
    fprintf(stderr, "size must be a multiple of 128\n");
    return 1;
  }
  harness::print_device();
  printf("M = N = K = %d\n\n", size);

  harness::Problem p(size, size, size);
  harness::Cublas cublas;

  double ref = harness::run(p, "cuBLAS", [&] { cublas.gemm(p); });

  harness::run(p, "1 mma direct", [&] {
    gemm_mma_direct<<<dim3(p.N / 8, p.M / 16), 32>>>(p.A, p.B, p.C, p.M, p.N, p.K);
  });
  harness::run(p, "2 smem, plain", [&] { launch_smem<PLAIN>(p); });
  harness::run(p, "2b smem, padded", [&] { launch_smem<PAD>(p); });
  double best = harness::run(p, "2c smem, swizzled", [&] { launch_smem<SWIZZLE>(p); });

  if (ref > 0 && best > 0) printf("\nswizzled = %.0f%% of cuBLAS\n", 100 * best / ref);
  return 0;
}
