// Shared test + benchmark harness for every GEMM lesson.
//
// Convention: C[M,N] = A[M,K] * B[N,K]^T, all row-major, A/B fp16, C fp32.
// Ground truth is a dumb-but-obviously-correct GPU kernel; speed reference is cuBLAS.
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                              \
  do {                                                                             \
    cudaError_t err_ = (x);                                                        \
    if (err_ != cudaSuccess) {                                                     \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
              __LINE__);                                                           \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

#define CUBLAS_CHECK(x)                                                    \
  do {                                                                     \
    cublasStatus_t st_ = (x);                                              \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

namespace harness {

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// One thread per output element, fp32 accumulation. Slow, but nothing to get wrong.
__global__ void reference_gemm_kernel(const half* A, const half* B, float* C, int M, int N,
                                      int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += __half2float(A[(size_t)row * K + k]) * __half2float(B[(size_t)col * K + k]);
  C[(size_t)row * N + col] = acc;
}

struct Problem {
  int M, N, K;
  half *A, *B;   // device inputs
  float* C;      // device output, written by the kernel under test
  float* C_ref;  // device ground truth

  Problem(int M_, int N_, int K_, unsigned seed = 0) : M(M_), N(N_), K(K_) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<half> hA((size_t)M * K), hB((size_t)N * K);
    for (auto& x : hA) x = __float2half(dist(rng));
    for (auto& x : hB) x = __float2half(dist(rng));
    CUDA_CHECK(cudaMalloc(&A, hA.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&B, hB.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&C, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&C_ref, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(A, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid(cdiv(N, 16), cdiv(M, 16));
    reference_gemm_kernel<<<grid, block>>>(A, B, C_ref, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  ~Problem() {
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cudaFree(C_ref);
  }
  Problem(const Problem&) = delete;
  Problem& operator=(const Problem&) = delete;

  double flops() const { return 2.0 * M * N * K; }
};

// Compare C against C_ref. fp16 inputs + fp32 accumulation: different summation
// orders differ by ~1e-5 relative, so the tolerance scales with sqrt(K).
inline bool check(const Problem& p, const char* name) {
  size_t n = (size_t)p.M * p.N;
  std::vector<float> c(n), r(n);
  CUDA_CHECK(cudaMemcpy(c.data(), p.C, n * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.data(), p.C_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
  double tol = 1e-3 * std::sqrt((double)p.K);
  double max_err = 0;
  size_t bad = 0, first_bad = n;
  for (size_t i = 0; i < n; ++i) {
    double e = std::fabs((double)c[i] - r[i]);
    if (!(e <= tol)) {  // also catches NaN
      if (first_bad == n) first_bad = i;
      ++bad;
    }
    if (e > max_err || std::isnan(e)) max_err = e;
  }
  if (bad) {
    size_t i = first_bad;
    printf("  %-22s FAIL  %zu/%zu wrong, first at (row %zu, col %zu): got %g, want %g\n", name,
           bad, n, i / p.N, i % p.N, c[i], r[i]);
    return false;
  }
  printf("  %-22s ok    max abs err %.2e\n", name, max_err);
  return true;
}

// Median time of `iters` launches after `warmup` launches, in milliseconds.
inline float time_ms(const std::function<void()>& launch, int warmup = 3, int iters = 20) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaGetLastError());
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[iters / 2];
}

// Set by tools/gpu.py when it runs the binary under ncu: ncu profiles only launches
// inside the NVTX range "profile", so each kernel is profiled exactly once.
inline bool profiling() {
  static const bool on = std::getenv("HARNESS_NCU") != nullptr;
  return on;
}

// Clears C, runs the kernel once, checks it, then benchmarks it.
// Returns achieved TFLOP/s, or 0 if the result was wrong.
inline double run(Problem& p, const char* name, const std::function<void()>& launch) {
  CUDA_CHECK(cudaMemset(p.C, 0, (size_t)p.M * p.N * sizeof(float)));
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  if (!check(p, name)) return 0;
  if (profiling()) {  // under Nsight Compute: one launch in the "profile" range, no timing
    nvtxRangePushA("profile");
    launch();
    nvtxRangePop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  }
  float ms = time_ms(launch);
  double tflops = p.flops() / (ms * 1e-3) / 1e12;
  printf("  %-22s       %8.3f ms  %7.2f TFLOP/s\n", "", ms, tflops);
  return tflops;
}

// cuBLAS sees column-major memory. Our row-major C = A B^T is, read column-major,
// C^T (N x M) = B (N x K) * A^T (K x M). B in memory is a column-major K x N matrix,
// so it needs OP_T; A in memory is a column-major K x M matrix, so OP_N.
struct Cublas {
  cublasHandle_t h;
  Cublas() { CUBLAS_CHECK(cublasCreate(&h)); }
  ~Cublas() { cublasDestroy(h); }
  void gemm(const Problem& p) const {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, p.N, p.M, p.K, &alpha, p.B,
                              CUDA_R_16F, p.K, p.A, CUDA_R_16F, p.K, &beta, p.C, CUDA_R_32F,
                              p.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
};

inline void print_device() {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("%s (sm_%d%d), %d SMs, %.0f KB smem/block opt-in\n\n", prop.name, prop.major,
         prop.minor, prop.multiProcessorCount, prop.sharedMemPerBlockOptin / 1024.0);
}

}  // namespace harness
