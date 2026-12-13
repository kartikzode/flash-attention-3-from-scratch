// Thin wrappers around the PTX instructions the lessons build on.
#pragma once

#include <cstdint>

namespace ptx {

// Shared-memory address (32-bit, in the shared window) of a generic pointer.
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// D = A * B + D for one warp: A is 16x16 (row-major), B is 16x8 (column-major, i.e. stored
// as [n][k]), D is 16x8 fp32. Operands are fp16 pairs packed into 32-bit registers.
//   a[4]  : the lane's 8 halves of A     b[2] : the lane's 4 halves of B
//   d[4]  : the lane's 4 fp32 accumulators
// Which elements each lane holds is the "fragment layout"; see lessons/01_tensor_cores/README.md.
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Loads four 8x8 b16 matrices from shared memory. Lane l supplies the address of one 16-byte
// row: lanes 0-7 address the rows of matrix 0, lanes 8-15 matrix 1, 16-23 matrix 2, 24-31
// matrix 3. Afterwards lane l holds, in r[i], elements (row l/4, cols 2*(l%4), 2*(l%4)+1)
// of matrix i. Each address must be 16-byte aligned.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

}  // namespace ptx
