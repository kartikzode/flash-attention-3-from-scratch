# Lesson 01 — Tensor cores, the synchronous way

**Goal:** replace lesson 00's FMA outer product with `mma.sync`, and learn the
three things that come with it: fragment layouts, `ldmatrix`, and swizzling.
Everything here is the vocabulary Hopper's WGMMA and TMA reuse.

```bash
make modal L=01_tensor_cores/mma                    # A100, 4096³
make modal-ncu L=01_tensor_cores/mma KERNEL=smem ARGS=2048
```

Results on an A100 at 4096³:

| Kernel | TFLOP/s | What changed |
|---|---|---|
| cuBLAS | 235 | |
| 1 mma direct | 12.8 | one warp per 16×8 tile, fragments straight from global |
| 2 smem, plain | 74 | 128×128 block, smem + `ldmatrix`, 4-way bank conflicts |
| 2b smem, padded | 119 | rows padded to 80 B: loads conflict-free |
| 2c smem, swizzled | 130 | XOR swizzle: no conflicts, no extra smem (55% of cuBLAS) |

Lesson 00's best FMA kernel reached 15.8, so tensor cores alone (kernel 1,
with terrible memory access) are already on par, and a decent data path gives 8×.

## 1. One instruction, 32 lanes

`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` computes
`D(16×8) += A(16×16) · B(16×8)` **with the whole warp cooperating**. No lane holds
a row or a column. With `g = lane / 4` and `t = lane % 4`:

```
A  (16x16 row-major)      4 regs, each 2 halves in adjacent columns
   a0 = A[g  ][2t, 2t+1]      a2 = A[g  ][2t+8, 2t+9]
   a1 = A[g+8][2t, 2t+1]      a3 = A[g+8][2t+8, 2t+9]
B  (16x8, element (k,n))  2 regs
   b0 = (k = 2t, 2t+1  ; n = g)       b1 = (k = 2t+8, 2t+9 ; n = g)
C/D (16x8 fp32)           4 regs
   c0,c1 = C[g  ][2t, 2t+1]           c2,c3 = C[g+8][2t, 2t+1]
```

`.row.col` means A is row-major and B is column-major. Our B is stored `[N][K]`,
which *is* column-major `K×N`, so the two k values in `b0` are adjacent halves
in memory: one aligned 32-bit load. This is why every lesson keeps both operands
K-major. Kernel 1 is just these formulas turned into loads; read it first.

## 2. `ldmatrix`

Loading fragments from smem with 32-bit loads would need many instructions.
`ldmatrix.x4` loads four 8×8 b16 matrices in one instruction: lanes 0–7 give
the addresses of the 8 rows (16 bytes each) of matrix 0, lanes 8–15 of matrix 1,
and so on. Lane `l` receives, in register `i`, row `l/4`, columns `2(l%4), 2(l%4)+1`
of matrix `i`. That is exactly the `(g, 2t)` pattern above, so a fragment is four
8×8 matrices and the A register order `a0..a3` is
(rows 0–7, k 0–7), (rows 8–15, k 0–7), (rows 0–7, k 8–15), (rows 8–15, k 8–15).
The comments in `gemm_mma_smem` derive the per-lane address formulas for A and B.

## 3. Bank conflicts, and two fixes

Shared memory has 32 banks of 4 bytes. `ldmatrix` reads 8 rows × 16 bytes per
matrix; they are conflict-free only if those 8 rows hit 8 different groups of 4
banks. A tile row is 64 bytes (BK = 32 halves), so row `r` starts in word
`16r`, banks repeat every 2 rows, and 4 rows pile onto each bank group.

- **Padding** (80 B row stride): the 8 rows start in banks 0, 20, 8, 28, 16, 4,
  24, 12, all distinct. Costs 25% more smem.
- **XOR swizzle**: keep 64 B rows but store 16-byte chunk `c` of row `r` at
  chunk `c ^ ((r >> 1) & 3)`. Rows `2j` and `2j+1` already differ by 16 banks;
  the XOR spreads the four row pairs over the four chunk positions. Same smem,
  no conflicts. Hopper's TMA does exactly this in hardware (lesson 05).

What Nsight Compute reports on the A100 (2048³, per kernel):

| Layout | shared loads | shared stores |
|---|---|---|
| plain | 4-way conflict (75% of wavefronts wasted) | clean |
| padded | clean | **2-way conflict** (50% wasted) |
| swizzled | clean | clean |

Padding trades the load conflict for a store conflict: the global → smem copy
writes 2 rows of 80 B per quarter-warp, and row 1's banks wrap onto row 0's.
The swizzle has neither problem.

## Exercises and questions

1. Derive the lane → address formulas for `ldmatrix` on A and B yourself, then
   compare with the kernel. What goes wrong for B if you use plain `row = lane`?
2. In kernel 1, how many global-load instructions does each lane issue per mma?
   What fraction of each 32-byte sector does a quarter-warp use?
3. Tensor pipe utilization (ncu `tensor%`) is 24 / 38 / 44% for plain / padded /
   swizzled. What is stalling the rest? Look at the Warp State section:
   `make modal-ncu L=01_tensor_cores/mma KERNEL=smem ARGS=2048` and read
   `.venv/bin/python -m tools.gpu ncu --section "Warp State" --full`.
4. This kernel stalls on its own loads: every iteration is load → barrier →
   compute → barrier. Estimate how much time the loads cost if nothing overlapped
   them. This is the motivation for lesson 02 (`cp.async` and multi-stage pipelines).
5. The kernel gets 55% of cuBLAS. List three things cuBLAS does that this does not.
