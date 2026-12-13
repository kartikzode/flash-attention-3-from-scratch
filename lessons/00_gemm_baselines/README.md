# Lesson 00 — GEMM baselines

**Goal:** have a test harness you trust and a feel for *why* matmul is hard to
make fast, before any tensor cores show up.

```bash
make modal L=00_gemm_baselines/gemm            # A100, 2048³ by default
make modal L=00_gemm_baselines/gemm ARGS=4096
```

All kernels are implemented; the source comments explain each design choice.
Reference numbers on an A100-80GB at 4096³:

| Kernel | TFLOP/s | Notes |
|---|---|---|
| cuBLAS | 233 | tensor cores |
| 1 naive | 0.53 | B loads uncoalesced |
| 2 smem tiled | 2.1 | 16-way bank conflict on `Bs[tx][k]` |
| 2b smem tiled, padded | 5.9 | +2 halves per row: conflict-free |
| 3 register tiled | 15.8 | 128×128 block, 8×8 per thread, 126 regs; 81% of fp32 FMA peak (19.5) |

## The problem

`C = A · Bᵀ` with A `M×K`, B `N×K`, C `M×N`, all row-major. It takes 2·M·N·K
FLOPs and reads 2·(M·K + N·K) bytes of fp16. At M=N=K=4096 that is 137 GFLOP
against 64 MB, about 2000 FLOP/byte. Any GPU is compute-bound on that, *if*
the kernel reuses each loaded byte enough times. The whole history of GEMM
kernels, Hopper included, is about getting reuse while keeping the math units
busy.

## Exercises

1. **Naive (given).** Work out which load is coalesced. With row-major B
   stored as `N×K`, neighbouring threads (neighbouring `col`) read addresses K
   halves apart. Confirm it with `make modal-ncu L=00_gemm_baselines/gemm KERNEL=naive`.
2. **Shared-memory tiling.** Each element brought into smem is reused TILE
   times. Kernels 2 and 2b differ only in padding: profile both and compare
   the shared-memory bank conflict counts.
3. **Register tiling.** Each value read from smem into a register is reused
   TM or TN times. This is the structure every later kernel keeps:
   global → smem → registers → math. On Hopper, TMA does the first arrow and
   WGMMA reads straight from smem, so the second arrow mostly disappears.

## Questions to answer before Lesson 01

- In kernel 3, how many FLOPs do you do per byte loaded from global memory?
  Per byte loaded from smem? Write both as formulas in BM, BN, BK, TM, TN.
- `make L=00_gemm_baselines/gemm` prints `ptxas info` lines. How many registers does kernel 3 use? What
  happens to occupancy if you double TM and TN?
- On the A100, cuBLAS gets about 240 TFLOP/s at 4096³. How far does fp32 FMA
  (kernel 3) get? (fp32 FMA peaks at 19.5 TFLOP/s on an A100.) The gap between your kernel and cuBLAS will be
  15–40×. That gap is tensor cores, and closing it is Lessons 01–09.
