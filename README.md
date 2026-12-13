# FlashAttention-3 from scratch

A hands-on path from "how does a Hopper GPU do an asynchronous matmul?" to a
working FlashAttention-3 forward kernel, written twice: once in raw CUDA
(PTX inline asm, no CUTLASS) and once in CuTe DSL (Python).

Every lesson is a single `.cu` (or `.py`) file with a lesson README, a
correctness check against a reference, and a benchmark against cuBLAS /
a known implementation. You write the kernel; the harness tells you whether
it is right and how fast it is.

## Hardware

Nothing runs on the local machine (a GTX 1650). Locally we only **compile**:
`nvcc` builds every lesson for its target arch, which catches errors and lets
you read PTX/SASS and ptxas register counts. Every run happens on Modal.

| Lessons | Modal GPU | Arch | Why |
|---|---|---|---|
| 00–02, 10–11 | A100 | `sm_80` (Ampere) | Synchronous tensor cores (`mma.sync`, `ldmatrix`) and `cp.async` |
| 03–09, 12–18 | H100 | `sm_90a` (Hopper) | TMA, mbarrier, WGMMA, clusters, `setmaxnreg` exist only here |

Each lesson's `.cu` declares its GPU on a `// target: A100` or
`// target: H100` line near the top; the Makefile and the Modal runner both
read it. `sm_90a` (note the `a`) is required for WGMMA and `setmaxnreg`;
plain `sm_90` will refuse to compile them.

```bash
make                                  # compile-check every lesson for its target
make L=00_gemm_baselines/gemm         # compile-check one lesson
make sass L=00_gemm_baselines/gemm    # read its SASS
```

## Running on Modal

`tools/` ships a lesson to its Modal GPU, builds it there, runs it, and can
profile it with Nsight Compute. The Modal image and the ncu parsing are ported
from the optimization-agent repo. One-time setup (Modal credentials come from
`~/.modal.toml`):

```bash
python3 -m venv .venv && .venv/bin/pip install modal
```

```bash
make modal     L=00_gemm_baselines/gemm ARGS=4096
make modal-ncu L=00_gemm_baselines/gemm ARGS=4096 KERNEL=regtile
.venv/bin/python -m tools.gpu ncu --kernel regtile --section "Memory Workload" --full
```

`make modal` compile-checks locally first, so a typo fails in seconds instead
of after a container starts. `GPU=H100` overrides the lesson's target (for
example, to see how an Ampere kernel does on Hopper).

Each run saves `build.log` (with ptxas register/smem counts), `run.log`,
`ncu.ncu-rep` (open it in the Nsight Compute GUI), `ncu_raw.csv`,
`ncu_details.txt` and `summary.json` under `runs/<lesson>/<timestamp>/`.
Under ncu, the harness profiles exactly one launch of each kernel that passed
its correctness check (`HARNESS_NCU=1` plus an NVTX range named `profile`).
ncu cannot lock clocks on Modal, so its durations are only relative: the
timings to trust are in `run.log`.

## Roadmap

Status: ✅ written · 🚧 next · ⬜ planned

### Part 0 — Ground truth

| # | Lesson | Key ideas | Runs on |
|---|---|---|---|
| 00 | ✅ [GEMM baselines](lessons/00_gemm_baselines) | Test harness, cuBLAS reference, naive → smem-tiled → register-tiled GEMM, roofline, measuring TFLOP/s | A100 |
| 01 | ✅ [Tensor cores, the synchronous way](lessons/01_tensor_cores) | `mma.sync.m16n8k16`, fragment layouts, `ldmatrix`, smem bank conflicts, XOR swizzle | A100 |
| 02 | 🚧 Ampere async copies | `cp.async`, commit/wait groups, multi-stage software pipelining | A100 |

Why start here: every Hopper idea is a fix for a bottleneck you can only feel
after writing the older version. Lesson 02 is the first "asynchronous matmul";
the rest of Part 1 makes it fully async.

### Part 1 — Asynchronous matmul on Hopper

| # | Lesson | Key ideas |
|---|---|---|
| 03 | ⬜ TMA loads | `CUtensorMap` / `cuTensorMapEncodeTiled`, `cp.async.bulk.tensor`, one thread issues a whole tile |
| 04 | ⬜ mbarrier | `mbarrier.init`, `arrive.expect_tx`, `try_wait.parity`, phase bits, transaction counts |
| 05 | ⬜ Swizzled shared memory | 32/64/128B swizzle modes, why TMA and WGMMA must agree on them |
| 06 | ⬜ WGMMA | Warpgroups, smem matrix descriptors, `wgmma.fence` / `commit_group` / `wait_group`, register accumulators, `m64nNk16` |
| 07 | ⬜ Pipelined TMA + WGMMA | Ring buffer of stages, full/empty barriers, keeping WGMMAs in flight |
| 08 | ⬜ Warp specialization | Producer warpgroup vs consumer warpgroups, `setmaxnreg`, ping-pong vs cooperative |
| 09 | ⬜ Clusters, multicast, persistence | Thread block clusters, TMA multicast, distributed smem, persistent tile scheduler, TMA store epilogue. Target: ≥ 80% of cuBLAS |

### Part 2 — Attention in CUDA

| # | Lesson | Key ideas | Runs on |
|---|---|---|---|
| 10 | ⬜ Attention math | Naive attention, numerically safe softmax, online softmax, the FA1/FA2 recurrence, log-sum-exp | A100 |
| 11 | ⬜ FlashAttention-2 | Tiled Q·Kᵀ → softmax → P·V with `mma.sync`, keeping P in registers, causal masking | A100 |
| 12 | ⬜ FA3 forward, part 1 | TMA for Q/K/V, WGMMA for S = QKᵀ (smem×smem) and O = PV (registers×smem), producer/consumer split | H100 |
| 13 | ⬜ FA3 forward, part 2 | Inter-warpgroup ping-pong (softmax of one WG hides GEMMs of the other), intra-warpgroup overlap of softmax with the next QKᵀ, causal + varlen | H100 |
| 14 | ⬜ Stretch: FP8 and the backward pass | FP8 WGMMA, in-register transposes, dQ/dK/dV kernels | H100 |

### Part 3 — CuTe and CuTe DSL

| # | Lesson | Key ideas |
|---|---|---|
| 15 | ⬜ CuTe layout algebra | Shape/stride, composition, complement, `logical_divide`, `zipped_divide`, `local_partition` — the vocabulary CuTe DSL is written in |
| 16 | ⬜ CuTe DSL basics | `nvidia-cutlass-dsl`, `@cute.jit` / `@cute.kernel`, tensors, TV-layouts, copy atoms, an elementwise kernel |
| 17 | ⬜ Hopper GEMM in CuTe DSL | TMA atoms, `MmaAtom` for WGMMA, `PipelineTmaAsync`, rebuilding lesson 09 in ~200 lines |
| 18 | ⬜ FA3 in CuTe DSL | Lesson 13 again, compared against the official `flash_attn/cute` implementation |

## Conventions

- Matmul is **C = A · Bᵀ**, everything row-major: A is `M×K`, B is `N×K`, C is
  `M×N`. Both operands are K-major, which is the layout WGMMA wants and the
  layout of Q·Kᵀ in attention.
- GEMM inputs are `half` (fp16); the attention lessons add bf16.
- Accumulation is always fp32.

## Reading list

Read alongside the matching part, not up front.

- Part 0: Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*
- Part 1: PTX ISA guide, sections on `cp.async.bulk.tensor`, `mbarrier` and `wgmma`; CUDA Programming Guide, *Tensor Memory Accelerator*; Pranjal Shankhdhar, *Outperforming cuBLAS on H100: a Worklog*
- Part 2: Dao et al., *FlashAttention* (2022), *FlashAttention-2* (2023), Shah et al., *FlashAttention-3* (2024)
- Part 3: CUTLASS docs, `media/docs/cute/` (layout algebra) and the CuTe DSL docs and `examples/python/CuTeDSL/hopper/` in the CUTLASS repo; `flash_attn/cute/` in the flash-attention repo
