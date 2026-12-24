# Make Rust BLAS competitive with OpenBLAS

The M4 results point to four first changes. Route checked GEMV calls to the right
kernel, route unit-stride vectors back to SIMD, eliminate the complex transpose
packing cliff, and reuse fast GEMM for structured Level 3. Keep the large Metal
win. It does not fix narrow FP32 GEMM, where OpenBLAS was faster than every Rust
backend we tried.

## Baseline on this machine

December 11, 2026. MacBook Air Mac16,12, Apple M4 with 4 performance and 6
efficiency CPU cores, a 10-core integrated Metal GPU and 16 GB unified memory,
on AC. macOS 27.2.1, Rust 1.100.0 and BLAS Rust `d0645d5`. The page size was
16 KiB. A previous capture on this host reported 128-byte CPU cache lines, P-core
128 KiB L1D and 16 MiB shared P-cluster L2, and E-core 64 KiB L1D and 4 MiB
shared E-cluster L2. OpenBLAS was vendored `93a2969ea`, self-reporting
`0.3.34.dev VORTEXM4 NO_AFFINITY MAX_THREADS=10`, and set to one worker for the
fresh suite. Both libraries can use SME on this device. A worker limit is not
an observed active-core count.

Stock benches ran sequentially. In their measured grid, with ±5% classed as
close, **contiguous Level 1** went 134 wins / 134 close / 40 losses across 308
vector fixtures, excluding the scalar rotation and sustained rows. **Level 2**
went 11 / 4 / 21 across 36. **Portable Level 3** went 2 / 0 / 82 across 84. These
are descriptive counts from one stock sweep, not significance tests. At 256²,
for example, OpenBLAS was 14.4× faster for DSYRK, 13.3× for ZHERK, 7.9× for
DSYMM, 7.3× for ZHEMM and 5.1× for right DTRSM. These are actionable gaps, even
allowing for differences in the fixture and the timed RHS copy.

The focused rows below are geometric means of two run medians with opposite
initial backend orders, not confidence intervals. The [raw results](benchmark-results/apple-m4-d0645d5/README.md)
include the separate orders, timings, and backend labels. GEMM dimensions are
M×N×K.

| Case | Rust latency | OpenBLAS latency | What it says |
| --- | ---: | ---: | --- |
| FP64 dot, 4096, inc=1 | 0.392 µs slice / 2.678 µs strided | 0.794 µs | Same data, 6.8× penalty for Rust view dispatch. |
| FP64 dot, 4096, inc=2047 / 2048 / 2049 | 16.4 / 24.5 / 15.3 µs | 16.7 / 24.4 / 16.3 µs | Exact page stride penalizes both. Nearby strides do comparable page work at different offsets. |
| FP64 GEMV N, 1024², hot | 93.4 µs portable | 25.2 µs | Unlike T, this is not covered by the Rust native GEMV API. |
| FP64 GEMV T, 1024², hot | 94.8 µs portable / 10.6 µs SME2 | 13.3 µs | Portable loses 7.1×. Rust SME2 wins 1.25×. |
| Same T, 8 rotating matrices | 205.3 µs portable / 123.4 µs SME2 | 124.5 µs | Native lead goes away when rotating 64 MiB of A. |
| Same T, lda=2047 / 2048 / 2049 | 23.2 / 64.8 / 21.0 µs SME2 | 25.2 / 66.9 / 24.0 µs | Page-sized row stride creates a shared locality penalty. |
| Complex64 GEMM TT, 512³ → 513³ | 28.5 → 70.4 ms portable | 2.82 → 3.14 ms | Rust NN stayed in the 28.5–30.3 ms range. This is a dispatch cliff, not a 1-column compute increase. |
| FP64 GEMM TT, 512² output, scaled and padded, K=64 / 512 | 133 / 638 µs SME2 | 112 / 626 µs | The current epilogue is almost at parity at K=512. Tune shallow K next. |
| FP64 GEMM NN, 6144×1024×4096, ldb=1024 / 1032 | 172 / 175 ms SME2 | 116 / 115 ms | Padding alone no longer reliably helps the current implementation. |
| FP32 GEMM NN, 4096³ | 90.0 ms SME / 53.2 ms automatic Metal | 88.0 ms | Actual GPU, 1.65× faster end-to-end. Preserve this route. |
| FP32 GEMM NN, 2048×16×2048 | 1.25 ms SME / 0.90 ms raw Metal | 0.276 ms | Kernel/shape policy issue. GPU offload would still be 3.3× slower. |
| FP32 GEMM NN, 128×4096×2048 | 1.90 ms raw Metal / 1.09 ms prepared | 1.78 ms | Repeated B changes the winner. Preparation costs about 2 ms extra. |

At 2048³ automatic Metal was 10.30 ms vs 10.68 ms for OpenBLAS, too close for a
claim on these runs. The 128×4096×2048 public automatic Metal path was more
variable than raw or prepared. The prepared benchmark calls the raw native
prepared route. It is not yet a measurement of the public prepared policy
including fallback. GPU timings include synchronous host staging and returning
the output. They do not imply cache hit rates or device-resident performance.

In the separate large GEMM scheduler sweep, at a matched limit of four
workers, FP32 4096³ took 83.4 ms with Rust's chosen SME route versus 87.4 ms
with OpenBLAS. Forcing row-split parallel SME took 119 ms, so do not replace
the scheduler with unconditional row splits. FP64 4096³ still took 442 ms
versus 325 ms at the same limit. The tall FP64 6144×1024×4096 case improved
from 175 to 160 ms going from one to four, but OpenBLAS was about 118–120 ms.
These are worker limits and the order-pair results are not confidence bounds.

## What the hardware profiles show

These are separate Instruments CPU Counters runs, not the timing runs. The
[counter summary](benchmark-results/apple-m4-d0645d5/pmu.csv) aggregates
the steady window of each attached process on P-cores. Per-call values are
estimates based on sampled running time and the traced loop's mean call time.
L1D-load misses and refills are distinct hardware events. SME streaming and
ordinary loads can feed those events differently, so do not compare either
event as bytes of traffic across modes.

- **Page-strided dot.** For inc=2047→2048, L1D load misses went from about
  194 to 361 per 1,000 instructions and P-core IPC fell from 0.76 to 0.49.
  Estimated hardware page walks were about 8.0k versus 8.3k per call, and
  walks per 1,000 instructions were effectively unchanged. Page strides do
  put pressure on translation, but the extra penalty at exactly 16 KiB is
  more consistent with cache/load locality than with extra walks alone.
  Check base offsets and same-stride read controls before tuning around it.
- **Cache-hot transpose GEMV.** The portable profile spent ~99.8% of
  sampled P-core running time in `gemv_transposed_f64`, at ~1.61M
  estimated instructions/call versus ~90k Rust SME2 and ~92k OpenBLAS.
  `gvn_sme2` dominated the vendor stacks. The Rust native route was asserted
  by the executable even though the leaf addresses did not symbolize.
  Both native kernels had more first-level dTLB misses than portable in
  this fixture, while estimated data walks were below one per call.
  Native times converge when rotating larger buffers. That supports
  prioritizing dispatch and instruction cost on cache-resident workloads.
- **Complex transpose GEMM.** At 512³ the packed `gemm_c64` leaf accounts for
  ~97% of sampled P-core running time. At 513³ the hot leaves move to the
  generic `gemm_checked` path and its inlined scalar complex adds. Estimated
  instructions go from 0.64B to 1.16B per call while estimated L1D refills
  fall from ~3.3M to ~3.1M. Packing eligibility is the first fix, even
  though the fallback also raises the count of sampled data walks.
- **Tall native FP64 GEMM.** For 6144×1024×4096 at ldb=1024, the Rust path
  estimated 958M instructions and 97k data walks per call, versus 647M and
  32k in OpenBLAS. At ldb=1032 Rust used fewer instructions (822M), but
  estimated walks increased to 142k and P-core IPC fell from 1.24 to 0.83.
  The two untraced Rust timings were close. Packing changes instruction
  work and translation in different directions. Isolate and share the
  packed B work before changing the default stride heuristic.
- **Metal 2048³.** A separate Metal System Trace found 860 active compute
  intervals across 563 command buffers, with a 5.77 ms median interval.
  Some buffers span more than one interval. This confirms GPU compute activity
  without attributing the rest of the end-to-end time to a specific GPU stall
  or cache level. [GPU interval summary](benchmark-results/apple-m4-d0645d5/gpu-intervals.csv)

## Implementation order

### 1. Close view-dispatch and fallback cliffs

**Started.** Unit-stride Level 1 routing is implemented. On the follow-up M4
probe, 4096-element FP64 dot dropped from 2.60 µs to 0.354 µs, matching the
slice path. The true-stride specialization work and complex GEMM packing
cliff are still open. [Follow-up measurements](benchmark-results/apple-m4-d0645d5/unit-stride/README.md)

- **Level 1, `src/strided.rs`, `real.rs`, `complex.rs`, `rotation.rs`, `vector.rs`.**
  Add private unit-stride views and forward +1 operations to the existing slice
  kernels, including copy. Specialize same-direction reversed elementwise
  operations where logical order is irrelevant. Keep first-tie IAMAX and
  first-nonfinite norm semantics. For true strides, hoist direction dispatch
  and benchmark scalar unroll versus fixed ±2/±4 kernels. Do not add
  heap allocation to the strided API. Acceptance is at most 1.10× the slice
  time for the same positive unit-stride dot and no worthwhile regression on
  true strides.
- **Complex GEMM, `src/backend/portable/gemm.rs::transpose_complex` and `src/level3.rs::gemm_checked`.**
  Replace the 4 MiB per-operand full-transpose staging cutoff with
  panel-local transpose/conjugation. Keep scratch bounded independent of
  matrix size and amortize it with a workspace where available. Preserve
  product-before-sum arithmetic, the complete K sum before alpha, exact
  beta-zero no-read semantics, and padded fringes. Target less than a 10%
  step at Complex64 512→513 and Complex32 724→725, no NN regression, and add
  adjoint and mixed-op boundaries. Increasing the cutoff simply moves the
  cliff. The old two-row and whole-operand 1m experiments did not justify
  adopting those paths. Try fused/panel-local 1m versus a direct
  interleaved complex kernel only after the safe fix. [BLIS 1m](https://www.cs.utexas.edu/~flame/pubs/blis6_sisc_rev1.pdf)
- **Reduction follow-up, `src/backend/portable/simd.rs`.** Profile hot Complex64 DOTU/DOTC,
  c/z IAMAX and short real ASUM before widening the effort. Look for LD2,
  FMLA/FMLS and multiple accumulators as used by the vendored
  `KERNEL.NEOVERSEN1` Level 1 paths inherited on M4. For FP32 self-DOTC and
  cancellation cases measure the existing reread and try single-pass
  per-product accumulation. For NRM2, which is often already competitive,
  compare robust scaled fallbacks with a three-accumulator design or a
  vectorized common path. Add mixed extremes, subnormals and nonfinite
  tests, including a termination check for modified Givens before optimizing
  it. Consider pooled Level 1 splits only when sustained bandwidth or
  independent-call throughput will actually improve. [Reference LAPACK safe norm](https://netlib.org/lapack/explore-html/d1/d2a/group__nrm2_gab5393665c8f0e7d5de9bd1dd2ff0d9d0.html)

### 2. Make real GEMV and real GEMM reach fast kernels

- **GEMV, `src/backend/portable/gemv.rs`, `src/matrix.rs`, `src/level2.rs`,
  `src/ops.rs`, `backends/sme/gemv.c`.** The opt-in SME2 API now handles
  non-transposed FP64 with a no-pack row dot kernel. The existing transpose
  kernel and ordinary portable API are unchanged. See the
  [non-transposed follow-up](benchmark-results/apple-m4-gemv-n/README.md).
  Next, improve the portable 4/8-row dot baseline and add FP32 N/T. Compare
  to the two orientations in the vendored
  `gemv_t_sme2.c` and `gemv_n_sme2.c`. CBLAS row-major swaps its interpretation
  of M/N and N/T. AArch64 vector `wide::mul_add` at the pinned version is not
  an automatic FMA fix. Use fixed-size safe scalar `mul_add` or an audited
  native kernel, then check emitted code for FMLA and spills. Hook feature-enabled
  automatic dispatch up once eligibility and fallback are deterministic.
  Route unit-stride `gemv_strided` through `gemv_checked`. Measure a bounded
  strided gather/scatter tile or explicit reused workspace before adding it.
  Keep the allocation-free API allocation-free. Do not pack all of A for
  one GEMV. For multiple RHS, compare batching into GEMM. [BLIS fused Level 2 kernels](https://www.cs.utexas.edu/~flame/pubs/BLISTOMSrev2.pdf#page=12)
- **FP32 GEMM, `src/matrix.rs::workspace_gemm_checked`,
  `src/backend/sme.rs::try_f32`, `backends/sme/kernel.c`.** The current
  quick native route is dense NN overwrite. Extend it to strided, transposed
  and scaled calls using reusable panel packing and separate beta-zero,
  beta-one and generic epilogues. Select a direct small NEON kernel and a
  one/two-ZA strip for thin output by measured work and packing cost, not
  a single M×N×K cutoff. Include N=1/M=1 GEMV routing only when semantics
  match. Guard the current 4096³ path. Test skinny axis rotations, odd
  post-tile sizes, 384 padded and accumulating, and 8³–64³. Read the vendor's
  small-kernel eligibility and `sme2_gemm_impl.h`. Fused first-use packing is
  worth testing after a conventional small kernel and bounded pack baseline.
  [OpenBLAS VORTEXM4](https://github.com/OpenMathLib/OpenBLAS/blob/93a2969ea669278b463ce8c73e501ca804ed9f56/kernel/arm64/KERNEL.VORTEXM4) · [GEMMFIP](https://arxiv.org/abs/2302.08417)
- **FP64 GEMM, `backends/sme/gemm_f64.c` and `src/workspace{,/apple}.rs`.**
  Keep the recent split epilogue. Compare reusable packed B across M slabs,
  then bounded K blocking with a final tile epilogue against current
  `f64_slab_rows`. Split pack, streaming transitions, outer products and
  C update in the trace. For 6144×1024×4096, change only ldb between
  1024/1027/1032 and compare forced-direct and forced-packed. Use 4096³,
  K at tile−1/tile/tile+1, 512² at K=64 scaled, and odd fringes as controls.
  Previous profiles saw about 22–24% of running samples in B preparation on
  large dense shapes. Some padding reduces walks without saving time.
  Do not tune off TLB misses alone or add another full-operand scratch slab.
  [Goto and van de Geijn on packing and TLB reach](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf) · [SME working-set study](https://arxiv.org/html/2512.21473v1#S4.SS2)

### 3. Reuse the fast kernels for structured operations

- **Level 3, `src/level3.rs::rank_update`, `structured_product`,
  `triangular_left_blocked`.** Route off-diagonal SYRK/SYR2K/HERK/HER2K tiles
  through the tuned GEMM path, use a masked diagonal leaf, and keep a direct
  small-K path. Apply beta once. Pack reflected/conjugated panels for
  SYMM/HEMM instead of full expansion or a scalar fallback. Block right
  TRSM/TRMM and use native GEMM for rectangular updates when requested.
  Extend left and right to transpose/adjoint and other types, then try a
  fused solve-update microkernel. Preserve the no-write singularity prescan,
  no reads of the unit diagonal or unstored triangle, and real Hermitian
  diagonals. Compare `vendor/openblas/driver/level3/trsm_R.c`,
  `level3_syrk.c`, `symm_k.c` and
  `vendor/blis/frame/3/trsm/bli_trsm_ll_ker_var2.c`.
  [BLIS kernel reuse](https://github.com/flame/blis/blob/master/docs/KernelsHowTo.md)
- **Level 2, `src/level2.rs`.** Separate dense/band/packed dispatch before the
  hot loop. Make logical contiguous rows and offsets explicit in `Stored`
  and `Update`. Advance packed offsets incrementally, use row DOT/AXPY
  and fused AXPY2 for rank-2, and change compact triangular T/H from
  cross-row gathering to dependency-ordered row updates. Try diagonal blocks
  of 16/32/64 with rectangular GEMV for larger dense triangular cases.
  Keep winning small and narrow-band paths. Connect complex HEMV to fused
  dot/update only after fresh timing. Compare
  `vendor/openblas/driver/level2/{trsv_L,tpsv_U,gbmv_k,spr2_k}.c` and
  `vendor/reference-lapack/BLAS/SRC` for traversal and semantics.
- **Threading, `src/workspace.rs::RowPlan` and native workspaces.** Use
  private M/N tiles and shared read-only packed B for wide/short products
  before split-K. Test 1/2/4/effective physical-core limits, P/E behavior,
  long sustained loads and concurrent clients sharing a process. Report
  vendor default separately. OpenBLAS is allowed to choose serial on small
  cases. Test actual workers rather than assuming the cap is reached.
  Keep reductions deterministic where required.
  [BLIS multithreaded GEMM](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf)

### 4. Keep Metal and portability as separate goals

- **Metal, `src/backend/metal.rs::worth_offloading`, `backends/metal/gemm.m`.**
  Keep dense automatic offload where it is decisively faster. Retune
  crossover after native shape/layout work, with a held-out ≥10–15% advantage
  over the best compatible Rust CPU route and no p95 regression. Measure
  fresh-process device/pipeline setup, warmed buffers, mixed shape and
  alpha/beta, padded outputs, and public prepared-RHS at 1/2/4/8/32 reuses
  inclusive of snapshot time. Add a separate owned, device-resident batched
  API experiment if users can reuse GPU buffers. Do not turn borrowed slices
  into asynchronous device buffers. This repo's Metal backend is FP32 only.
  GPU execution and host wait overlap. A host eviction buffer does not flush
  GPU caches. [Apple MPS matrix multiply](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) · [Apple GPU timestamps](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
- **Portable reach.** Keep the no-feature, safe Rust build as a separately
  reported tier. At 512³ FP32 it is roughly 25× behind an SME-capable
  OpenBLAS, so it cannot stand in for an optimized-policy claim. Keep
  the safe frontend and put runtime NEON/SME, x86 AVX2+FMA, and optional
  AVX-512/SVE tuning behind audited, separately built backends. Reserve
  `target-cpu=native` for a reported research configuration. Benchmark
  pre-SME Apple or force fallback, a physical non-SME Linux Arm host,
  and both AMD and Intel x86-64. Use real OpenBLAS target recognition,
  one socket before scaling to NUMA, and dedicate machines for performance
  gates. Current x86 hosted CI is sufficient for smoke tests, not a timing
  promise. [OpenBLAS runtime variables](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) · [Eigen M4 comparison and fixture ideas](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/)

## Define and enforce parity

1. Freeze a primary mix and a wider audit grid before tuning thresholds. Cover
   FP32, FP64 and both complex types across all implemented arithmetic families.
   Cover tiny 0/1/2/4/8/16/32 calls, microtile boundaries, primes, hot L1/L2,
   rotating/DRAM-scale, rectangular and shallow/deep K, large square, padded
   and misaligned views, positive/negative increments, transpose and adjoint,
   and alpha/beta zero/one/general. Add triangular side/uplo/diag, compact
   band widths and rank K, prepared inputs, and one- and multi-worker modes.
   Prioritize dot/AXPY/norm/IAMAX, dense GEMV, real/complex GEMM, TRSM/TRMM and
   rank updates. Report application-shaped batches and checked public entry
   points, not just inner kernels.
2. Fix benchmark fixtures before they become gates. Hide scalar rotation
   inputs from constant folding, use nontrivial ROTM, reset modifying vectors
   and triangular RHS outside operation-only timing, time real copy+call
   separately, and avoid accidentally scaling into subnormals. Negative
   increments not implemented by a vendor routine are N/A, not a performance
   win or loss. Confirm outputs and actual backend before measuring.
3. Use paired AB/BA batches across at least three fresh processes, randomized
   case order with a fixed seed, and enough batches to estimate uncertainty
   across process/run blocks. For tiny calls, amortize the timer. For p95 on
   Metal and threaded calls, keep individual-call latencies. Log thermal
   state, toolchain, CPU target, libraries, worker counts and scratch.
   Distinguish hot, rotating, and sustained tests. Run one hardware test at a
   time and capture traces in separate runs. Compare useful GB/s against
   same-stride read/copy and STREAM controls, not against a marketing
   bandwidth number. [Kalibera and Jones on rigorous benchmarking](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf) · [Roofline](https://escholarship.org/uc/item/5tz795vq)
4. Keep portable, optimized synchronous CPU, Metal host-resident, prepared,
   and any future device-resident results separate. For an optimized M4
   release require family geometric mean Rust/OpenBLAS ≤1.00 and an upper
   paired 95% confidence limit ≤1.10 on named priority cases. In broader
   coverage require at least 95% ≤1.15 and no unexplained case >1.25.
   Report the complete miss list. Protect previous winners and check for
   >5% regressions in both orders. Treat uncertain cases as inconclusive.
5. Run Reference-LAPACK and cross-backend differential tests alongside new
   kernels. Include NaN sentinel padding, alpha-zero no-input reads,
   beta-zero no-output reads, zero-size distinctions, complex cancellation,
   overflow/subnormals, singularity before mutation, negative increments,
   nonfinite tie/order behavior, and red zones. Require actual native route
   for coverage on capable hardware and visible portable fallback otherwise.

[Reproduce the focused probes and profiles](experiments/performance/README.md).
