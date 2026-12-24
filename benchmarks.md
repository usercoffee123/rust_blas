# Rust BLAS benchmark report

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](experiments/performance/blas-comparison.md) is the current benchmark.

**December 12, 2026 · Apple M4 · Rust BLAS versus OpenBLAS**

Rust covers the classic Netlib BLAS Level 1, 2, and 3 operation families. The
completed four-backend suite generally favored Rust on Level 1 and OpenBLAS
on Levels 2 and 3. The optimization work closed the measured FP32
`2048×16×2048` GEMM gap, brought `512³` with both inputs transposed to within
9.5% of OpenBLAS, and reduced the wide `128×4096×2048` gap. Metal won the
largest FP32 square case at **56.10 ms versus 87.84 ms** in the one-hour run.
The suite also exposed an FP32 norm accuracy issue on vectors with 8,388,608
elements.

## Coverage and correctness

| Level | Classic operation coverage | Additional routines present in the vendored Reference-LAPACK list |
|---|---|---|
| 1 | Vector operations, mixed-precision dot products, rotations, and strided copy | `AXPBY` and standalone `SCABS1` / `DCABS1` helpers |
| 2 | All 25 classic families, including banded and packed layouts | `SKEWSYMV`, `SKEWSYR2` |
| 3 | All nine classic families, including general, symmetric, Hermitian, and triangular matrix operations | `GEMMTR`, `SKEWSYMM`, `SKEWSYR2K` |

The crate exposes a Rust API with row-major matrix views. CBLAS and
Fortran callers need an adapter. Of the Level 2 functions, `GEMV` exposes
signed vector strides directly. [Classic Netlib routine table](https://www.netlib.org/lapack/lug/node145.html) · [Vendored BLAS list](vendor/reference-lapack/BLAS/SRC/CMakeLists.txt) · [Rust Level 2 implementation](src/level2.rs) · [Rust Level 3 implementation](src/level3.rs)

- The original `cargo test --offline --release --features reference-blas`
  passed **82 tests**, including the in-tree Reference-LAPACK comparisons.
- The **12 existing CBLAS output-comparison tests** were rebuilt against the
  vendored OpenBLAS dylib and all passed. They exercise all four scalar
  types in Level 1 and selected matrix cases, including signed-stride GEMV,
  padded GEMM, banded and packed matrix-vector products, triangular operations,
  and rank updates. The result describes the fixtures in those tests.
  [Level 1 tests](tests/reference_level1.rs) · [Matrix tests](tests/reference_matrix.rs) · [Level 2 tests](tests/level2.rs) · [Level 3 tests](tests/level3.rs)
- After the GEMM changes, **116 release tests** passed with SME, SME2,
  Metal, threading, and Reference-LAPACK enabled. The hardware-required
  run used `BLAS_REQUIRE_SME=1 BLAS_REQUIRE_SME2=1 BLAS_REQUIRE_METAL=1`.
  The default release suite passed **70 tests** after adding the tiered
  benchmark. [Hardware test log](target/sgemm-gap.imNjdKxp/final-tests.log)

## Benchmark design and environment

The presentation design uses AXPY, GEMV, and GEMM as representatives of
the three levels, with reductions and structured routines to expose gaps
outside dense GEMM. The workload varies vector stride, precision, operand
reuse, matrix layout, and which of M, N, and K is short. Four research
agents reviewed the workload mix, timing and validation, CPU fairness, and
Metal measurement. [BLASBench](https://icl.utk.edu/users/mucci/latest/pubs/blasbench.pdf) · [Netlib timing guide](https://netlib.org/lapack/lawn81/node29.html) · [BLIS methodology](https://github.com/flame/blis/blob/master/docs/Performance.md) · [Eigen's Apple M4 comparison](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/)

The full runs used an arm64 Apple M4, Darwin 27.2.0, Rust 1.100.0, and
vendored OpenBLAS `93a2969ea`. OpenBLAS reported `0.3.34.dev VORTEXM4`
and accepted a one-worker limit. Rust used the same CPU worker limit.
The full suite used GEMM commit `b3b58df` and the new harness from the
working tree. The seed was `20261212`. [Run metadata](target/blas-compare-full.uqtefnZG/large/run.txt) · [OpenBLAS binary SHA-256](target/blas-compare-full.uqtefnZG/openblas-sha256.txt)

The four arms time public calls with matched operands, coefficients, and
storage. They report the backend that ran, including CPU fallbacks in
the SME-enabled and Metal columns. All arms use the same timed reset copy
on destructive fixtures marked `-reset`. Metal times include host
staging, submission, synchronization, and returning C to host memory.
Prepared-B cases report steady-state latency and preparation separately.
The benchmark checks outputs against OpenBLAS before timing and withholds
a latency and speedup from invalid arms. [Harness](benches/blas_compare/main.rs) · [Workload inventory](benches/blas_compare/cases.rs) · [Reproduction guide](experiments/performance/blas-comparison.md) · [Apple GPU timing guidance](https://developer.apple.com/documentation/Metal/performing-calculations-on-a-gpu)

Short calls are batched. The runner shuffles cases, rotates backend order,
and reports medians and observed spread. Speedups are medians of paired
within-round latency ratios. The full runs gave each tier one process.
The spread captures within-run variation and the nested tiers share
fixtures and a seed. Independent launches would provide uncertainty
estimates across processes. [Google Benchmark timing guidance](https://github.com/google/benchmark/blob/main/docs/user_guide.md#timing-and-repetition-control) · [Kalibera and Jones](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf)

## Initial CPU pilot

The FP64 pilot used Rust `5ef25bd`, four fresh processes per case, and a
one-worker limit. The table uses medians of process medians. The
`DGEMM` portable run was added to a temporary copy of the probe, with its
output checked against OpenBLAS before timing. [Pilot source and setup](experiments/performance/README.md)

| FP64 case | Portable Rust (µs) | Rust + SME2 (µs) | OpenBLAS (µs) |
|---|---:|---:|---:|
| DDOT, 4,096 contiguous elements | 0.340 | Same portable path | 0.577 |
| DGEMV, transposed `1024²`, one reused matrix | 90.4 | 10.6 | 13.7 |
| Same DGEMV, eight rotating matrices | 204.9 | 121.1 | 122.5 |
| DGEMM, padded `512³`, both inputs transposed | 6,449.8 | 585.9 | 572.7 |

The OpenBLAS DDOT process medians ranged from 0.573 to 0.789 µs. On the
transposed GEMV fixture, the SME2 latency advantage over OpenBLAS was
about 23% with one reused matrix and about 1% with eight rotating matrices.

## Initial Metal sweep

The Metal backend accelerates FP32 GEMM, so the GPU comparison used
matching FP32 fixtures in every column. The numbers below combine the
warmed forward- and reverse-order medians. Every output passed the
harness's OpenBLAS comparison. Metal auto reports the actual route in
parentheses. [Raw forward run](target/metal-comparison.7Dj0ap0M/forward.csv) · [Raw reverse run](target/metal-comparison.7Dj0ap0M/reverse.csv) · [Combined CSV](target/metal-comparison.7Dj0ap0M/summary.csv)

| FP32 GEMM M×N×K | Portable Rust (ms) | SME preferred (ms) | OpenBLAS (ms) | Metal auto (ms) | Forced GPU (ms) | GPU with prepared B (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `512³`, both inputs transposed | 3.807 | 3.817 (portable) | 0.155 | 0.424 (GPU) | 0.568 | 0.627 |
| `1024³` | 29.739 | 1.427 | 1.194 | 1.420 (SME) | 1.727 | 1.636 |
| `2048³` | 238.012 | 12.001 | 10.643 | 7.653 (GPU) | 7.746 | 7.270 |
| `4096³` | 1,913.018 | 88.139 | 89.476 | 53.600 (GPU) | 53.849 | 53.785 |
| `2048×16×2048` | 7.044 | 1.255 | 0.278 | 1.277 (SME) | 0.927 | 0.979 |
| `128×4096×2048` | 35.713 | 4.941 | 1.830 | 2.031 (GPU) | 2.043 | 1.298 |

Automatic Metal was **1.39× faster** than OpenBLAS at `2048³` and
**1.67× faster** at `4096³`. OpenBLAS was **3.34× faster** than forced
Metal for the narrow `2048×16×2048` fixture. The wide prepared-B result
took 2.09 ms to prepare B and 1.30 ms per subsequent call. For `512³` TT,
the prepared GPU result varied from 0.386 to 0.867 ms between the sweeps.

## FP32 GEMM optimization pass

Four agents investigated the OpenBLAS wins. Rust and vendored OpenBLAS
source inspection was combined with serial measurements and Apple
Instruments CPU counters. The changes were committed and pushed as
[`b3b58df`, Optimize Apple M4 FP32 GEMM paths](https://github.com/usercoffee123/rust_blas/commit/b3b58df992f5418d6fea354383bc09d1e34f6484)
on `origin/optimize/m4-fp32-gemm`. [Committed benchmark evidence](benchmark-results/apple-m4-sgemm-sme/README.md) · [Full timing comparison](benchmark-results/apple-m4-sgemm-sme/comparison.csv) · [CPU counters](benchmark-results/apple-m4-sgemm-sme/pmu.csv)

| FP32 GEMM | Portable Rust after (ms) | SME preferred before (ms) | SME preferred after (ms) | OpenBLAS (ms) | Rust SME result |
|---|---:|---:|---:|---:|---|
| `512³`, both inputs transposed | 3.845 | 3.882 (portable) | 0.169 | 0.154 | 9.5% higher latency |
| `1024³` | 29.783 | 1.401 | 1.327 | 1.180 | 12.5% higher latency |
| `2048³` | 237.415 | 11.506 | 11.499 | 10.409 | 10.5% higher latency |
| `2048×16×2048` | 3.678 | 1.147 | 0.228 | 0.263 | 13.4% lower latency |
| `128×4096×2048` | 35.457 | 4.574 | 2.500 | 1.666 | 50.1% higher latency |

- **Transposed output.** SME computes BA and uses vertical ZA stores
  to write its transpose directly into the final layout, including
  padded output rows. The earlier intermediate-copy prototype
  informed the direct version. The sampled estimate fell from
  84.5 million to 2.0 million retired instructions per call.
  [Dispatch](src/backend/sme.rs) · [Native kernel](backends/sme/kernel.c)
- **Narrow output.** The prior Rust path spent about 73% of sampled
  P-core time packing A. The new SME2 kernel packs one depth block,
  uses four ZA tiles, and preserves FP32 accumulation order.
  Estimated data page-table walks fell from 162 to fewer than one
  per call. The portable cutoff also allows a filled FP32 microtile
  on narrow outputs. Portable latency went from 7.290 to 3.678 ms.
  [SME2 narrow kernel](backends/sme/gemm_f32_narrow.c) · [Portable packing](src/backend/portable/gemm.rs) · [Regression tests](tests/sme.rs)
- **Medium square and wide outputs.** SME2 multivector loads improved
  the aligned `1024³` case. The short-wide path packs B in 256-column
  groups with eight-row packing batches. Narrowing the packing batch
  reduced estimated wide-case walks from about 1,925 to 1,317 per call.
  OpenBLAS's estimate was about 79. Its driver fuses RHS packing with
  the first compute tile and blocks the depth dimension.
  [Rust SME backend](backends/sme/src/lib.rs) · [OpenBLAS SME2 driver](vendor/openblas/kernel/arm64/sme2_gemm_impl.h)
- **Large square.** For `2048³`, baseline Rust had about 108 million
  estimated retired instructions and 5,133 estimated page-table walks
  per call versus OpenBLAS's 63 million and 1,137. Tests of larger and
  smaller packing groups, tile traversal, and alternative 16×64
  depth-blocked kernels fell short of OpenBLAS. The existing large-square
  path remained in place. [Controlled sweep files](target/sgemm-2048-groups.IbY9iOpC/)

Counter values are estimates from sampled P-core execution. Timing claims
above come from separate, uninstrumented calls. The raw captures and
experimental variants remain under [the profiling run directory](target/sgemm-gap.imNjdKxp/).

## Full Small run on Apple M4

The Small profile completed in **12 minutes and 0.01 seconds**. All
**1,084 case/backend results** passed validation across 271 cases.
The archived report includes every latency, the actual execution routes,
and the raw timing rounds. [Full Small OpenBLAS comparison](benchmark-results/apple-m4-small-97076bd/README.md)

## Presentation suite pilot on Apple M4

The expanded suite ran all three nested inventories against the pinned
thread-enabled `VORTEXM4` OpenBLAS build. Each pilot used a single CPU
worker per arm and one measured round, with the same fixture seed. Every
case validated on OpenBLAS, portable Rust, SME-enabled Rust, and the
Metal arm. The route column identifies where Metal actually used the
GPU. [Workload and timing protocol](experiments/performance/blas-comparison.md)

| Tier | Cases | Valid case/backend rows | GPU routes | Pilot target | Pilot elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 271 | 1084 | 2 | 15 s | 15.5 s |
| Medium | 584 | 2336 | 9 | 24 s | 30.3 s |
| Large | 787 | 3148 | 16 | 36 s | 161.4 s |

Large spent 45.9 seconds on BLAS, 89.2 seconds on LAPACK, and 26.3
seconds on workflows. Validation and one complete call per participating
arm set a time floor for these short runs, especially for order-512
spectral jobs and the largest workflows. The 12-, 36-, and 72-minute
budgets are pacing targets for the regular profiles. [Per-tier pilot report](target/openblas-presentation-m4.pfBW3p/tier-report/report.md)

The CPU scaling pilot verified OpenBLAS worker limits of 1, 2, and 4
on matching FP32 and FP64 GEMM shapes. Five fresh processes also
repeated the same five headline fixtures while varying backend order.
A separate sampling run found `sme_sgemm_kernel` and `sme_dgemm_kernel`
on the respective OpenBLAS 2048³ call stacks. [CPU scaling](target/openblas-presentation-m4.pfBW3p/scaling-report/cpu-scaling.csv) · [Repeated runs](target/openblas-presentation-m4.pfBW3p/repeat-report/case-results.csv) · [OpenBLAS dispatch sample](target/openblas-presentation-m4.pfBW3p/openblas-hotspot.txt)

Same-host STREAM used three 128 MiB arrays and 20 iterations per
process. All three independent runs passed STREAM validation. Triad's
best rate per process was 96.6, 96.6, and 96.4 GB/s. This gives the
vector and matrix-vector results a measured memory-bandwidth reference.
[STREAM control](target/openblas-presentation-stream/stream-1.txt)

## Completed 10-, 30-, and 60-minute runs

The measurements in this section are from the historical BLAS-only run.
The presentation suite adds LAPACK and application workflows, bringing
the default targets to 12, 36, and 72 minutes. [Current workloads and reproduction commands](experiments/performance/blas-comparison.md)

The tiers contain nested case inventories. Small includes real Level 1
and Level 2 kernels, all four GEMM precisions, and structured Level 3
cases. Medium adds strides, bands, adjoints, padded and scaled operations,
rotating matrices, and prepared-B diagnostics. Large adds reversed
strides, larger squares, and more structured cases. [Exact inventory](benches/blas_compare/cases.rs)

| Tier | Runtime | Cases | Result rows | GPU routes | Invalid Rust rows | Results |
|---|---:|---:|---:|---:|---:|---|
| Small | 10:00 | 90 | 360 | 3 | 0 | [Timing CSV](target/blas-compare-full.uqtefnZG/small/comparison.csv) · [Raw rounds](target/blas-compare-full.uqtefnZG/small/samples.csv) |
| Medium | 30:00 | 159 | 636 | 9 | 3 | [All timings by level and routine](target/blas-compare-full.uqtefnZG/medium/all-timings.md) · [Raw rounds](target/blas-compare-full.uqtefnZG/medium/samples.csv) |
| Large | 60:00 | 203 | 812 | 14 | 3 | [Timing CSV](target/blas-compare-full.uqtefnZG/large/comparison.csv) · [Raw rounds](target/blas-compare-full.uqtefnZG/large/samples.csv) |

Every case had a result row for all four arms. The shortened harness
checks included all 203 fixtures and a 15-second budget check
that finished in 15.001 seconds. The full runs took **100 minutes** in
sequence. The following ratios are medians across valid cases within
each level. OpenBLAS latency divided by Rust latency gives values above
1× when Rust is faster. [Full run overview](target/blas-compare-full.uqtefnZG/overview.csv)

| Tier | Level | Portable Rust | SME-enabled Rust | Rust + Metal |
|---|---:|---:|---:|---:|
| Small | 1 | 1.132× | 1.126× | 1.132× |
| Small | 2 | 0.345× | 0.844× | 0.839× |
| Small | 3 | 0.081× | 0.491× | 0.455× |
| Medium | 1 | 1.094× | 1.105× | 1.101× |
| Medium | 2 | 0.385× | 0.880× | 0.887× |
| Medium | 3 | 0.076× | 0.466× | 0.395× |
| Large | 1 | 1.089× | 1.090× | 1.088× |
| Large | 2 | 0.591× | 0.915× | 0.937× |
| Large | 3 | 0.084× | 0.320× | 0.337× |

Selected results show where the aggregate numbers change by workload:

- Small transposed `1024²` DGEMV took **10.57 µs** with SME2 and
  **13.47 µs** with OpenBLAS. In Medium, eight rotating matrices brought
  those timings to **120.2 µs** and **121.5 µs**, respectively.
- Medium Metal FP32 `2048³` took **8.01 ms** versus **10.60 ms** for
  OpenBLAS. The prepared-B `128×4096×2048` case took **1.22 ms** per
  call versus **1.82 ms** for OpenBLAS, with approximately **2.01 ms**
  of preparation and a break-even of about **four calls**.
- Medium single-complex `1024³` took **115.2 ms** in the SME-enabled
  arm, which ran portable Rust, versus **6.46 ms** for OpenBLAS.
- Large FP32 `4096³` took **56.10 ms** on Metal, **89.47 ms** with
  Rust SME, and **87.84 ms** on OpenBLAS. Large FP64 `4096³` took
  **512.07 ms** with Rust SME2 versus **334.73 ms** on OpenBLAS.
  [Small per-case summary](target/blas-compare-full.uqtefnZG/small/summary.csv) · [Medium per-case summary](target/blas-compare-full.uqtefnZG/medium/summary.csv) · [Large per-case summary](target/blas-compare-full.uqtefnZG/large/summary.csv)

### FP32 NRM2 accuracy

On the `8,388,608`-element contiguous FP32 norm fixture, all three Rust
arms used the same portable path and returned **1665.3436**. OpenBLAS
returned **1672.0078**. An independent FP64 sum of squares for the same
deterministic inputs gave **1672.007798926**. This accounts for all the
invalid rows in Medium and Large. Their timings are blank and they are
excluded from the paired speedups. The kernel remains to be fixed.
[Medium validation log](target/blas-compare-full.uqtefnZG/medium/validation.tsv) · [Large validation log](target/blas-compare-full.uqtefnZG/large/validation.tsv)

## Small gap audit and remaining work

A separate agent audited all 90 Small cases across the three Rust arms
while Large ran. Of the **270 comparisons**, **137** had an OpenBLAS/Rust
latency ratio below **0.95×**, and **135** stayed below that threshold in
all five rounds. A win in the audit meant a ratio above 1.05×. The review
read existing data, code, and profiles while the full benchmark retained
exclusive use of the timing workload. [Case-by-case diagnosis and source references](target/blas-compare-full.uqtefnZG/small-gap-audit.md) · [All 270 comparisons and suggested fixes](target/blas-compare-full.uqtefnZG/small-gap-cases.csv)

| Area | Evidence and suggested next experiment |
|---|---|
| Metal dispatch | Automatic Metal sent `512³ TT` to the GPU at **429 µs**. The existing SME path took **169 µs**, and OpenBLAS took **155 µs**. Share the real SME TT eligibility predicate with the Metal policy, then remeasure the crossover. |
| FP32 NRM2 | Widen or combine block-local scaled sums, then verify long vectors, extreme values, and non-finite inputs against a higher-precision oracle. Preserve the Level 1 wins as a control. |
| Complex GEMM | The SME-enabled call used portable Rust for complex GEMM. The archived standalone SME2 prototype reached about **0.92 ms** for CGEMM and **3.42 ms** for ZGEMM at `512³`. Test those kernels through validated public NN overwrite calls with packing and output writes included. [Prototype](experiments/sme/native-complex.c) · [Archived measurements](benchmark-results/apple-m4-1f9753b/comparison.csv) |
| Portable and native GEMV | FP32 GEMV uses the portable path. Prototype native FP32 N and T kernels and improve portable reuse and accumulator blocking. Use the existing short, wide, padded, and rotating fixtures to check dispatch decisions. |
| Structured Level 3 | Rank-k updates and triangular solves leave large gaps in all three Rust arms. Reuse packed GEMM on off-diagonal tiles and develop dedicated diagonal kernels, with tests for selected triangles, overwrite behavior, and unit and singular diagonals. |
| Portable GEMM | Start with allocation-free SIMD microtiles for small dimensions, then tune register tiles and reuse of packed operands on larger cases. A verified NEON-only OpenBLAS control would help quantify the gap attributable to the instruction set alongside the tuned VORTEXM4 comparison. |
| Native wide and square GEMM | Investigate an integrated online RHS pack and depth-blocking schedule. The measured wide TLB activity and square instruction counts identify concrete differences from the vendor path. |
| Metal wide reuse | Continue recording end-to-end host latency and the actual route. Charge the setup cost when comparing a finite number of prepared-B calls. Preserve the large-square GPU wins as controls. |

## Reproduce or review

Run the [tiered benchmark instructions](experiments/performance/blas-comparison.md)
with the same OpenBLAS build and one-worker settings. Keep the raw CSVs
when collecting repeat runs, check `validation.tsv` alongside timing
tables, and include the backend route in any presentation chart.

The GEMM optimization and its compact benchmark evidence are committed
on the review branch. The tiered harness, its guide, and this report are
working-tree changes as of this report. Full run outputs are preserved
in [the local run directory](target/blas-compare-full.uqtefnZG/).

## Full cache, TLB, and hotspot replay

I replayed **203 distinct fixtures in each of the four backends** on the
M4. Large contains every Small and Medium fixture, so the replay covers
all three tiers without repeating identical cases. Instruments CPU
Counters recorded **812 case/backend pairs**. Every pair had usable
main-thread hardware-counter samples, and every valid pair used the
same backend route as its uninstrumented timing. A separate Metal System
Trace captured GPU compute intervals for **14 of 14 offloaded fixtures**.
[CPU counters by fixture and core](target/blas-m4-profile.0AblaHLQ/cpu-counters.csv) · [CPU leaf and inclusive hotspots](target/blas-m4-profile.0AblaHLQ/hotspots.csv) · [Metal GPU intervals](target/blas-m4-profile.0AblaHLQ/metal-intervals.csv) · [Reproduction guide](experiments/performance/blas-profiling.md)

Each replay used the original inputs and seed, validated output before
profiling, then recorded repeated public calls for at least 350 ms per
fixture. The signposts exclude allocation, validation, and warmup.
Instrumented results provide stack and counter attribution. Latencies
in the table below come from the original one-hour run. The
instruction, cache, and TLB figures are rounded P-core sampled estimates
per call. `Refills` refers to L1 data-cache refills, and `walks` refers
to data page-table walks. CPU event behavior can vary between streaming
and nonstreaming paths. OpenBLAS and Rust are shown in that order in
each comparison cell.

| Fixture | OpenBLAS / Rust latency | OpenBLAS / Rust instructions | Cache or TLB evidence | Dominant Rust CPU work |
|---|---:|---:|---|---|
| FP32 `GEMV T`, `1024²` | 7.44 / 48.23 µs | 69k / 508k | 37 / 20.9k L1 refills | Portable `transposed_f32` |
| FP64 `GEMV T`, `1024²`, eight rotating matrices | 129.59 / 126.38 µs | 92k / 91k | 18 / 11 walks | Native `blas_sme2_f64_gemv` |
| FP64 `SYRK`, `512×512` | 0.436 / 7.108 ms | 3.05M / 126.9M | 7.15k / 185k L1 refills | Per-entry NEON dot work in the rank update |
| FP64 `TRSM`, `512×8`, copy included | 59.1 / 655.8 µs | 0.42M / 13.75M | About 1 / 3,777 walks | `triangular_left_tiled` |
| Single-complex `GEMM`, `1024³` | 6.49 / 115.56 ms | 42.4M / 2.60B | 0.30M / 8.54M L1 refills | Portable `gemm_c32` |
| Double-complex `GEMM`, `1024³` | 23.79 / 241.12 ms | 118.7M / 5.13B | 4.14k / 365k walks | Portable `gemm_c64` |
| FP32 `GEMM`, `128×4096×2048` | 1.806 / 2.742 ms | 9.80M / 11.76M | 25 / 614 walks | `sme_sgemm_grouped` |
| FP64 `GEMM`, `4096³` | 334.73 / 512.07 ms | 1.68B / 2.54B | 112k / 2.03M walks | `blas_sme2_dgemm_strided` |

### Improvements supported by the new traces

1. **Fix the easy correctness and dispatch issues first.** The invalid
   FP32 norm spent 93% of sampled running time in the current scaled
   reduction. At 8,388,608 elements it used about 126M instructions, versus
   78M for OpenBLAS, with roughly 14k sampled L1 refills on each. Widen or
   combine the block sums and recheck the result against the FP64 oracle.
   For `512³` TT GEMM, Metal recorded about **0.114 ms of GPU compute**
   on a case with **0.447 ms uninstrumented host latency**. Copies
   accounted for 46% of sampled main-thread running time. The existing
   Rust SME path took **0.169 ms**. Share the native TT eligibility check
   with Metal's crossover logic. On `4096³`, Metal's GPU compute was
   about 46.0 ms per call and the host result still arrived in 56.10 ms,
   preserving the large-square advantage. GPU intervals describe active
   execution, while the cache and TLB counters here describe CPU work.
   [Norm](src/real.rs) · [Metal eligibility](src/workspace/cpu.rs#L231) · [Metal host staging and crossover](src/backend/metal.rs)
2. **Move complex GEMM and rank-k updates onto reusable compute tiles.**
   At `1024³`, the complex Rust paths were still portable and spent
   approximately 99% of sampled running time inside their GEMM kernels.
   Their instruction and cache figures support integrating the existing
   complex SME2 prototype for the native mode and improving A/B panel
   reuse in the portable mode. For rank-k updates, use
   packed rectangular kernels on off-diagonal tiles and a
   triangle-aware kernel on diagonal tiles. [Complex SME2 prototype](experiments/sme/native-complex.c) · [Portable GEMM](src/backend/portable/gemm.rs) · [Rank-k update](src/level3.rs#L452)
3. **Add FP32 native GEMV and tune the portable path independently.**
   The FP32 transposed fixture spent essentially all of its time in
   Rust's portable kernel, while OpenBLAS used its SME2 kernel. Use
   the existing FP64 dispatch as the integration model. On the CPU
   portable path, test vector tile widths, row grouping, and accumulator
   reuse. The rotating FP64 case is a useful control where the existing
   native route already matches OpenBLAS. [Portable GEMV](src/backend/portable/gemv.rs) · [Native GEMV](backends/sme/gemv.c)
4. **Separate narrow triangular solves from large GEMM updates.**
   The measured eight-RHS TRSM remained in the portable tiled solver
   even in the native arm, with 33× the instruction count. Profile
   diagonal solves and trailing updates independently, then test a
   dedicated small-RHS microkernel and packed updates through checked
   public calls. [Triangular solver](src/level3.rs#L683)
5. **Reduce translation pressure in native wide and deep GEMM.**
   The `128×4096×2048` FP32 and `4096³` FP64 cases show substantial
   page-walk differences even with both libraries using SME-class
   kernels. Test online B packing against the separate copy pass,
   depth blocking, and page-aware panel reuse. Use the narrow
   `2048×16×2048` fixture as a control because Rust's integrated
   kernel already beats OpenBLAS there. [Rust FP32 kernels](backends/sme/kernel.c) · [Rust FP64 kernels](backends/sme/gemm_f64.c) · [OpenBLAS packing and blocking](vendor/openblas/kernel/arm64/sme2_gemm_impl.h)

## Follow-up kernel experiments

The follow-up used the same Apple M4 host, vendored single-threaded
OpenBLAS, and public Rust calls as the original comparison. The benchmark
validated every timed implementation against OpenBLAS. The initial
candidate and baseline sweeps used two seeds and reversed the order of the
binaries. Subsequent trials isolated the relevant case families and used
three rounds per case. The archived phase binaries and fixture-level timing
files are in [the kernel trial directory](target/blas-kernel-trials.sIUpHN1L/).

| Recommendation | Variants tested and decision |
| --- | --- |
| Long FP32 norm and Metal routing | Kept widened FP32 norm accumulation. The original failed OpenBLAS validation at 8,388,608 elements in all three Rust modes. The widened reduction passed. Kept shared SME routing for eligible medium transposed overwrite GEMM. It avoids a GPU round trip at `512³` and still uses Metal for the large square control. |
| Complex GEMM and rank-k | Kept SME2 for eligible complex NN overwrite calls, with compact A and B panels and a portable fallback for extreme inputs, transpose, and scaling. Kept a reusable portable RHS panel cache and packed off-diagonal updates for SYRK and HERK. Computing whole diagonal tiles with GEMM was slower than using the triangle-aware kernel on the measured `512 × 512` updates. |
| FP32 GEMV | Kept the SME2 ZA kernel, with portable fallback on short non-transposed rows. The initial streaming-vector kernel lost badly on most shapes. Portable transpose trials with eight input rows per group or 32 output columns per tile gave inconsistent gains, so the four-row, 16-column portable path remains in use. |
| Narrow triangular solves | Kept width-specific register tiles. Lowering the packed trailing-update threshold to eight RHS slowed `512 × 8` and increased the portable `1024 × 16` solve from 0.531 to 0.974 ms. Kept the existing blocked path for large RHS counts. |
| Wide/deep SME GEMM | Kept online RHS packing for the qualifying short-wide FP32 and wide FP64 paths. The existing page-aware packer served as the FP32 comparison and remains in use for the narrower row counts. With the FP64 online packer, adding 512-deep blocks increased the `2048³` time from 41.72 to 44.43 ms and `4096³` from 337.72 to 371.75 ms, so the depth blocks were removed. |

### Cache, TLB, and hotspot follow-up

Instruments replayed the changed native kernels on nine fixtures and
the portable paths on six, marking at least 750 ms per fixture. The
figures below are sampled main-thread estimates per call. The OpenBLAS
and original Rust columns come from the initial profiling run. A
zero or very small count can reflect sampling coverage.

| Fixture and sampled event | OpenBLAS | Original Rust | Updated Rust |
| --- | ---: | ---: | ---: |
| Native FP32 GEMV `1024²` transposed, instructions | 69.0k | 505.2k | 36.9k |
| Native CGEMM `1024³`, L1 data refills | 296k | 8.54M | 241k |
| Native ZGEMM `1024³`, data page walks | 4.14k | 365k | 2.90k |
| Portable ZGEMM `1024³`, data page walks | 4.14k | 323k | 152k |
| Portable ZHERK `512 × 512`, instructions | 9.02M | 643.48M | 367.73M |
| Native-mode DTRSM `512 × 8`, instructions | 420k | 13.75M | 2.83M |
| Native FP32 GEMM `128 × 4096 × 2048`, data page walks | 25 | 614 | 388 |
| Native FP64 GEMM `4096³`, data page walks with online packing | 112k | 2.03M | 2.70M |

The hottest leaves moved into the ZA GEMV and compact complex SME2
kernels. FP64 online packing improved elapsed time in the matched
sweeps, while the profile still showed substantially more page walks
than OpenBLAS. Packed ZHERK reduced instructions while increasing
sampled cache and TLB activity.

[Updated CPU counters](target/blas-kernel-trials.sIUpHN1L/retained-profiles/cpu-counters.csv) · [Updated hotspots](target/blas-kernel-trials.sIUpHN1L/retained-profiles/hotspots.csv) · [Original counters, including OpenBLAS](target/blas-m4-profile.0AblaHLQ/cpu-counters.csv)

### Full fixture verification

The short full-fixture sweep completed in **76.2 seconds**. All **812
fixture/backend pairs** passed validation across the 203 unique fixtures.
The Metal configuration used the GPU in 11 fixtures and SME in 59.
Counts below use a ±5% band around OpenBLAS latency. Short-run timings
near the band edges can move between categories.

| Level | Fixtures | Portable faster / within 5% / slower | SME preferred faster / within 5% / slower | SME + Metal faster / within 5% / slower |
| --- | ---: | ---: | ---: | ---: |
| 1 | 76 | 45 / 13 / 18 | 46 / 12 / 18 | 46 / 13 / 17 |
| 2 | 51 | 8 / 4 / 39 | 14 / 16 / 21 | 17 / 15 / 19 |
| 3 | 76 | 0 / 1 / 75 | 2 / 4 / 70 | 2 / 4 / 70 |

The release test suites passed with default features (72 tests) and
with SME2, threading, Metal, and the reference BLAS enabled (121 tests).
The hardware run required the native dispatch paths to be available.

[Full timings and routes](target/blas-kernel-trials.sIUpHN1L/retained-all/comparison.csv) · [Full validation and sampled latency spread](target/blas-kernel-trials.sIUpHN1L/retained-all/summary.csv) · [Run configuration](target/blas-kernel-trials.sIUpHN1L/retained-all/run.txt)

### Matched before-and-after timings

Five rounds per fixture, in microseconds. The baseline and candidate used
the same seed and case list. The OpenBLAS column is from the candidate
sweep. Speedup compares each updated Rust configuration with its own
baseline.

| Fixture | Rust configuration | Before (µs) | Updated (µs) | OpenBLAS (µs) | Rust speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 norm, 8,388,608 entries | portable (`invalid` → `portable`) | Invalid | 5,586.9 | 7,924.0 | Passed |
| FP32 GEMV, `1024²` transposed | native (`portable` → `sme`) | 47.090 | 5.524 | 7.425 | 8.52× |
| FP32 GEMV, `4096²` untransposed | native (`portable` → `sme`) | 1,324.5 | 913.5 | 916.1 | 1.45× |
| FP32 GEMM, `512³` TT | metal (`gpu` → `sme`) | 941.2 | 168.3 | 154.3 | 5.59× |
| FP32 GEMM, `4096³` NN | metal | 67,925.8 | 69,060.4 | 82,875.5 | 0.98× |
| CGEMM, `1024³` NN | native (`portable` → `sme`) | 113,873.1 | 9,230.2 | 6,166.6 | 12.34× |
| ZGEMM, `1024³` NN | native (`portable` → `sme`) | 236,048.4 | 34,172.4 | 23,581.0 | 6.91× |
| CGEMM, `1024³` NN | portable | 114,262.8 | 103,496.2 | 6,166.6 | 1.10× |
| ZGEMM, `1024³` NN | portable | 237,165.0 | 214,880.8 | 23,581.0 | 1.10× |
| DSYRK, `512 × 512` | portable | 7,103.7 | 4,541.6 | 435.5 | 1.56× |
| ZHERK, `512 × 512` | portable | 25,469.7 | 15,302.2 | 1,496.4 | 1.66× |
| DTRSM, `512 × 8` RHS | portable | 646.667 | 94.583 | 61.083 | 6.84× |
| FP32 GEMM, `128 × 4096 × 2048` | native | 2,528.4 | 2,287.1 | 1,640.1 | 1.11× |
| FP64 GEMM, `4096³` | native | 405,593.8 | 340,702.5 | 310,302.5 | 1.19× |

OpenBLAS still led both native `1024³` complex products by about 1.5×
and the two `512 × 512` portable rank-k updates by about 10×. Native
FP32 transpose GEMV beat OpenBLAS on `1024²`. Metal retained its
advantage over OpenBLAS on the `4096³` FP32 square.

[Baseline results](target/blas-kernel-trials.sIUpHN1L/baseline-final-matched/comparison.csv) · [Updated results](target/blas-kernel-trials.sIUpHN1L/retained-final-matched/comparison.csv) · [Baseline long-norm validation failures](target/blas-kernel-trials.sIUpHN1L/baseline-final-matched/validation.tsv)

### FP64 RHS page-group control

The page-aware variant packed four adjacent 32-column RHS panels while
visiting each source row. Five-round timing controls showed that packing
each panel during computation was faster at both target sizes, so the
workspace uses the online packer.

| FP64 GEMM | Online packing | Page-group packing | OpenBLAS |
| --- | ---: | ---: | ---: |
| `1024³` control | 4.64 ms | 4.64 ms | 4.74 ms |
| `2048³` | 41.98 ms | 75.26 ms | 38.31 ms |
| `4096³` | 360.61 ms | 436.64 ms | 308.97 ms |

[Page-group trials](target/blas-kernel-trials.sIUpHN1L/page-groups-packing-control/comparison.csv) · [Online packing control](target/blas-kernel-trials.sIUpHN1L/retained-packing-control/comparison.csv)

The page-group variant reduced sampled `4096³` data page walks to
**1.67M** per call from **2.70M** with online packing. That reduction
did not translate into a latency gain. [Page-group CPU counters](target/blas-kernel-trials.sIUpHN1L/page-group-profiles/cpu-counters.csv) · [Page-group hotspots](target/blas-kernel-trials.sIUpHN1L/page-group-profiles/hotspots.csv)

## Second optimization pass

Three agents each reviewed the previous 203-fixture sweep, cache and TLB
counters, and hotspots for one BLAS level. Each agent then measured three
rounds against the vendored OpenBLAS on the same Apple M4. The tables give
representative paired medians from those rounds. OpenBLAS used one thread.
The Rust before and after columns are for the listed backend.

### Level 1

OpenBLAS hoists signed stride handling in its Arm copy kernel. The Rust
profiles showed iterator and bounds work on every element. For matching
stride-two views, the retained COPY and AXPY loops update four elements
at a time and handle the final partial group separately. A generic COPY
iterator rewrite slowed the stride-16 controls and was removed.
Contiguous NRM2 now uses SIMD with widened FP32 products. The original
FP64 scaled reduction handles underflow, overflow, and nonfinite inputs.
The reverse-order rerun put the unchanged stride-two norm controls within
2%. [OpenBLAS copy kernel](vendor/openblas/kernel/arm64/copy.S)

| Round and fixture | Before (µs) | Updated (µs) | OpenBLAS (µs) |
| --- | ---: | ---: | ---: |
| 1. Portable FP32 COPY, 4,099 elements, stride −2 | 2.273 | 0.601 | 1.113 |
| 1. Portable FP64 COPY, 65,536 elements, stride 2 | 34.026 | 20.580 | 20.611 |
| 2. Portable FP32 NRM2, 8,388,608 contiguous elements | 5,512.08 | 782.58 | 8,064 |
| 2. Portable FP64 NRM2, 8,388,608 contiguous elements | 6,356.07 | 930.08 | 7,820 |
| 3. Portable FP32 AXPY, 4,099 elements, stride −2 | 2.538 | 1.071 | 2.343 |
| 3. Portable FP64 AXPY, 65,539 elements, stride −2 | 48.426 | 33.887 | 45.270 |

[Level 1 timing, validation, and test artifacts](target/blas-next-level1/)

### Level 2

The banded GEMV profile showed arithmetic and per-entry indexing in the
inner loop. Using the active band as a slice lets the existing dot kernel
process the untransposed case. The native FP64 GEMV limit rises from
32 to 128 MiB for non-transposed products, while transposed products keep
the smaller limit because the kernel scans each column panel separately.
For portable real GEMV, the first four-row SIMD rewrite gave inconsistent
results. The retained path streams one matrix row at a time above
16 MiB and uses the existing four-row blocking for smaller matrices.
[OpenBLAS GBMV driver](vendor/openblas/driver/level2/gbmv_k.c) · [OpenBLAS SME2 GEMV kernel](vendor/openblas/kernel/arm64/gemv_n_sme2.c)

| Round and fixture | Before (µs) | Updated (µs) | OpenBLAS (µs) |
| --- | ---: | ---: | ---: |
| 1. Portable DGBMV, order 1,024, bandwidth 128 | 80.061 | 27.053 | 32.931 |
| 1. Portable DGBMV, order 1,024, bandwidth 32 | 13.301 | 7.154 | 12.590 |
| 2. SME-preferred DGEMV, `4096²` untransposed | 2,450.87 | 1,837.38 | 1,856.18 |
| 3. Portable DGEMV, `2048²` untransposed, four rotating matrices | 677.580 | 473.229 | 460.984 |
| 3. Portable DGEMV, `4096²` untransposed | 2,418.70 | 1,899.09 | 1,856.84 |
| 3. Portable SGEMV, `4096²` untransposed | 1,349.16 | 927.26 | 917.74 |

[Level 2 timing, validation, and test artifacts](target/level2-next/)

### Level 3

The largest complex products exceeded the old portable staging cap
and fell into scalar GEMM. The portable path now allows up to 32 MiB of
transposed A staging and packs B directly with its transpose or
conjugation. SME2 also handles qualifying transformed and scaled complex
products using the same compact packing and applies alpha and beta on
output. The wide FP32 profile spent nearly all its time in the
full-tile loop with strided RHS loads. Extending online RHS packing to
medium row counts reduced that cost. The existing larger-depth policy is
preserved for the newly covered row counts.
[OpenBLAS GEMM driver](vendor/openblas/driver/level3/level3.c) · [OpenBLAS M4 kernel selection](vendor/openblas/kernel/arm64/KERNEL.VORTEXM4)

| Round and fixture | Before (ms) | Updated (ms) | OpenBLAS (ms) |
| --- | ---: | ---: | ---: |
| 1. Portable CGEMM, `1536 × 1024 × 1024` HT | 425.06 | 157.56 | 9.09 |
| 1. Portable ZGEMM, `1536 × 1024 × 1024` HT | 835.99 | 366.99 | 35.17 |
| 2. Native CGEMM, `1536 × 1024 × 1024` HT | 157.54 | 14.14 | 9.08 |
| 2. Native ZGEMM, `1536 × 1024 × 1024` HT | 337.17 | 68.21 | 34.76 |
| 2. Native ZGEMM, padded and scaled `513 × 509 × 517` NH | 26.63 | 3.53 | 3.06 |
| 3. Native SGEMM, `1024 × 4096 × 2048` NN | 46.63 | 10.84 | 10.59 |
| 3. Native SGEMM, `256 × 4096 × 2048` NN | 13.23 | 3.52 | 2.81 |

[Level 3 timing, validation, and test artifacts](target/blas-next-l3/)

### Metal crossover check

The faster wide SME2 path prompted a separate Metal routing trial. A
five-round matched comparison confirmed that Metal still wins on these
unprepared shapes even with the improved CPU kernel. Forcing the jobs to
SME raised end-to-end latency from **2.03 to 2.29 ms** at
`128 × 4096 × 2048`, **2.85 to 3.53 ms** at `256 × 4096 × 2048`,
and **8.69 to 11.21 ms** at `1024 × 4096 × 2048`. All trial outputs
validated. The routing change was reverted.
[Existing routes](target/blas-next-pass.jIkVZB9v/old-route/comparison.csv) · [Forced SME routes](target/blas-next-pass.jIkVZB9v/new-route/comparison.csv)

### Integrated verification and profiling

The final 203-fixture comparison completed in **73.4 seconds**.
All **812 fixture/backend pairs** passed OpenBLAS validation. The
default release suite passed **76 tests**, and the release suite with
required SME2 and Metal hardware, threading, and reference BLAS passed
**127 tests**.

On the final build, native HT CGEMM took **13.85 ms** versus **9.14 ms**
for OpenBLAS. Native HT ZGEMM took **67.71 ms** versus **34.75 ms**.
Native wide SGEMM at `1024 × 4096 × 2048` took **11.23 ms** versus
**10.57 ms**. Portable ZHERK at `512 × 512` rose from **15.24 to
15.81 ms** between the full-fixture sweeps, a **3.8%** increase.

Instruments captured five portable and four native fixture phases on the
final build. These selected events are main-thread estimates per call.
The older column comes from the original profiles collected before the
two follow-up passes.

| Fixture and sampled event | Original Rust | Final Rust |
| --- | ---: | ---: |
| Portable FP32 COPY, 4,099 elements, stride −2, instructions | 69,955 | 12,424 |
| Portable FP64 NRM2, 8,388,608 entries, instructions | 126.0M | 13.6M |
| Portable DGBMV, order 1,024, bandwidth 128, instructions | 882.6k | 539.3k |
| Native DGEMV, `4096²` untransposed, instructions | 29.4M | 1.83M |
| Native HT CGEMM, `1536 × 1024 × 1024`, L1 data refills | 27.47M | 351k |
| Native HT ZGEMM, `1536 × 1024 × 1024`, L1 data refills | 58.49M | 625k |
| Native SGEMM, `1024 × 4096 × 2048`, data page walks | 1.58k | 331k |

The wide SGEMM trace moved from the strided full-tile loop to the
online-packing kernel. Its faster elapsed time came with more sampled
page walks. The complex HT hotspots moved from scalar complex
arithmetic to the split-complex SME2 kernels.

[All final timings](target/blas-next-pass.jIkVZB9v/full/comparison.csv) · [Per-arm validation and timing spread](target/blas-next-pass.jIkVZB9v/full/summary.csv) · [Final cache and TLB counters](target/blas-next-pass.jIkVZB9v/focus-profiles/cpu-counters.csv) · [Final hotspots](target/blas-next-pass.jIkVZB9v/focus-profiles/hotspots.csv)
