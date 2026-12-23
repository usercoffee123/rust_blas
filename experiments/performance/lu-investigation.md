# Why FP64 LU trails OpenBLAS on Apple M4

In a fresh uninstrumented run at cap 1, Rust SME took 28.45 ms and OpenBLAS took 21.24 ms for 2,000-square LU. At cap 8, Rust took 29.82 ms and OpenBLAS took 21.55 ms. The serial pivot panel is a substantial cost, and the trailing update is the largest stage. OpenBLAS executes its LU on one thread at both caps on this machine. [Cap-1 timing rounds](../../target/lu-study.phases.iF8HVK/baseline-1/comparison.csv) · [Cap-8 timing rounds](../../target/lu-study.phases.iF8HVK/baseline-8/comparison.csv)

The workload is the benchmark's 2,000 × 2,000 FP64 partial-pivot LU fixture. It adds a diagonal to seeded dense values and exchanges the first and last rows. OpenBLAS receives the same logical matrix in column-major storage. Rust uses row-major storage. Fixture generation, layout conversion, and resets are outside the timed factorization. [Fixture and timing source](../../benches/blas_compare/lapack_cases.rs)

## Measured Rust wall time by stage

Separate clocks in a scratch build measured the boundaries between the Rust stages. Values are median milliseconds per factorization across three rounds. GEMM includes inner and outer updates, packing performed by the GEMM kernel, and worker waits. Panel copies include copying into and out of LU scratch. Outside-leaf row swaps rounded to 0.00 ms on the 2,000 fixture. The direct comparison uses the uninstrumented build.

| Rust mode | Order | CPU cap | Pivot leaf | Panel copies | Triangular solves | GEMM updates | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SME | 2,000 | 1 | 8.35 | 3.02 | 2.07 | 15.27 | 28.73 |
| SME | 2,000 | 8 | 9.29 | 3.95 | 2.22 | 17.31 | 32.89 |
| SME | 4,000 | 1 | 33.90 | 14.73 | 10.40 | 114.68 | 173.44 |
| SME | 4,000 | 8 | 35.24 | 16.52 | 10.60 | 113.26 | 175.67 |
| Portable | 2,000 | 1 | 13.27 | 1.54 | 5.55 | 125.86 | 146.16 |
| Portable | 2,000 | 8 | 14.71 | 2.07 | 6.28 | 33.66 | 56.63 |

Each column is summarized independently. The instrumented cap-1 2,000-square total was within 1% of the matching uninstrumented Rust total, while the cap-8 total was 10% higher in the separate process. [Per-stage CSV](../../target/lu-study.phases.iF8HVK/phases.csv) · [Isolated timing source and runner](../../target/lu-study.phases.iF8HVK/)

## What each implementation does

- Rust starts with an outer panel width of 256 and inner leaves of 32 at this order. It copies each panel into row-major scratch, factors it, applies the recorded row swaps to the full matrix, and copies the factored panel back. The leaf scans one pivot column through the packed rows and divides each multiplier by its pivot. [Rust panel factorization](../../src/lapack/lu.rs)
- OpenBLAS chooses its single-thread recursive driver on this one-performance-cluster M4. The VORTEXM4 FP64 configuration takes panels up to 512 columns, and the recursion reaches a column-major leaf with contiguous pivot search and scaling. Ordinary pivots use one reciprocal and a vector scale. [OpenBLAS dispatcher](../../vendor/openblas/interface/lapack/getrf.c) · [Thread policy](../../vendor/openblas/common_thread.h) · [Block parameters](../../vendor/openblas/param.h) · [OpenBLAS leaf](../../vendor/openblas/lapack/getf2/getf2_k.c)
- OpenBLAS solves in its packed right-hand buffer and reuses it for GEMM. Rust solves into the row-major matrix and packs the solved upper panel again for GEMM. At higher caps Rust partitions the output rows across GEMM workers, each with its own packing workspace. [OpenBLAS factorization driver](../../vendor/openblas/lapack/getrf/getrf_single.c) · [Rust solve and trailing update](../../src/lapack/lu.rs) · [Rust worker dispatch](../../src/workspace.rs)

Counting one read and one write of each outer trailing block gives about 130 MiB of logical output traffic at width 256 and 52 MiB at width 512. Those figures cover only top-level updates. Inner panel work, packing, and cache hits can change the overall cost. [Cache and TLB considerations in blocked GEMM](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS.pdf)

## Cache, TLB, and hotspot evidence

Six Instruments captures covered 136 signposted LU calls and 20,009 running counter samples. They used the same executable and pinned OpenBLAS build as the earlier timing comparison. All six validated. The table compares performance-core samples at each worker cap. The event columns are counts per 1,000 retired CPU instructions.

| Backend | Cap | P-core samples | L1D refills | L1D load misses | L1 data TLB misses | L2 data TLB misses | Data walks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBLAS | 1 | 631 | 0.954 | 7.544 | 3.858 | 0.017 | 0.017 |
| Rust without SME | 1 | 853 | 7.670 | 49.858 | 2.180 | 0.002 | 0.002 |
| Rust with SME | 1 | 464 | 5.829 | 33.246 | 6.550 | 0.040 | 0.040 |
| OpenBLAS | 8 | 629 | 0.972 | 7.686 | 4.210 | 0.038 | 0.038 |
| Rust without SME | 8 | 5,441 | 7.473 | 47.034 | 2.489 | 0.017 | 0.017 |
| Rust with SME | 8 | 2,962 | 5.336 | 32.652 | 5.693 | 0.048 | 0.048 |

The one-worker SME trace had 222 efficiency-core samples in addition to 464 performance-core samples. The one-worker OpenBLAS trace had two efficiency-core samples. The higher-cap Rust traces included caller and worker activity on both core types. OpenBLAS showed a single running thread at both caps. Standalone timings provide the latency comparison. [Replay report](../../target/lu-study.counters.7g4UnZ/report.md) · [Counters by core type](../../target/lu-study.counters.7g4UnZ/replay/cpu-counters.csv)

At cap 1, the Rust SME blocked GEMM, serial pivot leaf, and triangular solve accounted for 55.7%, 23.9%, and 7.3% of running samples. OpenBLAS's main packed GEMM and triangular-solve leaves accounted for 54.2% and 20.7%. Comparing the two main packed GEMM leaves on performance cores gave 18.28 versus 2.74 L1D load misses and 13.39 versus 4.59 L1 data TLB misses per thousand instructions for Rust and OpenBLAS. Instruction mixes differ, so these densities describe the sampled code. [Stacks by symbol](../../target/lu-study.counters.7g4UnZ/lu-inclusive-stacks.csv) · [Counters by leaf](../../target/lu-study.counters.7g4UnZ/lu-leaf-pmu.csv)

The serial Rust pivot leaf had 38.53 L1D load misses, 1.92 L1 data TLB misses, and 0.007 data walks per thousand instructions. A 2,000-row by 32-column FP64 leaf holds 500 KiB, roughly four times an M4 performance core's 128 KiB L1D. The earlier one-worker replay recorded 0.020 data walks per thousand instructions for Rust SME LU versus 0.039 for OpenBLAS, reversing the small absolute gap in the new capture. The reproducible signal is higher L1 cache activity and more first-level TLB misses in the Rust SME update. [Earlier counter sweep](blas-profiling.md#pivoted-lu)

## Panel experiments

Three scratch variants kept the seeded workload and library fixed. One variant reused a reciprocal only for finite normal pivots with a normal reciprocal. This made no consistent difference. A column-packed leaf reduced native latency by 2.3–3.3% across the four caps. The largest gain was about 0.95 ms, so the serial panel alone still leaves most of the 7–8 ms gap.

| CPU cap | Baseline SME | Shared reciprocal | Column-packed leaf |
| ---: | ---: | ---: | ---: |
| 1 | 28.50 ms | 28.87 ms | 27.85 ms |
| 2 | 28.27 ms | 28.28 ms | 27.33 ms |
| 4 | 29.18 ms | 29.13 ms | 28.23 ms |
| 8 | 29.46 ms | 29.37 ms | 28.66 ms |

All 36 benchmark validations and six extra edge checks passed. The extra checks covered subnormal and extreme pivots, padded rectangular views, and singularity reporting. [Scratch timings and tests](../../target/lu-panel.PiBZMB/) · [Recursive LU with partial pivoting](https://netlib.org/utk/people/JackDongarra/PAPERS/cpe3110.pdf)

## Trailing-update experiments

The update experiment compared a row-first traversal of output microtiles with 512-column strips against the stock column-first traversal with 1,024-column strips. A second variant used an outer LU panel width of 320. The three variants ran in the same scratch executable, with two processes per size and cap. Values are median milliseconds for the complete Rust SME factorization.

| Order | CPU cap | Scratch baseline | Row-first, 512-column strips | Width-320 LU panel |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1 | 29.00 | 28.39 | 27.75 |
| 2,000 | 8 | 29.25 | 29.48 | 30.93 |
| 2,048 | 1 | 30.60 | 30.29 | 30.55 |
| 2,048 | 8 | 31.62 | 30.66 | 32.78 |
| 4,000 | 1 | 176.35 | 174.70 | 179.47 |
| 4,000 | 8 | 169.36 | 165.14 | 179.13 |

The smaller-strip traversal is the more promising of these two changes. Its gains were 1–3% in five rows, with a small regression at 2,000 and cap 8. The width-320 panel's best result was at 2,000 and cap 1, with larger matrices or caps showing regressions. The frozen executable's 4,000 wall times also varied across back-to-back runs. These experiments support tuning the update per size and worker policy. [Paired timing and validation data](../../target/lu-update-lab.kV7WjK/verify/)

A separate prototype fused the triangular solve with the update, consumed solved upper strips in an 8×64 microkernel, packed the full lower multiplier panel, and ran eligible updates serially. At cap 8 it moved 2,000 from 29.47 to 28.21 ms and 4,000 from 169.53 to 183.87 ms. At cap 1 the fused 2,000 runs both measured 28.39 ms. The cleaner same-binary baseline measured 28.80 ms, while the other baseline process was slower across multiple routines. The experiment changed packing, microkernel geometry, and scheduling together. All 56 timing validations and four separate validations for padded order 2,003 passed. [Fused experiment and tail checks](../../target/lu-update-lab.kV7WjK/fused/)

## Where to reduce the remaining cost

1. Tune the LU update's cache blocking with the current 16×32 SME kernel as a control. The wider 512-column factorization panel cuts top-level output sweeps, but moves more work into the panel and solve. Measure the full factorization at more than one order before choosing a panel width.
2. Pass the triangular solve's already-packed upper panel to the GEMM update. The Rust solve produces one 64-column packed strip at a time. The current GEMM consumes 32-column packed tiles. A LU-specific path can retain the strips, use the corresponding depth stride, and share the read-only upper panel with row workers. It still needs to write the upper factor in place for callers. For the full 32-column tiles in the seven outer updates, eliminating repeated upper-panel packing would avoid about 26 MiB of logical reads and writes at cap 1 and 140 MiB at cap 8. This model counts repeated packing work based on planned row jobs. Cache behavior and scheduling determine the time saved. [Rust triangular kernel](../../backends/sme/factor_f64.c) · [GEMM packing and traversal](../../backends/sme/gemm_f64.c) · [SME cache and packing analysis](https://arxiv.org/html/2512.21473v1)
3. Revisit overlap of panel work and trailing GEMM after tuning the update. Factoring the next panel early requires its columns to finish updating first. Pivots for that panel can only be applied to a far tile once the prior update to that tile is complete. Those dependencies matter for preserving the current partial-pivot semantics. [Recursive LU with lookahead](https://netlib.org/utk/people/JackDongarra/PAPERS/cpe3110.pdf)

Any packed handoff needs checks around the 16-row, 32-column, and 64-column tile boundaries, strided padding, rectangular views, and singular or subnormal pivots. Verify reconstruction and solve residuals as well as latency. If the solve has already written the upper panel and the packed update declines, resume at the trailing GEMM using the solved panel.

## Prototype selection

The follow-up retest repeated the original panel and update variants in matched pairs, with three fresh process pairs per setting and the same pinned OpenBLAS build. The reciprocal-only variant had no consistent effect. The column-packed leaf and the standalone row-first tiling gave small gains, while the wider LU panel and fused 8×64 kernel regressed at 4,000. Those variants remain in the scratch builds. [Original-prototype retest](../../target/lu-selection.zjflTC/existing/paired.csv)

The retained path keeps the 16×32 SME GEMM tile and passes the solved upper panel from the triangular solve to the existing GEMM row workers. Each worker consumes the same read-only packed strips and uses its own left-panel scratch. The update still writes U into the factored matrix and uses the existing strided kernel for partial tiles. The path applies when the update has multiple SME worker jobs and the packed upper panel fits in 16 MiB. [Same-kernel retest at caps 1 and 8](../../target/lu-selection.zjflTC/packed/paired.csv) · [Caps 2 and 4](../../target/lu-selection.zjflTC/packed-middle/paired.csv) · [Worker dispatch](../../src/workspace.rs) · [Packed update](../../backends/sme/gemm_f64.c)

The production code was compared with the frozen pre-change executable and the same OpenBLAS library. The entries show the median milliseconds per factorization before and after the change. The 2,000 and 4,000 results use three fresh processes per arm. The 6,000 extension uses two.

| CPU cap | Order 2,000 | Order 4,000 | Order 6,000 |
| ---: | ---: | ---: | ---: |
| 1 | 28.62 → 28.09 | 173.66 → 172.43 | |
| 2 | 28.90 → 27.83 | 168.10 → 164.29 | |
| 4 | 29.18 → 27.85 | 168.32 → 165.15 | 488.75 → 492.52 |
| 8 | 29.50 → 28.13 | 169.90 → 162.58 | 494.68 → 481.55 |

At a cap of 1, the packed path is inactive and the medians reflect run-to-run variation. At cap 4 and order 6,000 the median was 0.8% higher. All 112 production benchmark validations passed. The dedicated padded dense LU test exercises a multi-worker update with partial row and column tiles and checks the solve and untouched row padding. [Production timing pairs](../../target/lu-selection.zjflTC/retained/paired.csv) · [6,000-square timing pairs](../../target/lu-selection.zjflTC/retained-large/paired.csv) · [Regression test](../../tests/lapack_blocked.rs)

## Reproduce the timing comparison

```sh
./scripts/benchmark --thread-sweep --mode native --case-id LAPACK-dgetrf-2000x2000-pivot --repeats 3
```

The [profiling guide](blas-profiling.md) shows how to capture the same single case with `profile-blas-threads.py`. The CPU caps match the timing driver. The Instruments replay uses signposts to exclude caller resets and validation.
