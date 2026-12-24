# Apple M4 Rust and OpenBLAS profiling audit

The primary runs use the current Rust worktree snapshot and the pinned OpenBLAS `93a2969ea669278b463ce8c73e501ca804ed9f56` VORTEXM4 build with an eight-worker limit. The host has four performance cores sharing 16 MiB of L2, six efficiency cores sharing 4 MiB of L2, and 16 KiB pages. Per-core L1 data capacity is 128 KiB on a performance core and 64 KiB on an efficiency core. Eight review workstreams traced the M4-selected GEMM, Level 1 and 2, other Level 3, factorizations, portable kernels, and thread and GPU dispatch. The coverage is the sampled fixtures and the source paths they exercise. Other OpenBLAS architecture ports and unmeasured LAPACK routines are outside this measurement set. [Source snapshot](../../target/m4-full-profile.BS7CM3/source.patch) · [Binary hashes](../../target/m4-full-profile.BS7CM3/binary-hashes.txt)

At one worker, the same-ISA GEMM control puts portable Rust near OpenBLAS NEON. The much larger portable gap appears against SME-enabled OpenBLAS. The remaining native LU gap is concentrated in the packed trailing update. The one-worker 4,000-square Rust LU run took 153.32 ms against 135.65 ms for OpenBLAS.

## Routine timings

Each cell shows Rust / OpenBLAS in median milliseconds. The five Intel oneMKL fixtures were timed at each cap in two separate processes with three rounds per process. The routine timer excludes operand reset and the profiler was off. All 280 case/backend process validations passed. [2,000 raw comparison](../../target/m4-full-profile.BS7CM3/timing-2000/comparison.csv) · [4,000 raw comparison](../../target/m4-full-profile.BS7CM3/timing-4000/comparison.csv)

| Order | Rust route | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | --- | ---: | ---: | ---: | ---: |
| 2000 | SGEMM SME | 10.12 / 9.87 | 10.01 / 9.84 | 10.17 / 9.81 | 8.85 / 10.23 |
| 2000 | SGEMM Metal | 8.13 / 9.87 | 9.25 / 9.84 | 8.01 / 9.81 | 9.08 / 10.23 |
| 2000 | DGEMM SME | 37.30 / 36.06 | 33.34 / 35.49 | 34.92 / 36.19 | 33.22 / 36.12 |
| 2000 | LU SME | 23.21 / 21.18 | 25.63 / 21.28 | 23.09 / 20.82 | 22.84 / 21.05 |
| 2000 | Cholesky SME | 8.83 / 9.90 | 8.90 / 9.94 | 9.11 / 10.03 | 8.88 / 9.90 |
| 2000 | QR SME | 50.34 / 57.69 | 50.70 / 56.22 | 51.17 / 56.19 | 52.34 / 57.20 |
| 4000 | SGEMM SME | 82.12 / 76.37 | 79.93 / 76.23 | 81.10 / 76.28 | 80.45 / 76.42 |
| 4000 | SGEMM Metal | 54.01 / 76.37 | 54.95 / 76.23 | 56.57 / 76.28 | 54.07 / 76.42 |
| 4000 | DGEMM SME | 309.19 / 282.59 | 281.99 / 281.57 | 282.59 / 284.09 | 282.88 / 281.90 |
| 4000 | LU SME | 153.32 / 135.65 | 147.65 / 135.57 | 145.27 / 135.96 | 143.22 / 138.51 |
| 4000 | Cholesky SME | 70.92 / 66.79 | 70.99 / 67.14 | 70.72 / 66.89 | 70.95 / 67.99 |
| 4000 | QR SME | 414.03 / 446.98 | 400.37 / 439.53 | 396.65 / 446.68 | 393.16 / 455.97 |

Portable Rust / SME-enabled OpenBLAS at order 2,000, also in milliseconds.

| Portable Rust | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | ---: | ---: | ---: | ---: |
| SGEMM | 150.84 / 9.87 | 76.77 / 9.84 | 45.19 / 9.81 | 36.50 / 10.23 |
| DGEMM | 300.36 / 36.06 | 152.57 / 35.49 | 90.02 / 36.19 | 70.06 / 36.12 |
| LU | 143.17 / 21.18 | 92.91 / 21.28 | 59.55 / 20.82 | 55.61 / 21.05 |
| Cholesky | 72.91 / 9.90 | 55.25 / 9.94 | 53.40 / 10.03 | 51.23 / 9.90 |
| QR | 360.41 / 57.69 | 184.08 / 56.22 | 163.04 / 56.19 | 139.46 / 57.20 |

## Same-ISA GEMM control

Portable Rust / OpenBLAS NEON at order 2,000, in milliseconds. The second library is the same OpenBLAS revision built as Apple `VORTEX` with `NO_SME=1`. It preserves an eight-worker limit. This controls for instruction set while allowing each library its own kernel and scheduler. Each backend ran in its own process. In the Rust-only arm, the idle vendor pool used its shortest supported polling timeout. The standalone control passed 48 case/backend validations in three fresh process pairs per cap. [NEON timing pairs](../../target/m4-full-profile.BS7CM3/timing-neon-isolated/comparison.csv) · [Same-process timing control](../../target/m4-full-profile.BS7CM3/timing-neon/comparison.csv) · [NEON capture](../../target/m4-full-profile.BS7CM3/cpu-neon/cpu-hotspots.csv) · [Library configuration](../../target/m4-full-profile.BS7CM3/timing-neon/1t-0/run.txt)

The cap-8 numbers use a fresh serial recheck because an early cap-8 run overlapped trace parsing. [Cap-8 serial recheck](../../target/m4-full-profile.BS7CM3/timing-neon-isolated-8t-recheck/comparison.csv)

| Portable Rust | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | ---: | ---: | ---: | ---: |
| SGEMM | 149.63 / 142.87 | 85.26 / 83.06 | 53.08 / 51.97 | 40.79 / 52.65 |
| DGEMM | 297.80 / 287.13 | 162.62 / 161.47 | 106.27 / 101.01 | 79.19 / 84.12 |

## CPU counters, scheduling and hotspots

Instruments CPU Counters covers 80 primary case/backend/cap groups. It runs the saturated CPU paths at caps 1, 2, 4 and 8 for order 2,000 and native Rust and OpenBLAS at caps 1 and 8 for 4,000. The next table uses one-worker caller samples on performance cores. Every cell is Rust SME / OpenBLAS events per thousand retired instructions. These are sampled event densities across different instruction streams. A zero count on some SME loops does not establish a perfect hit rate. This capture reports L1 data-cache events and both data-TLB levels. L2 data-cache capacity and blocking footprints are not measured L2 occupancy or bandwidth. [2,000 counters](../../target/m4-full-profile.BS7CM3/cpu-2000/cpu-counters.csv) · [4,000 counters](../../target/m4-full-profile.BS7CM3/cpu-4000/cpu-counters.csv) · [Caller/worker counter split](../../target/m4-full-profile.BS7CM3/cpu-role-breakdown.csv)

| Order | Routine | L1D refills | L1D load misses | L1 dTLB misses | L2 dTLB misses | Data page walks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2000 | SGEMM | 0.000 / 0.000 | 0.000 / 32.924 | 7.242 / 9.588 | 0.036 / 0.028 | 0.036 / 0.028 |
| 2000 | DGEMM | 0.000 / 0.000 | 110.996 / 22.774 | 142.970 / 9.249 | 0.333 / 0.079 | 0.333 / 0.079 |
| 2000 | LU | 11.570 / 0.987 | 43.240 / 7.537 | 12.453 / 4.151 | 0.004 / 0.035 | 0.004 / 0.036 |
| 2000 | Cholesky | 3.646 / 1.967 | 20.439 / 7.505 | 16.774 / 11.955 | 0.002 / 0.026 | 0.002 / 0.026 |
| 2000 | QR | 7.348 / 13.992 | 49.286 / 106.200 | 38.352 / 17.964 | 0.007 / 0.002 | 0.007 / 0.003 |
| 4000 | SGEMM | 1.676 / 0.000 | 5.990 / 25.390 | 5.744 / 13.076 | 0.111 / 0.122 | 0.111 / 0.122 |
| 4000 | DGEMM | 0.000 / 0.000 | 0.000 / 18.818 | 6.581 / 10.212 | 0.089 / 0.136 | 0.088 / 0.136 |
| 4000 | LU | 7.621 / 0.367 | 32.988 / 3.861 | 23.441 / 3.507 | 0.819 / 0.059 | 0.819 / 0.059 |
| 4000 | Cholesky | 3.224 / 0.743 | 18.472 / 3.689 | 16.708 / 8.355 | 0.386 / 0.089 | 0.386 / 0.089 |
| 4000 | QR | 8.518 / 8.334 | 54.909 / 116.072 | 30.586 / 40.456 | 1.158 / 2.736 | 1.157 / 2.735 |

Distinct running thread IDs with at least five samples inside timed calls. Order 2,000 cells are OpenBLAS / Rust portable / Rust SME. Order 4,000 cells are OpenBLAS / Rust SME. These are sampled IDs, including time spent in polling. At cap 8, 373 of 376 OpenBLAS SGEMM worker P-core samples at order 2,000 contained both a clock function and the thread server, as did 220 of 226 at 4,000. In 2,000-square QR the corresponding count was 689 of 729. Those samples are polling. The remaining samples include genuine Level 1 work in QR and unresolved stacks. [2,000 hotspots](../../target/m4-full-profile.BS7CM3/cpu-2000/cpu-hotspots.csv) · [4,000 hotspots](../../target/m4-full-profile.BS7CM3/cpu-4000/cpu-hotspots.csv) · [Role analysis script](../../target/m4-full-profile.BS7CM3/cpu-role-breakdown.py)

| Order | Routine | 1 cap | 2 cap | 4 cap | 8 cap |
| --- | --- | ---: | ---: | ---: | ---: |
| 2000 | SGEMM | 1 / 1 / 1 | 2 / 2 / 1 | 3 / 4 / 1 | 3 / 8 / 8 |
| 2000 | DGEMM | 1 / 1 / 1 | 1 / 2 / 2 | 1 / 4 / 3 | 1 / 8 / 8 |
| 2000 | LU | 1 / 1 / 1 | 1 / 3 / 3 | 1 / 5 / 5 | 1 / 9 / 9 |
| 2000 | Cholesky | 1 / 1 / 1 | 1 / 3 / 1 | 1 / 5 / 1 | 1 / 9 / 1 |
| 2000 | QR | 1 / 1 / 1 | 2 / 3 / 1 | 3 / 5 / 1 | 3 / 9 / 1 |
| 4000 | SGEMM | 1 / 1 | · | · | 3 / 9 |
| 4000 | DGEMM | 1 / 1 | · | · | 1 / 3 |
| 4000 | LU | 1 / 1 | · | · | 1 / 9 |
| 4000 | Cholesky | 1 / 1 | · | · | 1 / 1 |
| 4000 | QR | 1 / 1 | · | · | 8 / 9 |

With an eight-worker cap at order 2,000, 41.0% of Rust SME SGEMM worker samples and 47.5% of portable SGEMM worker samples were on efficiency cores. Only 4 of 307 OpenBLAS SGEMM caller samples were on efficiency cores. The placement export records changes between successive samples of a thread within a call. The sampled changes are lower bounds, since short migrations can happen between samples. [CPU placement and sampled changes](../../target/m4-full-profile.BS7CM3/cpu-placement.csv)

The cap-8 traces also export exact scheduler intervals. The average worker count below is noncaller Running thread-time divided by marked wall time. It includes polling and runtime work as well as kernel execution. Rust delegates SGEMM and DGEMM jobs at 2,000 and the caller waits for most of the interval. In LU the caller alternates between factoring pivots and waiting for trailing-update work. OpenBLAS's extra scheduled time on SGEMM and QR is predominantly the thread-server polling shown above. [Running and waiting intervals by case](../../target/m4-full-profile.BS7CM3/cpu-thread-states.csv) · [Interval coverage checks](../../target/m4-full-profile.BS7CM3/cpu-thread-states-status.csv)

| Order | Routine | OpenBLAS worker running | Rust SME worker running | Rust caller blocked |
| --- | --- | ---: | ---: | ---: |
| 2000 | SGEMM | 1.23 | 5.63 | 99.8% |
| 2000 | DGEMM | 0.00 | 6.00 | 99.9% |
| 2000 | LU | 0.00 | 2.43 | 44.9% |
| 2000 | Cholesky | 0.00 | 0.00 | 0.0% |
| 2000 | QR | 1.99 | 0.00 | 0.0% |
| 4000 | SGEMM | 0.48 | 0.22 | 0.4% |
| 4000 | DGEMM | 0.00 | 1.57 | 100.0% |
| 4000 | LU | 0.00 | 3.58 | 59.5% |
| 4000 | Cholesky | 0.00 | 0.00 | 0.0% |
| 4000 | QR | 6.89 | 0.85 | 40.5% |

The one-worker Rust packed LU update accounted for 64.4% of caller samples at order 2,000 and 71.2% at order 4,000. The new vectorized pivot leaf accounted for 19.7% and 16.5%. The 4,000-square locality problem remains after the pivot leaf optimization. For Cholesky and LU the priority is to isolate input packing and output traversal in the trailing update. Changing the entire panel algorithm in one trial would mix those effects. [LU and Cholesky hotspots](../../target/m4-full-profile.BS7CM3/cpu-4000/cpu-hotspots.csv)

## Metal System Trace

FP32 SGEMM produced one command buffer per timed call. GPU active time is the union of the exported active compute intervals divided by call count. Profiled routine time includes host staging, synchronizing and copying the output. [GPU interval data](../../target/m4-full-profile.BS7CM3/gpu/metal-intervals.csv)

| Cap | Order | Command buffers | Profiled call ms | GPU active ms per call |
| --- | ---: | ---: | ---: | ---: |
| metal-1t | 2000 | 42 | 9.66 | 7.36 |
| metal-1t | 4000 | 9 | 49.01 | 43.26 |
| metal-2t | 2000 | 42 | 9.64 | 7.22 |
| metal-2t | 4000 | 9 | 49.21 | 43.25 |
| metal-4t | 2000 | 41 | 9.83 | 7.39 |
| metal-4t | 4000 | 9 | 49.16 | 43.29 |
| metal-8t | 2000 | 36 | 11.17 | 8.29 |
| metal-8t | 4000 | 9 | 49.08 | 43.31 |

## LAPACK layout control

The main OpenBLAS comparison supplies column-major data before timing. The control passes the same logical row-major input directly into LAPACKE. That call performs layout copies inside the timed interval. The Rust input stays row-major in both processes. The routine timings below are milliseconds. [All layout pairs](../../target/m4-full-profile.BS7CM3/timing-layout/comparison.csv)

| Order | Cap | Routine | Rust row-major | OpenBLAS column-major | OpenBLAS row-major |
| --- | --- | --- | ---: | ---: | ---: |
| 2000 | 1 | QR | 51.412 | 60.349 | 66.469 |
| 2000 | 1 | LU | 23.674 | 21.427 | 27.177 |
| 2000 | 1 | Cholesky | 9.516 | 10.217 | 13.088 |
| 4000 | 1 | QR | 431.484 | 464.075 | 593.443 |
| 4000 | 1 | LU | 155.277 | 140.227 | 256.140 |
| 4000 | 1 | Cholesky | 72.020 | 68.983 | 91.639 |
| 2000 | 8 | QR | 55.546 | 61.570 | 67.074 |
| 2000 | 8 | LU | 23.383 | 22.781 | 27.464 |
| 2000 | 8 | Cholesky | 9.589 | 10.817 | 13.001 |
| 4000 | 8 | QR | 474.915 | 520.968 | 696.019 |
| 4000 | 8 | LU | 148.615 | 148.791 | 272.746 |
| 4000 | 8 | Cholesky | 72.906 | 70.852 | 93.068 |

The OpenBLAS row-major GETRF wrapper allocates a temporary and transposes the matrix before and after calling the same factorization kernel. The two full transposes move about 122 MiB at 2,000 and 488 MiB at 4,000 in a logical byte count. Both conversions are inside the row-major API measurement. [LAPACKE row-major wrapper](../../vendor/openblas/lapack-netlib/LAPACKE/src/lapacke_dgetrf_work.c#L35) · [Layout-copy loop](../../vendor/openblas/lapack-netlib/LAPACKE/utils/lapacke_dge_trans.c#L49)

## Supplemental BLAS controls

The diagnostic driver uses the broad case inventory at `1782ad8` with the current Rust library sources. It covers 97 fixture and precision combinations across Levels 1, 2, and 3 at caps 1 and 8. The uninstrumented routine timings omit operand resets. Supplemental CPU captures use one signposted batch per case and include the reset when the routine mutates its input. They have 582 case/backend/cap groups. The standalone timing series passed 1164 process-level case/backend validations. [Cases](../../target/m4-full-profile.BS7CM3/cases-supplemental.txt) · [Timings](../../target/m4-full-profile.BS7CM3/timing-supplemental/comparison.csv) · [Supplemental counters](../../target/m4-full-profile.BS7CM3/cpu-supplemental/cpu-counters.csv) · [Supplemental hotspots](../../target/m4-full-profile.BS7CM3/cpu-supplemental/cpu-hotspots.csv)

Selected supplemental routine timings in microseconds.

| Fixture | Cap | OpenBLAS | Rust portable | Rust native | Native route |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1-ddot-8388608-inc1 | 1 | 1844.26 | 1853.61 | 1818.24 | portable |
| L1-ddot-8388608-inc1 | 8 | 1547.99 | 2447.78 | 2778.02 | portable |
| L2-dgemv-1024x1024-n | 1 | 27.83 | 118.31 | 27.15 | sme |
| L2-dgemv-1024x1024-n | 8 | 40.60 | 110.35 | 34.58 | sme |
| L2-dgemv-1024x1024-t | 1 | 13.53 | 103.00 | 11.07 | sme |
| L2-dgemv-1024x1024-t | 8 | 13.46 | 93.29 | 10.49 | sme |
| L2-dgemv-4096x4096-t | 1 | 2362.75 | 2077.06 | 2128.88 | portable |
| L2-dgemv-4096x4096-t | 8 | 2347.74 | 2536.15 | 2625.75 | portable |
| L2-zgemv-512x512-h | 1 | 128.96 | 112.32 | 109.95 | portable |
| L2-zgemv-512x512-h | 8 | 245.99 | 138.77 | 175.28 | portable |
| L2-dtrsv-1024-reset | 1 | 42.88 | 60.71 | 60.20 | portable |
| L2-dtrsv-1024-reset | 8 | 50.33 | 88.68 | 70.40 | portable |
| L3-dtrsm-1024x16-reset | 1 | 225.41 | 868.93 | 709.17 | portable |
| L3-dtrsm-1024x16-reset | 8 | 173.44 | 592.72 | 562.80 | portable |
| L3-dtrsm-1024x256-reset | 1 | 955.86 | 7156.24 | 1415.96 | portable+sme |
| L3-dtrsm-1024x256-reset | 8 | 960.68 | 3954.56 | 1426.15 | portable+sme |
| L3-dtrmm-1024x256-reset | 1 | 818.60 | 8564.14 | 1270.33 | portable+sme |
| L3-dtrmm-1024x256-reset | 8 | 802.38 | 8339.51 | 1228.90 | portable+sme |
| L3-dsyrk-1536x128 | 1 | 1281.89 | 9858.10 | 893.73 | portable+sme |
| L3-dsyrk-1536x128 | 8 | 1969.95 | 12156.03 | 1310.72 | portable+sme |
| L2-dtpmv-1024-reset | 1 | 71.90 | 924.97 | 900.25 | portable |
| L2-dtpmv-1024-reset | 8 | 29.42 | 1227.48 | 1247.14 | portable |
| L2-dtpsv-1024-reset | 1 | 78.16 | 867.97 | 880.21 | portable |
| L2-dtpsv-1024-reset | 8 | 102.05 | 1062.43 | 1048.06 | portable |
| L2-dspmv-1024 | 1 | 125.77 | 899.91 | 929.37 | portable |
| L2-dspmv-1024 | 8 | 127.68 | 923.03 | 946.25 | portable |
| L2-zhpmv-1024 | 1 | 644.71 | 1311.26 | 1330.45 | portable |
| L2-zhpmv-1024 | 8 | 112.75 | 2151.45 | 1628.35 | portable |

The 1,024 by 16 TRSM profile places Rust in its register triangular solve and its inlined indexing. OpenBLAS executes the packed triangular kernel and its copy step. The wider right-hand side lets Rust use SME for the rectangular update, while the diagonal part remains a separate solve. [Selected Level 3 stacks](../../target/m4-full-profile.BS7CM3/cpu-supplemental/cpu-hotspots.csv)

The comparison executable loads OpenBLAS for its CBLAS ABI even in a Rust-only capture. Its initialized worker pool can poll on the same host during a Rust call. For example, OpenBLAS worker samples include the actual DOT routine on the long DDOT control. The extra worker samples in the Rust-only DDOT trace are predominantly clock calls and the OpenBLAS thread server. The routine has one Rust compute caller. For this reason, use stack attribution for those worker counts and use the separate-process NEON control to reduce inter-backend interference. [Supplemental caller and worker stacks](../../target/m4-full-profile.BS7CM3/cpu-supplemental/cpu-hotspots.csv)

## Packed triangular performance experiment

In the one-worker traces, Rust's packed double-precision TPMV and TPSV spend 54% of caller samples in the packed element accessor, with additional samples in packed index calculations. OpenBLAS spends more than 96% of its caller samples in its contiguous dot kernel on those fixtures. The scratch prototype takes one validated slice per stored row and reuses Rust's existing triangular row kernel. This combines hoisting of packed index calculations with SIMD dot products on the nontransposed route.

The uninstrumented table reports median microseconds. Two separate processes per arm ran in alternating order. The dense cases are controls. All 32 benchmark validations and all 20 Level 2 tests passed. [Paired timing results](../../target/m4-full-profile.BS7CM3/timing-packed-prototype/comparison.csv) · [Scratch change](../../target/m4-full-profile.BS7CM3/packed-row-prototype.diff) · [Level 2 test log](../../target/m4-full-profile.BS7CM3/packed-tests.log)

| Fixture | Rust baseline | Rust row-slice prototype | OpenBLAS |
| --- | ---: | ---: | ---: |
| L2-dtpmv-1024-reset | 854.599 | 56.861 | 68.113 |
| L2-dtpsv-1024-reset | 856.657 | 71.214 | 76.328 |
| L2-dtrmv-1024-reset | 64.871 | 64.289 | 34.245 |
| L2-dtrsv-1024-reset | 59.541 | 58.380 | 46.727 |

## What the source accounts for

### Real and complex GEMM

- The M4 OpenBLAS interface sends eligible real GEMM directly to a dedicated SME2 driver. CBLAS converts row-major arguments at the interface and the SME driver restores row-major addressing without transposing the matrices. The direct driver chooses a blocking plan against an 8 MiB working-set model and a translation budget of 160 modeled entries. It packs RHS panels online during the first output tile row and reuses the contiguous result. It chooses one compute job on this one-performance-cluster M4. The ordinary packed Level 3 driver uses different kernels for LU and Cholesky updates. [OpenBLAS direct dispatch](../../vendor/openblas/interface/gemm.c#L583) · [GEMM blocking and cluster policy](../../vendor/openblas/kernel/arm64/sme2_gemm_impl.h#L337) · [Packed Level 3 kernels](../../vendor/openblas/kernel/arm64/KERNEL.VORTEXM4)
- At order 2,000, the Rust SME DGEMM kernel packs A and traverses 32-column RHS strips directly. The 16,000-byte RHS row stride spreads a strip over roughly 1,954 virtual pages. That tradeoff keeps an output tile in ZA across the full dot product and stores it once. At 4,000, Rust changes to a depth-blocked kernel with both operands packed, so the 2,000-square TLB explanation cannot be applied to 4,000. Rust's requested caps 1, 2, 4 and 8 select 1, 2, 2 and 8 DGEMM jobs at 2,000 and 1, 2, 2 and 2 at 4,000. [Rust FP64 kernel selection](../../src/backend/sme.rs#L727) · [Rust direct DGEMM](../../backends/sme/gemm_f64.c#L329) · [Blocked DGEMM](../../backends/sme/gemm_f64.c#L249)
- Rust SGEMM at 2,000 uses a 16×64 blocked tile on one job at caps 1, 2 and 4. At cap 8 it selects short row jobs with a 32×32 online-packing tile. Both paths execute on the same shared SME hardware. At 4,000, the grouped path can use separate packing and compute workers, so its worker behavior is different from the 2,000-square path. [Rust SGEMM dispatch](../../src/backend/sme.rs#L108) · [Rust 32×32 kernel](../../backends/sme/kernel.c#L236) · [Rust 16×64 kernel](../../backends/sme/kernel.c#L501)
- Portable Rust packs operands and uses NEON FMAs. Its real register tiles are 6×16 for FP32 and 6×8 for FP64 on the M4. Workers split output rows and ordinarily each prepare their own RHS packing. At higher caps the smaller local row shards can also change the packed strip width. General-coefficient FP32 and complex workspace GEMM currently stay on the caller on the portable route. Complex native GEMM has separate packing and eligibility rules. [Rust portable real GEMM](../../src/backend/portable/gemm.rs#L37) · [Rust portable complex GEMM](../../src/backend/portable/gemm.rs#L421) · [Workspace jobs](../../src/workspace/parallel.rs#L48) · [Native complex workspace](../../src/backend/sme/complex.rs)
- Metal runs FP32 through MPS on the large fixtures. The call stages A and B, initializes staging C according to beta, submits and waits, and copies C back. Reuse of the MPS object and buffers reduces allocations. The ordinary call still makes the operand copies. The table's Metal configuration delegates DGEMM and all three LAPACK fixtures to the native CPU route. [Metal host path](../../backends/metal/gemm.m#L133) · [Benchmark dispatch](../../benches/blas_compare/kernels.rs#L95)

### LU, Cholesky and QR

- The LU benchmark uses the same logical input and pivot rule. The main comparison gives Rust a row-major matrix and OpenBLAS a column-major matrix before timing. Rust uses 256- and 384-column outer panels, factors eligible 32-column leaves using NEON with column-packed scratch, and replays row swaps outside the factored panel. The SME path retains solved U in 64-column strips and uses a packed 16×32 row-major update. OpenBLAS uses recursive panels up to 512 columns, applies pivots to each trailing strip before packing, solves in its packed buffer and reuses it for the update. The column-major leaf uses contiguous IAMAX/scaling and the column-major packed update uses a 64×8 tile. Their panel widths and output traversal differ even with SME available on both sides. [Rust LU](../../src/lapack/lu.rs) · [Rust pivot and update kernels](../../backends/sme/factor_f64.c#L224) · [OpenBLAS recursive LU](../../vendor/openblas/lapack/getrf/getrf_single.c#L69) · [OpenBLAS unblocked leaf](../../vendor/openblas/lapack/getf2/getf2_k.c#L76)
- Rust Cholesky uses outer panels of 128 at 2,000 and 256 at 4,000. It solves into the matrix, copies the resulting factor panel, then calls its specialized 8×64 SME lower-triangle update. OpenBLAS's recursive right-looking driver uses outer widths of 500 and 512 for these shapes. It packs solved operands for off-diagonal updates using its Level 3 kernel. One read and write of each outer trailing triangle gives a model of roughly 144 vs 27 MiB at 2,000 and 576 vs 260 MiB at 4,000 for Rust and OpenBLAS, respectively. This model excludes inner panel work and cache hits. The wider outer panels reduce logical output sweeps. [Rust lower factorization](../../src/lapack/cholesky.rs#L173) · [Rust lower update](../../backends/sme/factor_f64.c#L55) · [OpenBLAS recursive POTRF](../../vendor/openblas/lapack/potrf/potrf_L_single.c#L109)
- Rust QR builds compact reflectors, packs whole reflector columns, and completes projection and update on roughly 384-column strips before advancing. The OpenBLAS Netlib driver uses 32-column panels and separates copies, triangular operations, and GEMMs across each trailing block. At 2,000 the OpenBLAS one-worker trace attributes 16.5% of caller samples to RHS packing. Rust's main sampled phases include its blocked and strided GEMMs and the serial panel. [Rust compact QR](../../src/lapack/qr.rs#L519) · [OpenBLAS DGEQRF](../../vendor/openblas/lapack-netlib/SRC/dgeqrf.f#L181) · [OpenBLAS DLARFB](../../vendor/openblas/lapack-netlib/SRC/dlarfb.f#L249)
- The benchmark explicitly disables the LAPACKE NaN scan on the OpenBLAS image it loads. The QR call also queries and allocates vendor workspace before timing. LAPACKE row-major GETRF, POTRF and GEQRF make internal layout copies. The separate API comparison measures those copies as part of the call. [Benchmark LAPACKE configuration](../../benches/blas_compare/lapacke.rs#L91) · [Benchmark preparation](../../benches/blas_compare/lapack_cases.rs#L141) · [OpenBLAS row-major GETRF](../../vendor/openblas/lapack-netlib/LAPACKE/src/lapacke_dgetrf_work.c#L35)

### Other BLAS families

- **Level 1.** Rust uses contiguous SIMD, independent reduction accumulators, bounded fast paths for norms and complex dots, and checked slice paths for selected strides. It does not dispatch worker threads for these vector calls. VORTEXM4 inherits hand-scheduled Arm NEON kernels for Level 1. Several OpenBLAS vector operations, including AXPY, COPY and DOT, can use the pool above routine-specific thresholds. Complex DOT uses deinterleaving loads and fused accumulators. Rust's numerical guards can trigger a second pass on some complex inputs. [Rust SIMD](../../src/backend/portable/simd.rs) · [Rust real and complex reductions](../../src/real.rs) · [OpenBLAS kernel map](../../vendor/openblas/kernel/arm64/KERNEL.NEOVERSEN1) · [OpenBLAS AXPY dispatch](../../vendor/openblas/interface/axpy.c)
- **Level 2.** Real GEMV has SME2 paths in both libraries, with different shape and stride gates. The general Rust Level 2 API is portable, and its explicit native path is exercised by the native GEMV fixtures. Both implementations already use grouped loads for the contiguous dot-oriented SME2 route. OpenBLAS additionally has threaded complex GEMV and threaded kernels in parts of the symmetric, packed, banded and rank-one families. Rust normally runs these on one caller and currently computes packed triangular indices inside the coefficient loop. Both libraries keep the dependency chain of triangular solves serial. [Rust Level 2](../../src/level2.rs) · [Rust triangular operations](../../src/level2/triangular.rs) · [Rust GEMV kernels](../../backends/sme/gemv_dot_panel.h) · [OpenBLAS GEMV interface](../../vendor/openblas/interface/gemv.c) · [OpenBLAS complex GEMV](../../vendor/openblas/interface/zgemv.c)
- **Level 3 beyond GEMM.** Rust workspace TRSM accelerates eligible rectangular updates, while the public diagonal solve uses a Rust register or generic kernel. OpenBLAS packs the diagonal and fuses the triangular solve and update inside its SME kernels for real and complex variants. Rust has direct native rank-update paths for limited coefficient, layout and shape combinations. Other cases use GEMM rectangles and separate diagonal handling. OpenBLAS’s symmetric and Hermitian drivers reflect the stored triangle while packing. Rust has that packing path for portable DSYMM and stages dense panels on other paths. [Rust triangular drivers](../../src/level3/triangular.rs#L358) · [Rust rank updates](../../src/level3/rank_update.rs#L124) · [Rust symmetric multiplication](../../src/level3/symmetric.rs#L37) · [OpenBLAS fused triangular kernel](../../vendor/openblas/kernel/arm64/trsm_kernel_sme2.c#L128)

## Reproduction and further coverage

The trace and timing sets are separate. The supplemental fixtures select representative sizes and variants rather than exhaustively enumerating every valid stride, coefficient, precision and layout. The raw runs, Instruments traces, CSV exports and scratch diagnostic drivers are under `target/m4-full-profile.BS7CM3`. Run the standard four-backend sweep with this command.

```sh
./scripts/benchmark --thread-sweep --mode all --sample-ms 100 --rounds 3 --repeats 2
```

The CPU Counters and Metal System Trace runner accepts exact case IDs and worker caps. The audit uses both local core types and records the actual backend route for each case. Source review also covered the separate structured LU, eigenvalue, SVD and refinement modules, which have no direct measurements in the five official fixtures. [Official cases at 2,000](../../target/m4-full-profile.BS7CM3/cases-2000.txt) · [Official cases at 4,000](../../target/m4-full-profile.BS7CM3/cases-4000.txt) · [Instruments runner](profile-blas-threads.py) · [LAPACK module inventory](../../src/lapack.rs#L38)
