# BLAS and LAPACK benchmark progress

## December 23 follow-up tuning

SGEMM uses a cache-blocked 16-by-64 SME2 tile for eligible medium-sized products and accumulates directly into the output for the unscaled `C += A B` case. DGEMM uses grouped vector loads on the direct path. Cholesky uses a smaller panel at medium orders and reuses its packed factors. QR applies reflectors to batches of trailing columns and computes normal-range reflector lengths directly.

Three independent Apple M4 processes measured the five 2,000-square cases. Each process had three rotated rounds and one CPU worker per arm. Values are the median of the process medians in milliseconds.

| Routine | Previous Rust SME | OpenBLAS | Current Rust SME | Current Rust with Metal |
| --- | ---: | ---: | ---: | ---: |
| SGEMM | 11.31 | 9.93 | 10.19 | **7.80** |
| DGEMM | 40.10 | **35.81** | 39.36 | 39.38 |
| LU | 29.79 | **21.50** | 29.03 | 28.96 |
| Cholesky | 10.56 | 10.47 | 9.96 | **9.59** |
| QR | 64.53 | 59.93 | 55.48 | **55.27** |

Both Rust configurations led OpenBLAS on QR and Cholesky at this order. The Metal configuration used the GPU for SGEMM and the native CPU path for the other four routines. All 45 case/backend validation checks passed. [Quick comparison report](target/parity-candidate-2000/report/report.md) · [Paired observations](target/parity-candidate-2000/report/observations.csv)

In the complete 21-case CPU sweep, native Rust QR led at all four orders from 2,000 to 8,000. At 8,000 it took 2.99 s versus 3.39 s for OpenBLAS. The accumulating SGEMM example improved from 26.70 ms in the previous native run to 23.32 ms versus 21.25 ms for OpenBLAS. OpenBLAS still led native GEMM and LU across the sweep, and Cholesky at 4,000 and larger. A separate Metal sweep led on all five SGEMM cases by 1.31–1.55×. The two sweeps passed 52 validation checks. [Native sweep](target/parity-candidate-native/run-01/comparison.csv) · [Metal SGEMM sweep](target/parity-candidate-metal/run-01/comparison.csv)

## December 23 benchmark replacement and performance results

`blas_compare` is the sole Cargo benchmark. It contains the 66 matrix cases from Intel's oneMKL 2026.2 GEMM and LAPACK charts plus the worked SGEMM example. The default sweep covers 21 cases through order 8,000. `--all-sizes` includes every published order. The worked example uses Intel's operands, one warmup call, and 100 timed accumulating calls per round. [Benchmark guide](experiments/performance/blas-comparison.md)

The Apple M4 runs used one CPU worker and the same VORTEXM4 OpenBLAS build. Each median covers three rotated rounds. The native sweep validated 42 case/backend pairs. A separate Metal sweep validated 10 pairs and used the GPU for all five SGEMM cases.

| 4,000-square routine | Original native Rust ms | Optimized native Rust ms | Paired OpenBLAS ms |
| --- | ---: | ---: | ---: |
| DGEMM | 652.93 | 311.29 | 284.92 |
| DGETRF | 332.46 | 175.12 | 143.12 |
| DPOTRF | 196.02 | 73.50 | 67.60 |
| DGEQRF | 634.18 | 471.88 | 460.71 |

FP64 GEMM uses bounded packed panels and accumulates eligible updates directly in SME. LU uses wider panels. Cholesky solves triangular systems in place and applies packed rank-k updates to the stored triangle. QR uses packed reflectors and a compact block transform.

Across the CPU sweep, native Rust ran 9–13% longer than OpenBLAS for DGEMM, 21–38% longer for LU, and 3–20% longer for Cholesky. The QR recheck validated eight more case/backend pairs and reproduced the lead at 6,000 and 8,000. Native Rust QR latency was 7% lower at 6,000 and 9–10% lower at 8,000 across the two processes. OpenBLAS led QR at 2,000 and 4,000.

Metal ran 1.35–1.57× as fast as its paired OpenBLAS for SGEMM. The worked example measured 14.66 ms on Metal versus 21.17 ms for OpenBLAS in the GPU comparison and 26.70 ms on SME versus 21.10 ms for OpenBLAS in the CPU comparison.

[Original-code baseline](target/intel-verification.2Joezr/baseline-small/comparison.csv) · [Native medians](target/intel-verification.2Joezr/native/run-01/comparison.csv) · [Native rounds](target/intel-verification.2Joezr/native/run-01/samples.csv) · [Metal medians](target/intel-verification.2Joezr/metal/run-01/comparison.csv) · [Metal rounds](target/intel-verification.2Joezr/metal/run-01/samples.csv) · [QR recheck](target/intel-verification.2Joezr/qr-repeat/run-01/comparison.csv)

## December 22 benchmark history

### Results at a glance

- The full four-backend pass covered 21 cases and all 84 case/backend validation checks passed. Metal used the GPU for all five SGEMM cases and had the lowest median latency in each.
- At 8,000 square, SGEMM took 399.02 ms on Metal, 611.52 ms on OpenBLAS, 672.79 ms on SME-enabled Rust, and 22,126.67 ms on the portable Rust path.
- In the CPU size sweep, OpenBLAS led on paired median latency for every case. Its QR advantage narrowed from 1.51× at 2,000 to 1.22× at 8,000, while its DGEMM advantage was 2.18× to 2.31× from 4,000 through 8,000.

### Workloads and setup

The suite uses Intel oneMKL's published SGEMM, DGEMM, DGETRF (LU), DPOTRF (Cholesky), and DGEQRF (QR) square sizes of 2,000, 4,000, 6,000, and 8,000. The extra SGEMM case matches the 2,048 × 2,048 × 4,096 shape and α = β = 1 coefficients in Intel's timing example. The local harness supplied the seeded operands and timing protocol on Apple M4. Intel's published Xeon timings use a separate host and multiple concurrent problems. [Intel oneMKL benchmarks](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html#benchmarks) · [Intel SGEMM timing example](https://www.intel.com/content/www/us/en/developer/articles/technical/a-simple-example-to-measure-the-performance-of-an-intel-mkl-function.html)

- The runs used an Apple M4 (Mac16,12) on AC power with Darwin 27.2.0 and one unpinned CPU worker per arm. OpenBLAS was the LP64 VORTEXM4 build of 0.3.34.dev with CBLAS and LAPACKE.
- The Rust builds used a working-tree snapshot based on `1782ad8` and `rustc 1.100.0`. The CPU sweeps enabled `sme2-gemm` and `sme2-gemv`. The four-backend pass enabled `sme2-gemm` and `metal`, with `openblas-bench` for the comparison harness.
- Plain Rust selects the portable CPU path in the same executable. The SME arm uses the native CPU workspace. The Metal arm uses the public Metal workspace for FP32 GEMM and the native CPU paths for DGEMM and LAPACK.
- The GEMM cases share row-major operands. LAPACK compares the same matrix values through row-major Rust and column-major LAPACKE. LU uses a pivoting fixture, Cholesky uses a condition-number-2 positive-definite fixture, and QR uses the harness's standard dense fixture.
- Each backend gets three rotated rounds per case and at least 250 ms per round. A long call can fill a round by itself. Setup, validation, and caller resets are outside the timed interval. Metal includes input staging, GPU completion, and copying the result back.

### Run history

| Run | Cases | Backends | Processes | Timing samples | Validation failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,000 and 4,000 CPU pass, including accumulating SGEMM | 11 | 3 | 6 | 594 | 0 |
| CPU repeat with six new order seeds | 11 | 3 | 6 | 594 | 0 |
| 6,000 and 8,000 CPU extension | 10 | 2 | 3 | 180 | 0 |
| Full four-backend pass | 21 | 4 | 1 | 252 | 0 |
| Targeted four-backend rechecks | 12 | 2–4 per case | 4 | 102 | 0 |

### CPU baseline and repeat

Values are milliseconds per call, reported as the median of the six process medians. The two passes reused the binary, OpenBLAS library, and fixture seed. The repeat used a different case and backend order. The OpenBLAS-versus-SME paired speed ratios moved by at most 1.7%.

| Routine | Size | First OpenBLAS | First plain Rust | First SME Rust | Repeat OpenBLAS | Repeat plain Rust | Repeat SME Rust |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGEMM | 2,000 square | 9.86 | 180.29 | 11.20 | 9.83 | 179.75 | 11.17 |
| DGEMM | 2,000 square | 35.79 | 351.63 | 39.82 | 35.79 | 350.21 | 39.63 |
| SGEMM | 4,000 square | 76.57 | 1524.55 | 81.60 | 76.46 | 1529.80 | 82.23 |
| DGEMM | 4,000 square | 282.55 | 2837.96 | 647.20 | 282.30 | 2846.13 | 644.04 |
| DGETRF | 2,000 square | 21.31 | 145.50 | 44.00 | 21.31 | 145.27 | 44.15 |
| DPOTRF | 2,000 square | 10.11 | 101.93 | 20.29 | 10.14 | 101.86 | 20.05 |
| DGEQRF | 2,000 square | 59.76 | 370.81 | 89.61 | 59.48 | 368.28 | 89.82 |
| DGETRF | 4,000 square | 137.23 | 1233.86 | 328.28 | 137.07 | 1234.19 | 327.40 |
| DPOTRF | 4,000 square | 67.71 | 857.56 | 195.52 | 67.72 | 858.71 | 195.92 |
| DGEQRF | 4,000 square | 460.24 | 3024.47 | 625.84 | 459.27 | 3028.12 | 626.48 |
| SGEMM (β = 1) | 2,048 × 2,048 × 4,096 | 21.01 | 397.86 | 397.90 | 20.99 | 399.58 | 397.67 |

The accumulating SGEMM used the portable CPU route even with SME enabled. Each input has 8,388,608 elements, beyond the 4,194,304-element staging limit. Metal executed that same case on the GPU in the four-backend pass. [FP32 SME staging guard](src/workspace/apple.rs#L227)

### CPU extension to 6,000 and 8,000

The larger-size CPU comparison pairs OpenBLAS with SME-enabled Rust across three processes. Nominal GFLOP/s uses 2mnk for GEMM, 2n³/3 for LU, n³/3 for Cholesky, and 4n³/3 for QR.

| Routine | Order | OpenBLAS ms | Rust ms | OpenBLAS GFLOP/s | Rust GFLOP/s | Rust route |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SGEMM | 6,000 | 277.3 | 289.2 | 1,558.0 | 1,493.9 | SME |
| DGEMM | 6,000 | 950.3 | 2,192.8 | 454.6 | 197.0 | SME |
| DGETRF | 6,000 | 427.5 | 1,091.8 | 336.8 | 131.9 | Portable + SME |
| DPOTRF | 6,000 | 213.0 | 609.1 | 338.1 | 118.2 | Portable + SME |
| DGEQRF | 6,000 | 1,470.7 | 1,924.6 | 195.8 | 149.6 | Portable + SME |
| SGEMM | 8,000 | 602.4 | 708.7 | 1,699.9 | 1,445.0 | SME |
| DGEMM | 8,000 | 2,247.8 | 4,914.0 | 455.5 | 208.4 | SME |
| DGETRF | 8,000 | 977.6 | 2,507.0 | 349.1 | 136.2 | Portable + SME |
| DPOTRF | 8,000 | 488.8 | 1,345.2 | 349.1 | 126.9 | Portable + SME |
| DGEQRF | 8,000 | 3,365.6 | 4,113.1 | 202.8 | 166.0 | Portable + SME |

#### CPU scaling across matrix sizes

Each value is OpenBLAS speed relative to SME-enabled Rust, computed from paired process medians. The smaller-size results come from the six-process repeat.

| Routine | 2,000 | 4,000 | 6,000 | 8,000 |
| --- | ---: | ---: | ---: | ---: |
| SGEMM | 1.14× | 1.08× | 1.05× | 1.17× |
| DGEMM | 1.11× | 2.28× | 2.31× | 2.18× |
| DGETRF | 2.07× | 2.40× | 2.55× | 2.57× |
| DPOTRF | 1.98× | 2.87× | 2.85× | 2.75× |
| DGEQRF | 1.51× | 1.37× | 1.31× | 1.22× |

### Full four-backend timings

These are medians of three rounds in one process. The route columns show what ran. Metal used a CPU route for the 16 DGEMM and LAPACK cases. The focused rechecks below show how the variable cases measured in fresh processes.

| Routine | Size | OpenBLAS ms | Plain Rust ms | Rust with SME ms | Metal ms | SME route | Metal route |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| SGEMM | 2,048 × 2,048 × 4,096, β = 1 | 20.53 | 381.93 | 380.41 | 15.06 | Portable CPU | GPU |
| SGEMM | 2,000 square | 19.77 | 480.41 | 24.54 | 8.51 | SME CPU | GPU |
| DGEMM | 2,000 square | 54.58 | 447.29 | 60.24 | 51.17 | SME CPU | SME CPU |
| DGETRF | 2,000 square | 20.52 | 141.01 | 43.10 | 42.92 | Portable + SME CPU | Portable + SME CPU |
| DPOTRF | 2,000 square | 9.70 | 99.52 | 19.60 | 19.64 | Portable + SME CPU | Portable + SME CPU |
| DGEQRF | 2,000 square | 57.19 | 358.59 | 87.08 | 87.19 | Portable + SME CPU | Portable + SME CPU |
| SGEMM | 4,000 square | 75.53 | 1,505.60 | 79.25 | 55.42 | SME CPU | GPU |
| DGEMM | 4,000 square | 284.14 | 2,840.45 | 610.20 | 790.90 | SME CPU | SME CPU |
| DGETRF | 4,000 square | 132.37 | 1,221.00 | 325.25 | 326.88 | Portable + SME CPU | Portable + SME CPU |
| DPOTRF | 4,000 square | 65.41 | 848.52 | 200.01 | 198.91 | Portable + SME CPU | Portable + SME CPU |
| DGEQRF | 4,000 square | 673.95 | 3,814.29 | 787.96 | 665.59 | Portable + SME CPU | Portable + SME CPU |
| SGEMM | 6,000 square | 308.34 | 8,501.40 | 327.17 | 215.93 | SME CPU | GPU |
| DGEMM | 6,000 square | 1,757.58 | 16,606.78 | 2,682.53 | 2,861.87 | SME CPU | SME CPU |
| DGETRF | 6,000 square | 419.18 | 4,244.71 | 1,067.28 | 1,077.60 | Portable + SME CPU | Portable + SME CPU |
| DPOTRF | 6,000 square | 209.08 | 3,129.11 | 852.67 | 760.29 | Portable + SME CPU | Portable + SME CPU |
| DGEQRF | 6,000 square | 1,444.73 | 10,482.45 | 1,858.01 | 1,872.16 | Portable + SME CPU | Portable + SME CPU |
| SGEMM | 8,000 square | 611.52 | 22,126.67 | 672.79 | 399.02 | SME CPU | GPU |
| DGEMM | 8,000 square | 2,321.79 | 39,437.75 | 4,998.01 | 6,539.87 | SME CPU | SME CPU |
| DGETRF | 8,000 square | 943.26 | 10,484.43 | 2,484.74 | 2,473.21 | Portable + SME CPU | Portable + SME CPU |
| DPOTRF | 8,000 square | 472.87 | 6,494.14 | 1,739.82 | 1,369.09 | Portable + SME CPU | Portable + SME CPU |
| DGEQRF | 8,000 square | 3,320.62 | 25,287.82 | 4,021.28 | 4,027.11 | Portable + SME CPU | Portable + SME CPU |

### Targeted rechecks

A case entered the recheck when at least one arm's maximum round latency exceeded 1.25 times its minimum. The rechecks repeated the affected arms alongside OpenBLAS and included Metal for every SGEMM recheck. A dash marks an arm outside the targeted group. Six of the twelve cases still exceeded the timing-spread threshold in at least one measured arm. The full-pass values remain above so both observations are visible.

| Routine | Size | OpenBLAS ms | Plain Rust ms | Rust with SME ms | Metal ms | SME route | Metal route |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| SGEMM | 2,000 square | 9.58 | 175.92 | 11.02 | 7.95 | SME CPU | GPU |
| DGEMM (variable) | 2,000 square | 36.44 | 344.70 | 38.71 | 38.73 | SME CPU | SME CPU |
| SGEMM | 4,000 square | 76.46 | — | — | 51.65 | — | GPU |
| DGEMM | 4,000 square | 282.62 | — | 639.10 | 632.45 | SME CPU | SME CPU |
| DGETRF | 4,000 square | 135.39 | — | — | 324.94 | — | Portable + SME CPU |
| DGEQRF (variable) | 4,000 square | 457.78 | 3,051.22 | 615.04 | 626.96 | Portable + SME CPU | Portable + SME CPU |
| SGEMM (variable) | 6,000 square | 274.87 | — | 300.89 | 182.56 | SME CPU | GPU |
| DGEMM (variable) | 6,000 square | 1,707.52 | — | — | 2,828.97 | — | SME CPU |
| DPOTRF | 6,000 square | 208.46 | 3,003.36 | 625.19 | 601.69 | Portable + SME CPU | Portable + SME CPU |
| DGEMM (variable) | 8,000 square | 2,226.12 | — | 5,698.05 | — | SME CPU | — |
| DGETRF (variable) | 8,000 square | 960.61 | — | 2,943.69 | — | Portable + SME CPU | — |
| DPOTRF | 8,000 square | 482.27 | — | — | 1,378.61 | — | Portable + SME CPU |

The 2,000-square SGEMM recheck measured 9.58 ms for OpenBLAS, 175.92 ms for plain Rust, 11.02 ms for SME Rust, and 7.95 ms for Metal. Its CPU times tracked the earlier six-process baseline more closely than the full four-backend pass.

### Run artifacts

The tables above are copied from the recorded results. The local artifacts under `target/` include raw timing rounds, validation logs, run plans, and fixture patches.

- Initial CPU pass. [Summary](target/intel-workloads.NZguXr/RESULTS.md) · [Paired data](target/intel-workloads.NZguXr/cpu/report/observations.csv) · [Plan](target/intel-workloads.NZguXr/cpu/plan.json)
- CPU repeat. [Summary and throughput](target/intel-rerun.9Z20Yr/RESULTS.md) · [Paired data](target/intel-rerun.9Z20Yr/cpu/report/observations.csv) · [Plan](target/intel-rerun.9Z20Yr/cpu/plan.json)
- Larger CPU sizes. [Summary](target/intel-large.SmhuPD/RESULTS.md) · [Paired data](target/intel-large.SmhuPD/cpu/report/observations.csv) · [Plan](target/intel-large.SmhuPD/cpu/plan.json)
- Four-backend pass. [Summary and recheck links](target/intel-four-backends.A75Rnv/RESULTS.md) · [All comparison medians](target/intel-four-backends.A75Rnv/cpu/run-01/comparison.csv) · [Raw timing rounds](target/intel-four-backends.A75Rnv/cpu/run-01/samples.csv) · [Plan](target/intel-four-backends.A75Rnv/cpu/plan.json)
