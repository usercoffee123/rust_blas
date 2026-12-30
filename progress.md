# BLAS and LAPACK benchmark progress

## December 30 extended run

### Run log

- 21:15 UTC — Pushed the seven completed commits through 843b2e1 and verified the remote branch. Started clean builds for the six-worker and single-worker comparisons. Next up are FP32 values-only SVD and symmetric and Hermitian indefinite solves.
- 21:19 UTC — The first 49 of 84 six-worker measurements passed validation. Queued isolated tests for FP32 values-only SVD, multi-RHS indefinite solves and mirrored matrix-vector products. Builds and timing runs share a hardware lock.
- 21:24 UTC — All 84 measurements in the [six-worker sweep](experiments/performance/results/epyc-blackwell-2026-12-30/843b2e1-6t.csv) validated. Native Rust won 5 of 21 pairs, four by over 5%, with a median paired speedup of 0.921×. AVX2 won four and portable Rust won none. The 25 focused SVD and solve tests passed.
- 21:25 UTC — All [34 SVD and indefinite solve comparisons](experiments/performance/results/epyc-blackwell-2026-12-30/svd-indefinite.csv) validated across three two-round blocks. Of those, 30 improved by over 5% against 843b2e1. The updated Rust build beat OpenBLAS on 16 cases, 12 by over 5%. FP32 values-only SVD at 192 × 96 fell from 3.47 ms to 0.498 ms. Complex FP32 symmetric solves at 512² with 16 right-hand sides fell from 4.44 to 1.72 ms.
- 21:29 UTC — The initial 35 matrix-vector cases validated. Large packed Hermitian products ran about 3× faster, but the 65-element real FP32 packed case went from 0.55 to 0.69 µs. Holding the patch for a second trial with fused AVX2 and AVX-512 updates. The full single-worker run on 843b2e1 has validated its first 1,260 measurements.
- 21:33 UTC — All first 804 fixtures validated across native, AVX2, portable Rust and OpenBLAS. The 1,024 × 512 DGELS timing was unusually slow. Queued a matched rerun of 25 QR, least-squares and SVD cases to separate timing spread from regressions.
- 21:38 UTC — The [843b2e1 single-worker sweep](experiments/performance/results/epyc-blackwell-2026-12-30/843b2e1-1t.csv) finished with 672 native wins in 1,401 valid pairs, unchanged from 5bf42fe. Of those wins, 517 exceeded 5%. Median paired speedup was 0.995×. All 4,212 Rust measurements validated. The three invalid results were OpenBLAS DSDOT at length 32, CROTG and ZROTG.
- 21:41 UTC — The [22-case LU repeat](experiments/performance/results/epyc-blackwell-2026-12-30/lu-widths.csv) validated in three blocks. Rust won 18 pairs against OpenBLAS, 15 by over 5%. FP64 GETRS with eight RHS at 1,024² fell from 1.20 to 0.306 ms. The 2,048² workflow with 32 repeated eight-RHS solves fell from 320 to 201 ms. The expanded tests cover 1, 8, 16 and 32 RHS, padded factors, pivots and partial tiles.
- 21:42 UTC — The [25-case recheck](experiments/performance/results/epyc-blackwell-2026-12-30/qr-gap-recheck.csv) compared 5bf42fe with 843b2e1. The 1,024 × 512 DGELS slowdown did not repeat. Medians were 29.64 and 29.63 ms. Three pivoted QR cases improved by 7.6–15.6% in speed. No case lost more than 5%.
- 21:44 UTC — The integrated trial passed 362 all-feature workspace tests, 306 combined-feature tests, 205 default tests and 38 Python benchmark tests. Formatting, strict x86 and CUDA backend Clippy checks, and portable Apple target compilation passed. The added indefinite solve test checks row padding for both triangles.
- 21:46 UTC — The [selected matrix-vector kernels](experiments/performance/results/epyc-blackwell-2026-12-30/mirrored-mv.csv) improved 35 of 35 medians against 843b2e1, with 34 gains above 5%. Rust beat OpenBLAS on 30 cases, 29 by over 5%. Specializing upper and lower storage separately recovered both small FP32 regressions. The 2,048² complex FP64 Hermitian product fell from 4.58 to 1.31 ms. Dense real symmetric products still trail OpenBLAS.
- 22:28 UTC — Added three padded FP32 SYMV cases and three lower-triangle FP64 cases. All 17 dense and packed cases validated for native Rust, AVX2 and OpenBLAS across three two-round blocks. FP32 order 65 stayed portable and order 68 reached AVX-512. Native Rust beat OpenBLAS by 29% and 27% in throughput at FP32 orders 512 and 1,024. The new padded 833² Cholesky test passed with eight workers.
- 22:29 UTC — The [seven HERK comparisons](experiments/performance/results/epyc-blackwell-2026-12-30/small-herk.csv) against 6f9c3ab validated over three two-round blocks. Reusing the x86 diagonal GEMM tile at orders 64–127 cut CHERK at 65 × 69 from 64.28 to 37.57 µs and ZHERK at 100 × 100 from 314.70 to 179.83 µs. OpenBLAS remained faster on both. All 32 x86 plus threading Level 3 tests passed.
- 22:33 UTC — Held back the six-worker DPOTRF patch that rounded interior row boundaries to multiples of 16. The [first run](experiments/performance/results/epyc-blackwell-2026-12-30/cholesky-band-trial.csv) against 6f9c3ab overlapped compilation in the first baseline block. The [isolated repeat](experiments/performance/results/epyc-blackwell-2026-12-30/cholesky-band-repeat.csv) alternated the two Rust builds in three pairs of two-round runs. The median paired speedup fell to 1.009× at order 6,000 and 0.891× at 8,000. All four orders validated.
- 22:34 UTC — The [AVX-512 alignment trial](experiments/performance/results/epyc-blackwell-2026-12-30/symv-alignment.csv) uses a masked prefix on strips of at least 16 vectors when the first two matrix rows have matching offsets within a cache line. Five alternating pairs against the cfa965e kernels on [CPU 80](experiments/performance/results/epyc-blackwell-2026-12-30/symv-alignment-cpu80.csv) and [CPU 112](experiments/performance/results/epyc-blackwell-2026-12-30/symv-alignment-cpu112.csv) showed 6.4–9.4% higher median paired throughput at order 1,024 for both dense FP64 triangles. The packed upper 1,024 case measured 0.486× on CPU 80 and 1.001× on CPU 112. An [isolated CPU 80 repeat](experiments/performance/results/epyc-blackwell-2026-12-30/symv-packed-recheck.csv) with five pairs of three 100 ms rounds measured 1.017×. Timing spread remains high. All 363 all-feature workspace, 205 default and 38 Python benchmark tests passed, along with formatting and strict x86 Clippy.
- 22:41 UTC — Split the [cuBLAS handle](backends/cuda/src/cublas.rs) and [Rust PTX launcher](backends/cuda/src/rust_kernel.rs) into feature-gated modules with a common device job. All three feature combinations passed strict Clippy and backend unit tests. The 15 GPU-required integration cases and their 15 hidden-device fallback runs passed.
- 22:44 UTC — Extended QR checks for narrow right-hand sides, including poisoned unused entries, partial reflector groups, row padding and complex transpose modes. The focused suites passed 24 x86 plus threading and 23 default tests on the original kernels.
- 22:47 UTC — Moved host layout checks and reusable buffers into [staging](backends/cuda/src/staging.rs). Both upload and download use the same checked row copier. The three feature combinations passed 9 unit test runs, 15 GPU executions, 15 fallback executions and strict Clippy.
- 22:49 UTC — The [21 real QR and least-squares comparisons](experiments/performance/results/epyc-blackwell-2026-12-30/real-apply-q.csv) validated in three two-round blocks against 4f87644. Packing four adjacent reflector columns together reduced 1,024 × 256 DORMQR from 416 to 204 µs with one right-hand side and from 964 to 645 µs with eight. Eleven cases gained over 5% and none lost over 2%. The narrow path reuses the x86 projection kernel when available. All 24 x86 plus threading and 23 default focused tests passed.
- 22:51 UTC — All [14 complex QR and least-squares comparisons](experiments/performance/results/epyc-blackwell-2026-12-30/complex-apply-q.csv) validated in three two-round blocks against 4f87644. Transposing narrow outputs for contiguous projections reduced 384 × 128 ZUNMQR with 16 right-hand sides from 1,004 to 370 µs. OpenBLAS measured 433 µs. Requiring at least 512 bytes per packed column avoided the first trial’s small FP32 slowdown. The tests cover all three transpose modes on both sides.
- 22:53 UTC — The [CUDA workspace](src/backend/cuda.rs) now supplies the launcher with an initialized device. A regression test verifies that a failed probe is cached and CPU fallback applies beta correctly. All three builds passed their workspace, GPU-required and hidden-device tests. NVIDIA Compute Sanitizer memcheck reported zero errors across all six combined-feature GPU tests. Kernel source, embedded PTX and public CUDA APIs are unchanged.
- 22:54 UTC — Added 33 FP32 Cholesky cases to the exhaustive tier. The new POTRF and POTRS fixtures preserve the specified condition number of two by skipping the diagonal replacement used for unconditioned inputs. All 40 baseline cases validated on native Rust, AVX2 and OpenBLAS across three blocks.
- 23:09 UTC — Added [AVX-512 partial pivoting](backends/x86/src/lu.rs) for packed FP64 LU panels with 32 columns and at least 128 rows, retaining the scalar fallback. Both focused x86 LU tests passed. The new test matched scalar pivots, singularity reports and factor bits for 128–135 rows and covered ties, zero and subnormal pivots. Formatting passed. Performance comparisons remain pending.

## December 30 follow-up from e7666f4

### CPU follow-up

The [40-case comparison](experiments/performance/results/epyc-blackwell-2026-12-30/cpu-follow-up.csv)
ran on CPU 80 of the EPYC 9554. The baseline uses the same implementation
as e7666f4. Each build ran three blocks of two rounds with a 20 ms sample
floor and one worker. All cases validated. Rust improved on 35 of 40
medians, with 23 speedups above 1.05×. Against OpenBLAS, the updated
build won 22 cases, 19 by more than 5%. The CSV reports median paired
OpenBLAS speedups, which can differ from ratios of separate medians.
These targeted cases do not update the full-suite counts below.

| Workload | Before ms | After ms | OpenBLAS ms |
| --- | ---: | ---: | ---: |
| LU solve, 2,048², one RHS | 1.171 | 0.840 | 1.156 |
| Prepared LU, 2,048², 32 RHS, eight solves | 75.03 | 38.61 | 67.25 |
| LU factorization, 2,048² | 139.34 | 134.44 | 124.79 |
| Complex eigenvectors, 512² | 646.07 | 508.21 | 474.84 |
| Real pivoted QR, 1,024² | 127.92 | 115.18 | 75.36 |
| Rank-deficient regression, 8,192 × 256, one RHS | 163.86 | 136.13 | 80.20 |
| Rank-deficient regression, 8,192 × 256, eight RHS | 204.23 | 145.16 | 84.54 |

The earlier baseline measured 592 ms for complex eigenvectors and 173 ms
for the eight-RHS regression. Both improved in the repeat comparison,
but the size of the gain is sensitive to baseline variation. The two
4,096 × 128 regression cases changed by less than 2%.

The new FP64 LU solver updates blocks of 16 rows for one right-hand side.
For 32 right-hand sides it solves four rows together. The LU panel
factorization now searches for the next pivot while updating the current
column. A test compares the fused path against the original algorithm
through a tied maximum and a singular column. The NEON update is unchanged.

Real pivoted QR uses x86 vector operations for reflectors with 128 to
2,048 elements. Longer columns retain the four-row update. Complex
reflectors use x86 row updates during Hessenberg reduction. Strided
complex norms accumulate four pairs of FP64 sums and fall back to
ordered scaling for exceptional inputs. At 4,096 elements with stride
four, FP64 fell from 10.37 to 2.28 µs and FP32 from 7.23 to 1.71 µs.
FP32 still trails OpenBLAS at 1.20 µs. Neither contiguous control
regressed by more than 1%.

### LU and Schur profiles

An instrumented build ran four times on deterministic dense random
inputs. The figures below are medians of the last three runs. With six
workers on CPUs 88–93, outer LU panels and pivot handling took 20.92 ms
at order 2,000 and 309.45 ms at order 8,000. The corresponding outer
trailing updates took 33.61 and 1,334.70 ms. The latter remains the
largest part of the 8,000² factorization. Separate 32-column leaf tests
measured 332 to 280 µs at 2,000 rows and 1,530 to 1,269 µs at 8,000.

At order 512, complex Hessenberg reduction took 98.16 ms, basis
rotations took 138.87 ms and the remaining Schur work took 255.86 ms.
These times exclude subsequent eigenvector recovery.

### FP64 GEMV

The [six GEMV comparisons](experiments/performance/results/epyc-blackwell-2026-12-30/gemv-follow-up.csv)
used five blocks of two rounds with a 50 ms sample floor on CPU 80.
All validated. The combined build won three cases against OpenBLAS,
two by more than 5%. The AVX-512 kernel now streams one row at a time
for long FP64 rows in the 4–16 MiB range. At 1,024², rotating padded
inputs fell from 164.11 to 152.52 µs and rotating contiguous inputs
from 181.80 to 172.72 µs. Hot padded inputs rose from 108.77 to
111.09 µs. The isolated trial took 108.73 µs, so a hot-input gain
remains unconfirmed.

### Rust CUDA with transposed B

The [six-block measurements](experiments/performance/results/epyc-blackwell-2026-12-30/cuda-transpose-b.csv)
cover FP32 A·Bᵀ with and without prepared B on Blackwell. At order 2,048,
prepared Rust time fell from 13.71 to 5.05 ms. Without preparation it
fell from 14.62 to 5.85 ms. At 513, the existing path stayed within 1%.
cuBLAS remained faster in all eight comparisons. The new path uses an
extra device buffer the size of B and falls back to the original kernel
if allocation fails. Both paths use the existing host transfers.

All six CUDA tests passed with the GPU required, hidden, and with both
engines compiled. Compute Sanitizer reported zero memory errors. The
standalone Rust example loaded neither cuBLAS nor NVRTC.

### Verification

The final implementation at d3cd0b7 passed 359 all-feature workspace
tests and 203 default tests in release mode. Formatting, strict x86
and CUDA backend Clippy checks, and all 38 Python benchmark tests
passed. The main crate still has existing Clippy warnings. The
portable Rust tests compiled
for aarch64-apple-darwin. The Apple backend Rust code also passed a
separate cross-check with native build scripts omitted. The 102 Linux
fallback checks passed. The new macOS CI job covers SME, SME2 and Metal
dispatch. Native compilation and execution still require an Apple host.

## Rust CUDA and CPU follow-up from c859233

The host has a 6.8 CPU quota and 31 GB memory limit. CUDA development uses GPU 0 and CPUs 72–73. CPU benchmarks run sequentially after compilation. Each run records the worker hashes, validation status and timing data under `target/round2`.

### Full results on 5bf42fe

Native Rust won **672 of 1,401 valid single-worker pairs (48.0%)** and
**4 of 21 six-worker pairs (19.0%)**. The first figure rose from 530 in
the original sweep and 602 on `56f270c`. Both 80% and 75% targets remain
open. These are one-block comparisons with a 5 ms sample floor. Among
single-worker pairs, 143 changed from a loss to a win since `56f270c`,
while 73 moved the other way. Small changes can reflect measurement noise.

| Workers | Rust provider | Wins | Wins above 5% | Median OpenBLAS time ÷ Rust time |
|---:|---|---:|---:|---:|
| 1 | Native | 672 | 526 | 0.993× |
| 1 | AVX2 | 584 | 464 | 0.963× |
| 1 | Portable | 420 | 368 | 0.683× |
| 6 | Native | 4 | 1 | 0.920× |
| 6 | AVX2 | 1 | 0 | 0.796× |
| 6 | Portable | 0 | 0 | 0.159× |

All 4,212 Rust measurements passed in the [single-worker sweep](experiments/performance/results/epyc-blackwell-2026-12-30/5bf42fe-1t.csv).
OpenBLAS 0.3.26 again failed DSDOT at length 32, CROTG and ZROTG.
Those three pairs are excluded. Validation tolerances were unchanged.

| Family | Valid pairs | Wins on 56f270c | Wins on 5bf42fe | Updated wins above 5% |
|---|---:|---:|---:|---:|
| Level 1 | 291 | 156 | 149 | 106 |
| Level 2 | 262 | 104 | 134 | 117 |
| Level 3 | 260 | 80 | 103 | 49 |
| LAPACK | 459 | 197 | 211 | 199 |
| Workflows | 129 | 65 | 75 | 55 |

In the full sweep, Rust won 24 of 48 symmetric and Hermitian updates
and all 16 FP64 values-only SVD cases. The largest extra times were
127.5 ms for 512² complex eigenvectors, 87.1 ms for 4096² DGEMM and
83.5 ms for the 8192×256 rank-deficient regression with eight right-hand
sides. By ratio, FP32 192×96 SVD was 6.55× slower, complex norm at stride
four was 5.94× slower, and the 512² complex symmetric solve with 16
right-hand sides was 5.88× slower.

### Updated six-worker comparison on 5bf42fe

All 84 measurements passed validation. In the [21-case sweep](experiments/performance/results/epyc-blackwell-2026-12-30/5bf42fe-6t.csv),
native Rust won **4 of 21** cases. The median paired speedup rose from
0.703× to 0.920×. The implementation and validation thread policy both
changed. The sweep cannot separate their contributions.

| Workload | Rust | OpenBLAS | OpenBLAS time ÷ Rust time |
|---|---:|---:|---:|
| DGEMM 2000² | 51.9 ms | 54.6 ms | 1.0505× |
| QR 6000² | 1746.2 ms | 1748.8 ms | 1.0015× |
| QR 8000² | 3952.7 ms | 4053.2 ms | 1.0254× |
| Cholesky 4000² | 102.9 ms | 105.0 ms | 1.0203× |

These are all four wins. Only DGEMM exceeded 5%, by a small margin.
The largest losses were 8000² LU (512 ms extra), 8000² DGEMM (256 ms)
and 6000² LU (249 ms). The 2000² LU case took 3.18× OpenBLAS time.
The 75% target remains open.

### Matched six-worker repeats

The [eight-case comparison](experiments/performance/results/epyc-blackwell-2026-12-30/confirm.csv)
used three blocks per revision with the same validation timeout on both.
At 4000², Cholesky fell from 172.99 to 108.63 ms and LU from 272.78 to
252.83 ms. OpenBLAS won both repeat comparisons. DGEMM at 2000² was
the sole Rust win out of eight, by 2.2%. No win cleared 5%.

SGEMM at 2000² rose from 27.08 to 32.63 ms, and LU at 2000² rose from
59.66 to 69.03 ms. Individual block times varied substantially. These
runs give a more cautious estimate than the synthetic factorization tests.

The [longer 2000² check](experiments/performance/results/epyc-blackwell-2026-12-30/near2k.csv)
used five blocks of five rounds on each revision. The LU and SGEMM
slowdowns did not reproduce. LU went from 57.47 to 56.24 ms, SGEMM
from 26.05 to 25.76 ms, DGEMM from 51.81 to 52.47 ms and Cholesky
from 35.65 to 21.60 ms. Compared with OpenBLAS, only SGEMM won (1.002×).
That margin is too small to establish a reliable lead.

### Repeated checks on the combined build

All [91 selected single-worker pairs](experiments/performance/results/epyc-blackwell-2026-12-30/verifiedpanel.csv)
validated in three blocks of two rounds. Rust won 50 cases, 45 by more
than 5%. Median paired speedup was 1.048×. By group, Rust won 24/48
rank updates, 14/16 FP64 values-only SVD cases, 7/17 GEMMs, 3/6 GEMVs
and 2/4 complex eigen cases. At widths 63, 64 and 65, SGEMM took 24.18,
24.70 and 28.53 ms. Only width 63 beat OpenBLAS. The 512² complex
eigenvector calculation took 609.82 ms, still 133.98 ms behind OpenBLAS.

Both rotating 1024² GEMV cases won by about 47% in speedup. With hot
padded data Rust took 126.69 µs, a 0.883× speedup. The hot-input loss
remains open.

Rust also won **8 of 12** [solve checks](experiments/performance/results/epyc-blackwell-2026-12-30/solvecheck.csv)
by over 5%. All six single-RHS and prepared Cholesky cases won, with
speedups from 1.69× to 3.62×. LU won the two 512² prepared workflows
and lost the 2048² prepared workflow and all three single-RHS cases.

### First full comparison on 56f270c

On one worker, Rust won **602 of 1,401** valid comparisons (43.0%).
461 wins exceeded 5%. Median paired speedup was 0.973×. OpenBLAS failed
validation for DSDOT at length 32, CROTG and ZROTG. All three Rust
providers passed those cases. The largest extra times were 163 ms for
512² complex eigenvectors and 143 ms for 4096² DGEMM. CHER at 512 had
the largest relative loss at 18.24× OpenBLAS time.

At six workers Rust won **4 of 21** pairs, including one above 5%.
All 84 provider measurements validated. Median speedup was 0.703×.
At order 8000, QR took 2.05 s longer than OpenBLAS, LU 698 ms longer,
and Cholesky 472 ms longer. The full sweeps use one block with a 5 ms
minimum sample, so close calls can change between runs.

The first threaded measurements include interference from OpenBLAS
validation workers. With the same four-worker Rust binary, the median
first-round 1024² DGEMM across five launches fell from 21.14 to 10.54 ms
when idle validators released the CPU sooner. Round five took 10.45 and
10.38 ms respectively. The [updated runner](experiments/performance/benchmark-suite.md)
records this setting and leaves timed OpenBLAS processes unchanged.

### Rust CUDA on Blackwell

The optional `cuda-rust` feature uses a Rust device kernel and the NVIDIA
driver. It supports FP32 GEMM, transposed operands, padded host rows,
alpha and beta, and reused device weights. Building the host uses stable
Rust and embedded PTX. Nightly regeneration reproduced the PTX byte for
byte. The [standalone example](examples/cuda_rust.rs) loaded neither cuBLAS
nor NVRTC in the loader trace. With both features enabled, select
`CudaWorkspace::rust()` explicitly. The existing `cuda` feature and
`CudaWorkspace::new()` still allow the cuBLAS engine.

The first version used a 4×4 register tile. The updated kernel uses 8×4
for ordinary B and computes the transposed product in swapped coordinates
when B is transposed. The following [paired GPU measurements](experiments/performance/results/epyc-blackwell-2026-12-30/cuda.csv)
used a Blackwell RTX PRO 6000 Server Edition MIG 1g.24gb. Values are
medians over six blocks of nine calls after three warm-ups. Each call
includes staging, transfers and synchronization. Reuse excludes the first
upload of B. Inputs are small integers so every output can be compared
exactly. All comparisons passed and neither engine fell back to the CPU.

| FP32 product | B reused | First Rust | Updated Rust | cuBLAS in updated run |
|---|---|---:|---:|---:|
| 256² | No | 129.6 µs | 115.9 µs | 70.3 µs |
| 513² | No | 300.7 µs | 291.5 µs | 231.5 µs |
| 1024² | No | 1.252 ms | 1.183 ms | 0.915 ms |
| 1024² | Yes | 0.971 ms | 0.897 ms | 0.656 ms |
| 2048² | Yes | 4.987 ms | 4.693 ms | 3.155 ms |
| 1024², both transposed | Yes | 3.474 ms | 0.949 ms | 0.624 ms |
| 2048², both transposed | Yes | 30.657 ms | 5.719 ms | 3.194 ms |

The largest improvement in this table is 5.36× over the first Rust
kernel. cuBLAS still won every matched median. Five integration tests
passed with the GPU required, five with it hidden and five with both
engines enabled. Compute Sanitizer reported zero memory errors.

### CPU follow-up after the first sweep

The [targeted data](experiments/performance/results/epyc-blackwell-2026-12-30/targeted.csv)
use three two-round blocks per case. The baseline was `56f270c`. Each
candidate was tested separately except that the GEMM tail kernel also
uses the packing change.

| Workload | Before | Candidate |
|---|---:|---:|
| SGEMM 4096×63×4096 | 31.30 ms | 24.78 ms |
| SGEMM 4096×64×4096 | 31.20 ms | 23.87 ms |
| SGEMM 4096×65×4096 | 40.35 ms | 28.80 ms |
| SGEMM 2048×16×2048 | 3.88 ms | 1.87 ms |
| CHER 512, padded | 254.40 µs | 51.05 µs |
| DSPR 512 | 215.78 µs | 25.78 µs |
| DGESVD 256×128, values | 14.70 ms | 0.91 ms |
| DGESVD 192×96, values | 6.07 ms | 0.46 ms |

All 48 symmetric and Hermitian update medians improved. Rust went from
zero to 25 wins in that subset. The FP64 values-only SVD candidate won
15 of 16 comparisons, up from four. Three small SVD medians regressed
by 4–8%. The new path uses the smaller Gram matrix, limits its order to
512, and retains the condition-number cutoff below eight. Ill-conditioned
cases still use the existing fallback.

In separate six-worker diagnostics, the lower Cholesky solver reduced
the 4000² median from 226.63 to 95.95 ms. LU fell from 370.45 to 225.23 ms
at 4000² and from 856.61 to 687.47 ms at 6000². These compared interleaved
runs on synthetic matrices with known-solution checks. The full harness
uses different fixtures.

A 12-row GEMM kernel did worse overall than six rows. I excluded one
duplicate build and recompiled that trial before comparing it. The
eight-accumulator GEMV candidate reduced hot padded time from 126.64 to
117.43 µs across ten blocks but slowed rotating and odd-width inputs.
I kept the existing streaming implementation.

### Initial CPU improvements over c859233

The first targeted tests compared the CPU changes leading up to
`56f270c` with `c859233`. Both versions used the
same cached OpenBLAS 0.3.26 with system LAPACKE. The table shows median
latencies from three blocks, with five longer blocks for the 1024² GEMV
cases. Each version ran separately. Small differences can reflect noise.

| Workload | Workers | Before | After |
|---|---:|---:|---:|
| Cholesky 2000² | 6 | 54.15 ms | 36.50 ms |
| Cholesky 4000² | 6 | 238.14 ms | 210.10 ms |
| LU 4000² | 6 | 377.96 ms | 376.19 ms |
| DGEMM 4000² | 6 | 452.29 ms | 424.44 ms |
| DGEMM 6000² | 6 | 1451.67 ms | 1413.11 ms |
| SGEMM 6000² | 6 | 695.04 ms | 687.49 ms |
| Complex eigenvectors 512² | 1 | 804.14 ms | 601.69 ms |
| Complex eigenvalues 512² | 1 | 377.16 ms | 329.19 ms |
| FP32 complex GEMV 257×253, stride 2 | 1 | 12.00 µs | 7.86 µs |
| FP64 complex GEMV 257×253, stride 2 | 1 | 17.67 µs | 14.00 µs |
| DGEMV 1024², padded, four buffers | 1 | 207.98 µs | 164.59 µs |
| DGEMV 1024², eight buffers | 1 | 283.52 µs | 189.27 µs |
| DGEMV 1024², padded, one buffer | 1 | 110.95 µs | 126.23 µs |

The FP64 streaming path recovered the two rotating-buffer losses. The
single-buffer padded case regressed by 14%. LU changed little and the
512² complex eigenvector case still trails OpenBLAS. The larger 2048²
and 4096² GEMV cases retain the four-row path.

### Diagnostic profiles

A separate instrumented build ran four times on synthetic inputs. These are
the medians of the last three runs. On six workers, the 2048² LU panel phase
took 22.65 ms and trailing updates took 59.73 ms. Cholesky spent 24.11 ms
on panel work and 31.13 ms on updates. These measurements exclude RHS solves.
In the single-thread 512² complex Schur calculation, reduction took 184 ms,
basis rotations took 112 ms and other iteration work took 250 ms. Fine-grained
timers add overhead.

For single-thread FP32 products with M = K = 4096, packing A took 11.8–12.4 ms
at widths 63, 64 and 65. The remaining computation after packing rose from
19.1 ms at 64 to 28.6 ms at 65, consistent with an additional partial tile.

### GEMM scaling on 5bf42fe

Speedups use the median native time with one worker divided by the
median time at each worker count. Each run used three blocks of two
rounds. The machine limits the eight-worker run to 6.8 CPUs. The
[scaling data](experiments/performance/results/epyc-blackwell-2026-12-30/scale2.csv)
include absolute times. More workers did not always help at width 65.

| Matrix product | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| L3-dgemm-1024x1024x1024-nn | 1.00× | 1.86× | 2.75× | 4.04× |
| L3-sgemm-1024x1024x1024-nn | 1.00× | 1.66× | 2.18× | 3.67× |
| L3-sgemm-4096x64x4096-nn-dispatch | 1.00× | 1.93× | 2.21× | 3.99× |
| L3-sgemm-4096x63x4096-nn-dispatch | 1.00× | 1.94× | 2.42× | 5.24× |
| L3-sgemm-4096x65x4096-nn-dispatch | 1.00× | 1.99× | 1.89× | 4.97× |

### Verification on 5bf42fe

Default, combined-feature and all-feature workspace release runs passed
201, 299 and 355 tests respectively. Counts overlap. All 38 Python tests,
workspace formatting, strict x86 Clippy, strict CUDA backend Clippy and
the packaged ndarray consumer passed. Apple Silicon was unavailable.

### Work log

- 2026-12-30 19:20 UTC — Started the Rust GPU backend, threaded GEMM and LU/Cholesky assignments. Building comparison workers from a frozen copy of c859233.
- 2026-12-30 19:25 UTC — The Rust-only CUDA release suite passed four tests on Blackwell and four with the GPU hidden. Completed the baseline CPU comparisons. Candidate timing and correctness checks are running one at a time.
- 2026-12-30 19:30 UTC — Verified all 37 Python benchmark tests. Five repeats reduced the two rotating 1024-square GEMV medians to 165 and 189 µs. The hot padded case slowed from 111 to 126 µs. Running the final release suites, scaling checks and full benchmark inventories.
- 2026-12-30 19:35 UTC — The 1, 2, 4 and 8 worker sweep finished. At eight workers the 1024-square FP32 and FP64 products were 3.75× and 3.28× faster than one worker. The full six-thread comparison is running before the single-thread catalog.
- 2026-12-30 19:40 UTC — The full six-thread comparison has completed the first 15 cases without validation failures. Remaining large cases run on cores 88 through 93. The single-thread sweep waits for the hardware lock.
- 2026-12-30 19:45 UTC — The six-worker sweep validated all 84 measurements. Native Rust won 4 of 21 comparisons. The full single-worker run is underway while we prepare isolated GPU, factorization and scheduling experiments.
- 2026-12-30 19:50 UTC — The first results show several Level 2 rank updates taking 7–12 times as long as OpenBLAS. I prepared a row-based implementation and queued all 48 affected cases alongside 17 GEMM cases. The benchmark lock is still holding back the additional jobs. The first single-thread sweep has recorded 4,464 of 5,616 measurements, including 1 that did not validate.
- 2026-12-30 19:55 UTC — The first four-provider sweep finished on 56f270c. Rust won 602 of 1,401 valid single-worker pairs, including 461 by more than 5%. OpenBLAS alone failed DSDOT-32, CROTG and ZROTG. An isolated experiment showed that idle OpenBLAS validation workers doubled some first-round Rust timings. We are testing a runner fix and retaining the original results.
- 2026-12-30 20:00 UTC — Pushed the code and first report to optimize/rust-cuda-cpu. Packing full A panels in one pass reduced 4096×64×4096 SGEMM from 31.20 to 23.96 ms. Two GPU variants together beat the original Rust CUDA kernel on all 71 measured shape and transfer combinations. Integration tests are next. A duplicated experimental binary was excluded and queued for a clean rebuild.
- 2026-12-30 20:05 UTC — Pushed the row updates, Cholesky solver, CUDA tuning and GEMM tail kernel. All 48 rank-update medians improved and 25 now beat OpenBLAS. The 4000² Cholesky diagnostic dropped from 226.63 to 95.95 ms. The integrated CUDA kernel passed five tests with device execution required, five under CPU fallback and five with both engines. Compute Sanitizer found zero errors. Reviewing LU and singular-value candidates.
- 2026-12-30 20:10 UTC — The second five-block GEMV run did not reproduce the hot-input gain consistently. Across ten blocks the candidate slowed both rotating cases and the odd padded matrix. Kept the original streaming path and froze 5bf42fe for release verification and both full sweeps.
- 2026-12-30 20:15 UTC — All release checks passed on 5bf42fe. Default ran 201 tests, combined features ran 299 and the all-feature workspace ran 355. All 38 Python tests, strict x86 Clippy, formatting and the packaged ndarray consumer passed. Fresh workers finished building. The scaling and four-provider sweeps are running sequentially. The updated six-worker sweep has recorded 21 of 84 measurements, including 0 that did not validate.
- 2026-12-30 20:20 UTC — Published benchmark tables in 265bffc. In the new six-worker sweep 4000² Cholesky took 102.9 ms versus 105.0 ms for OpenBLAS. LU improved to 246.5 ms at that order but still trails 157.0 ms for OpenBLAS. These one-block timings need the queued repeat comparison. The updated six-worker sweep has recorded 70 of 84 measurements, including 0 that did not validate.
- 2026-12-30 20:25 UTC — The second six-worker run validated all 84 measurements. Native Rust still won 4 of 21 pairs. Median paired speedup rose from 0.703× to 0.920×. The largest remaining loss was 512 ms for 8000² LU. The second single-worker comparison is in progress. The updated single-thread sweep has recorded 1,380 of 5,616 measurements, including 0 that did not validate.
- 2026-12-30 20:30 UTC — During the second full comparison 421 of the first 899 valid pairs favored native Rust. Fourteen of 31 completed rank updates and all six completed FP64 values-only SVD cases were wins. OpenBLAS failed DSDOT at length 32 again. The controlled six-worker repeats are queued behind this sweep. The updated single-thread sweep has recorded 3,984 of 5,616 measurements, including 1 that did not validate.
- 2026-12-30 20:35 UTC — Both full sweeps finished. Native Rust won 672 of 1,401 valid single-worker pairs, including 526 by over 5%. Rust passed all 1,404 cases. The same three OpenBLAS failures were excluded. Running three-block checks on eight threaded cases under the same validation policy, then 91 single-worker cases on the combined build.
<!-- parallel-run -->

## Linux x86-64 tuning on AMD EPYC 9554

The pre-tuning test runs passed 193 default debug tests, 260 combined debug tests, 332 all-feature release workspace tests and 33 Python benchmark tests. Counts overlap across configurations. The [local logs](target/verified/) include the baseline results.

The benchmark compares portable Rust, AVX2, native dispatch and OpenBLAS with one round and a 5 ms sample floor. The 1,404 core, dispatch and workflow cases use one thread. The 21 full Intel cases use six threads. The runs overlap on distinct cores and share the host CPU quota. Treat small differences as provisional.

### Results after tuning

Native Rust beat OpenBLAS on **109 of 152 selected cases**, up from **23**. Rust improved its own median latency on 141 cases. The median of the per-case Rust speedups was **1.52×**. With a stricter 5% margin the OpenBLAS win count rose from 20 to 89.

The full baseline had 530 wins against OpenBLAS in 1,401 valid single-thread comparisons and 4 wins in 21 six-thread comparisons. All 4,212 single-thread Rust measurements and all 84 six-thread measurements passed validation. OpenBLAS 0.3.26 with system LAPACKE failed the 32-element DSDOT and both complex ROTG checks. These rows have no speedup. The complete baseline ran alongside other work, including compilation.

The follow-up selected workloads with large gaps and related cases to check for regressions. It ran the original and revised native workers separately on CPU 80 with the same OpenBLAS library, three independent blocks per build, two rounds and a 15 ms sample floor. All 1,824 measurements passed validation. The win count uses a median paired OpenBLAS-to-Rust latency ratio above one. The table shows medians across cases. These results apply to the selected workloads. The entire catalog has only been measured on the original build.

| Workload | Cases | Wins before | Wins after | Rust speedup over original | Tuned Rust speedup over OpenBLAS |
|---|---:|---:|---:|---:|---:|
| Cholesky | 24 | 5 | 20 | 1.81× | 1.59× |
| Complex GEMM | 1 | 0 | 0 | 1.02× | 0.99× |
| Complex GEMV | 14 | 2 | 6 | 1.10× | 0.90× |
| Complex SVD | 14 | 0 | 12 | 7.91× | 1.54× |
| Complex eigenvalues | 4 | 0 | 0 | 1.46× | 0.79× |
| LU | 6 | 0 | 2 | 1.53× | 0.92× |
| QR and related workflows | 16 | 5 | 11 | 1.43× | 1.12× |
| Real GEMV | 65 | 11 | 55 | 1.38× | 1.07× |
| Strided GEMV | 8 | 0 | 3 | 6.89× | 0.98× |
| All selected cases | 152 | 23 | 109 | 1.52× | 1.07× |

### Changes and remaining gaps

- Real GEMV processes four rows per group. Complex transposed GEMV reuses the destination across four rows. Strided GEMV gathers and scatters through bounded stack storage. Negative strides, padded matrices, tails and cancellation at extreme magnitudes have regression coverage.
- Complex SVD uses a guarded Hermitian Gram reduction for well-conditioned inputs and retains Jacobi for difficult spectra. The 192×96 double-complex values-only case fell from 26.70 ms to 0.91 ms. OpenBLAS took 1.21 ms.
- The x86 Cholesky solve streams the lower factor for contiguous FP64 right-hand sides of width 8, 16, 32, 64 or 128. The repeated 2048×2048 solve with eight columns and 32 uses fell from 403.14 ms to 139.62 ms. OpenBLAS took 210.87 ms.
- Tall FP64 QR uses compact 32-column panels. The 8192×256 least-squares workflow with eight right-hand sides fell from 139.37 ms to 61.63 ms. OpenBLAS took 71.57 ms.
- LU reuses a workspace for both triangular solves on large multi-column inputs. Complex Schur iterations apply deferred rotations across four independent rows. The 512×512 eigenvector case improved from 1,178 ms to 816 ms but still trails OpenBLAS at 471 ms.
- An isolated rerun put 2048² complex GEMM within 1% of OpenBLAS. Two rotating 1024² FP64 GEMV cases regressed against the original Rust worker. Five longer repeats confirmed increases from 163 to 195 µs and 179 to 257 µs. Both still beat OpenBLAS in the longer run. The same kernel improved the larger 2048² and 4096² cases. No dispatch rule depends on benchmark buffer rotation.
- Six-thread LU and Cholesky factorization, complex eigenvectors and narrow LU solves remain priorities. The selected follow-up measures single-thread work.

### Verification and evidence

Release tests passed in all three configurations with 198 default, 288 combined and 344 all-feature workspace tests. All 33 Python benchmark tests, workspace formatting, strict x86 backend Clippy and the whitespace check passed. The formatting check required a line-wrap change in the SME backend. The test counts overlap.

Local artifacts include the [baseline](target/verified/broad/report/report.md), [six-thread measurements](target/verified/intel/report/report.md), [original worker](target/verified/repeat/report/report.md), [tuned worker](target/verified/tuned/report/report.md), [case selection](target/verified/selected.txt) and [comparison CSV](target/verified/comparison.csv).

### Activity log

- 2026-12-30 18:42 UTC — Ranked initial losses against OpenBLAS. Work is underway on matrix-vector products, complex SVD and repeated Cholesky solves. Broad has 3,527 validated measurements out of 3,528 recorded across a planned 1,404 cases. Intel has 16 validated measurements out of 16 recorded across a planned 21 cases.
- 2026-12-30 18:47 UTC — The first tuning pass validated all 154 measurements in 77 selected cases. Reproduced an OpenBLAS precision loss on dsdot independently. Added a regression test for subnormal complex SVD inputs. Testing wider Cholesky solves, complex transpose GEMV and tall QR next. Broad has 5,373 validated measurements out of 5,376 recorded across a planned 1,404 cases. Intel has 55 validated measurements out of 55 recorded across a planned 21 cases.
- 2026-12-30 18:52 UTC — The updated release workspace passed all 344 tests with every feature enabled. The combined release run passed 288 and the default run passed 198. Fixed edge cases in complex SVD and transposed GEMV. The single-thread baseline has three invalid OpenBLAS results and no invalid Rust results. The next comparison covers 152 selected cases with three independent repeats. Broad has 5,613 validated measurements out of 5,616 recorded across a planned 1,404 cases. Intel has 84 validated measurements out of 84 recorded across a planned 21 cases. Repeat has 72 validated measurements out of 72 recorded across a planned 152 cases.
- 2026-12-30 18:57 UTC — Finished all 21 six-thread cases with 84 successful validations. Native Rust beat portable in 21 cases and OpenBLAS in four before tuning. Comparing the original and revised kernels on an isolated core for 152 selected cases using three repeats. Both runs use the same OpenBLAS build and numerical thresholds. Broad has 5,613 validated measurements out of 5,616 recorded across a planned 1,404 cases. Intel has 84 validated measurements out of 84 recorded across a planned 21 cases. Tuned has 912 validated measurements out of 912 recorded across a planned 152 cases. Repeat has 912 validated measurements out of 912 recorded across a planned 152 cases.
- 2026-12-30 18:58 UTC — Finished the comparison and checked the two rotating GEMV regressions with five longer repeats. Final measurements and remaining losses are summarized above.

## Integrated M4 tuning

The merge set includes SME DGEMM edge reuse, SME LU tile traversal, portable LU SIMD, lower Cholesky tuning, and threaded portable QR. The native lower Cholesky path uses recursive diagonal panels from order 3,072.

Full-matrix SGEMM packing and two-worker LU look-ahead remain experiments in commit `74a853c`. SGEMM's order-2,000 speedup used about 14 MiB more A scratch. LU look-ahead improved order 4,000 and had variable results at order 2,000. Both would benefit from timing across more eligible shapes. [Kernel research and experiment results](experiments/performance/m4-kernel-research.md)

The merge set passed 185 default release tests and 249 accelerated release tests. The benchmark tables below record the experiment checkpoint. [Default suite](target/m4-merge-set.A9RYpD/default-tests.log) · [Accelerated suite](target/m4-merge-set.A9RYpD/accelerated-tests.log)

Run the five order-2,000 workloads across all four worker caps and backends with `./scripts/benchmark --mode all --thread-sweep --repeats 2`. The runner writes Markdown and CSV results to the output directory.

### Native LU look-ahead trial

DGETRF median milliseconds across three fresh process pairs per worker cap. Each pair used the same pinned OpenBLAS VORTEXM4 build. [Paired results](target/m4-lu-integration.xbvcpc/lu-final/comparison.csv) · [Process medians](target/m4-lu-integration.xbvcpc/lu-final/runs.csv)

| Square order | Worker cap | Rust SME before look-ahead | Rust SME with look-ahead | OpenBLAS |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1 | 23.31 | 23.85 | 21.70 |
| 4,000 | 1 | 153.50 | 153.65 | 140.75 |
| 2,000 | 2 | 23.30 | 23.57 | 21.44 |
| 4,000 | 2 | 153.22 | 141.99 | 137.82 |
| 2,000 | 4 | 23.78 | 23.59 | 21.89 |
| 4,000 | 4 | 151.30 | 149.59 | 140.41 |
| 2,000 | 8 | 23.48 | 23.13 | 21.76 |
| 4,000 | 8 | 149.19 | 147.88 | 140.88 |

At two workers the 4,000-square factorization took 7.3% less time than the previous Rust build and 3.0% more time than OpenBLAS. The paired 2,000-square run ranged from 20.29 to 23.67 ms with look-ahead. Its median was 1.1% above the previous Rust build.

### Five-workload comparison at the experiment checkpoint

Median milliseconds for the 2,000-square oneMKL workloads across two fresh processes per worker cap. The Metal column used the GPU for SGEMM and the same SME-enabled CPU implementation as the native arm for DGEMM and LAPACK. [Comparison CSV](target/m4-lu-integration.xbvcpc/five-final/comparison.csv) · [Process medians](target/m4-lu-integration.xbvcpc/five-final/runs.csv)

| Routine | Worker cap | OpenBLAS | Rust portable | Rust SME | Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGEMM | 1 | 10.05 | 150.08 | 10.14 | 9.54 |
| SGEMM | 2 | 10.00 | 77.34 | 9.96 | 9.27 |
| SGEMM | 4 | 9.96 | 45.63 | 10.04 | 9.25 |
| SGEMM | 8 | 10.08 | 36.97 | 8.95 | 10.18 |
| DGEMM | 1 | 35.96 | 299.93 | 35.73 | 35.76 |
| DGEMM | 2 | 35.90 | 154.70 | 33.80 | 34.04 |
| DGEMM | 4 | 36.16 | 92.28 | 34.65 | 34.78 |
| DGEMM | 8 | 36.00 | 73.77 | 34.51 | 34.12 |
| LU | 1 | 21.43 | 142.78 | 23.06 | 23.12 |
| LU | 2 | 21.37 | 85.78 | 21.18 | 21.11 |
| LU | 4 | 21.03 | 60.70 | 24.12 | 23.30 |
| LU | 8 | 21.14 | 56.77 | 23.86 | 23.14 |
| Cholesky | 1 | 10.34 | 70.87 | 9.63 | 9.64 |
| Cholesky | 2 | 10.24 | 51.29 | 9.41 | 9.33 |
| Cholesky | 4 | 10.24 | 46.63 | 9.55 | 9.63 |
| Cholesky | 8 | 10.48 | 46.97 | 9.71 | 9.77 |
| QR | 1 | 60.81 | 377.69 | 51.77 | 51.38 |
| QR | 2 | 65.49 | 176.75 | 51.50 | 51.50 |
| QR | 4 | 66.02 | 133.62 | 51.91 | 52.79 |
| QR | 8 | 66.34 | 123.26 | 52.38 | 52.45 |

All benchmark case and backend combinations passed numerical validation at the experiment checkpoint. Its default release suite passed 185 tests and its accelerated release suite passed 250. The blocked LAPACK suite also passed with SME and no threading, and with portable threading.

## Five-workload M4 tuning pass

Five agents reviewed SGEMM, DGEMM, LU, Cholesky, and QR. The timing queue ran one benchmark process at a time. The 2,000-square sweep used two fresh processes per arm, three rounds per case, alternating build order, and the same pinned OpenBLAS VORTEXM4 library.

- The SME SGEMM experiment reuses full-depth packed A across RHS strips in the blocked kernel. The preferred A scratch for the 2,000-square fixture grows from about 1 MiB to about 15 MiB. The experimental backend also accepts the earlier scratch size for per-strip packing. [SGEMM screen](target/sweep-five.xQ4iwL/sgemm-screen/comparison.csv)
- SME DGEMM uses the packed left operand for the untransposed RHS edge, then handles any partial bottom rows. [DGEMM screen](target/sweep-five.xQ4iwL/dgemm-screen/comparison.csv)
- FP64 LU uses the portable SIMD scaled-row update on AArch64 NEON. Wide SME trailing-update shards pack each left slab once and visit neighboring columns in 64-row by 128-column rectangles. [Portable LU screen](target/sweep-five.xQ4iwL/leaf-axpy-screen/comparison.csv) · [SME LU locality screen](target/sweep-five.xQ4iwL/lu-alt-screen/comparison.csv)
- Portable lower Cholesky gives eligible rank updates larger off-diagonal GEMM rectangles. [Cholesky screen](target/sweep-five.xQ4iwL/cholesky-screen/comparison.csv)
- Threaded portable FP64 QR uses the compact reflector path at orders 1,024 through 3,071 on AArch64 NEON. The transposed projection distributes trailing columns across the worker pool. [QR screen](target/sweep-five.xQ4iwL/qr-screen/comparison.csv) · [Larger QR control](target/sweep-five.xQ4iwL/qr-large/comparison.csv)

The order-2,000 table shows Rust latency before → after / OpenBLAS in milliseconds. [Per-process results](target/sweep-five.xQ4iwL/integrated-2000/runs.csv)

| Routine | Rust mode | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | --- | ---: | ---: | ---: | ---: |
| SGEMM | Portable | 149.34 → 151.10 / 10.09 | 76.29 → 76.47 / 9.65 | 45.37 → 45.28 / 9.65 | 35.16 → 35.81 / 10.32 |
| SGEMM | SME | 10.38 → 9.86 / 10.09 | 10.09 → 9.68 / 9.65 | 10.06 → 9.82 / 9.65 | 9.08 → 9.08 / 10.32 |
| SGEMM | Metal | 9.24 → 9.39 / 10.09 | 9.67 → 8.14 / 9.65 | 8.15 → 8.25 / 9.65 | 8.01 → 8.24 / 10.32 |
| DGEMM | Portable | 297.76 → 299.66 / 36.13 | 152.76 → 153.04 / 35.78 | 90.49 → 90.40 / 35.46 | 69.30 → 69.98 / 35.72 |
| DGEMM | SME | 36.78 → 36.00 / 36.13 | 33.93 → 33.72 / 35.78 | 35.44 → 34.19 / 35.46 | 33.19 → 32.04 / 35.72 |
| DGEMM | Metal | 37.23 → 36.43 / 36.13 | 33.54 → 33.32 / 35.78 | 35.04 → 33.67 / 35.46 | 33.29 → 31.29 / 35.72 |
| LU | Portable | 143.48 → 140.54 / 21.53 | 84.27 → 83.44 / 20.73 | 58.93 → 58.93 / 20.36 | 55.04 → 55.41 / 20.62 |
| LU | SME | 23.16 → 22.93 / 21.53 | 22.68 → 22.42 / 20.73 | 23.53 → 23.38 / 20.36 | 23.08 → 22.86 / 20.62 |
| LU | Metal | 23.17 → 22.82 / 21.53 | 22.70 → 22.33 / 20.73 | 22.55 → 22.63 / 20.36 | 22.22 → 22.30 / 20.62 |
| Cholesky | Portable | 77.09 → 71.57 / 10.30 | 55.24 → 50.25 / 9.79 | 51.78 → 46.28 / 9.92 | 51.99 → 46.44 / 9.85 |
| Cholesky | SME | 10.54 → 9.62 / 10.30 | 9.00 → 8.70 / 9.79 | 8.72 → 8.91 / 9.92 | 8.63 → 8.79 / 9.85 |
| Cholesky | Metal | 9.44 → 9.59 / 10.30 | 9.00 → 8.61 / 9.79 | 8.83 → 8.93 / 9.92 | 8.92 → 8.93 / 9.85 |
| QR | Portable | 367.50 → 367.51 / 60.03 | 182.93 → 173.16 / 62.04 | 140.32 → 131.23 / 62.96 | 122.66 → 119.53 / 62.38 |
| QR | SME | 51.28 → 51.26 / 60.03 | 50.28 → 49.67 / 62.04 | 49.43 → 49.60 / 62.96 | 49.76 → 49.45 / 62.38 |
| QR | Metal | 51.25 → 51.13 / 60.03 | 50.16 → 49.30 / 62.04 | 50.46 → 50.82 / 62.96 | 50.87 → 50.78 / 62.38 |

Order-4,000 SME LU latency in milliseconds. The retest used three process pairs per cap. The preceding run's OpenBLAS control varied substantially across processes. [Retest pairs](target/sweep-five.xQ4iwL/integrated-lu-4000-quiet/runs.csv) · [Initial run](target/sweep-five.xQ4iwL/integrated-lu-4000/runs.csv)

| Worker cap | OpenBLAS | Rust SME before → after |
| ---: | ---: | ---: |
| 1 | 137.84 | 148.98 → 147.84 |
| 8 | 134.75 | 143.76 → 142.08 |

The default and accelerated release suites passed.

## Packed Level 2 and single-worker FP64 LU on Apple M4

Packed triangular, symmetric and Hermitian matrix-vector routines now take a slice of each stored row. Transposed triangular operations process four rows together, and real symmetric multiply reuses the existing fused update. The native configuration uses the same portable SIMD kernels for these Level 2 operations.

Median routine latency in microseconds for the order-1,024 supplemental fixtures. Each build ran in two fresh processes per worker cap with three timing rounds per case against the pinned OpenBLAS VORTEXM4 library. [Packed timing pairs](target/m4-next.slByFV/rows-verified/runs.csv)

| Worker cap | Routine | OpenBLAS | Rust portable before → after | Rust with SME enabled |
| ---: | --- | ---: | ---: | ---: |
| 1 | DTPMV | 66.73 | 851.02 → 56.24 | 56.31 |
| 1 | DTPSV | 74.25 | 854.37 → 70.94 | 70.87 |
| 1 | DTPSV transposed, lower, unit | 71.20 | 722.27 → 54.10 | 54.10 |
| 1 | DSPMV upper | 121.00 | 882.43 → 74.08 | 72.89 |
| 1 | DSPMV lower | 117.96 | 720.43 → 72.72 | 73.71 |
| 1 | ZHPMV lower | 357.61 | 902.81 → 467.13 | 465.26 |
| 1 | DSYMV dense control | 58.76 | 69.57 → 83.15 | 77.83 |
| 2 | DTPMV | 36.50 | 849.90 → 56.51 | 56.47 |
| 2 | DTPSV | 74.58 | 852.11 → 71.76 | 71.78 |
| 2 | DTPSV transposed, lower, unit | 72.54 | 722.26 → 56.12 | 56.18 |
| 2 | DSPMV upper | 121.97 | 915.84 → 73.43 | 75.17 |
| 2 | DSPMV lower | 118.73 | 727.17 → 73.60 | 75.48 |
| 2 | ZHPMV lower | 188.96 | 930.68 → 464.62 | 464.48 |
| 2 | DSYMV dense control | 31.56 | 69.42 → 81.41 | 80.62 |
| 4 | DTPMV | 26.53 | 864.05 → 57.87 | 56.40 |
| 4 | DTPSV | 74.76 | 851.91 → 71.58 | 72.41 |
| 4 | DTPSV transposed, lower, unit | 74.28 | 749.94 → 57.84 | 58.79 |
| 4 | DSPMV upper | 120.99 | 881.74 → 72.39 | 72.89 |
| 4 | DSPMV lower | 118.88 | 725.78 → 73.87 | 75.98 |
| 4 | ZHPMV lower | 111.92 | 993.01 → 505.64 | 500.16 |
| 4 | DSYMV dense control | 26.61 | 78.11 → 85.23 | 85.21 |
| 8 | DTPMV | 38.43 | 851.98 → 56.25 | 56.39 |
| 8 | DTPSV | 74.59 | 852.70 → 71.40 | 72.33 |
| 8 | DTPSV transposed, lower, unit | 73.83 | 724.69 → 57.24 | 56.87 |
| 8 | DSPMV upper | 121.37 | 913.49 → 75.28 | 74.15 |
| 8 | DSPMV lower | 118.22 | 725.25 → 73.98 | 75.08 |
| 8 | ZHPMV lower | 116.84 | 949.53 → 486.15 | 483.46 |
| 8 | DSYMV dense control | 38.94 | 72.31 → 81.27 | 80.45 |

The isolated one-worker dense DSYMV control also measured a slowdown from 70.09 to 77.24 µs. The dense kernel source was restored before this retest. [Baseline control](target/m4-next.slByFV/dense-control-0-before/summary.csv) · [Current control](target/m4-next.slByFV/dense-control-1-after/summary.csv)

At one worker, portable FP64 LU on AArch64 NEON uses 128-column panels from order 1,024. The SME path uses 512-column outer panels from order 1,536. Both changes reduce the number of trailing updates. The wider SME tile and alternate loop order produced mixed results, as did the standalone narrow TRSM prototype. [Native LU screen](target/m4-next.slByFV/lu-screen/comparison.csv) · [Portable LU screen](target/m4-next.slByFV/portable-lu-screen/comparison.csv) · [TRSM screen](target/m4-next.slByFV/trsm/comparison.csv)

Median one-worker LU latency in milliseconds. The baseline and the panel-width trial ran in alternating process order. The rerun validates the shipping configuration at all four caps. [SME paired runs](target/m4-next.slByFV/lu-final/runs.csv) · [Portable paired runs](target/m4-next.slByFV/portable-lu-final/runs.csv) · [Shipping 4,000-square LU](target/m4-next.slByFV/shipping-4000/comparison.csv)

| Order | OpenBLAS | Rust portable before → serial panel trial | Rust SME before → serial panel trial |
| ---: | ---: | ---: | ---: |
| 2000 | 21.20 | 142.91 → 139.96 | 23.20 → 22.85 |
| 4000 | 137.19 | 1219.21 → 1080.55 | 153.31 → 151.55 |

Shipping Intel oneMKL workload timings at order 2,000, in milliseconds. The benchmark uses the column-major OpenBLAS LAPACK calls and row-major Rust calls. Metal runs SGEMM on the GPU and uses the selected native CPU kernels for the other fixtures. [Matched timing runs](target/m4-next.slByFV/shipping/runs.csv)

| Worker cap | Routine | OpenBLAS | Rust portable | Rust SME | Rust Metal |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | SGEMM | 9.81 | 148.49 | 9.99 | **8.41** |
| 1 | DGEMM | **35.82** | 296.52 | 36.68 | 36.50 |
| 1 | LU | **21.09** | 138.82 | 22.63 | 22.72 |
| 1 | Cholesky | 9.97 | 72.80 | **8.79** | 8.90 |
| 1 | QR | 57.67 | 360.56 | **50.25** | 50.33 |
| 2 | SGEMM | 9.75 | 76.24 | 10.05 | **7.99** |
| 2 | DGEMM | 35.48 | 152.80 | 34.01 | **33.65** |
| 2 | LU | **21.27** | 84.60 | 23.57 | 22.93 |
| 2 | Cholesky | 9.93 | 55.43 | 8.89 | **8.89** |
| 2 | QR | 62.44 | 183.03 | **50.09** | 50.12 |
| 4 | SGEMM | 9.66 | 45.26 | 10.40 | **8.05** |
| 4 | DGEMM | 36.47 | 90.53 | 35.29 | **35.01** |
| 4 | LU | **20.98** | 59.22 | 23.26 | 23.46 |
| 4 | Cholesky | 10.05 | 52.26 | 9.07 | **9.01** |
| 4 | QR | 62.87 | 139.72 | **51.25** | 51.44 |
| 8 | SGEMM | 10.09 | 36.24 | 9.28 | **8.26** |
| 8 | DGEMM | 36.73 | 72.73 | 33.69 | **33.59** |
| 8 | LU | **20.86** | 55.47 | 23.05 | 22.75 |
| 8 | Cholesky | 10.03 | 52.00 | **8.96** | 9.00 |
| 8 | QR | 63.29 | 124.81 | **51.09** | 52.09 |

The default and accelerated release suites passed, including the packed triangle tile-tail checks and the odd-order padded LU checks.

## Vectorized pivot panels for FP64 LU on Apple M4

The accelerated FP64 LU path now packs eligible 32-column pivot panels by column in reusable scratch. NEON performs the pivot scan, applies the first maximum, and updates four destination columns using the same loaded multipliers. The final transpose writes both the matrix panel and the packed input for the trailing update. The checked backend entry point bounds every strided and packed access. Existing blocked LAPACK tests cover padded rectangles, cross-panel pivots, subnormal pivots, and singularity reporting. [Pivot panel implementation](backends/sme/factor_f64.c)

Median routine latency in milliseconds for the Intel oneMKL LU fixtures. Each build ran in two separate processes per size and cap, with three timing rounds per process and matched OpenBLAS VORTEXM4 controls. All 64 case/backend validations passed. [Timing pairs](target/lu-next.jOGD4w/final/runs.csv) · [Medians](target/lu-next.jOGD4w/final/comparison.csv)

| Worker cap | 2,000 Rust before → after | 2,000 OpenBLAS | 4,000 Rust before → after | 4,000 OpenBLAS |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 26.12 → 23.55 | 21.79 | 164.13 → 155.05 | 140.22 |
| 2 | 25.94 → 23.32 | 21.68 | 159.50 → 152.53 | 136.63 |
| 4 | 26.19 → 23.43 | 21.59 | 157.70 → 150.66 | 140.81 |
| 8 | 25.80 → 23.29 | 21.52 | 155.74 → 147.87 | 138.09 |

In the baseline one-worker profile, the packed SME trailing update accounted for 58.8% of samples at 2,000 and 68.8% at 4,000. At 4,000 the Rust data TLB miss density was 21.47 per thousand retired instructions, against 3.67 for OpenBLAS. These rates describe the sampled instruction streams. The independent in-place update prototype was neutral at 2,000 and roughly 3% faster at 4,000. The Cholesky panel-width screen was inconclusive because its OpenBLAS control shifted during system activity. [Cache and TLB counters](target/lu-next.jOGD4w/baseline-profile/cpu-counters.csv) · [Hotspots](target/lu-next.jOGD4w/baseline-profile/cpu-hotspots.csv) · [In-place update timing pairs](target/lu-next.jOGD4w/retest/comparison.csv) · [Cholesky screen](target/lu-next.jOGD4w/cholesky-width/runs.csv)

## Apple M4 follow-up for LU and portable Cholesky

- Single-worker SME LU now reuses the packed upper factor from the triangular solve in the trailing update. The isolated 2,000-square retest improved in all four process pairs, with a 2.27% median paired gain. Rust went from 26.23 to 25.81 ms against 21.32 ms for OpenBLAS. The new serial route applies to one-worker workspaces, including SME builds without threading. [LU timing pairs](target/lu-pass.hZ6MYC/clean-abba/confirmation-pairs.csv)
- Portable lower FP64 Cholesky on AArch64 NEON uses 128-column panels on eligible shapes. At one worker, the recursive rank update also sends larger off-diagonal rectangles to GEMM so it can reuse packed operands. The isolated 2,000-square retest went from 98.66 to 71.47 ms, and the 4,000-square retest went from 834.46 to 569.78 ms. In the combined 2,000-square sweep, portable Cholesky improved by 31.9%, 6.0%, 6.3%, and 6.9% at caps 1, 2, 4, and 8. [Isolated timing pairs](target/portable-refine.nbjFOF/isolate/comparison.csv) · [Combined comparison](target/gap-pass2.aYLflj/integrated/comparison.csv)
- The SGEMM, DGEMM, and portable GEMM screens found no repeatable improvement across the main fixtures and their controls. [SGEMM experiments](target/sgemm-refine.KWMabo/report.md) · [DGEMM experiments](target/fp64-pass.XsI5g5/) · [Portable experiments](target/portable-refine.nbjFOF/report.md)

The following median latencies are in milliseconds for the five 2,000-square Intel oneMKL workload fixtures. The baseline was a frozen build of `4fdc424`. Each build ran in two independent processes per worker cap, with three timed rounds per process and the same pinned OpenBLAS VORTEXM4 library. The Metal configuration ran SGEMM on the GPU and used the native CPU route for DGEMM and LAPACK. [Per-process measurements](target/gap-pass2.aYLflj/integrated/runs.csv)

| Workers | Routine | OpenBLAS | Rust portable | Rust SME | Rust Metal |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | SGEMM | 9.71 | 148.03 | 10.12 | **8.03** |
| 1 | DGEMM | **35.68** | 295.55 | 36.46 | 36.43 |
| 1 | LU | **20.91** | 143.24 | 25.29 | 25.47 |
| 1 | Cholesky | 9.87 | 72.52 | **8.79** | 8.82 |
| 1 | QR | 57.31 | 359.26 | 50.09 | **50.05** |
| 2 | SGEMM | 10.05 | 76.71 | 10.13 | **8.48** |
| 2 | DGEMM | 35.73 | 153.48 | 34.55 | **34.08** |
| 2 | LU | **21.12** | 84.29 | 25.09 | 25.13 |
| 2 | Cholesky | 10.01 | 55.24 | 9.06 | **9.06** |
| 2 | QR | 56.79 | 184.19 | **50.67** | 50.76 |
| 4 | SGEMM | 9.78 | 45.56 | 10.15 | **7.98** |
| 4 | DGEMM | 35.37 | 90.36 | **34.79** | 34.97 |
| 4 | LU | **20.48** | 58.87 | 24.88 | 24.71 |
| 4 | Cholesky | 9.88 | 51.92 | 8.89 | **8.82** |
| 4 | QR | 55.27 | 158.46 | **50.69** | 50.70 |
| 8 | SGEMM | 10.48 | 36.39 | 9.12 | **7.89** |
| 8 | DGEMM | 35.84 | 70.62 | 32.54 | **32.53** |
| 8 | LU | **20.38** | 55.87 | 24.98 | 24.49 |
| 8 | Cholesky | 9.84 | 51.93 | 8.79 | **8.70** |
| 8 | QR | 56.14 | 135.80 | **51.26** | 51.44 |

The four-backend sweep passed all 320 case/backend validations, including both builds. The larger validation passed another 32 checks covering 4,000-square SGEMM, DGEMM, LU, and the 2,048 × 2,048 × 4,096 accumulating SGEMM example at caps 1 and 8. The default and accelerated release suites, the SME-only blocked LAPACK tests, and the x86_64 Linux build check passed. [One-worker larger validation](target/gap-pass2.aYLflj/large-validation-1/validation.tsv) · [Eight-worker larger validation](target/gap-pass2.aYLflj/large-validation-8/validation.tsv)

The 4,000-square paired recheck passed all 48 validations. Portable Cholesky went from 820.79 to 531.46 ms at cap 1 and from 311.39 to 287.26 ms at cap 8. SME LU went from 164.43 to 160.87 ms at cap 1 against 137.27 ms for OpenBLAS. OpenBLAS led both 4,000-square factorizations at caps 1 and 8. [Larger timing pairs](target/gap-pass2.aYLflj/large-paired/comparison.csv)

## Apple M4 GEMM and LU gap retests

- For blocked FP32 GEMM on a confirmed single performance cluster, worker caps that fit within that cluster now use one SME job. The FP32 blocked kernel uses a full-depth pass with narrower packed column strips for eligible depths up to 2,048. In the isolated 2,000-square pairs, caps 2 and 4 went from 16.25 and 14.54 ms to 10.14 and 10.24 ms. Paired OpenBLAS medians were 9.93 and 9.98 ms. The eight-worker scheduling policy stays available. [SGEMM trials](target/sgemm-tune.WfNCyP/primary.txt)
- The direct unscaled FP64 overwrite kernel groups four strided RHS loads and prefetches later rows. Large unscaled NN overwrites use two jobs when three or four configured workers fit on one performance cluster. The isolated cap-4 2,000-square DGEMM went from 40.08 to 36.24 ms against 36.08 ms for OpenBLAS. Accumulating and transposed operations keep their prior scheduling, and the packed LU update uses its own existing plan. The separate 4,000-square block-depth trial gave mixed results. [DGEMM trials](target/dgemm-gap.PW0iTZ/exact.csv)
- Wide FP64 LU factors the enclosing panel in its original strided view. It applies the resulting row swaps outside that panel, then packs the factored panel once for the trailing update. A separate change keeps one pivot-row borrow for the entire leaf update. The in-place panel alone went from 28.35 to 26.32 ms at cap 1 and from 27.25 to 25.20 ms at cap 8 in paired 2,000-square runs. The test suite covers dense padded tall and wide matrices with pivots across panel boundaries. [Outer-panel trials](target/lu-close.rhuJy8/verify/raw.csv) · [Pivot-row trials](target/gap-close.rsRNP1/pivot-split-1-0/comparison.csv)
- Portable GEMM kept its existing microkernel and worker path. The alternate register tile was slower, and neither shared packing nor wider strips improved consistently against adjacent controls. The LU pivot-row change also applies to the portable factorization. [Portable trials](target/portable-gap.otp1p6/report.md)

The combined implementation was paired with a frozen build of `12f712b` at each worker cap. Each arm had two independent processes with three timing rounds per case and the same OpenBLAS VORTEXM4 dylib. The table shows native Rust before and after, followed by the updated build's matched OpenBLAS control. Values are median milliseconds for the 2,000-square fixtures.

| CPU worker cap | SGEMM Rust before → after / OpenBLAS | DGEMM Rust before → after / OpenBLAS | LU Rust before → after / OpenBLAS |
| ---: | ---: | ---: | ---: |
| 1 | 10.03 → 10.03 / 9.86 | 37.54 → 36.86 / 35.81 | 28.12 → 25.92 / 20.91 |
| 2 | 14.27 → 9.94 / 9.51 | 33.57 → 33.76 / 35.38 | 26.73 → 24.73 / 20.64 |
| 4 | 13.10 → 10.58 / 10.16 | 36.20 → 34.84 / 36.80 | 28.44 → 25.51 / 20.58 |
| 8 | 9.68 → 9.65 / 10.92 | 35.21 → 34.02 / 37.15 | 27.65 → 25.74 / 20.94 |

All 320 before-and-after case/backend validations passed. The Rust SME Cholesky and QR medians remained below OpenBLAS at every cap. The Metal configuration led the FP32 GEMM comparison. OpenBLAS remained faster for LU and for portable Rust GEMM. [Combined comparison](target/gap-close.rsRNP1/integrated/comparison.csv) · [Per-process timings](target/gap-close.rsRNP1/integrated/runs.csv)

The larger-shape recheck found that validation for the accumulating SGEMM example shared the previous backend's output. The harness now clears the output before each backend validates, matching the reset used for timing rounds. The recheck passed all four backends on the accumulating example and the 4,000-square SGEMM, DGEMM, and LU controls. A timed OpenBLAS and Metal run also validated the full accumulating sequence. [Larger-shape validation](target/gap-close.rsRNP1/large-controls-recheck/validation.tsv) · [Accumulating SGEMM recheck](target/gap-close.rsRNP1/accumulation-recheck/comparison.csv)

## Apple M4 comparison at 1, 2, 4, and 8 CPU workers

Run the four-backend comparison with the timing settings used here.

```sh
./scripts/benchmark --thread-sweep --mode all --sample-ms 150 --rounds 3 --repeats 2 --order-start 20261268
```

This run used the five 2,000-square Intel oneMKL workloads, the pinned OpenBLAS VORTEXM4 build capable of eight workers, and an Apple M4 with four performance cores, six efficiency cores, and 16 KiB pages. The before run used the production code from `0a12995` with the same threaded harness. Each timed round covered at least 150 ms, the backend order rotated across three rounds, and the updated results use two fresh processes per cap. [Benchmark guide](experiments/performance/blas-comparison.md)

The portable Rust arm forces the non-SME CPU route. It uses AArch64 NEON on the M4. Its GEMM now reuses wider packed strips for eligible large products. Portable FP64 Cholesky gives larger off-diagonal rank-k updates to the GEMM pool, and portable FP64 QR splits the transposed projection across trailing columns. Native FP64 GEMM prefetches upcoming strided rows in its deep, unpacked RHS panels.

Median latency in milliseconds, with the lowest measured latency in bold. The worker cap is the configured CPU limit. Metal runs SGEMM on the GPU and uses the native CPU route for DGEMM and LAPACK.

| CPU cap | Routine | OpenBLAS | Rust portable | Rust SME | Rust Metal |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | SGEMM | 9.87 | 149.30 | 10.07 | **7.75** |
| 1 | DGEMM | **35.92** | 298.68 | 37.54 | 37.51 |
| 1 | LU | **21.35** | 147.19 | 28.71 | 28.64 |
| 1 | Cholesky | 10.13 | 102.18 | **9.19** | 9.29 |
| 1 | QR | 59.44 | 365.99 | **52.69** | 52.83 |
| 2 | SGEMM | 9.89 | 76.78 | 15.50 | **7.95** |
| 2 | DGEMM | 35.79 | 153.26 | **34.91** | 34.92 |
| 2 | LU | **21.37** | 85.12 | 28.22 | 28.17 |
| 2 | Cholesky | 10.11 | 60.13 | **9.20** | 9.73 |
| 2 | QR | 58.34 | 185.56 | **53.34** | 53.40 |
| 4 | SGEMM | 9.94 | 45.86 | 12.44 | **7.90** |
| 4 | DGEMM | **35.94** | 94.64 | 38.97 | 38.65 |
| 4 | LU | **21.30** | 61.30 | 29.18 | 28.50 |
| 4 | Cholesky | 10.23 | 55.25 | 9.38 | **9.30** |
| 4 | QR | 58.86 | 161.34 | **53.76** | 54.05 |
| 8 | SGEMM | 9.93 | 36.83 | 8.78 | **7.86** |
| 8 | DGEMM | 36.07 | 72.40 | 35.69 | **35.28** |
| 8 | LU | **21.35** | 55.93 | 29.39 | 29.00 |
| 8 | Cholesky | 10.19 | 55.89 | 9.42 | **9.34** |
| 8 | QR | 58.82 | 130.69 | 54.22 | **53.85** |

Portable Cholesky improved by 41–46% at caps 2–8 and QR by 39–53%. At cap 1, latency fell 20% for portable SGEMM and 16% for portable DGEMM. The portable GEMM medians at caps 4 and 8 varied by up to 4% from the previous code. Native DGEMM improved by 2–5% and was close to OpenBLAS at every cap. OpenBLAS still led LU by 24–26% in latency against the faster of the two accelerated Rust arms. Metal led SGEMM at every cap, and the accelerated CPU paths led Cholesky and QR.

All 160 updated and 80 before-run backend validations passed. The before run used one fresh process per cap. [Updated timings and routes](target/worker-study.eOtcDf/final/thread-sweep.md) · [Updated CSV](target/worker-study.eOtcDf/final/thread-sweep.csv) · [Before-run CSV](target/worker-study.eOtcDf/baseline-results/thread-sweep.csv)

### Cache, TLB, and worker profiles

The M4 has a 128 KiB L1 data cache per performance core and a 16 MiB shared performance-cluster L2. The efficiency cores have 64 KiB of L1 data cache each and share a 4 MiB L2. In 2,000-square FP64 GEMM, an unpacked 32-column RHS tile spans roughly 1,954 pages across the row-major matrix. Packing the same data contiguously reduces its span to about 32 pages. OpenBLAS blocks GEMM by depth and reuses packed panels. The Rust direct kernel's prefetch targets the page-strided reads. [OpenBLAS SME GEMM source](vendor/openblas/kernel/arm64/sme2_gemm_impl.h) · [Goto and van de Geijn's GEMM analysis](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS.pdf#page=7)

The OpenBLAS direct SME GEMM dispatcher derives its worker count from the number of performance-core clusters. This M4 has one. At cap 1, the measured portable SGEMM reached about 107 GFLOP/s and OpenBLAS reached about 1,621 GFLOP/s. Published M4 measurements also show a much higher FP32 throughput for SME than for NEON and shared SME throughput among a cluster's cores. [OpenBLAS worker selection](vendor/openblas/kernel/arm64/sme2_gemm_impl.h#L579) · [Apple M4 SME measurements](https://scalable.uni-jena.de/opt/sme/micro.html#multicore-performance)

Instruments observed one OpenBLAS thread in both DGEMM and LU at every cap. Both Rust CPU paths used 1, 2, 4, and 8 sampled threads for DGEMM and 1, 3, 5, and 9 for LU, including the LU caller. A thread had to contribute at least five running samples to count. At cap 1, native DGEMM recorded 85.0 L1 data-TLB misses and 71.4 L1 data-cache load misses per 1,000 retired instructions. OpenBLAS recorded 9.7 and 21.7. The native LU panel accounted for 27.2% of cap-1 running samples. [CPU profiling table](target/worker-study.eOtcDf/cpu-final/thread-counters.md) · [CPU counters by cap and core](target/worker-study.eOtcDf/cpu-final/cpu-counters.csv) · [CPU hotspots](target/worker-study.eOtcDf/cpu-final/cpu-hotspots.csv) · [Profiling guide](experiments/performance/blas-profiling.md)

Metal System Trace recorded 56 SGEMM calls at host cap 8. GPU compute occupied 419 ms of 550 ms of instrumented call intervals, or 7.47 ms of active GPU compute per call. The timing table uses the uninstrumented calls. [GPU activity CSV](target/worker-study.eOtcDf/metal-gpu-profile/metal-intervals.csv)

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

The accumulating SGEMM used the portable CPU route even with SME enabled. Each input has 8,388,608 elements, beyond the 4,194,304-element staging limit. Metal executed that same case on the GPU in the four-backend pass. [FP32 SME staging guard](src/backend/sme.rs#L331)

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
