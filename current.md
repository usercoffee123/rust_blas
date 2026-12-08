# Apple M4 BLAS performance

## Opt-in Metal FP32 GEMM

`MetalWorkspace` uses Apple's row-major MPS GEMM through a small Objective-C bridge. It reuses three shared staging buffers and waits for GPU completion before returning CPU output. This follows the explicit-device choice in PyTorch. GPU BLAS libraries such as cuBLAS also offer device-resident APIs, which would be a better fit for a future batched or repeated-input interface. [Apple MPS GEMM](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) · [PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html) · [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html)

These warmed end-to-end timings include host copies, command submission, and the wait. They average medians from two run orders on this M4. The CPU baselines below use a one-worker limit.

| Dense FP32 | Metal workspace | Rust SME | OpenBLAS |
|---|---:|---:|---:|
| 1536³ | 4.16 ms | 5.03 ms | 4.36 ms |
| 2048³ | 7.75 ms | 12.00 ms | 10.51 ms |
| 3072³ | 23.49 ms | 38.27 ms | 36.46 ms |
| 4096³ | 54.49 ms | 96.63 ms | 94.00 ms |

- When SME is available for a contiguous overwrite, the GPU gate requires every dimension to be at least 1024 and `M×N×K` to be at least 1536³. For portable-only CPU alternatives, the gate is 384 per dimension and 512³ total work. In the tested padded and transposed cases, Metal beat the portable Rust fallback but not external OpenBLAS.
- Setup in a fresh process and the first call can cost much more than the warmed timing. A dense 4096³ FP32 job uses about 192 MiB of retained staging buffers in addition to caller A, B, and C. No GPU support is selected by default.
- The device-required tests exercised transpose, alpha, beta, and padding on the GPU. The benchmark also checks output against the CPU reference before timing. [Local benchmark archive](target/metal-results/metal-gemm-results.zip)

## Workspace backend policy extraction

Apple SME now owns its GEMM packing buffers and scheduling rules. The shared workspace handles validation, row scheduling, and portable fallback. Compared with `a82846b` on the same M4, median case times changed by +0.04% for Level 3, +0.08% for regular GEMM, and +0.31% for large native GEMM. All cases selected the same backends in both orders. Longer, warmed retests did not reproduce the two slowdowns flagged by the short sweeps, portable FP64 at 32³ and one-worker SME FP32 at 4096³. The default, threading, native, and Reference-LAPACK test suites passed. [Local timing and test archive](target/backend-policy-results/backend-policy-benchmarks.zip)

## API simplification check

Compared the simpler dense-output and workspace APIs with `e4f3fe3` on the same M4, with separate release binaries and both run orders. Median time per case changed by less than 0.3% in each sweep, including focused GEMM and strided operations, Levels 1–3, regular threaded GEMM, and large native GEMM. The short sweeps showed a 15–17% slowdown for portable 32³ FP32 NN GEMM. A longer, warmed retest of that direct operation did not reproduce it (2.51 µs before, 2.52 µs after). The default, native, and Reference-LAPACK correctness suites passed. [Local timing and test archive](target/simplify-results/simplification-benchmarks.zip)

## Latest GEMM tuning

The portable and native backends both closed specific gaps against the vendored OpenBLAS `VORTEXM4` build. These are single-worker results in GFLOP/s on this M4. Dimensions are `M×N×K`. Each value combines elapsed time from forward and reverse runs before converting it to throughput.

| Case | Rust before | Rust after | OpenBLAS |
|---|---:|---:|---:|
| Portable FP32, 512³ | 47 | 67 | 1,759 |
| Portable FP64, 512³ | 26 | 42 | 485 |
| Portable complex FP32, 512³ | 58 | 75 | 1,170 |
| Native FP64, 6144×1024×4096 | 191 | 309 | 448 |
| Native FP64, same shape with RHS stride padded to 1032 elements | 285 | 286 | 441 |

- The portable AArch64 NEON microkernels use safe lane-wise `mul_add` calls. Disassembly showed 16 vector FMLAs per depth iteration in each real kernel in place of 16 multiplies and 16 adds. The fused kernel also makes packing pay at the smaller FP32 transposed-A cutoff. For 127×129×65, the focused TN and TT runs reached about 42 and 41 GFLOP/s, respectively.
- The portable complex kernel fuses within each product component, then adds the finished real and imaginary parts to the accumulator. This keeps cancellation within the product before summation. Both orders improved for complex FP32 at 256³ and 512³, and for complex FP64 at 256³. The 512³ complex FP64 improvement was smaller in the focused runs.
- Portable GEMM now reuses a packed 64-column RHS strip through K=4096, with at most 1 MiB of cached RHS scratch in FP32 or 2 MiB in FP64 per worker. It still applies alpha after the full inner sum. In the three tested shapes above K=1024, throughput rose roughly 40–65% over the fused kernel alone. The K=768 control was essentially unchanged.
- Native FP64 packs the RHS for K≥2048 and an 8 KiB row stride, reusing the existing 32-column panel. Padding the stride was a useful control. It improved the baseline substantially but produced no meaningful gain when the packing rule was added, since that padded layout still takes the same path.
- Scratch alignment and depth blocking were tried separately and not retained. Neither produced a repeatable improvement across the large native shapes. The large square FP64 gap still needs work.

In the final native sweep, the tall FP64 case also improved from 228 to 334 GFLOP/s at a two-worker limit and from 251 to 319 at four. OpenBLAS stayed near 448. At a four-worker limit, the 4096³ FP32 control still led OpenBLAS by 3.4% and was unchanged within run-to-run variation. [Large native sweep summary](target/parity-results/native-large-summary.csv)

The [vendored OpenBLAS SME2 driver](vendor/openblas/kernel/arm64/sme2_gemm_impl.h) models the packed working set and uses bounded depth blocks. [Eigen's M4 tuning notes](https://libeigen.gitlab.io/eigen/docs-master/TopicPreprocessorDirectives.html) motivated the scratch-alignment and stride tests. The measurements above are specific to this implementation and machine.

For native 6144×1024×4096 FP64 with the original stride, Instruments sampling estimated roughly 105.3 million to 9.0 million L1 data-TLB misses per call after packing. Estimated data page walks fell from 198,000 to 105,000. That supports a translation-locality improvement. For portable 512³ GEMM, sampled instructions per call fell 27% in FP32 and 30% in FP64, consistent with the fused loops. Estimated L1 data-cache refills rose in FP32 and fell in FP64, so the portable gain is not evidence of a general cache improvement. Traces have instrumentation overhead, and the streaming SME cache-load events should not be interpreted as bytes transferred. [Sampled cache, TLB, and core counters](target/parity-results/pmu-samples.csv)

The sequential sweep covered the regular Level 1 operation/size matrix, 36 Level 2 and 84 Level 3 cases per configuration, and explicit portable and native GEMM at worker limits of 1, 2, and 4. It omitted the optional sustained Level 1 probes. The [benchmark and profiling archive](target/parity-results/m4-parity-results.zip) contains the timings and sampled counters. For the portable sweep, run `cargo bench --bench level3 --features openblas-bench`. For the large native sweep, use the two `threaded_gemm` commands below. Use the vendored OpenBLAS search paths from [README.md](README.md) and run one sweep at a time.

The default test suite passed 63 tests, the native release suite passed 76, and the portable release suite against Reference-LAPACK passed 79. Counts include doctests. The `target/parity-results` archive and [validation status](target/parity-results/test-status.csv) are local artifacts and aren't tracked in Git.

## Previous threading sweep

### Bottom line

On this Apple M4, Rust's optional native SME backend beat the vendored OpenBLAS on **4096×4096 FP32 GEMM** in both benchmark orders. At a four-thread limit, it delivered **1,652 GFLOP/s versus 1,602 GFLOP/s** for OpenBLAS, a **3.1% lead**. It was **8.4% faster** than its own one-thread path. This is a win on a specific workload, not across BLAS or all matrix sizes.

| 4096×4096 FP32 | Rust SME (GFLOP/s) | OpenBLAS (GFLOP/s) |
|---|---:|---:|
| 1 thread | 1,524 | 1,570 |
| 2 threads | 1,607 | 1,588 |
| 4 threads | 1,652 | 1,602 |

In the two four-thread runs, Rust measured **1,667 and 1,636 GFLOP/s**, against **1,591 and 1,613 GFLOP/s** for OpenBLAS. The table combines the two sweep medians in elapsed time before converting to throughput. Thread counts are configured limits, not the number of SME engines. The vendored OpenBLAS caps Level 3 workers at one per performance-core cluster on this M4, which has one such cluster.

### What worked

- **Portable Rust:** Keep the reusable worker pool and divide output rows among workers. Four workers gave **3.3–3.5×** speedup in the larger matrix sweep, though portable Rust remained well behind native OpenBLAS.
- **Native FP32:** Reuse two packed RHS buffers. For eligible large shapes, overlap packing the next group with computing the current one. The largest shapes use two SME row jobs that read the **same packed panel** and write disjoint output rows. They do not pack B independently or get separate SME engines. The two buffers use up to **16 MiB** of RHS scratch.
- **Native FP64:** Keep row-slab cache blocking and selectively pack RHS panels with large, cache-conflict-prone strides. At **3072×3072**, the broader packing rule raised two-thread throughput from about **237 to 369 GFLOP/s**, still below OpenBLAS at **448 GFLOP/s**.

Mixed SME and portable-SIMD arithmetic was slower. Parallel FP32 A packing alone did not consistently help. Forcing four independent SME row jobs also hurt large square FP32 because it lost the benefit of packing and sharing panels. The retained implementation uses shape-dependent dispatch and leaves the default at one thread.

### What to investigate next

Focus on FP64 data reuse at **3072×3072 and 4096×4096**, rather than raising the worker limit. Measure how much time is spent repacking B across row slabs, then test sharing packed RHS panels across slabs without losing packed-A locality. Keep the full large-shape sweep, including both rectangular cases, to check for regressions.

### Reproduce

With the vendored OpenBLAS library search paths set as described in [README.md](README.md):

```sh
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench -- --large --native-only 4 2 1
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench -- --large --native-only --reverse 2 4 1
```

Omit `--native-only` to include portable Rust. The benchmark checks results against OpenBLAS before timing, includes packing and synchronization, and excludes pool creation. The native release suite passed **75 tests**. The default suite and portable-threaded checks also passed.

[Raw CSVs, tuning sweeps, and test logs](target/large-gemm-tuning/large-gemm-tuning-results.zip) are local build artifacts and are not tracked in Git. The baseline adaptive threading commit is `b817254`.
