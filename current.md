# Apple M4 BLAS performance

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](experiments/performance/blas-comparison.md) is the current benchmark.

## Opt-in Metal FP32 GEMM

`MetalWorkspace` uses Apple's row-major MPS GEMM through a small Objective-C bridge. It reuses three shared staging buffers and waits for GPU completion before returning CPU output. This follows the explicit-device choice in PyTorch. GPU BLAS libraries such as cuBLAS also offer device-resident APIs, which would be a better fit for a future batched or repeated-input interface. [Apple MPS GEMM](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) · [PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html) · [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html)

### Prepared RHS and the revised crossover

On the 10-core M4 MacBook Air, the right-hand copy was the best optimization
target when B was large and reused. `prepare_rhs` adds one copy into a shared
Metal buffer. Later calls still stage A and return C to the host. The
immutable host view is kept for CPU fallback. Nothing is cached by slice address.

| FP32 GEMM, M×N×K | Rust CPU, one worker | Ordinary Metal | Prepared Metal | B copy skipped per call |
|---|---:|---:|---:|---:|
| 256×4096×1024 | 4.20–4.30 ms | 3.92–3.95 ms | 3.46–3.50 ms | 16 MiB |
| 64×4096×2048 | 2.82–2.92 ms | 2.91–2.93 ms | 2.03–2.05 ms | 32 MiB |
| 128×4096×2048 | 5.77–5.88 ms | 4.28–4.34 ms | 3.35–3.48 ms | 32 MiB |
| 128×8192×4096 | 23.56–24.47 ms | 10.39–16.10 ms | 4.86–5.07 ms | 128 MiB |

Ranges are warmed medians in forward and reverse order. The one-time
preparation paid back by the third warmed call for these shapes, compared with
ordinary Metal. At 4096³ the gain was under 3%, and at 2048³ it was not
repeatable across run orders. Preparing every RHS is not a general win.

The one-worker CPU is still the comparison for dispatch. In the matched
84-case crossover sweep, the 19 newly offloaded portable layouts were
1.56–14.99× faster than portable Rust in the two warmed run orders. That
includes padded 256³ and padded 16×1024×2048 and its rotations. Dense 256³
still runs on SME when available. Against SME, ordinary Metal now takes
some deep, wide jobs and large jobs with very narrow output, while prepared
B brings 64×4096×2048 across the boundary. Dense 1536³ and 1664³ were less
consistent on Metal and now stay on SME. Dense 1792³ was 1.12–1.19× faster
on Metal in the focused retest. The wide rule near the shallower boundary
keeps unaligned widths such as 4097 on SME.

The attached CPU profile of warmed 2048³ put 489 of 525 active bridge samples
in copies or clears. At 128×4096×2048, preparing B reduced sampled copy/clear
stacks per call from 0.88 to 0.11 and the logical copy payload from 35 MiB
to 3 MiB. The 2048³ matrices total 48 MiB, before the separate shared staging
allocation, compared with 16 MiB of P-cluster CPU L2. Neither footprint nor
CPU samples measure GPU cache residency. The Instruments GPU cache-counter
tables were empty, so no GPU cache hit rate is reported.

With a 64 MiB scratch walk before each timed call, padded 256³ was near
parity with portable Rust. Prepared 128×4096×2048 still beat ordinary Metal
in both orders, while 2048³ remained variable. The scratch walk adds host
cache pressure, but can also affect scheduling between GPU calls.

Run `cargo bench --bench metal_gemm --features metal,sme -- --require-metal --crossover`
and repeat with `--reverse`. The prepared comparison uses `--backend metal-raw
--backend metal-prepared` and repeatable `--shape` flags. See the
[profiling guide](experiments/metal/README.md). The local
[timing CSVs](target/metal-iteration/) include both orders and the baseline
from `540bc0b`. The default, Metal-only, combined native, and device-required
tests passed. Nine focused backend selections were also checked on the device.

### Previous thin-shape and repeated-input experiments

The 57-case thin-shape sweep ran in both orders with explicit CPU limits of one and four workers. The 18 newly routed padded or transposed shapes, including 32×32×65536, were 3.13–13.60× faster than one-worker portable Rust. All 228 routing comparisons selected the expected backend. The workspace's own CPU fallback always uses one worker, and the four-worker baseline still lost on all 18 shapes, with the closest case near parity. Dense SME routing did not change. These rows average the two warmed single-worker medians.

| FP32 GEMM, M×N×K | Opt-in workspace | Portable Rust | OpenBLAS |
|---|---:|---:|---:|
| 32×32×65536, padded | 1.19 ms | 4.56 ms | 0.21 ms |
| 64×2048×2048, padded | 1.06 ms | 9.25 ms | 0.44 ms |
| 256×1024×1024, transposed and padded | 0.71 ms | 7.91 ms | 0.34 ms |

Three additional paths were tested against the existing Metal bridge. None changes the public API.

- **Prepared RHS.** A read-only shared Metal snapshot cut wall time 22–24% at 256×4096×1024 and 42% at 128×8192×4096 versus staging B for each call. The measured setup cost broke even in roughly three to four warmed calls for those shapes. At 4096³ the gain was about 3%. Private GPU storage added upload cost without a repeatable advantage over the shared snapshot. This is most useful when the same immutable B is reused and dominates staging. [Apple resource storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)
- **Batching.** Sixteen 768³ jobs sharing B took about 7.4 ms when their A and C rows were stacked for one Metal GEMM, versus 12.1 ms in separate warmed Metal calls and 8.0 ms for the OpenBLAS loop. Native MPS descriptor batching with distinct B took 8.35 ms versus 8.62 ms for OpenBLAS. OpenBLAS or SME is still a better comparator than forced Metal on small packed jobs. When data is already row-contiguous and B is shared, a caller can express the stacked product using the existing API. Its normal dispatch still decides whether to offload. [Apple MPS matrix multiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)
- **MPS NDArray.** With identical staging, FP32 identity and cancellation checks passed on all 13 shapes. Encoding and committing often saved about 10–20 µs, but there was no repeatable meaningful end-to-end gain on the core offloaded shapes. At 4096³ both paths took about 51.4 ms. The existing MPS matrix primitive stays. [Apple MPS NDArray matrix multiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsndarraymatrixmultiplication)

The regular and extended GPU suites passed with SME, and a portable-only build selected the expected backend on all 57 skinny cases. Two already-offloaded padded shapes looked slower in the short extended sweep. Longer alternating baseline/candidate runs put both within 1%. The device-required tests passed.

Run the skinny sweep using the benchmark command in [README.md](README.md) plus `--skinny`. The [local probe archive](target/metal-next/metal-next-results.zip) includes the stage logs, timings, and harness source. Baseline commit `51d0bca`.

### Original warmed crossover

These warmed end-to-end timings include host copies, command submission, and the wait. They average medians from two run orders on this M4. The CPU baselines below use a one-worker limit.

| Dense FP32 | Metal workspace | Rust SME | OpenBLAS |
|---|---:|---:|---:|
| 1536³ | 4.16 ms | 5.03 ms | 4.36 ms |
| 2048³ | 7.75 ms | 12.00 ms | 10.51 ms |
| 3072³ | 23.49 ms | 38.27 ms | 36.46 ms |
| 4096³ | 54.49 ms | 96.63 ms | 94.00 ms |

- For portable-only CPU alternatives, Metal considers jobs with every dimension at least 384, plus thin products with every dimension at least 32 and `M×N×K` of at least 67,108,864. Against SME, the large-shape rule stays at 1024 per dimension and `M×N×K` of at least 1536³. A wide-output rule allows some smaller jobs through. Swapping M and N can change the CPU cost enough to reverse the winner.
- Metal initializes on the first eligible call or when explicitly probed. In three fresh processes per version, median workspace creation plus a CPU-only 16³ call dropped from 28.3 ms to 12 µs. The first GPU call still pays for GPU setup unless the device was already probed. A dense 4096³ FP32 job uses about 192 MiB of retained staging buffers in addition to caller A, B, and C. No GPU support is selected by default.
- The device-required tests exercised transpose, alpha, beta, and padding on the GPU. The benchmark also checks output against the CPU reference before timing. [Local benchmark archive](target/metal-results/metal-gemm-results.zip)

### Dispatch crossover retest

The wide-output rule is `M ≥ 256`, `N ≥ 4096`, and `K ≥ 1024`. It was 1.39–3.43× faster than the one-worker Rust SME fallback over ten shapes and both run orders. With up to four CPU workers, the nearest unaligned case (257×4097×1025) was a tie and the other tested wide shapes still favored offload. The 4096×256×1024 and 1408³ controls stay on the CPU. The seven newly routed portable-only shapes were 2.94–6.23× faster than the one-worker fallback. Dense 384³ stays on the CPU when SME can handle it.

These times average the forward and reverse medians with one CPU worker. The workspace routes against Rust's own CPU backend. OpenBLAS is a separate benchmark, not a runtime dependency.

| FP32 GEMM, M×N×K | New workspace | Rust CPU | OpenBLAS |
|---|---:|---:|---:|
| 384³, padded | 0.42 ms (Metal) | 1.66 ms | 0.06 ms |
| 256×4096×1024 | 1.92 ms (Metal) | 3.32 ms | 1.49 ms |
| 256×4096×2048 | 2.89 ms (Metal) | 9.54 ms | 3.03 ms |
| 4096×256×1024 | 2.13 ms (SME) | 2.13 ms | 1.38 ms |
| 1536³ | 3.82 ms (Metal) | 5.00 ms | 4.39 ms |

Use `cargo bench --bench metal_gemm --features metal,threading,sme,openblas-bench -- --require-metal --tuning --threads 1` with the OpenBLAS library paths in [README.md](README.md). Add `--reverse` for the opposite order and `--threads 4` for the explicit CPU baseline sensitivity check. The policy workspace always uses one CPU worker. [Local timing and profile archive](target/metal-tuning/metal-tuning-results.zip)

### Metal staging profile

These ranges are medians from two run orders on this M4, with eight warmed samples per shape and staging variant. GPU time is the command buffer's `GPUEndTime - GPUStartTime`, not a count of arithmetic cycles. The synchronous host wait overlaps GPU execution. [Apple command-buffer timestamps](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)

| FP32 GEMM | End to end | GPU command | Host copies and C preparation |
|---|---:|---:|---:|
| 2048³ | 7.57–7.66 ms | 5.77–5.81 ms | ~1.2 ms |
| 4096³ | 52.27–52.52 ms | 46.66–46.94 ms | ~4.9 ms |

An Instruments Metal System Trace attached to the 2048³ workload captured 958 active Compute intervals for the benchmark over six seconds. The median interval was 4.96 ms. A command buffer can span several intervals, so use the timestamps above for end-to-end GPU command duration. The trace corroborates GPU compute activity but does not identify the MPS kernel's bottleneck.

Write-combined A and B buffers and a same-command-buffer GPU zero fill for C did not improve end-to-end time consistently, separately or together. Keep cached shared staging and the CPU clear. At 4096³, the GPU command takes about 89% of wall time. At 384³, GPU command time is under 0.1 ms, so host submission and scheduling matter more. The next experiment worth isolating is reusing an explicitly prepared, device-owned RHS across calls. It would avoid staging repeated inputs without caching mutable CPU slices by address. MLX's different paths for output tiling and split-K, and Metal.jl's measurements of MPS and custom kernels, support measuring shape-specific paths before replacing MPS. [Apple buffer cache mode](https://developer.apple.com/documentation/metal/mtlcpucachemode/writecombined) · [MLX Metal matmul](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/matmul.cpp#L3715-L3798) · [Metal.jl performance](https://metal.juliagpu.org/stable/development/performance/)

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
