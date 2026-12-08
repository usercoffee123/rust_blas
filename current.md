# Current GEMM threading results

## Bottom line

On this Apple M4, Rust's optional native SME backend beat the vendored OpenBLAS on **4096×4096 FP32 GEMM** in both benchmark orders. At a four-thread limit, it delivered **1,652 GFLOP/s versus 1,602 GFLOP/s** for OpenBLAS, a **3.1% lead**. It was **8.4% faster** than its own one-thread path. This is a win on a specific workload, not across BLAS or all matrix sizes.

| 4096×4096 FP32 | Rust SME (GFLOP/s) | OpenBLAS (GFLOP/s) |
|---|---:|---:|
| 1 thread | 1,524 | 1,570 |
| 2 threads | 1,607 | 1,588 |
| 4 threads | 1,652 | 1,602 |

In the two four-thread runs, Rust measured **1,667 and 1,636 GFLOP/s**, against **1,591 and 1,613 GFLOP/s** for OpenBLAS. The table combines the two sweep medians in elapsed time before converting to throughput. Thread counts are configured limits, not the number of SME engines. The vendored OpenBLAS caps Level 3 workers at one per performance-core cluster on this M4, which has one such cluster.

## What worked

- **Portable Rust:** Keep the reusable worker pool and divide output rows among workers. Four workers gave **3.3–3.5×** speedup in the larger matrix sweep, though portable Rust remained well behind native OpenBLAS.
- **Native FP32:** Reuse two packed RHS buffers. For eligible large shapes, overlap packing the next group with computing the current one. The largest shapes use two SME row jobs that read the **same packed panel** and write disjoint output rows. They do not pack B independently or get separate SME engines. The two buffers use up to **16 MiB** of RHS scratch.
- **Native FP64:** Keep row-slab cache blocking and selectively pack RHS panels with large, cache-conflict-prone strides. At **3072×3072**, the broader packing rule raised two-thread throughput from about **237 to 369 GFLOP/s**, still below OpenBLAS at **448 GFLOP/s**.

Mixed SME and portable-SIMD arithmetic was slower. Parallel FP32 A packing alone did not consistently help. Forcing four independent SME row jobs also hurt large square FP32 because it lost the benefit of packing and sharing panels. The retained implementation uses shape-dependent dispatch and leaves the default at one thread.

## What to investigate next

Focus on FP64 data reuse at **3072×3072 and 4096×4096**, rather than raising the worker limit. Measure how much time is spent repacking B across row slabs, then test sharing packed RHS panels across slabs without losing packed-A locality. Keep the full large-shape sweep, including both rectangular cases, to check for regressions.

## Reproduce

With the vendored OpenBLAS library search paths set as described in [README.md](README.md):

```sh
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench -- --large --native-only 4 2 1
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench -- --large --native-only --reverse 2 4 1
```

Omit `--native-only` to include portable Rust. The benchmark checks results against OpenBLAS before timing, includes packing and synchronization, and excludes pool creation. The native release suite passed **75 tests**. The default suite and portable-threaded checks also passed.

[Raw CSVs, tuning sweeps, and test logs](target/large-gemm-tuning/large-gemm-tuning-results.zip) are local build artifacts and are not tracked in Git. The baseline adaptive threading commit is `b817254`.
