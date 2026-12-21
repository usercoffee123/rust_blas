# BLAS and LAPACK follow-up

## Rust workflow comparison

Status as of December 13, 2026. The `ndarray` adapter, reusable workspace,
downstream example, and first workflow benchmark are committed and pushed in
`2364bd6` on `optimize/m4-fp32-gemm`. The figures below record the first
workflow comparison on Apple M4.

### Completed locally

- [x] Added an OpenBLAS comparison mode to
  [`ndarray_workflow`](benches/ndarray_workflow/compare.rs). It runs matched
  single-threaded `f64` GEMM, LU and Cholesky with four solves per factor,
  QR least squares, and thin SVD. It covers two sizes and row- and
  column-major storage for each workflow.
- [x] Ran all 40 timing rows on Apple M4 with preferred Rust CPU dispatch
  and OpenBLAS 0.3.34.dev (VORTEXM4). Prepared timing excludes caller-side
  allocation and input copies. Workflow timing includes them. Both include
  any conversion and allocation inside either implementation. Five paired
  rounds alternate backend order. The largest numerical check, including
  residual and SVD orthogonality checks, was `1.13e-14`.
- [x] Built Cargo archives for the main crate and both backend crates.

### What the first Mac run showed

These are selected prepared timings from one run, in microseconds per call.
The two solve rows each include one factorization and four solves.

| Workflow | Layout | Matrix shape | Rust | OpenBLAS |
| --- | --- | ---: | ---: | ---: |
| GEMM | Row | 192 × 208, output width 96 | 22.1 | 21.9 |
| LU and solves | Row | 192 × 192 | 261.9 | 249.7 |
| LU and solves | Column | 192 × 192 | 409.9 | 164.7 |
| Cholesky and solves | Row | 192 × 192 | 488.9 | 183.8 |
| Cholesky and solves | Column | 192 × 192 | 480.3 | 118.4 |
| QR least squares | Row | 192 × 64 | 185.2 | 193.5 |
| Thin SVD | Column | 192 × 64 | 1826.4 | 881.8 |

The largest absolute gap here is thin SVD. Cholesky has the largest relative
gap among the prepared cases shown. Repeat the run, then time factorization,
solves, and layout conversion separately before attributing the gaps to a
particular kernel.

Local artifacts are
[`mac-native.csv`](target/workflow-comparison/mac-native.csv) and
[`mac-native.log`](target/workflow-comparison/mac-native.log). Reproduce this run
with an LP64 OpenBLAS shared library that exports LAPACKE. This is the command
used with the existing local build on macOS.

```sh
lib="$PWD/target/blas-compare-lapack-threaded"
RUSTFLAGS="-L native=$lib" DYLD_LIBRARY_PATH="$lib" \
  cargo bench --locked --features ndarray,openblas-bench,sme2-gemm \
  --bench ndarray_workflow -- --compare
```

### Remaining work

- [x] Resolve the extracted sources before the locked
  [packaged consumer check](scripts/check-packaged-ndarray.sh). CI runs the
  portable check on macOS and Linux and the native check on macOS.
- [x] Run the paired benchmark repeatedly on the Mac with both preferred and
  portable Rust policies. Three runs each covered all 40 rows. The largest
  residual was `1.165e-14`. Raw CSVs are under `target/todo-followup/workflow/`.
- [ ] Run the comparison on a physical Linux x86-64 machine when one is
  available. The crate and the workflow comparison both pass `cargo check`
  for `x86_64-unknown-linux-gnu`.
- [x] Add reusable `ndarray` LU factors to eliminate repeated column-major
  factor packing. Extend the packed lower-triangle Cholesky path to medium
  FP64 matrices. The order-192 row-major factorization fell from 164.44 µs
  to 98.00 µs in three paired trials on the Mac.
- [ ] Profile thin SVD. Profiling was deferred when the timing runs stopped.
- [x] Document the Rust migration and supported routine and layout coverage,
  including when the adapter packs operands, with reproducible benchmark
  commands. The [interface audit](experiments/performance/interface-audit/README.md)
  records the private backend packages and licensing metadata.

## Earlier BLAS Level 1 follow-up

- [x] Optimize contiguous single-precision complex `iamax`, currently
  0.190 ns/element in Rust versus 0.105 in OpenBLAS at 4,194,304 elements.
  Test ways to compute `|re| + |im|` directly from interleaved loads inside
  the SIMD block scan. Preserve the first index on ties, the current NaN
  behavior, empty and tail handling, and the scalar strided path.
- [ ] Optimize contiguous single-precision complex `dotu` and `dotc`.
  Rust runs at 0.334–0.336 ns/element versus 0.196–0.198 in OpenBLAS at the
  largest size. Compare Rust's scalar loads and lane assembly with
  OpenBLAS's deinterleaving loads and fused accumulators in
  `vendor/openblas/kernel/arm64/zdot_thunderx2t99.c`. Try load layout and
  accumulation changes separately. Check both conjugation modes, rounding
  and cancellation against higher-precision results, and non-finite inputs.
  The December 21 trials covered block loads, wider blocks, fused
  accumulators, and a typed slice cast. The existing kernel stays in use
  after the candidates showed inconsistent gains. The correctness checks
  are now covered by tests.
- [x] Rerun correctness tests for each candidate with
  `cargo test --offline --release --features reference-blas`. Benchmark at
  the small and large sizes before keeping a change. Compare with the
  current optimized implementation as well as OpenBLAS, and check that
  improvements do not regress the other types or smaller inputs.
- [ ] Run the optimized basic, Reference-LAPACK, and single-threaded
  OpenBLAS suites 10 times each, including the sustained OpenBLAS cases.
  Preserve each run's Rust and BLAS timings and report the median and
  spread separately. The current optimized results are from one full
  before/after comparison.
  The December 21 follow-up stopped after four basic and Reference-LAPACK
  runs and three complete OpenBLAS runs. The fourth OpenBLAS log is partial.
- [ ] Collect matched macOS hardware-counter traces for the remaining hot
  kernels. Configure named cache-refill/miss and data-TLB events if the
  machine exposes them. Sweep working-set sizes with identical inputs
  and normalize counters by elements processed. Record unavailable events
  explicitly. The default Instruments template did not expose separate
  cache or TLB miss counts, so the existing traces cannot attribute the
  remaining gaps to either.

### Earlier measurements

That pass ran 19 tests. At 4,194,304 elements, sustained
single-precision real `iamax` went from 0.917 to 0.047 ns/element in
Rust, versus 0.043 in OpenBLAS. Rust matched OpenBLAS within 10% or beat
it in 38 of 44 vector cases at that size. The ten optimization ideas have
already been tested and do not need to be repeated.

Earlier measurements and profiles are local temporary artifacts under
`/private/tmp/blas-opt/`: `before-after.csv`, `ten-ideas.md`,
`profile-notes.md`, `macos-samples.zip`, and `macos-counter-traces.zip`.
