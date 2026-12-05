# BLAS Level 1 optimization follow-up

Work is paused. The current optimizations are in the working tree and are
not committed. No benchmarks or profiling jobs are running.

## Remaining work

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
- [ ] Collect matched macOS hardware-counter traces for the remaining hot
  kernels. Configure named cache-refill/miss and data-TLB events if the
  machine exposes them. Sweep working-set sizes with identical inputs
  and normalize counters by elements processed. Record unavailable events
  explicitly. The default Instruments template did not expose separate
  cache or TLB miss counts, so the existing traces cannot attribute the
  remaining gaps to either.

## Resume from here

The current version passed 19 tests. At 4,194,304 elements, sustained
single-precision real `iamax` went from 0.917 to 0.047 ns/element in
Rust, versus 0.043 in OpenBLAS. Rust matched OpenBLAS within 10% or beat
it in 38 of 44 vector cases at that size. The ten optimization ideas have
already been tested and do not need to be repeated.

Earlier measurements and profiles are local temporary artifacts under
`/private/tmp/blas-opt/`: `before-after.csv`, `ten-ideas.md`,
`profile-notes.md`, `macos-samples.zip`, and `macos-counter-traces.zip`.
