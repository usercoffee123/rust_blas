# BLAS 1 Optimization Report

Date: 2026-12-05

## Scope

This report compares the vendored ARM64 OpenBLAS Level-1 kernels with the
Rust implementation and identifies the most promising next optimizations.
The main sources reviewed were:

- `vendor/openblas/kernel/arm64/zdot_thunderx2t99.c`
- `vendor/openblas/kernel/arm64/izamax_thunderx2t99.c`
- `vendor/openblas/kernel/arm64/iamax_thunderx2t99.c`
- `vendor/openblas/kernel/arm64/dot_kernel_asimd.c`
- `vendor/openblas/kernel/arm64/dot_kernel_sve.c`
- `src/backend/portable/simd.rs`
- `src/complex.rs`
- `src/lib.rs`
- `src/strided.rs`
- `benches/support/level1_comparison.rs`

## Conclusions

The largest remaining gap is contiguous complex dot (`cdotu`, `cdotc`,
`zdotu`, and `zdotc`). OpenBLAS processes these with deinterleaved real and
imaginary vectors and several independent FMA/FMLS accumulator chains.
The Rust kernel currently gathers separate component vectors from the
interleaved struct representation, then combines multiply/add expressions
into four or eight independent vectors. It has the basic horizontal
accumulation concept, but it does not yet expose the most efficient
wide-load/deinterleave instruction shape.

The other strong ideas are:

1. make complex dot use native lane deinterleave operations;
2. add explicit pairwise or grouped FMA accumulation;
3. specialize and prefetch the known-hot kernels;
4. improve the contiguous block and tail boundaries;
5. optimize strided and negative-stride iterators more selectively;
6. benchmark and align the remaining real and complex reductions.

## Vendor Kernel Patterns Worth Adopting

### 1. Deinterleave complex loads

OpenBLAS loads each complex vector with `ld2` and obtains separate real and
imaginary lanes. The Rust kernel instead uses `components_f32` and
`components_f64`, which construct vectors from individual `Complex32`/
`Complex64` fields.

Promising implementation:

- add a safe `wide` deinterleave helper when supported;
- otherwise add narrowly scoped target-specific shuffles;
- keep the public API and existing struct layout unchanged;
- test `ld2`-equivalent output against scalar component assembly.

Why it matters: it may reduce loads and removes scalar field gathering,
especially for `c dotu/dotc`. It is not enough by itself to guarantee a
speedup, so test it independently from accumulation changes.

### 2. Use more independent FMA chains

The ThunderX kernel maintains separate vectors for real and imaginary
partial products and issues interlocked FMLA/FMLS operations over eight
`v` registers. The Rust kernel already has independent accumulators, but
its expression form creates normal multiply-plus-add sequences.

Promising implementation:

- one candidate for four real and four imaginary accumulators;
- one candidate for eight real and eight imaginary accumulators;
- compare `fma` semantics with separate multiply/add only if `wide`
  exposes fused operations consistently;
- preserve BLAS-style non-finite behavior and test cancellation.

The previous eight-vector c/z accumulator experiment was not retained:
it did not consistently improve over the baseline. More accumulators
should therefore be tested in conjunction with better loads rather than
as an isolated tuning parameter.

### 3. Match OpenBLAS block size and prefetch distance

OpenBLAS uses 32-element complex blocks for single precision and
16-element blocks for double in the ThunderX dot kernel. It also emits
software prefetches far ahead of the current load position.

Promising implementation:

- retain 16/32-element Rust blocks as candidates and measure 32/64;
- add candidate prefetches only for large contiguous vectors;
- do not prefetch small vectors or strided vectors;
- measure cache-refill, TLB, bandwidth, and no-prefetch baselines.

Rust's portable abstraction may make explicit prefetching harder, but
the benchmark and hardware traces should identify whether prefetch is
actually missing rather than guessing.

### 4. Use pairwise finalization only where rounding allows it

OpenBLAS combines partial accumulators with grouped vector adds, then
reduces them horizontally. Rust uses scalar field assembly followed by
horizontal reduction.

Promising implementation:

- benchmark balanced add trees against sequential lane reductions;
- keep separate real and imaginary reduction trees;
- verify the exact dot rounding behavior with a high-precision reference;
- avoid correctness changes for cancellation-heavy or non-finite inputs.

No pairwise strategy should be kept solely for speed if it changes
accepted BLAS or reference-test results outside the project's tolerance.

### 5. Create a deinterleaved complex dotu/dotc kernel pair

The conjugated mode differs mainly in two signs. OpenBLAS uses FMLA/FMLS
for one and FMLS/FMLA for the other.

Promising implementation:

- maintain a shared load/deinterleave routine;
- keep separate dotu and dotc inner expressions;
- avoid runtime `conjugate` branches inside the innermost loop;
- keep non-finite behavior in focused tests.

This should improve instruction predictability and remove the boolean
branch from each vector lane iteration.

## `iamax` Ideas

Complex `iamax` now computes `|re| + |im|` directly from lane values.
The remaining work is mostly robustness and speed consistency.

### 6. Larger contiguous block sweep

The vendor complex `iamax` kernel scans 32 single-precision elements per
block and 16 double-precision elements per block. Rust uses 64 and 32
element blocks internally after paired 32-lane reductions.

Promising implementation:

- benchmark 32, 64, and 128-element block sizes;
- compare direct magnitude assembly with separate absolute lanes;
- measure the effect of software prefetches;
- retain first-index and NaN behavior.

### 7. Preserve NaNs without reducing block throughput

Rust uses NEON `fast_max` propagation and rescans the winning block.
Non-NEON targets clear NaN lanes before reduction.

Promising implementation:

- maintain explicit NaN detection outside the normal loop;
- avoid repeated NaN checks per lane;
- keep the existing "first index wins" tie behavior;
- test infinities, signed zero, and combinations of NaN components.

## Real Reduction Ideas

### 8. Revisit real dot/asum/iamax with vendor block patterns

Real kernels are currently close to or ahead of OpenBLAS in many cases,
so broad rewrites carry regression risk.

Promising implementation:

- compare 16- versus 32-element real dot blocks;
- compare 64- versus 128-element real `iamax` blocks;
- retain balanced add trees for real dot/asum;
- do not replace a working kernel for a small in-size improvement.

Candidate priority: low for dot/asum, medium for `iamax` if block and
prefetch measurements show a gap.

## Strided and Negative-Stride Ideas

### 9. Add SIMD only for stride-1 views

Contiguous slices have SIMD kernels. Strided APIs currently iterate scalar
logical elements in `src/strided.rs` and `src/complex.rs`.

Promising implementation:

- detect stride 1 and reuse contiguous kernels;
- keep scalar kernels for negative strides and non-unit strides;
- optimize immutable iterator index calculations with checked arithmetic
  already performed by `Strided::new`;
- avoid mutable iterator closures in hot loops if profiling shows overhead.

The strided views validate bounds once, but each immutable element lookup
currently computes `start + i * stride` or `start - i * stride`. For
forward unit-stride views, direct slice iteration could remove this work.

### 10. Optimize negative-stride mutable iteration

`StridedMutIter` builds a forward or backward iterator in advance. The
backward path reverses and steps through a slice.

Promising implementation:

- benchmark a dedicated descending index iterator;
- special-case unit negative stride;
- keep exact-size iterator behavior;
- test alias and mutation behavior at all lengths.

## `nrm2` and Complex `asum` Ideas

### 11. Scale complex `nrm2` components with less repeated branching

Complex `nrm2` already handles scaled accumulation, infinities, and NaNs.
The innermost loop checks the component twice and branches on scale.

Promising implementation:

- separate finite and non-finite fast/slow paths;
- preserve the first component that is NaN or infinity;
- benchmark one-component-at-a-time versus paired component loops;
- keep overflow-safe scaling unchanged unless a correctness case justifies it.

### 12. Increase complex `asum` block locality

The complex `asum` kernel already uses 8 vector accumulators. This is a
strong pattern and close to OpenBLAS in the observed benchmark.

Promising implementation:

- experiment with interleaved loads plus paired lane sums;
- compare that against the current component-gather and absolute sum;
- only keep a candidate that improves at both small and large sizes.

## Implementation Priority

### P0: next candidates

1. deinterleave complex dot loads and measure alone;
2. specialize dotu/dotc inner loops;
3. tune prefetch and block size for large complex dot vectors;
4. add 10-run median/spread benchmarking.

### P1: follow-up

1. stride-1 fast paths for real and complex strided operations;
2. complex `iamax` block/prefetch sweep;
3. real reduction block sweeps;
4. hardware-counter working-set sweep.

### P2: only if profiling supports it

1. more complex dot accumulators;
2. complex `nrm2` branch restructuring;
3. negative-stride mutable iterator rewrites.

## Required Validation for Every Candidate

Each candidate should run through the following sequence:

1. `cargo test --offline --release --features reference-blas`
2. benchmark small and large sizes in the same process;
3. benchmark against OpenBLAS, if linked;
4. retain or reject by median across several runs;
5. check for regression in real, complex, strided, tail, and NaN cases;
6. compare complex dot cancellation with higher-precision results.
