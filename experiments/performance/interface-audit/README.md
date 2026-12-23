# Rust application interface audit

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](../blas-comparison.md) is the current benchmark.

Use `LinearAlgebraWorkspace` as the main entry point for applications that
repeat CPU operations. A caller should be able to go from a one-shot solve
to reusable factors and caller-owned buffers through the same workspace.
Keep the slice traits, checked matrix views, and specialized backend APIs
available for callers that use them directly.

## Workspace API

1. `LinearAlgebraWorkspace::lu_factor` and `solve_factored_in_place` use
   the existing `Lu` representation and delegate to workspace `getrf`
   and `getrs`. The reusable factor owns its pivots and accepts
   caller-owned output.
   [Dense API](../../../src/linalg/dense.rs)
   [Workspace API](../../../src/linalg.rs)
2. `NdarrayWorkspace::lu_factor` converts the input once into the factor's
   row-major storage. Repeated solves reuse that factor and apply the copy
   policy to the right-hand side. The borrowed `getrs` path applies the
   copy policy to both the factor and the right-hand side.
   [Array adapter](../../../src/ndarray_adapter.rs)
3. `MatrixRef::column` and `MatrixMut::column` borrow a single right-hand
   side. The owned `matmul`, `least_squares`, and `svd` methods use the
   same output allocation code as the one-shot functions and call the
   workspace kernels.
   [Matrix views](../../../src/matrix.rs)
   [Dense API](../../../src/linalg/dense.rs)
## Registry packaging

The two native backends are independent private packages. Each workspace
crate declares the shared all-rights-reserved notice and disables Cargo
publishing. The SME archive includes its existing OpenBLAS attribution in
`gemv_dot_panel.h`. [Project notice](../../../LICENSE)

The archive check builds a downstream consumer from the three extracted
archives. A second smoke test used the normalized archives in a local
Cargo registry, resolving the backend packages by version without path
dependencies or patches.
[Archive check](../../../scripts/check-packaged-ndarray.sh)

## December 21 baseline

The probes ran on an Apple M4 with Rust 1.100.0 against `0efda30`.
They exercise existing public entry points from a separate crate. The LU
wrapper is a downstream prototype. Both LU probes use single-worker
portable workspaces, alternate paired execution order, and verify the
solutions. They time restoring the right-hand side and solving with
precomputed factors. Factorization is outside the timed interval.

The current versions of both probes include the public API and report
factorization time separately from solve time. The CSVs below record
the original baseline.

- Across orders 16, 128, and 512 with one or eight right-hand sides, the
  prototype's median paired latency was within 0.5% of direct
  `getrs`. Both paths had zero Rust allocator calls after warmup.
  Returning an owned solution through `Lu::solve` made one allocator call
  per case. [Prepared solve data](prepared-lu.csv)
- At order 512 with one right-hand side, `NdarrayWorkspace::getrs` took
  31.1 µs with a row-major factor and 238.6 µs with the same factor stored
  column-major. The benchmark used `CopyPolicy::Allow` and reused packing
  scratch. [Factor layout data](ndarray-lu-layout.csv)
- In the existing workflow benchmark with the SME2 feature enabled, its
  borrowed row-major GEMM took 3.70 µs and the corresponding core call
  took 3.70 µs at the displayed precision. Packing a strided GEMM took
  15.6 µs with a reused workspace and 22.7 µs with fresh workspace storage.
  [Array workflow data](ndarray-workflow.csv)

The release suite passed 232 tests with the features shown below. The
native packaged-consumer check also passed using local backend patches.

## Reproduce

Run these commands from the repository root. The native test and benchmark
commands were verified on Apple Silicon.

```sh
audit=experiments/performance/interface-audit
export CARGO_TARGET_DIR="$PWD/target/interface-audit-build"

cargo run --locked --release --manifest-path "$audit/Cargo.toml" --bin interface-audit
cargo run --locked --release --manifest-path "$audit/Cargo.toml" --features layout-probe --bin ndarray_lu
cargo bench --locked --features ndarray,sme2-gemm --bench ndarray_workflow
cargo test --locked --release --features ndarray,threading,sme2-gemm,sme2-gemv,metal
scripts/check-packaged-ndarray.sh --features native
```
