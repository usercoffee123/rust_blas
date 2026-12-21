# Rust application interface audit

Use `LinearAlgebraWorkspace` as the main entry point for applications that
repeat CPU operations. A caller should be able to go from a one-shot solve
to reusable factors and caller-owned buffers through the same workspace.
Keep the slice traits, checked matrix views, and specialized backend APIs
available for callers that use them directly.

## Proposed changes

1. Add `LinearAlgebraWorkspace::lu_factor` and
   `LinearAlgebraWorkspace::solve_factored_in_place`. Reuse the existing
   `Lu` representation and delegate to workspace `getrf` and `getrs`, so
   the reusable factor keeps its pivots, accepts caller-owned output, and
   honors the workspace's scratch and backend preferences.
   [Dense API](../../../src/linalg/dense.rs)
   [Workspace API](../../../src/linalg.rs)
2. Add a reusable LU workflow for `NdarrayWorkspace`. Convert the input
   once into the factor's row-major storage. Repeated solves can borrow
   those same factors, whereas the current `getrs` path packs a
   column-major factor on every call. Keep the explicit copy policy for
   borrowed operands, including right-hand sides.
   [Array adapter](../../../src/ndarray_adapter.rs)
3. Add `MatrixRef::column` and `MatrixMut::column` helpers for callers
   passing a single right-hand side. Add owned `matmul`, `least_squares`,
   and `svd` methods on the CPU workspace by sharing the existing output
   allocation code and calling the workspace kernels. Document when each
   method takes caller storage, allocates output, or packs data.
   [Matrix views](../../../src/matrix.rs)
   [Dense API](../../../src/linalg/dense.rs)
4. Make the registry dependency usable from a fresh project. The existing
   native packaged-consumer check builds extracted archives using local
   patches. A standalone `cargo package --locked -p blas-rust --no-verify`
   fails because Cargo cannot resolve `blas-rust-metal` on crates.io. The
   native package manifests currently declare `publish = false`.
   [Archive check](../../../scripts/check-packaged-ndarray.sh)
   [Metal manifest](../../../backends/metal/Cargo.toml)
   [SME manifest](../../../backends/sme/Cargo.toml)

Use the current matrix and vector checks in the new entry points. Preserve
empty-product semantics, complex conjugation, padded outputs, and error
behavior. Keep packing and backend decisions outside the numeric inner
loops. Measure warmed caller-buffer calls alongside end-to-end owned calls,
since only the latter include output allocation.

## Measurements

The probes ran on an Apple M4 with Rust 1.100.0 against `0efda30`.
They exercise existing public entry points from a separate crate. The LU
wrapper is a downstream prototype. Both LU probes use single-worker
portable workspaces, alternate paired execution order, and verify the
solutions. They time restoring the right-hand side and solving with
precomputed factors. Factorization is outside the timed interval.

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
