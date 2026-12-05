# Rust BLAS

A safe Rust BLAS implementation, beginning with Level 1 vector operations.
The goal is to combine an ergonomic, bounds-checked API with performance
competitive with optimized vendor BLAS libraries.

## Current implementation

The `s` and `d` modules provide real `f32` and `f64` routines; `c` and `z`
provide complex `Complex32` and `Complex64` routines. The implementation
covers the standard BLAS-1 vector and rotation routines:

- Real: `axpy`, `copy`, `dot`, `asum`, `iamax`, `scal`, `swap`, `nrm2`,
  `rot`, `rotg`, `rotm`, and `rotmg`
- Complex: `axpy`, `copy`, `dotu`, `dotc`, `asum`, `iamax`, `scal`, `swap`,
  `nrm2`, `rotg`, and real-cosine/sine rotations (`csrot`/`zdrot` semantics)
- Real scaling of complex vectors: `csscal` and `zdscal`
- Mixed precision: `sdsdot` and `dsdot`

`Strided` and `StridedMut` provide checked views with positive or negative
increments. The routines operate on safe slices or these validated views;
the production library forbids unsafe Rust.

- Binary operations return `LengthMismatch` if vector lengths differ.
- `iamax` returns `None` for an empty vector; other reductions return zero
  for empty input.
- `nrm2` uses scaled accumulation to avoid intermediate overflow and
  underflow. Real `axpy`, `scal`, `dot`, and `asum` use portable SIMD kernels
  with scalar tails and portable fallbacks. Rotation generators return typed
  Rust results; `rotmg` returns the full equivalent matrix rather than
  exposing BLAS's packed flag encoding.

Example:

```rust
use blas_rust::d;

let x = [1.0, 2.0, 3.0];
let mut y = [4.0, 5.0, 6.0];
d::axpy(2.0, &x, &mut y)?;
assert_eq!(y, [6.0, 9.0, 12.0]);
# Ok::<(), blas_rust::LengthMismatch>(())
```

Run the test suite with `cargo test`. The basic Rust/scalar throughput
benchmark is `cargo bench --bench level1`. For the complete comparison against
optimized OpenBLAS, build the vendored library and run:

```sh
make -C vendor/openblas NOFORTRAN=1 NO_LAPACK=1
RUSTFLAGS="-L native=$PWD/vendor/openblas" \
DYLD_LIBRARY_PATH="$PWD/vendor/openblas" \
  cargo bench --bench openblas_level1 --features openblas-bench
```

The benchmark compares every standard Level-1 routine in `s`, `d`, `c`, and
`z`, plus mixed-precision dots, at 256, 16,384, and 1,048,576 elements. It
prints the OpenBLAS runtime configuration, pins OpenBLAS to one thread, and
reports median timings and Rust/OpenBLAS ratios after warm-up. These are
machine- and build-specific microbenchmark results, not performance guarantees.

## Reference correctness and performance checks

The optional `reference-blas` feature builds the vendored Reference-LAPACK
Fortran BLAS and CBLAS wrappers. GNU Fortran (or another compatible compiler
selected with `FC`), `clang` (overridable with `CC`), and `ar` are required.
It enables comparisons of all implemented standard Level-1 routines,
including rotations, complex routines, mixed-precision dots, and negative
increments:

```sh
cargo test --release --features reference-blas
cargo bench --bench reference_level1 --features reference-blas
```

The reference benchmark reports median Rust and Reference-LAPACK timings for
each routine at three vector sizes. It is a local microbenchmark, not a
hardware-independent performance guarantee; use the output on target hardware
to assess relative performance.

## Upstream comparison implementations

| Submodule | Role |
| --- | --- |
| [`vendor/openblas`](vendor/openblas) | Optimized, general-purpose CPU BLAS (and LAPACK) baseline. |
| [`vendor/blis`](vendor/blis) | High-performance BLAS-like framework and alternative CPU-kernel design. |
| [`vendor/reference-lapack`](vendor/reference-lapack) | Reference BLAS and LAPACK implementation for portable correctness comparisons. |

Results depend on CPU architecture, threading, vector sizes, and build
options. Vendor libraries such as Apple Accelerate and Intel oneMKL are not
included because they are platform-specific or not distributed as portable
upstream source submodules.

## Checkout

Clone this repository with `--recurse-submodules`, or initialize the submodules
after cloning:

```sh
git submodule update --init --recursive
```

Each submodule contains its upstream build instructions and license.
