# Rust BLAS

A safe Rust BLAS implementation, beginning with Level 1 vector operations.
The goal is to combine an ergonomic, bounds-checked API with performance
competitive with optimized vendor BLAS libraries.

## Quick start

Import the prelude and call vector methods directly on slices, arrays, or
`Vec`s. The element type selects the implementation. No BLAS library is linked
into the default build.

```rust
use blas_rust::prelude::*;

let x = [1.0_f64, 2.0, 3.0];
let mut y = [4.0, 5.0, 6.0];

assert_eq!(x.dot(&y)?, 32.0);
assert!((x.norm() - 14.0_f64.sqrt()).abs() < 1e-14);

y.add_scaled(2.0, &x)?;
assert_eq!(y, [6.0, 9.0, 12.0]);
# Ok::<(), blas_rust::LengthMismatch>(())
```

Use the same vector methods with checked strided views. Use `every` to start at
the first element or `new` for an explicit start, signed stride, and length.

```rust
use blas_rust::prelude::*;

let x = [1.0_f32, 99.0, 3.0, 99.0];
let mut y = [4.0_f32, 0.0, 6.0, 0.0];
let x = Strided::every(&x, 2)?;
let mut y_view = StridedMut::every(&mut y, 2)?;
y_view.add_scaled(2.0, &x)?;
assert_eq!(y_view.as_view().dot(&x)?, 42.0);
assert_eq!(y, [6.0, 0.0, 12.0, 0.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

- `norm`, `dot`, `abs_sum`, `max_abs_index`, `scale`, `add_scaled`, and
  `swap_with` work on real and complex vectors. For copying, use
  `copy_from_slice` on slices and `copy_from` on mutable strided views.
- Complex `dot` conjugates its first operand. Use `dot_unconjugated` when
  neither operand should be conjugated and `scale_real` for real multipliers.
  Complex `abs_sum` and `max_abs_index` use `|re| + |im|`.
- On `f32` vectors, `dot_precise` accumulates and returns in double precision.
  `dot_precise_with_offset` includes an offset and rounds the result to `f32`.
- Use the `rotation` module for plane rotations, Givens parameters, and
  modified Givens transformations.

Binary vector methods report a `LengthMismatch` before writing if the lengths
differ. Reductions return zero on empty vectors, except `max_abs_index`, which
returns `None`. Norms use scaled accumulation to avoid intermediate overflow
and underflow. SIMD reductions can round differently from strided scalar paths.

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
`z`, plus mixed-precision dots, at 256, 16,384, 1,048,576, 2,097,152,
4,194,304, 8,388,608, and 16,777,216 elements. It prints the OpenBLAS runtime configuration, pins OpenBLAS
to one thread, and
reports median timings and Rust/OpenBLAS ratios after warm-up. These are
machine- and build-specific microbenchmark results, not performance guarantees.

The OpenBLAS comparison also runs sustained single-precision `iamax` and
`nrm2` cases at the largest size. Each case takes about 30 seconds total,
with three five-second samples per implementation. It reports every sample's
call count and time per element, plus the median for each implementation.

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
each routine at the same seven vector sizes. It is a local microbenchmark, not a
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
