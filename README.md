# Rust BLAS

A safe Rust BLAS implementation, beginning with Level 1 vector operations.
The goal is to combine an ergonomic, bounds-checked API with performance
competitive with optimized vendor BLAS libraries.

## Current implementation

The `s` and `d` modules provide real `f32` and `f64` routines; `c` and `z`
provide complex `Complex32` and `Complex64` routines. Implemented operations
include:

- Real: `axpy`, `copy`, `dot`, `asum`, `iamax`, `scal`, `swap`, `nrm2`
- Complex: `axpy`, `copy`, `dotu`, `dotc`, `asum`, `iamax`, `scal`, `swap`,
  `nrm2`
- Positive-stride views are available through `Strided` and `StridedMut`;
  constructing a view validates its bounds.
- Binary operations return `LengthMismatch` if vector lengths differ.
- `iamax` returns `None` for an empty vector; other reductions return zero
  for empty input.
- `nrm2` uses scaled accumulation to avoid intermediate overflow and
  underflow. Real `axpy`, `scal`, `dot`, and `asum` use portable SIMD kernels
  with scalar tails and portable fallbacks.

Example:

```rust
use blas_rust::d;

let x = [1.0, 2.0, 3.0];
let mut y = [4.0, 5.0, 6.0];
d::axpy(2.0, &x, &mut y)?;
assert_eq!(y, [6.0, 9.0, 12.0]);
# Ok::<(), blas_rust::LengthMismatch>(())
```

Run the test suite with `cargo test`. Run the Rust throughput benchmark with
`cargo bench --bench level1`. To compare with OpenBLAS, build the vendored
library and enable the optional CBLAS benchmark adapter:

```sh
make -C vendor/openblas NOFORTRAN=1 NO_LAPACK=1
RUSTFLAGS="-L native=$PWD/vendor/openblas" \
DYLD_LIBRARY_PATH="$PWD/vendor/openblas" \
  cargo bench --bench level1 --features openblas-bench
```

The adapter links `cblas_daxpy`, `cblas_ddot`, `cblas_dasum`, and
`cblas_dnrm2` from OpenBLAS and pins it to one thread for a single-threaded
comparison. It reports the median of three timed samples after warm-up.
Performance parity remains to be established on target hardware.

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
