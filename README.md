# Rust BLAS

Safe Rust vector and matrix operations on slices. The default build does not
link to a native BLAS library.

## Start here

Import `blas_rust::prelude::*`. The element type selects the precision. Use
`f32`, `f64`, `Complex32`, or `Complex64`.

```rust
use blas_rust::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = [1.0_f32, 2.0, 3.0];
    let mut y = [4.0, 5.0, 6.0];
    assert_eq!(x.dot(&y)?, 32.0);
    y.add_scaled(2.0, &x)?;
    assert_eq!(y, [6.0, 9.0, 12.0]);

    let a = MatrixRef::new(&[1.0_f32, 2., 3., 4., 5., 6.], 2, 3)?;
    let b = MatrixRef::new(&[1., 0., 0., 1., 1., 1.], 3, 2)?;
    let mut c = [0.; 4];
    a.mul_mat_into(b, &mut c)?;
    assert_eq!(c, [4., 5., 10., 11.]);
    Ok(())
}
```

| To do this | Use this |
| --- | --- |
| Get a new vector or matrix | `a.mul_vec(&x)?` or `a.mul_mat(b)?` |
| Write to a buffer you already have | `a.mul_vec_into(&x, &mut y)?` or `a.mul_mat_into(b, &mut c)?` |
| Transpose or scale | `mul_vec_into_with` and `GemvOptions`, or `mul_mat_into_with` and `GemmOptions` |
| Use padded rows | `MatrixRef::with_stride` for input and `MatrixMut::with_stride` for output |
| Use a strided vector | `Strided::every(&x, step)?`, or `Strided::new` for a signed stride and explicit length |
| Solve triangular systems or use structured matrices | The routines in [`level2`](src/level2.rs) and [`level3`](src/level3.rs) |

Both matrix views take and report the **stored row-major shape**. Use
`shape()` to get `(rows, columns)`. A transpose option changes how an
operation reads the view, not the shape you pass to its constructor.

For GEMM, pass a mutable slice, array, or `Vec` to infer the output shape
from the effective inputs. Pass a `MatrixMut` if you want to supply the
shape explicitly or preserve padding between rows. Either way, extra
elements and padding are left alone.

```rust
use blas_rust::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = MatrixRef::new(&[1.0_f64, 2., 3., 4., 5., 6.], 2, 3)?;
    let b = MatrixRef::new(&[1., 0., 0., 0., 1., 0.], 2, 3)?;
    let mut c = [1.; 4];
    let opts = GemmOptions {
        op_b: Transpose::Transpose,
        alpha: 2.,
        beta: 1.,
        ..Default::default()
    };
    a.mul_mat_into_with(b, &mut c, opts)?;
    assert_eq!(c, [3., 5., 9., 11.]);
    Ok(())
}
```

For vectors, `dot` conjugates the first complex operand. Use
`dot_unconjugated` for no conjugation, or `dot_precise` for an FP64
accumulation of FP32 inputs. With a strided operand, wrap a contiguous
slice with `Strided::from_slice(&x)`. For `add_scaled` on a
`StridedMut`, wrap the source the same way. See [rotations](src/rotation.rs)
for Givens rotations and related operations.

Default matrix options overwrite the output. With zero inner dimension
`mul_vec_into` writes zeros, while `mul_vec_into_with` follows BLAS GEMV
and leaves the output unchanged.

## Reuse a workspace for GEMM

Use `GemmWorkspace::new()` with the same `mul_mat_into` and
`mul_mat_into_with` methods for FP32, FP64, and complex values.
The workspace selects an eligible native backend when enabled and keeps its
scratch for later calls. It returns the backend used, which you can ignore
with `?`. You do not need the precision-specific workspace methods.

```rust
use blas_rust::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = MatrixRef::new(&[1.0_f32, 2., 3., 4.], 2, 2)?;
    let b = MatrixRef::new(&[2., 0., 0., 3.], 2, 2)?;
    let mut c = [0.; 4];
    let mut gemm = GemmWorkspace::new();

    gemm.mul_mat_into(a, b, &mut c)?;
    assert_eq!(c, [2., 6., 6., 12.]);
    Ok(())
}
```

- Enable `sme` for contiguous FP32 overwrite GEMM or `sme2-gemm` for eligible
  FP64 and complex GEMM with transpose, scaling, and strided views.
  Unsupported shapes or systems use portable Rust.
- Enable `threading` and call `gemm.set_num_threads` with a
  `NonZeroUsize` to set the worker limit for supported real GEMM paths.
  The default is one worker.
- Use `GemmWorkspace::portable()` to skip native detection and stay on
  portable Rust. `GemmWorkspace::default()` also does this. The ordinary
  multiplication methods on `MatrixRef` do not use a native backend.
- Advanced SME APIs include reusable packed operands and optional GEMV
  (`sme2-gemv`). `MatrixRef::mul_vec_into_with_sme` for FP64 and
  `MatrixRef::mul_vec_into_with_sme_f32` for FP32 can use SME2 for
  non-transposed and transposed products. These APIs require supported Apple
  Silicon and Clang with Arm SME support. See [the SME experiments](experiments/sme/README.md).

## Opt in to the Metal GPU

Enable the Cargo feature `metal`. On Apple Silicon macOS, use
`MetalWorkspace::new()` in place of `GemmWorkspace::new()` for FP32 GEMM.
The workspace uses the same `mul_mat_into` and `mul_mat_into_with` calls and
reports which backend ran. It considers the matrix shape and the available
CPU kernel before offloading. Jobs below the crossover, unsupported devices,
and declined GPU jobs use the normal one-worker CPU workspace.

The first eligible job initializes Metal. Call `is_available()` to check
the device and pay that setup cost ahead of time. Reuse the workspace to
reuse the GPU buffers. Calls are synchronous and include staging and copying
results back to the CPU. Other APIs stay on the CPU, including FP64 GEMM.

If several products share the same large B, prepare it once. This saves the
B copy on each Metal call at the cost of an upfront copy and a retained
Metal buffer. A and C still go through host staging and the normal CPU
fallback remains available. For a one-off product, use `mul_mat_into`.

```rust
# #[cfg(feature = "metal")]
# fn run() -> Result<(), Box<dyn std::error::Error>> {
use blas_rust::{MatrixRef, MetalWorkspace};

let (m, n, k) = (256, 4096, 1024);
let weights = vec![0.25_f32; k * n];
let mut workspace = MetalWorkspace::new();
let rhs = workspace.prepare_rhs(MatrixRef::new(&weights, k, n)?);
let mut output = vec![0.; m * n];
for value in [1.0, 2.0, 3.0, 4.0] {
    let batch = vec![value; m * k];
    workspace.mul_mat_into_prepared_rhs(MatrixRef::new(&batch, m, k)?, &rhs, &mut output)?;
}
# Ok(())
# }
```

The optional build uses Apple Clang and the system Metal and Metal
Performance Shaders frameworks. Measure the shape and layout crossover with
`cargo bench --bench metal_gemm --features metal,sme -- --require-metal --crossover`.
Use `--shape 256x4096x1024 --backend metal-raw --backend metal-prepared` to
compare ordinary and prepared calls for one shape. See the [profiling guide](experiments/metal/README.md)
for cache-pressure runs and Instruments traces.

## Solve dense systems with LAPACK

The `lapack` module provides real and complex LU, Cholesky, QR, and
least squares, along with structured solves and spectral decompositions.
It uses the same checked row-major matrix views as the BLAS routines.
See the [LAPACK usage, coverage, and benchmark guide](LAPACK.md).

## Use BLAS and LAPACK with `ndarray`

Enable the `ndarray` Cargo feature and use `ndarray` 0.17. Pass borrowed
`ArrayView2` inputs and `ArrayViewMut2` outputs to an
`NdarrayWorkspace`. The same workspace can multiply matrices, factor and
solve systems, and compute least-squares solutions and decompositions.

```rust
# #[cfg(not(feature = "ndarray"))]
# fn main() {}
# #[cfg(feature = "ndarray")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use blas_rust::{ndarray_adapter::NdarrayWorkspace, Transpose};
    use ndarray::array;

    let mut work = NdarrayWorkspace::portable();
    let a = array![[4.0_f64, 1.0], [1.0, 3.0]];
    let mut product = ndarray::Array2::zeros((2, 2));
    work.mul_mat_into(a.view(), a.view(), product.view_mut())?;

    let mut factors = a;
    let mut pivots = [0; 2];
    work.getrf(factors.view_mut(), &mut pivots)?;
    for mut rhs in [array![[6.0], [7.0]], array![[9.0], [5.0]]] {
        work.getrs(Transpose::None, factors.view(), &pivots, rhs.view_mut())?;
    }
    Ok(())
}
```

The default `CopyPolicy::Reject` requires a layout the adapter can borrow directly.
Compact row-major matrices are borrowed for both BLAS and LAPACK. GEMM
also borrows compact column-major and transposed views when it can express
the requested operation using the underlying matrix views. For other
layouts, use `work.with_copy_policy(CopyPolicy::Allow)` to pack into reusable
buffers and copy results back into the supplied output view. This includes
many sliced views and column-major inputs to LU, QR, and SVD.
Output copy-back touches only elements in the supplied view.

`LinearAlgebraWorkspace` offers the same backend choice for callers using
the crate's checked `MatrixRef` and `MatrixMut` types directly. Use
`new()` to select native acceleration when enabled and available, or
`portable()` to select portable kernels. The workspace retains GEMM
packing buffers, LU and Cholesky panels, Householder scratch, and buffers
used by SVD and Hermitian eigensolves. Some algorithm paths still allocate
temporary storage. The lower-level BLAS and LAPACK entry points remain
available.

The downstream example covers factor reuse, least squares, and SVD. Add
`--features native` to exercise SME dispatch on supported hardware. The
benchmark compares borrowed layouts, packing with fresh and reused workspaces,
and complete solve and decomposition workflows that include allocation.

```sh
CARGO_TARGET_DIR=target/ndarray-downstream \
  cargo run --locked --release --manifest-path tests/ndarray-downstream/Cargo.toml
cargo bench --locked --features ndarray --bench ndarray_workflow
```

## Verify and benchmark

```sh
cargo test
cargo bench --bench level1
cargo bench --bench level2
cargo bench --bench level3
```

To compare to vendored OpenBLAS on macOS, run these commands.

```sh
git submodule update --init --recursive
make -C vendor/openblas NOFORTRAN=1 NO_LAPACK=1
export RUSTFLAGS="-L native=$PWD/vendor/openblas"
export DYLD_LIBRARY_PATH="$PWD/vendor/openblas"
cargo bench --bench openblas_level1 --features openblas-bench
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench
```

Use `LD_LIBRARY_PATH` on Linux. Add `openblas-bench` for OpenBLAS in the
Level 2 and 3 targets. Use `-- --large` for the large GEMM sweep. Run
benchmarks one at a time. For Reference-LAPACK correctness checks, install
GNU Fortran and Clang and run `cargo test --release --features reference-blas`.
The tiered [BLAS and LAPACK comparison](experiments/performance/blas-comparison.md)
uses a LAPACKE-enabled OpenBLAS shared library and reports the four benchmark arms.

The default library forbids unsafe code. The portable SIMD dependency
`wide` encapsulates SIMD intrinsics. Optional native kernels and CBLAS
comparisons are outside the safe library boundary. See [current performance
results](current.md) and the upstream [OpenBLAS](vendor/openblas),
[BLIS](vendor/blis), and [Reference-LAPACK](vendor/reference-lapack) submodules.

For the latest M4 audit, see the [OpenBLAS parity plan](performance-plan.md)
and its [reproducible timing and profiling probes](experiments/performance/README.md).

The [tiered comparison benchmark](experiments/performance/blas-comparison.md)
runs OpenBLAS, portable Rust, SME-enabled Rust, and Rust with Metal on
the same fixtures in 10-, 30-, or 60-minute tiers.
