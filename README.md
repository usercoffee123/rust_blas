# Rust BLAS

Safe Rust vector and matrix operations on slices. The default build does not
link to a native BLAS library.

Implement the checked GEMM and GEMV backend interface to add CPU instruction
sets or GPU libraries. [Backend integration guide](BACKENDS.md)

## Start here

The element type selects the precision. Use `f32`, `f64`, `Complex32`,
or `Complex64`.

```rust
use blas_rust::{MatrixRef, Vector, VectorMut};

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
| Compute a dot product or norm | `x.dot(&y)?` or `x.norm()` with the `Vector` trait |
| Multiply into a new vector or matrix | `a.mul_vec(&x)?` or `linalg::matmul(a, b)?` |
| Multiply into a buffer you already have | `a.mul_vec_into(&x, &mut y)?` or `a.mul_mat_into(b, &mut c)?` |
| Multiply with transpose or scaling | `mul_vec_into_with` and `GemvOptions`, or `mul_mat_into_with` and `GemmOptions` |
| Solve a square system | [`linalg::solve(a, b)?`](#solve-a-square-system) |
| Solve repeatedly with the same A | [`work.lu_factor(a)?` and `work.solve_factored_in_place(&lu, rhs)?`](#reuse-a-factor-fit-least-squares-or-compute-an-svd) |
| Multiply and solve with the same banded matrix | [`BandedMatrixRef` and `linalg::banded_lu_factor(a)?`](LAPACK.md#structured-and-expert-solves) |
| Fit least squares or compute a thin SVD | [`linalg::least_squares(a, b)?` or `linalg::svd(a)?`](#reuse-a-factor-fit-least-squares-or-compute-an-svd) |
| Reuse GEMM scratch or select acceleration | [`GemmWorkspace`](#reuse-a-workspace-for-gemm) |
| Use `ndarray` views | [`NdarrayWorkspace`](#use-blas-and-lapack-with-ndarray) |

Both matrix views take and report the **stored row-major shape**. Use
`shape()` to get `(rows, columns)`. A transpose option swaps the effective
rows and columns for that operation. Use
`MatrixRef::with_stride` and `MatrixMut::with_stride` for padded rows. Use
`MatrixRef::column` and `MatrixMut::column` to view a slice as an `n × 1` matrix.

For GEMM, pass a mutable slice, array, or `Vec` to infer the output shape
from the effective inputs. Pass a `MatrixMut` if you want to supply the
shape explicitly or preserve padding between rows. Either way, extra
elements and padding are left alone.

```rust
use blas_rust::{GemmOptions, MatrixRef, Transpose};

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
accumulation of FP32 inputs. Use `Strided::every(&x, step)?` for evenly
spaced elements or `Strided::new` for a signed stride and explicit length.
When passing a contiguous operand alongside a strided one, wrap the slice
with `Strided::from_slice(&x)`. See [rotations](src/rotation.rs) for Givens
rotations and related operations.

Default matrix options overwrite nonempty products. With zero inner
dimension, `mul_vec_into` writes zeros. `mul_vec_into_with` preserves the
output under BLAS GEMV rules.

## Solve a square system

Pass a square `n × n` coefficient matrix and an `n × nrhs` matrix with one
right-hand side per column. The returned matrix has shape `(n, nrhs)` and
owns its row-major elements. Both inputs are borrowed read-only.
Pass an owned result to another operation with `as_ref()` or borrow it as
an output with `as_mut()`. `linalg::Matrix::from_vec` takes ownership of an
existing row-major buffer and checks its length against the shape.

```rust
use blas_rust::{linalg, MatrixRef};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = MatrixRef::new(&[2.0_f64, 1., 1., 3.], 2, 2)?;
    let b = MatrixRef::column(&[4., 7.]);
    let x = linalg::solve(a, b)?;
    assert_eq!(x.shape(), (2, 1));
    assert_eq!(x.as_slice(), [1., 2.]);
    Ok(())
}
```

Use `LinearAlgebraWorkspace::solve(a, b)` to reuse factorization scratch
and share the workspace's CPU backend across solves.

## Reuse a factor, fit least squares, or compute an SVD

Use `LinearAlgebraWorkspace` to share scratch and CPU backend selection
across matrix products, solves, and decompositions. `work.lu_factor(a)`
copies A into owned row-major factors and allocates the pivots. The factor
can outlive the workspace that created it. `work.solve_factored_in_place`
overwrites caller-owned right-hand sides. The factor also offers
`lu.solve(b)` for a new result and `lu.solve_in_place(b)` for a portable solve.

```rust
use blas_rust::{LinearAlgebraWorkspace, MatrixMut, MatrixRef};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = MatrixRef::new(&[2.0_f64, 1., 1., 3.], 2, 2)?;
    let mut work = LinearAlgebraWorkspace::new();
    let lu = work.lu_factor(a)?;
    for (mut rhs, expected) in [([4., 7.], [1., 2.]), ([5., 5.], [2., 1.])] {
        work.solve_factored_in_place(&lu, MatrixMut::column(&mut rhs))?;
        assert_eq!(rhs, expected);
    }

    let a = MatrixRef::new(&[1.0_f64, 0., 0., 2., 0., 0.], 3, 2)?;
    let b = MatrixRef::column(&[1., 4., 0.]);
    let fit = work.least_squares(a, b)?;
    assert_eq!(fit.rank, 2);
    assert_eq!(fit.solution.as_slice(), [1., 2.]);

    let decomposition = work.svd(a)?;
    assert_eq!(decomposition.singular_values, [2., 1.]);
    assert_eq!(decomposition.u.shape(), (3, 2));
    assert_eq!(decomposition.vh.shape(), (2, 2));
    Ok(())
}
```

`work.matmul(a, b)` allocates the product and reuses GEMM scratch. To
write into an existing buffer, use `work.mul_mat_into(a, b, &mut output)`.
The owned `work.solve`, `work.least_squares`, and `work.svd` calls allocate
their results and reuse the workspace's algorithm scratch. The corresponding
free functions in `linalg` support one-shot calls.

Least squares accepts B with the same number of rows as A and returns a
minimum-norm solution with one row per column of A. It uses a rank cutoff
relative to machine epsilon. Thin SVD returns `U`, the singular values, and
`Vᴴ` for `A = U Σ Vᴴ`. Use the [LAPACK routines](LAPACK.md) for explicit
output buffers, Cholesky and other structured solves, full singular
vectors, or a custom rank cutoff.

## Reuse a workspace for GEMM

Use `GemmWorkspace::new()` with the same `mul_mat_into` and
`mul_mat_into_with` methods for FP32, FP64, and complex values.
The workspace selects an eligible native backend when enabled and keeps its
scratch for later calls. It returns the backend used, which you can ignore
with `?`.

```rust
use blas_rust::{GemmWorkspace, MatrixRef};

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

- Enable `x86` on x86-64 for runtime selection of AVX-512F or AVX2 with FMA.
  `GemmWorkspace::new()` uses these kernels for eligible real and complex
  FP32 and FP64 GEMM and GEMV. Contiguous dot products, scaled addition,
  and real scaling also use runtime detection. See the [x86 guide](BACKENDS.md#x86-64)
  for explicit selection and packed right operands.
- Enable `sme` for eligible FP32 products, including some transpose, scaling,
  and padded layout cases. Enable `sme2-gemm` for eligible FP64 and complex
  products. Shapes outside the native kernels' supported ranges use portable Rust.
- Enable `threading` and call `gemm.set_num_threads` with a
  `NonZeroUsize` to set the worker limit for supported GEMM paths.
  The default is one worker.
- Use `GemmWorkspace::portable()` to skip native detection and stay on
  portable Rust. `GemmWorkspace::default()` also does this. The ordinary
  multiplication methods on `MatrixRef` do not use a native backend.
- Advanced SME APIs include reusable packed operands and optional GEMV
  (`sme2-gemv`). `MatrixRef::mul_vec_into_with_sme` for FP64 and
  `MatrixRef::mul_vec_into_with_sme_f32` for FP32 can use SME2 for
  non-transposed and transposed products. These APIs require supported Apple
  Silicon and Clang with Arm SME support. See [the SME experiments](experiments/sme/README.md).

## Use a Rust kernel on NVIDIA GPUs

Enable `cuda-rust` and create `CudaWorkspace::rust()` to run a
[register-tiled FP32 kernel](backends/cuda/kernels/sgemm.rs) written in Rust.
This feature alone uses the NVIDIA driver without enabling cuBLAS. The
compiled PTX ships with the backend, so a normal build uses stable Rust.
A compatible GPU and driver are needed to run the kernel.

```rust
# #[cfg(not(feature = "cuda-rust"))]
# fn main() {}
# #[cfg(feature = "cuda-rust")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use blas_rust::{CudaWorkspace, MatrixRef};
    let mut work = CudaWorkspace::rust();
    let data = vec![1.0_f32; 256 * 256];
    let a = MatrixRef::new(&data, 256, 256)?;
    let mut output = vec![0.0; 256 * 256];
    let route = work.mul_mat_into(a, a, &mut output)?;
    println!("{route:?}");
    assert_eq!(output[0], 256.);
    Ok(())
}
```

With only `cuda-rust` enabled, `CudaWorkspace::new()` also uses the Rust
kernel. With both `cuda` and `cuda-rust`, `new()` selects cuBLAS and `rust()`
selects the Rust kernel. Both support transpose, scaling, padded row-major
views and prepared weights. Both report `CudaGemmBackend::Cuda` for GPU
execution and `CudaGemmBackend::Cpu(_)` for fallback. The Rust kernel always
computes in FP32, even when TF32 is enabled for cuBLAS.

Run the GPU checks or the [timing example](examples/cuda_rust.rs) on a
compatible machine. Both commands require actual GPU execution.

```sh
BLAS_REQUIRE_CUDA=1 cargo test --locked --release --features cuda-rust --test cuda
cargo run --locked --release --features cuda-rust --example cuda_rust
```

See [CUDA kernel development](BACKENDS.md#rust-cuda-kernel) to regenerate the PTX.

## Use NVIDIA cuBLAS for FP32 GEMM

Enable the `cuda` feature and use `CudaWorkspace`. The workspace loads the
NVIDIA driver and cuBLAS at runtime through `cudarc`. The build needs no
CUDA headers or compiler. GPU execution needs a compatible driver and
cuBLAS shared library on the loader path. The workspace uses the first
visible GPU. Set `CUDA_VISIBLE_DEVICES` before starting the process to
choose a device.

```rust
# #[cfg(not(feature = "cuda"))]
# fn main() {}
# #[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use blas_rust::{CudaWorkspace, MatrixRef};

    let mut work = CudaWorkspace::new();
    let weights = vec![0.25_f32; 512 * 512];
    let b = MatrixRef::new(&weights, 512, 512)?;
    let rhs = work.prepare_rhs(b);
    let mut output = vec![0.; 16 * 512];
    for value in [1.0, 2.0] {
        let batch = vec![value; 16 * 512];
        let a = MatrixRef::new(&batch, 16, 512)?;
        let route = work.mul_mat_into_prepared_rhs(a, &rhs, &mut output)?;
        println!("{route:?}");
        assert_eq!(output[0], 128. * value);
    }
    Ok(())
}
```

For a single product use `work.mul_mat_into(a, b, &mut output)`.
Use `mul_mat_into_with` for transpose and scaling. Results are ready in
host memory when the call returns. Reuse the workspace to keep its stream,
cuBLAS handle and staging buffers. Prepared weights stay on the original
GPU and retain a borrowed host view for fallback.

Small jobs, unavailable devices and failed submissions use the CPU.
Check `CudaGemmBackend::Cuda` on each call to confirm GPU execution.
`is_available()` initializes the device early. Full FP32 is the default.
Use `work.set_allow_tf32(true)` to allow lower-precision TF32 inputs on
supported hardware. This can change the numerical results.

```sh
BLAS_REQUIRE_CUDA=1 cargo test --locked --release --features cuda --test cuda
./scripts/benchmark --suite core --provider openblas --provider cuda --case-id L3-sgemm-256x256x256-nn
```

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
Performance Shaders frameworks. The [BLAS comparison](experiments/performance/blas-comparison.md)
measures Metal on Intel's FP32 GEMM workloads.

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
    use blas_rust::ndarray_adapter::NdarrayWorkspace;
    use ndarray::array;

    let mut work = NdarrayWorkspace::portable();
    let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
    let b = work.matmul(a.view(), array![[1.0], [2.0]].view())?;
    let x = work.solve(a.view(), b.view())?;
    assert_eq!(x, array![[1.0], [2.0]]);
    Ok(())
}
```

The owned `solve` copies A into its factors and B into its result in any
array layout. If A is shared across solves, call `work.lu_factor(a.view())`
once and `work.solve_factored_in_place(&lu, rhs.view_mut())` for each RHS.
Factorization copies the logical input into row-major storage regardless
of `CopyPolicy`. Solves reuse that storage and apply the copy policy only
to the RHS. The same factor also works with `LinearAlgebraWorkspace`.

For the buffer-based routines and matrix multiplication,
the default `CopyPolicy::Reject` requires a layout the adapter can borrow directly.
Compact row-major matrices are borrowed for both BLAS and LAPACK. GEMM
also borrows compact column-major and transposed views when it can express
the requested operation using the underlying matrix views. `potrf` can
borrow compact column-major inputs, and `potrs` can reuse those factors
for real and complex matrices. `getrs` and `potrs` can borrow compact
column-major right-hand sides column by column. For layouts that
require packing, such as many sliced views and column-major inputs to
`getrf`, `geqrf`, and `gesvd`, use
`work.with_copy_policy(CopyPolicy::Allow)`. The workspace reuses its
packing buffers and copies back only elements in the supplied output view.

`LinearAlgebraWorkspace` offers the same backend choice for callers using
the crate's checked `MatrixRef` and `MatrixMut` types directly. `new()`
prefers enabled native kernels. `portable()` and `default()` select
portable kernels. The workspace retains GEMM
packing buffers, LU and Cholesky panels, Householder scratch, and buffers
used by SVD and Hermitian eigensolves. Some algorithm paths still allocate
temporary storage. The lower-level BLAS and LAPACK entry points remain
available.

To migrate a slice-based or native BLAS call, use the same scalar precision
and pass checked views with the stored dimensions. Options carry transpose,
conjugation, and scaling for GEMM. Use the workspace's LAPACK methods for
explicit factor, pivot, and output buffers. The adapter exposes GEMM, LU,
Cholesky, QR and Q application, QR and SVD least squares, SVD, and Hermitian
eigendecomposition. See [LAPACK coverage](LAPACK.md) for additional routines
available directly through `blas_rust::lapack`.

The downstream example covers factor reuse, least squares, and SVD. Add
`--features native` to exercise SME dispatch on supported hardware.

```sh
CARGO_TARGET_DIR=target/ndarray-downstream \
  cargo run --locked --release --manifest-path tests/ndarray-downstream/Cargo.toml
```

## Verify and benchmark

Run `cargo test` for the default correctness suite. For Reference-LAPACK
correctness checks, install GNU Fortran and Clang and run
`cargo test --release --features reference-blas`.

Run the five 2,000-square GEMM and LAPACK comparisons against OpenBLAS.

```sh
./scripts/benchmark
```

The command selects Rust backends for the host, prints timings and speedups,
and saves the report under `target/benchmarks`. Add `--full` for the 21-case
sweep through 8,000, or `--thread-sweep` for worker caps of 1, 2, 4, and 8.
The first run can build the pinned OpenBLAS when GNU Fortran and the build
tools are installed. [Benchmark options](experiments/performance/blas-comparison.md)

Use `./scripts/benchmark --suite core --tier smoke` for a broader comparison
and `--suite workflow` for end-to-end applications. The suite can compare
OpenBLAS, BLIS, faer, and the supported Rust, CUDA and Metal paths. [Benchmark suite](experiments/performance/benchmark-suite.md)

### Find the implementation

| Area | Start here | Tests |
| --- | --- | --- |
| Vector operations and strides | [Vector traits](src/vector.rs), [strided views](src/strided.rs) | [Level 1](tests/level1.rs) |
| Matrix views and shape checks | [Views](src/matrix.rs), [checked options](src/ops.rs) | [Matrix views](tests/matrix.rs), [convenience methods](tests/ergonomics.rs) |
| Matrix multiplication and backend selection | [GEMM](src/level3.rs), [scalar dispatch](src/matrix/kernels.rs), [workspace dispatch](src/workspace.rs), [x86](backends/x86), [SME](backends/sme), [Metal](backends/metal), [CUDA](backends/cuda) | [Level 3](tests/level3.rs) |
| Structured matrices | [Level 2 symmetric](src/level2/symmetric.rs), [Level 2 triangular](src/level2/triangular.rs), [Level 3 symmetric](src/level3/symmetric.rs), [rank updates](src/level3/rank_update.rs) | [Level 2](tests/level2.rs), [Level 3](tests/level3.rs) |
| Solves and decompositions | [Dense API](src/linalg/dense.rs), [LU](src/lapack/lu.rs), [Cholesky](src/lapack/cholesky.rs), [LAPACK index](src/lapack.rs) | [Dense API](tests/linalg.rs), [LAPACK](tests/lapack.rs) |
| Array layouts and packing | [ndarray adapter](src/ndarray_adapter.rs) | [Adapter tests](tests/ndarray_adapter.rs) |

The default library forbids unsafe code. The portable SIMD dependency
`wide` encapsulates SIMD intrinsics. Optional native kernels and CBLAS
comparisons are outside the safe library boundary. See the
[historical performance results](current.md) and upstream
[OpenBLAS](vendor/openblas), [BLIS](vendor/blis), and
[Reference-LAPACK](vendor/reference-lapack) submodules.
