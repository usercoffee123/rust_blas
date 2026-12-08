# Rust BLAS

A safe Rust implementation of BLAS vector, matrix–vector, and matrix–matrix
operations. The default build does not link a native BLAS library.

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

## Matrix operations

Use `MatrixRef` and `MatrixMut` to borrow row-major slices. For padded rows,
use `with_stride` to specify the distance in elements between row starts.
The views validate dimensions, stride, and storage before a kernel runs.

```rust
use blas_rust::prelude::*;

let a = MatrixRef::new(&[1.0_f64, 2.0, 3.0, 4.0], 2, 2)?;
let b = MatrixRef::new(&[2.0, 0.0, 0.0, 3.0], 2, 2)?;

assert_eq!(a.mul_vec(&[2.0, 1.0])?, [4.0, 10.0]);
assert_eq!(a.mul_mat(b)?, [2.0, 6.0, 6.0, 12.0]);

let mut output = [0.0; 4];
a.mul_mat_into(b, MatrixMut::new(&mut output, 2, 2)?)?;
assert_eq!(output, [2.0, 6.0, 6.0, 12.0]);
# Ok::<(), blas_rust::MatrixError>(())
```

The `level2` and `level3` modules provide explicit BLAS operations for
scaled products, transpose and conjugate-transpose, structured matrices,
rank updates, and triangular multiply and solve. Both support `f32`,
`f64`, `Complex32`, and `Complex64`. Routine docs describe the row-major
banded and packed formats and which triangle is read or written. Level-2
vector operands are slices except for `gemv_strided`, which accepts checked
positive and negative strides.

## Which API should I use?

The crate's [compiled recipes](src/lib.rs) show these calls with real
dimensions and expected results.

| Task | Start here |
| --- | --- |
| One portable matrix product | `a.mul_mat_into(b, c)` |
| Repeated FP32 products with optional hardware acceleration | Create one `GemmWorkspace::prefer_sme()`, then reuse `workspace.multiply_into(a, b, c)` |
| Matrix product with scaling or transpose | `a.mul_mat_into_with(b, c, GemmOptions { .. })` |
| Matrix–vector product with scaling or transpose | `a.mul_vec_into_with(x, y, GemvOptions { .. })` |
| Triangular solve or exact BLAS semantics | `level3::trsm` or the relevant routine in `level2` / `level3` |
| Dot product with a strided operand | Use `Strided` for both operands, with a step of one for a contiguous operand |

All matrix shapes are specified in stored row-major order. The named options
methods report expected and actual dimensions without changing the original
BLAS error types. A zero inner dimension in `mul_vec_into` writes zeros.
`mul_vec_into_with` preserves BLAS GEMV's behavior and leaves y unchanged
when either dimension of A is zero.

## Safe Rust and where `unsafe` is needed

The library itself forbids `unsafe` with `#![forbid(unsafe_code)]`.
Vector and matrix operations use borrowed slices, checked views, and safe
iterators. A strided view checks that its endpoints are in bounds and that the
stride is nonzero. Its mutable iterator steps through a slice iterator, which
can yield distinct mutable references without this crate doing any raw
pointer arithmetic.

The SIMD kernels call the safe API of [`wide`](https://crates.io/crates/wide).
That dependency uses `unsafe` internally for operations such as architecture
intrinsics. The library can use SIMD without writing its own unsafe loads or
requiring callers to manage CPU features.

The repository's explicit `unsafe` blocks are in optional native comparison
tests and benchmarks and the opt-in SME backend. Calling CBLAS requires an
unsafe foreign-function call because Rust cannot verify what the linked C or
Fortran code will do with the pointers it receives. The caller must match the native ABI and
provide live, correctly laid out buffers with sufficient storage for the
specified dimensions and strides, plus writable output and no overlap where
the routine disallows it. This boundary is needed to compare with native
BLAS implementations. It is not used to compute results in the Rust library,
and the default build does not link native BLAS.

## Opt in to Arm SME matrix multiplication

Enable the Cargo feature with `cargo add blas-rust --path /path/to/blas_rust --features sme`
or add `features = ["sme"]` to an existing dependency entry. On arm64 macOS,
building this feature requires Clang with Arm SME ACLE support. Enabling it
does not change the behavior of existing portable GEMM calls. Use
`GemmWorkspace::prefer_sme()` for repeated contiguous FP32 products. It
gets dimensions from the matrix views, reuses scratch, and falls back to
portable Rust for unsupported CPUs and layouts. The same code builds without
the feature. The returned `GemmBackend` tells you which path ran.

```rust
use blas_rust::{GemmWorkspace, MatrixMut, MatrixRef};

let a = MatrixRef::new(&[1.0_f32, 2., 3., 4., 5., 6.], 2, 3)?;
let b = MatrixRef::new(&[1.0, 0., 0., 1., 1., 1.], 3, 2)?;
let mut c = [0.; 4];
let mut workspace = GemmWorkspace::prefer_sme();
workspace.multiply_into(a, b, MatrixMut::new(&mut c, 2, 2)?)?;
assert_eq!(c, [4., 5., 10., 11.]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Use the lower-level SME API only when you need to manage scratch or reuse
a prepacked A directly.

```rust
use blas_rust::{sme::Sme, MatrixMut, MatrixRef};

let a = [1.0_f32, 2.0, 3.0, 4.0];
let b = [2.0_f32, 0.0, 0.0, 3.0];
let mut c = [0.0_f32; 4];

if let Some(sme) = Sme::detect() {
    let mut scratch = [0.0_f32; 4]; // Reuse across products of the same shape.
    sme.mul_into(2, 2, 2, &a, &b, &mut c, &mut scratch)?;
} else {
    MatrixRef::new(&a, 2, 2)?
        .mul_mat_into(MatrixRef::new(&b, 2, 2)?, MatrixMut::new(&mut c, 2, 2)?)?;
}
assert_eq!(c, [2.0, 6.0, 6.0, 12.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Both SME APIs compute contiguous row-major `C = A × B` in `f32` only.
The low-level API takes an `m × k` scratch buffer. SME does not support
strides, transpose, or scaling. To multiply the same A by different right operands, call
`pack_a(m, k, a, scratch)` once and pass the returned operand to
`mul_packed_into(n, &packed, b, c)`. This avoids repacking A on every call.
For large products, SME also packs B in bounded groups. To avoid allocating
that scratch on every call, allocate
`sme.recommended_b_scratch_len(m, n, k)` floats once and pass the buffer to
`mul_into_with_b_scratch` along with the existing A scratch. Use
`mul_packed_into_with_b_scratch` when A is already packed. A zero-length
recommendation means the shape does not need B scratch. The default
recommendation is at most 8 MiB.

Unsupported targets and CPUs return `None` from `Sme::detect()`.
The native call lives in an optional backend crate, so this library still
forbids `unsafe`. See the [correctness and performance results](experiments/sme/README.md).

## Optional FP64 SME2 GEMM

Enable the `sme2-gemm` feature and reuse a `GemmWorkspace::prefer_sme()`.
Call `workspace.multiply_f64_into_with(a, b, c, options)` to compute
`C = alpha * op(A) * op(B) + beta * C` and see which backend ran. The
native path accepts strides and transpose options. It requires dimensions of
at least 32 and an Apple CPU with FP64 ZA and a 512-bit streaming vector
length. Other cases fall back to portable Rust. The workspace reuses packing
scratch between calls. The default safe GEMM APIs are unchanged.

Run `bash experiments/sme/run.sh --dgemm` on supported hardware to compare
safe Rust, the opt-in backend, and single-threaded OpenBLAS. Add
`--general` to exercise all transpose combinations on padded views. Add
`--overwrite` for unit alpha and zero beta, or `--accumulate` for nonzero beta.


## Opt in to transposed FP64 GEMV on SME2

Enable the `sme2-gemv` Cargo feature (it includes `sme`). The
`mul_vec_into_with_sme` method uses the same named options as
`mul_vec_into_with` and reports which path ran. Detect SME once if
you will make repeated calls.

```rust
use blas_rust::{sme::Sme, GemvOptions, MatrixRef, Transpose};

let data = [1.0_f64; 64 * 64];
let a = MatrixRef::new(&data, 64, 64)?;
let x = [1.0; 64];
let mut y = [0.0; 64];
let sme = Sme::detect();
a.mul_vec_into_with_sme(
    &x, &mut y,
    GemvOptions { op: Transpose::Transpose, ..Default::default() },
    sme.as_ref(),
)?;
assert_eq!(y, [64.0; 64]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

On arm64 macOS this feature requires Clang with SME2 ACLE support.
The acceleration requires OS-reported SME2 and FP64 ZA support.
Nontransposed products, unsupported hosts, and shapes outside the tuned
range use portable Rust. Standard GEMV calls do not dispatch to SME2.
The native kernel uses fused arithmetic, so rounding may differ.
See the [per-shape benchmark](experiments/sme/README.md#transposed-fp64-gemv).

## Tests and benchmarks

Run the test suite with `cargo test`. The basic Rust/scalar throughput
benchmark is `cargo bench --bench level1`. For the complete comparison against
optimized OpenBLAS, build the vendored library and run:

```sh
make -C vendor/openblas NOFORTRAN=1 NO_LAPACK=1
RUSTFLAGS="-L native=$PWD/vendor/openblas" \
DYLD_LIBRARY_PATH="$PWD/vendor/openblas" \
  cargo bench --bench openblas_level1 --features openblas-bench
```

The benchmark compares the standard Level-1 routines in single and double
precision, real and complex, plus mixed-precision dots. It uses seven vector
sizes from 256 to 16,777,216 elements, prints the OpenBLAS runtime configuration,
pins OpenBLAS to one thread, and reports median timings and Rust/OpenBLAS
ratios after warm-up. These are
machine- and build-specific microbenchmark results, not performance guarantees.

The OpenBLAS comparison also runs sustained single-precision `iamax` and
`nrm2` cases at the largest size. Each case takes about 30 seconds total,
with three five-second samples per implementation. It reports every sample's
call count and time per element, plus the median for each implementation.

Matrix benchmarks run without any native library:

```sh
cargo bench --bench level2
cargo bench --bench level3
```

To compare against the same single-threaded OpenBLAS build, use
`--features openblas-bench` and the library search paths above. On Linux, use
`LD_LIBRARY_PATH` in place of `DYLD_LIBRARY_PATH`. Alternatively use
`--features reference-blas` to compare against Reference-LAPACK. Run the
benchmark targets separately to avoid competing for CPU time.

Level 2 covers representative dense, banded, structured, and triangular
matrix–vector operations and a rank update. Level 3 covers all nine matrix
operation families, including rectangular GEMM. Results are medians of three
samples. The timings are local measurements, not performance guarantees.

## Threaded GEMM

Enable the optional `threading` feature and call
`GemmWorkspace::set_num_threads` with a nonzero worker limit. The default is
one thread. The workspace reuses a private worker pool and scratch; it falls
back to fewer workers on small or short products. Both the portable and opt-in
SME GEMM backends can use the pool. The native path uses tile-aligned row
shards and avoids dispatching small products. On Apple M4, large grouped
FP32 jobs can overlap RHS packing with SME computation. For the largest
shapes, two compute jobs share each packed panel rather than repacking it
independently. The pipeline reuses two RHS buffers, with up to 16 MiB total
RHS scratch. Very large FP64 products use at most two workers, and large
FP64 row slabs use cache blocking independently of thread count.
FP32 takes the overwrite-only
`multiply_into` path, and FP64 uses `multiply_f64_into_with` for alpha, beta,
transpose and strided views. The standalone BLAS routines remain serial.

```rust
# #[cfg(feature = "threading")]
# fn example() -> Result<(), Box<dyn std::error::Error>> {
use blas_rust::GemmWorkspace;
use std::num::NonZeroUsize;

let mut workspace = GemmWorkspace::portable();
workspace.set_num_threads(NonZeroUsize::new(4).unwrap())?;
// Reuse workspace.multiply_into(...) or workspace.multiply_f64_into_with(...).
# Ok(())
# }
```

With the OpenBLAS library search paths shown above, run:

```sh
cargo bench --bench threaded_gemm --features threading,sme2-gemm,openblas-bench
```

The CSV compares portable Rust, SME, and OpenBLAS on contiguous FP32 and
FP64 GEMM at worker limits of 1, 2 and 4. It reports the backend actually
selected. OpenBLAS can likewise use fewer
threads for a given shape. Timings exclude thread-pool creation and workspace
warm-up but include packing and synchronization. To reverse the run order,
pass `-- 4 2 1`. Pass `-- --large` to benchmark up to 4096×4096 square
and 6144-row/column rectangular products, with an extra forced SME row split
at 2 and 4 threads. Add `--native-only` to skip the slower portable runs and
`--reverse` to reverse backend order. The forced comparison requires native
SME support.

## Reference correctness and performance checks

The optional `reference-blas` feature builds the vendored Reference-LAPACK
Fortran BLAS and CBLAS wrappers. GNU Fortran (or another compatible compiler
selected with `FC`), `clang` (overridable with `CC`), and `ar` are required.
It enables comparisons of the standard Level-1 routines, plus selected
Level-2 and Level-3 operations with padded rows and transpose options:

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
