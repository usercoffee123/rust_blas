# LAPACK support

The `blas_rust::lapack` module provides dense factorizations and solves
in place using the existing checked row-major matrix views. LU and
Cholesky support `f32`, `f64`, `Complex32`, and `Complex64`. QR and
least squares support the two real precisions.

| Routine | Operation |
| --- | --- |
| `getrf` | Rectangular LU factorization with partial row pivoting |
| `getrs` | Solve from square LU factors with normal, transposed, or conjugate-transposed A |
| `gesv` | Factor and solve a general square system |
| `potrf` | Cholesky factorization using the selected triangle of a symmetric or Hermitian positive-definite matrix |
| `potrs` | Solve using a Cholesky factor |
| `posv` | Factor and solve an SPD system |
| `geqrf` | Rectangular Householder QR factorization |
| `orgqr` | Form selected leading columns of Q from Householder factors |
| `ormqr` | Apply Q or Qᵀ to another matrix from either side |
| `gels` | Full-rank least squares or minimum-norm solve for a rectangular system |
| `geqp3` | Householder QR with column pivoting |
| `gelsy` | Rank-revealing minimum-norm least squares |

Use `getrf` or `potrf` once when solving repeatedly with the same
coefficient matrix. Each right-hand side is a column of B, even though
the storage is row-major. LU pivots record zero-based row swaps. Cholesky
reads and writes only the selected triangle.
Complex Cholesky reads only the real part of the input diagonal. It
uses conjugate-transpose solves and Hermitian rank-k updates.

```rust
use blas_rust::{lapack, MatrixMut, MatrixRef, Transpose};

let mut a = [2.0_f64, 1.0, 1.0, 3.0];
let mut pivots = [0; 2];
lapack::getrf(MatrixMut::new(&mut a, 2, 2)?, &mut pivots)?;

let lu = MatrixRef::new(&a, 2, 2)?;
let mut b = [4.0, 7.0];
lapack::getrs(Transpose::None, lu, &pivots, MatrixMut::new(&mut b, 2, 1)?)?;
assert_eq!(b, [1.0, 2.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Shape and pivot-buffer errors leave the inputs unchanged. On a zero LU
pivot, the factorization reports the first zero diagonal after completing
the remaining columns. Cholesky reports the first nonpositive or
nonfinite diagonal update. The combined drivers preserve B on a
factorization failure. Fortran LAPACK's argument order, column-major
storage, one-based pivots, and integer `INFO` codes differ from this API.
[Reference LAPACK routine documentation](https://www.netlib.org/lapack/explore-html/)

## QR and least squares

`geqrf` stores R and the Householder vector tails in A. Pass a tau
slice of length `min(m, n)`. Keep the factors and tau for repeated
`ormqr` calls. To form Q explicitly, copy the reflector columns into
an output matrix with the desired number of columns, then call
`orgqr` in place.

`gels` accepts A or its transpose and multiple right-hand sides.
Use a B view with `max(m, n)` rows and put the inputs in its leading
rows. The solution overwrites the leading rows of B. In an
overdetermined problem, the remaining rows contain orthogonally
transformed residuals. An exactly zero diagonal of the triangular
factor is reported as `RankDeficient`. [Reference LAPACK GELS](https://www.netlib.org/lapack/lapack_routine/dgels.f)

`geqp3` adds column pivoting and writes the permutation into an output
slice of length n. The permutation gives the original zero-based column
index at each pivoted position. Its reflectors work with `orgqr` and
`ormqr`. Every column is eligible for pivoting.

`gelsy` uses pivoted QR and an incremental condition estimate to select
the effective rank. Supply an `rcond` cutoff in `[0, 1]`. The solver
returns the rank and writes the minimum-norm solution to the first n
rows of B. It accepts rectangular and rank-deficient matrices and
multiple right-hand sides. [Reference LAPACK GELSY](https://www.netlib.org/lapack/explore-html/dc/d8b/group__gelsy_ga6d1d46ead18df76e993cd4eda6dc1bbb.html)

The implementations reuse the Rust BLAS vector norm and scaling
kernels, GEMV and GER for individual Householder transformations,
and TRSV or TRSM for the least-squares triangular system. Qualifying
larger QR factorizations combine a panel of reflectors and update the
trailing matrix through `GemmWorkspace`, which can use SME when enabled
and the operands qualify. The crossover keeps the rank-one path for
tall FP32 shapes, where it measured faster on the Apple M4.

## Tests and benchmarks

The default test suite covers reconstruction, solve residuals, row
pivoting, transposed solves, multiple right-hand sides, padded views,
empty operands, and factorization failures.

```sh
cargo test --release --test lapack
cargo bench --bench lapack
```

The existing `vendor/reference-lapack` submodule supplies the oracle.
Initialize it before running the reference tests. A Fortran compiler
is required for the opt-in feature.

```sh
git submodule update --init vendor/reference-lapack
cargo test --release --features reference-lapack --test reference_lapack
cargo bench --features reference-lapack --bench lapack
```

For QR, run the native and differential suites and the paired benchmark.

```sh
cargo test --release --test lapack_qr
cargo test --release --features reference-lapack --test reference_qr
cargo bench --features reference-lapack --bench lapack_qr
```

The QR benchmark reports per-routine medians for tall, wide, and
square operands. Inputs and layout conversion are outside the timed
interval. It includes one and eight right-hand sides and accepts
`-- --quick` for a shorter run.

The extended tests compare complex direct solves, pivoted QR, and
rank-revealing solutions with Reference LAPACK in both precisions.

```sh
cargo test --release --features reference-lapack --test reference_complex --test reference_rank
cargo bench --features reference-lapack --bench lapack -- --complex
cargo bench --features reference-lapack --bench lapack_qr -- --pivoted
```

Use `-- --complex --upper` for upper Hermitian storage. The pivoted
benchmark includes rank-deficient tall and wide fixtures.

Selected Apple M4 medians for the extended routines:

| Fixture | Rust | Reference LAPACK |
| --- | ---: | ---: |
| Complex64 GETRF, order 512 | 11.77 ms | 13.59 ms |
| Complex64 lower POTRF, order 512 | 7.12 ms | 7.21 ms |
| Complex64 upper POTRF, order 512 | 6.83 ms | 12.66 ms |
| FP64 GEQP3, `512 × 256` | 4.72 ms | 15.15 ms |
| FP64 GELSY, `512 × 256`, 8 RHS | 5.94 ms | 16.00 ms |

On the Apple M4, FP64 QR at order 512 took **8.90 ms** with portable
blocked updates, down from **11.98 ms** with rank-one updates alone.
It took **4.24 ms** with `sme2-gemm` enabled. Reference LAPACK with
reference BLAS took **41.24 ms** in the portable comparison.
The complete FP64 least-squares solve at that order with eight
right-hand sides took **9.81 ms** in the portable build and **5.31 ms**
in the SME-enabled build.

The benchmarks measure factorization, a solve with reused factors,
and factor-plus-solve separately. Data generation, conversion between
matrix layouts, and reset copies are outside the timed interval. The
reference timings use Reference LAPACK and its reference BLAS.
The default orders are 32, 128, and 512, with one or eight right-hand
sides for the solves. Pass `-- --large` to include order 1024,
`-- --upper` to measure upper Cholesky storage, or `-- --quick` for
a smoke test. Results are emitted as CSV.

The first test run failed at the six routine stubs. The implementation
then passed reconstruction and solve tests, followed by differential
checks in both precisions. Baseline benchmarks preceded the use of
BLAS-3 panel updates in larger factorizations and the BLAS triangular
vector solve for contiguous single-column right-hand sides.

Representative order-512 medians from the Apple M4 runs, in
microseconds per call:

| Fixture | Initial Rust | Updated Rust | Reference LAPACK |
| --- | ---: | ---: | ---: |
| FP32 GETRF | 3,860 | 2,202 | 12,318 |
| FP64 GETRF | 7,623 | 3,626 | 12,564 |
| FP64 lower POTRF | 3,261 | 2,479 | 6,581 |
| FP32 GETRS, 1 RHS | 344 | 23.1 | 80.5 |
| FP64 lower POTRS, 1 RHS | 468 | 36.5 | 146 |

The comparison uses the reference BLAS kernels shipped with Reference
LAPACK. Results for a vendor LAPACK with tuned BLAS kernels can differ.

## Development order

1. Extend Householder QR and least squares to complex inputs.
2. Add symmetric eigenvalue and singular-value decompositions. Check
   residuals and invariant subspaces, including repeated eigenvalues
   and clustered or tiny singular values. Add an SVD-based least-squares
   driver once SVD is available.
3. Add structured storage and expert drivers based on workload demand,
   including banded systems, condition estimates, and iterative
   refinement. Extend each precision and storage layout through the
   same reference checks and benchmarks.
