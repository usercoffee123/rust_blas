# LAPACK support

The `blas_rust::lapack` module provides factorizations, solves, and
eigenvalue decompositions using checked row-major matrix views.
The real precisions are `f32` and `f64`, and their complex counterparts
are `Complex32` and `Complex64`.

For common operations that return owned results, start with
[`linalg::solve`, `lu_factor`, `least_squares`, or `svd`](README.md#solve-a-square-system).
For repeated positive-definite solves, `linalg::cholesky_factor(triangle, a)`
copies and factors the coefficient matrix once. The factor retains the
selected triangle. Use `factor.solve(b)` for an owned solution or
`factor.solve_in_place(b)` to overwrite the right-hand sides. The core and
`ndarray` workspaces expose `cholesky_factor` and `solve_cholesky_in_place`
for sharing scratch and the CPU backend. The `ndarray` factor creation
accepts any input layout. Its in-place solve applies the workspace copy
policy to the right-hand sides.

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
| `complex_qr::{geqrf, ungqr, unmqr, gels, geqp3, gelsy}` | Complex QR, unitary Q formation and application, and least squares |
| `syev`, `heev` | Symmetric and Hermitian eigenvalues and optional eigenvectors |
| `gesvd`, `gelss` | Singular values and optional singular vectors, and SVD-based minimum-norm least squares |
| `gees`, `geev` | Complex Schur form and general eigenvalues with optional left and right eigenvectors |
| `gges`, `ggev` | Generalized Schur form and homogeneous eigenvalues of regular pencils |
| `gttrf`, `gttrs`, `gtsv` | Tridiagonal LU and solves |
| `gbtrf`, `gbtrs`, `gbsv` | General banded LU and solves using expanded band storage |
| `sytrf`, `sytrs`, `sysv` | Symmetric indefinite factorization and solves |
| `hetrf`, `hetrs`, `hesv` | Hermitian indefinite factorization and solves |
| `gecon`, `gerfs` | Reciprocal condition estimation and iterative refinement with dense LU |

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

### Complex QR

The `complex_qr` module provides the same compact QR storage for complex
inputs, with complex reflector coefficients. `ungqr` forms columns of the
unitary Q, and `unmqr` applies Q, Qᵀ, or Qᴴ from either side. `gels` and
`gelsy` cover full-rank and rank-revealing solves, respectively. The
complex implementation uses Rust GEMV, GERC, GEMM, and triangular solves.

## Symmetric, Hermitian, and singular-value decompositions

`syev` and `heev` use scaled cyclic Jacobi sweeps on the selected
triangle. Eigenvalues are returned in ascending order. With
`Eigenvectors::Compute`, A is overwritten by the eigenvectors as columns.
The Hermitian path uses only the real part of each diagonal entry.

`gesvd` borrows A read-only and computes singular values in descending
order with one-sided Jacobi sweeps. Optional U and Vᴴ views can request
thin or full singular vectors independently. `gelss` uses the singular
values and the supplied cutoff to determine rank and find a minimum-norm
least-squares solution. The driver accepts a negative cutoff to select
machine epsilon. [Netlib LAPACK SVD routines](https://netlib.org/lapack/explore-html/d1/d7f/group__gesvd.html)

## General and generalized eigenproblems

`gees` returns a triangular Schur form and a unitary basis. `geev`
returns eigenvalues and can compute left eigenvectors, right
eigenvectors, or both. Real operands also produce complex eigenvalues
and vectors. Both routines use a Hessenberg reduction and shifted QR.

`gges` returns a generalized Schur form of a regular pencil `A − λB`.
`ggev` returns homogeneous eigenvalue pairs `(alpha, beta)` and optional
left and right eigenvectors. A zero `beta` represents an infinite
eigenvalue. The reduction solves with a sufficiently well-conditioned
member of the pencil, so it can handle a singular B when the pencil is
regular. Singular pencils and failed reductions return an error.

## Structured and expert solves

Tridiagonal LU accepts the two off-diagonals and the diagonal as separate
slices. Reusable factors include a second superdiagonal and zero-based
row pivots. Use `BandedMatrixRef` for a band stored by logical row. You
can multiply with the view and pass it to `linalg::banded_lu_factor` to
convert its layout and retain the factors for multiple solves.

The low-level expanded band storage uses one Rust row per original matrix
column, with `2 * lower + upper + 1` slots and the diagonal in slot
`lower + upper`. The extra slots store fill from pivoting.

Symmetric and Hermitian indefinite solves use Bunch–Kaufman pivots with
one- and two-row blocks. The chosen triangle stores the factors.
`gecon` estimates a reciprocal condition number from dense LU factors
and the original matrix norm. `gerfs` uses the original matrix and
those factors to refine a solution and estimate forward and backward
error.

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

## Extended benchmark targets

```sh
cargo bench --features reference-lapack --bench lapack_complex_qr
cargo bench --features reference-lapack --bench lapack_symmetric_eigen
cargo bench --features reference-lapack --bench lapack_svd
cargo bench --features reference-lapack --bench lapack_general_eigen
cargo bench --features reference-lapack --bench lapack_structured
```

The decomposition benchmarks cover real or complex precisions as
applicable and measure vector-producing routines separately from
values-only routines. The general-eigen benchmark covers all four
precisions and compares the Complex64 cases with Reference LAPACK.
The structured benchmark covers tridiagonal, banded, indefinite, and
expert solves. It also measures factorization and reuse of factors
individually with Rust. Each command writes CSV and accepts `-- --quick`.
Inputs and layout conversion are prepared before timing. Rust driver
timings include their internal working allocations. Reference
LAPACK receives caller-allocated work buffers.

Selected Apple M4 release medians using the portable Rust build and
Reference LAPACK with its reference BLAS are shown below. The full run
completed 267 cases, including 177 paired timings.

| Workload | Rust | Reference LAPACK |
| --- | ---: | ---: |
| Complex64 GEQRF, order 256 | 4.71 ms | 5.20 ms |
| FP64 SYEV with vectors, order 128 | 6.77 ms | 2.16 ms |
| Complex64 HEEV with vectors, order 128 | 29.29 ms | 4.28 ms |
| Complex64 GESVD with thin vectors, order 96 | 21.57 ms | 2.10 ms |
| FP64 GBSV, order 512, 1 RHS | 22.28 µs | 15.59 µs |
| FP64 GERFS, order 512, 1 RHS | 704.31 µs | 1,576.55 µs |
| Complex64 GEEV with both vector sets, order 96 | 4.99 ms | 4.21 ms |
| Complex64 GGEV with both vector sets, order 96 | 5.91 ms | 10.37 ms |

The opt-in suite checks the extended drivers against the vendored
Reference LAPACK. Native tests also check reconstruction, orthogonality,
eigenpair and solve residuals, and selected rank-deficient, singular,
and extreme-scale inputs.

```sh
cargo test --release --features reference-lapack \
  --test lapack_complex_qr --test lapack_symmetric_eigen --test lapack_svd \
  --test lapack_general_eigen --test reference_general_eigen \
  --test lapack_structured --test reference_structured
```

## Remaining coverage

The generalized drivers currently cover regular pencils through a
shifted linear solve. A native QZ reduction, Schur reordering and
condition estimates, divide-and-conquer drivers such as `gesdd` and
`gelsd`, and additional storage-specific expert drivers remain outside
the current API. The benchmark suite measures the performance of the
current Jacobi-based spectral algorithms.
