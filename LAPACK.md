# LAPACK support

The `blas_rust::lapack` module provides real FP32 and FP64 dense
factorizations and linear solves in place using the existing checked
row-major matrix views.

| Routine | Operation |
| --- | --- |
| `getrf` | Rectangular LU factorization with partial row pivoting |
| `getrs` | Solve from square LU factors with normal or transposed A |
| `gesv` | Factor and solve a general square system |
| `potrf` | Cholesky factorization using the selected triangle of an SPD matrix |
| `potrs` | Solve using a Cholesky factor |
| `posv` | Factor and solve an SPD system |

Use `getrf` or `potrf` once when solving repeatedly with the same
coefficient matrix. Each right-hand side is a column of B, even though
the storage is row-major. LU pivots record zero-based row swaps. Cholesky
reads and writes only the selected triangle.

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

1. Establish the dense direct solves and measure the effects of panel
   size and using BLAS-3 updates. Extend the same routines to complex
   inputs with conjugation and magnitude tests.
2. Add Householder QR and orthogonal-factor application, then least
   squares. Check orthogonality, reconstruction, and residuals for
   tall, square, wide, and rank-deficient cases. Use the matching
   pivoted drivers where rank detection is part of the contract.
3. Add symmetric eigenvalue and singular-value decompositions. Check
   residuals and invariant subspaces, including repeated eigenvalues
   and clustered or tiny singular values.
4. Add structured storage and expert drivers based on workload demand,
   including banded systems, condition estimates, and iterative
   refinement. Extend each precision and storage layout through the
   same reference checks and benchmarks.
