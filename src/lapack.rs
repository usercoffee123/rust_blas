//! LAPACK factorization and linear solve routines for row-major matrices.
//!
//! Factors are stored in place. Indices, including LU pivots, are zero-based.

mod cholesky;
pub mod complex_qr;
mod general_eigen;
mod qr;
mod qr_views;
mod structured;
mod svd;
mod symmetric_eigen;

#[cfg(feature = "openblas-bench")]
#[doc(hidden)]
pub mod benchmark;

fn qr_workspace() -> crate::GemmWorkspace {
    #[cfg(feature = "openblas-bench")]
    if benchmark::force_portable() {
        return crate::GemmWorkspace::portable();
    }
    crate::GemmWorkspace::new()
}

fn report_qr_backend(_backend: crate::GemmBackend) {
    #[cfg(feature = "openblas-bench")]
    benchmark::record(_backend);
}

fn report_block_backend(blocks: &BlockGemm<'_>) {
    if blocks.used_sme() {
        report_qr_backend(crate::GemmBackend::Sme);
    }
}

pub use general_eigen::{
    gees, geev, gges, ggev, GeneralEigen, GeneralEigenScalar, GeneralEigenvectors,
    GeneralizedEigen, GeneralizedSchur, Schur,
};
pub use qr::{gels, gelsy, geqp3, geqrf, orgqr, ormqr};
pub use structured::{
    gbsv, gbtrf, gbtrs, gecon, gerfs, gtsv, gttrf, gttrs, hesv, hetrf, hetrs, sysv, sytrf, sytrs,
    ConditionNorm, SymmetricPivot,
};
pub use svd::{gelss, gesvd, SvdScalar};
pub use symmetric_eigen::{heev, syev, Eigenvectors, HermitianEigenScalar};

use std::fmt;

use crate::{
    level3::{trsm, BlockGemm},
    matrix::matrix_dot_adjoint,
    Complex32, Complex64, Diagonal, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Side,
    Transpose, Triangle,
};

/// A real or complex scalar supported by LU and Cholesky.
pub trait LapackScalar: MatrixScalar {
    #[doc(hidden)]
    fn pivot_magnitude(self) -> f64;
    #[doc(hidden)]
    fn euclidean_magnitude(self) -> f64;
    #[doc(hidden)]
    fn positive_diagonal(self) -> bool;
    #[doc(hidden)]
    fn root_diagonal(self) -> Self;
}

macro_rules! lapack_scalar {
    ($ty:ty, $magnitude:expr, $euclidean:expr) => {
        impl LapackScalar for $ty {
            #[inline]
            fn pivot_magnitude(self) -> f64 {
                ($magnitude)(self)
            }

            #[inline]
            fn euclidean_magnitude(self) -> f64 {
                ($euclidean)(self)
            }

            #[inline]
            fn positive_diagonal(self) -> bool {
                let value = self.real();
                value.is_finite() && value > 0.
            }

            #[inline]
            fn root_diagonal(self) -> Self {
                Self::from_real(self.real().sqrt())
            }
        }
    };
}

lapack_scalar!(f32, |x: f32| f64::from(x.abs()), |x: f32| f64::from(
    x.abs()
));
lapack_scalar!(f64, |x: f64| x.abs(), |x: f64| x.abs());
lapack_scalar!(
    Complex32,
    |x: Complex32| f64::from(x.re.abs()) + f64::from(x.im.abs()),
    |x: Complex32| f64::from(x.re).hypot(f64::from(x.im))
);
lapack_scalar!(
    Complex64,
    |x: Complex64| x.re.abs() + x.im.abs(),
    |x: Complex64| x.re.hypot(x.im)
);

/// A real scalar supported by the LAPACK routines.
pub trait LapackReal: LapackScalar<Real = Self> + PartialOrd + Into<f64> {
    #[doc(hidden)]
    fn abs(self) -> Self;
    #[doc(hidden)]
    fn sqrt(self) -> Self;
    #[doc(hidden)]
    fn is_finite(self) -> bool;
    #[doc(hidden)]
    fn vector_norm(values: &[Self]) -> Self;
    #[doc(hidden)]
    fn scale_vector(values: &mut [Self], alpha: Self);
    #[doc(hidden)]
    fn minimum_normal() -> Self;
    #[doc(hidden)]
    fn epsilon() -> Self;
    #[doc(hidden)]
    fn from_f64(value: f64) -> Self;
}

macro_rules! lapack_real {
    ($ty:ty) => {
        impl LapackReal for $ty {
            fn abs(self) -> Self {
                self.abs()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn vector_norm(values: &[Self]) -> Self {
                crate::Vector::norm(values)
            }
            fn scale_vector(values: &mut [Self], alpha: Self) {
                crate::VectorMut::scale(values, alpha);
            }
            fn minimum_normal() -> Self {
                Self::MIN_POSITIVE
            }
            fn epsilon() -> Self {
                Self::EPSILON
            }
            fn from_f64(value: f64) -> Self {
                value as Self
            }
        }
    };
}

lapack_real!(f32);
lapack_real!(f64);

fn filled_workspace<T: Copy>(len: usize, value: T) -> Result<Vec<T>, LapackError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| LapackError::WorkspaceAllocation)?;
    values.resize(len, value);
    Ok(values)
}

/// An invalid input or failed factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LapackError {
    /// The operand shapes are incompatible.
    ShapeMismatch,
    /// The pivot buffer does not have the required length.
    PivotLengthMismatch {
        /// Number of pivots required by the matrix shape.
        expected: usize,
        /// Number of pivots supplied.
        actual: usize,
    },
    /// A pivot row is outside the allowable range for its step.
    InvalidPivot {
        /// The zero-based step.
        index: usize,
        /// The supplied row index.
        pivot: usize,
    },
    /// An LU factor has a zero on its upper diagonal.
    Singular {
        /// The zero-based position of the first zero diagonal entry.
        index: usize,
    },
    /// The Cholesky pivot is nonpositive or non-finite.
    NotPositiveDefinite {
        /// The zero-based diagonal position where the factorization failed.
        index: usize,
    },
    /// The least-squares triangular factor has a zero diagonal.
    RankDeficient {
        /// The zero-based diagonal position.
        index: usize,
    },
    /// The requested temporary storage could not be allocated.
    WorkspaceAllocation,
    /// The rank tolerance is outside the finite interval [0, 1].
    InvalidRcond,
    /// An active input element is NaN or infinite.
    NonFiniteInput,
    /// An iterative factorization failed to converge.
    NoConvergence,
    /// A supplied norm is negative or non-finite.
    InvalidNorm,
}

impl fmt::Display for LapackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RankDeficient { index } => {
                write!(f, "zero least-squares diagonal at index {index}")
            }
            Self::WorkspaceAllocation => f.write_str("unable to allocate LAPACK workspace"),
            Self::NonFiniteInput => f.write_str("matrix contains a non-finite input"),
            Self::NoConvergence => f.write_str("LAPACK iteration did not converge"),
            Self::InvalidNorm => f.write_str("matrix norm must be finite and nonnegative"),
            Self::InvalidRcond => {
                f.write_str("rank tolerance must be finite and between zero and one")
            }
            Self::ShapeMismatch => f.write_str("matrix shapes are incompatible"),
            Self::PivotLengthMismatch { expected, actual } => {
                write!(f, "expected {expected} pivots, got {actual}")
            }
            Self::InvalidPivot { index, pivot } => {
                write!(f, "invalid pivot row {pivot} at step {index}")
            }
            Self::Singular { index } => write!(f, "zero LU diagonal at index {index}"),
            Self::NotPositiveDefinite { index } => {
                write!(
                    f,
                    "nonpositive or non-finite Cholesky pivot at index {index}"
                )
            }
        }
    }
}

impl std::error::Error for LapackError {}

/// Factors a general `m × n` matrix in place using partial row pivoting.
///
/// The strict lower part stores the multipliers of unit-diagonal L. The
/// upper part stores U. Apply the `min(m, n)` row swaps in order to the
/// original matrix to obtain L × U. The first zero pivot is reported after
/// completing the factorization. Invalid pivot storage leaves A unchanged.
pub fn getrf<T: LapackScalar>(
    mut a: MatrixMut<'_, T>,
    pivots: &mut [usize],
) -> Result<(), LapackError> {
    check_pivot_length(a.rows().min(a.cols()), pivots.len())?;
    const BLOCK: usize = 64;
    let depth = pivots.len();
    let mut panel = Vec::new();
    let count = if depth >= 3 * BLOCK {
        a.rows().checked_mul(BLOCK).unwrap_or(0)
    } else {
        0
    };
    if count == 0 || panel.try_reserve_exact(count).is_err() {
        let cols = a.cols();
        return factor_lu_panel(&mut a, pivots, 0, cols);
    }
    panel.resize(count, T::zero());
    let mut workspace = qr_workspace();
    let mut blocks = BlockGemm::new(Some(&mut workspace));
    let mut first_zero = None;
    for (group, swaps) in pivots.chunks_mut(BLOCK).enumerate() {
        let start = group * BLOCK;
        let end = start + swaps.len();
        let last_panel = end == depth;
        let update_end = if last_panel { a.cols() } else { end };
        if let Err(error) = factor_lu_panel(&mut a, swaps, start, update_end) {
            first_zero.get_or_insert(error);
        }
        if !last_panel {
            update_lu_trailing(&mut a, &mut panel, start, end, &mut blocks)?;
        }
    }
    report_block_backend(&blocks);
    first_zero.map_or(Ok(()), Err)
}

fn factor_lu_panel<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    start: usize,
    update_end: usize,
) -> Result<(), LapackError> {
    let mut first_zero = None;
    for (offset, pivot) in pivots.iter_mut().enumerate() {
        let k = start + offset;
        let mut row = k;
        let mut largest = a[(k, k)].pivot_magnitude();
        for candidate in k + 1..a.rows() {
            let value = a[(candidate, k)].pivot_magnitude();
            if value > largest {
                row = candidate;
                largest = value;
            }
        }
        *pivot = row;
        swap_rows(a, k, row);

        let diagonal = a[(k, k)];
        if diagonal == T::zero() {
            first_zero.get_or_insert(k);
            continue;
        }
        for i in k + 1..a.rows() {
            let (row, upper) = a.row_update(i, k);
            // Divide directly so subnormal pivots do not require a reciprocal.
            let multiplier = row[k] / diagonal;
            row[k] = multiplier;
            for (entry, &u) in row[k + 1..update_end]
                .iter_mut()
                .zip(&upper[k + 1..update_end])
            {
                *entry = *entry - multiplier * u;
            }
        }
    }
    match first_zero {
        Some(index) => Err(LapackError::Singular { index }),
        None => Ok(()),
    }
}

fn update_lu_trailing<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    panel: &mut [T],
    start: usize,
    end: usize,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let width = end - start;
    let (rows, cols) = a.shape();
    let stride = a.row_stride();
    let trailing_cols = cols - end;
    let panel = &mut panel[..(rows - start) * width];
    // Pack the two pieces of L so the output can borrow disjoint row views.
    for (row, packed) in panel.chunks_exact_mut(width).enumerate() {
        packed.copy_from_slice(&a.row(start + row)[start..end]);
    }
    let (diagonal, left) = panel.split_at(width * width);
    let diagonal = MatrixRef::new(diagonal, width, width).expect("square LU diagonal");
    let left = MatrixRef::new(left, rows - end, width).expect("packed LU panel");
    let (mut before, mut after) = a.split_rows(end);
    let upper = MatrixMut::with_stride(
        &mut before.backing_slice_mut()[start * stride + end..],
        width,
        trailing_cols,
        stride,
    )
    .expect("LU upper panel within the matrix");
    solve_triangle(
        diagonal,
        Transpose::None,
        Triangle::Lower,
        Diagonal::Unit,
        upper,
    )?;
    let upper = before.as_ref().submatrix(start..end, end..cols);
    let trailing = MatrixMut::with_stride(
        &mut after.backing_slice_mut()[end..],
        rows - end,
        trailing_cols,
        stride,
    )
    .expect("LU trailing block within the matrix");
    blocks.multiply(-T::one(), left, upper, Transpose::None, T::one(), trailing);
    Ok(())
}

/// Solves `op(A) × X = B` using LU factors and pivots from [`getrf`].
///
/// B is overwritten with X. For real scalars, conjugate transpose is the
/// same as transpose. Invalid inputs leave B unchanged.
pub fn getrs<T: LapackScalar>(
    op: Transpose,
    lu: MatrixRef<'_, T>,
    pivots: &[usize],
    mut b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    check_solve_shapes(lu.shape(), b.rows())?;
    let n = lu.rows();
    check_pivot_length(n, pivots.len())?;
    if n == 0 || b.cols() == 0 {
        return Ok(());
    }
    for (index, &pivot) in pivots.iter().enumerate() {
        if !(index..n).contains(&pivot) {
            return Err(LapackError::InvalidPivot { index, pivot });
        }
    }
    for index in 0..n {
        if lu[(index, index)] == T::zero() {
            return Err(LapackError::Singular { index });
        }
    }
    if op == Transpose::None {
        for (index, &pivot) in pivots.iter().enumerate() {
            swap_rows(&mut b, index, pivot);
        }
        solve_triangle(lu, op, Triangle::Lower, Diagonal::Unit, b.reborrow())?;
        solve_triangle(lu, op, Triangle::Upper, Diagonal::NonUnit, b)?;
    } else {
        solve_triangle(lu, op, Triangle::Upper, Diagonal::NonUnit, b.reborrow())?;
        solve_triangle(lu, op, Triangle::Lower, Diagonal::Unit, b.reborrow())?;
        for (index, &pivot) in pivots.iter().enumerate().rev() {
            swap_rows(&mut b, index, pivot);
        }
    }
    Ok(())
}

/// Factors a square A with [`getrf`] and solves `A × X = B`.
///
/// A and the pivot buffer retain the factorization. B is overwritten with X
/// only if factorization succeeds.
pub fn gesv<T: LapackScalar>(
    mut a: MatrixMut<'_, T>,
    pivots: &mut [usize],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), b.rows())?;
    getrf(a.reborrow(), pivots)?;
    getrs(Transpose::None, a.as_ref(), pivots, b)
}

/// Computes an in-place Cholesky factorization of a symmetric or Hermitian
/// positive-definite matrix.
///
/// Only the selected triangle is accessed. It is overwritten with L
/// for `A = L × Lᴴ` or U for `A = Uᴴ × U`. Only the real part of each
/// input diagonal entry is read. On failure the leading part may already
/// contain factors.
pub fn potrf<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), a.rows())?;
    if let Some(result) = cholesky::try_potrf(triangle, &mut a) {
        return result;
    }
    potrf_unblocked(triangle, a)
}

fn potrf_unblocked<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    match triangle {
        Triangle::Lower => {
            for i in 0..a.rows() {
                for j in 0..i {
                    let (row, previous) = a.row_update(i, j);
                    row[j] = (row[j] - matrix_dot_adjoint(&row[..j], &previous[..j])) / previous[j];
                }
                let row = a.row_mut(i);
                row[i] = T::from_real((row[i] - matrix_dot_adjoint(&row[..i], &row[..i])).real());
                check_positive_pivot(i, row[i])?;
                row[i] = row[i].root_diagonal();
            }
        }
        Triangle::Upper => {
            for k in 0..a.rows() {
                let diagonal = a[(k, k)];
                check_positive_pivot(k, diagonal)?;
                let root = diagonal.root_diagonal();
                let row = a.row_mut(k);
                row[k] = root;
                for entry in &mut row[k + 1..] {
                    *entry = *entry / root;
                }
                for i in k + 1..a.rows() {
                    let (row, upper) = a.row_update(i, k);
                    let scalar = upper[i].conj();
                    for (entry, &u) in row[i..].iter_mut().zip(&upper[i..]) {
                        *entry = *entry - scalar * u;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Solves `A × X = B` using the selected triangle of a Cholesky factor
/// from [`potrf`]. B is overwritten with X.
pub fn potrs<T: LapackScalar>(
    triangle: Triangle,
    factor: MatrixRef<'_, T>,
    mut b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    check_solve_shapes(factor.shape(), b.rows())?;
    if b.rows() == 0 || b.cols() == 0 {
        return Ok(());
    }
    for index in 0..factor.rows() {
        check_positive_pivot(index, factor[(index, index)])?;
    }
    let (first, second) = match triangle {
        Triangle::Lower => (Transpose::None, Transpose::ConjugateTranspose),
        Triangle::Upper => (Transpose::ConjugateTranspose, Transpose::None),
    };
    solve_triangle(factor, first, triangle, Diagonal::NonUnit, b.reborrow())?;
    solve_triangle(factor, second, triangle, Diagonal::NonUnit, b)
}

/// Factors the selected triangle of A with [`potrf`] and solves
/// `A × X = B`. B is overwritten with X only if factorization succeeds.
pub fn posv<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), b.rows())?;
    potrf(triangle, a.reborrow())?;
    potrs(triangle, a.as_ref(), b)
}

fn check_pivot_length(expected: usize, actual: usize) -> Result<(), LapackError> {
    if expected != actual {
        return Err(LapackError::PivotLengthMismatch { expected, actual });
    }
    Ok(())
}

fn check_solve_shapes((rows, cols): (usize, usize), rhs_rows: usize) -> Result<(), LapackError> {
    if rows != cols || rows != rhs_rows {
        return Err(LapackError::ShapeMismatch);
    }
    Ok(())
}

fn check_positive_pivot<T: LapackScalar>(index: usize, pivot: T) -> Result<(), LapackError> {
    if !pivot.positive_diagonal() {
        return Err(LapackError::NotPositiveDefinite { index });
    }
    Ok(())
}

fn swap_rows<T>(a: &mut MatrixMut<'_, T>, i: usize, j: usize) {
    if i != j {
        let (low, high) = (i.min(j), i.max(j));
        let (mut before, mut after) = a.split_rows(high);
        before.row_mut(low).swap_with_slice(after.row_mut(0));
    }
}

fn solve_triangle<T: LapackScalar>(
    a: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    diagonal: Diagonal,
    mut b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    let result = if b.cols() == 1 && b.row_stride() == 1 {
        let n = b.rows();
        crate::level2::trsv(triangle, op, diagonal, a, &mut b.backing_slice_mut()[..n])
    } else {
        trsm(T::one(), a, op, Side::Left, triangle, diagonal, b)
    };
    result.map_err(|error| match error {
        MatrixError::Singular { index } => LapackError::Singular { index },
        _ => LapackError::ShapeMismatch,
    })
}
