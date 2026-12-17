use crate::lapack::{self, filled_workspace, LapackError, LapackScalar, SvdScalar};
use crate::{
    ops::GemmSize, MatrixError, MatrixMut, MatrixRef, MatrixScalar, OperationError, Transpose,
};

use super::LinearAlgebraWorkspace;

/// An owned, contiguous row-major matrix returned by a dense operation.
#[derive(Debug, Clone)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T> {
    /// Takes ownership of exactly `rows * cols` row-major elements.
    pub fn from_vec(data: Vec<T>, rows: usize, cols: usize) -> Result<Self, MatrixError> {
        let len = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;
        if data.len() != len {
            return Err(MatrixError::LengthMismatch);
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns `(rows, columns)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Borrows the matrix as a view for another operation.
    pub fn as_ref(&self) -> MatrixRef<'_, T> {
        MatrixRef::new(&self.data, self.rows, self.cols).expect("owned matrix has the stored shape")
    }

    /// Borrows the elements in row-major order.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Takes the elements in row-major order.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Borrows the matrix as a writable view.
    pub fn as_mut(&mut self) -> MatrixMut<'_, T> {
        MatrixMut::new(&mut self.data, self.rows, self.cols)
            .expect("owned matrix has the stored shape")
    }
}

impl<T: MatrixScalar> Matrix<T> {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Result<Self, LapackError> {
        let len = rows
            .checked_mul(cols)
            .ok_or(LapackError::WorkspaceAllocation)?;
        let data = filled_workspace(len, T::zero())?;
        Ok(Self { rows, cols, data })
    }

    pub(super) fn copy_from(view: MatrixRef<'_, T>, rows: usize) -> Result<Self, LapackError> {
        debug_assert!(rows >= view.rows());
        let cols = view.cols();
        let len = rows
            .checked_mul(cols)
            .ok_or(LapackError::WorkspaceAllocation)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| LapackError::WorkspaceAllocation)?;
        if cols != 0 {
            for row in 0..view.rows() {
                data.extend_from_slice(view.row(row));
            }
        }
        data.resize(len, T::zero());
        Ok(Self { rows, cols, data })
    }
}

/// Multiplies two matrices and returns their product with its shape.
pub fn matmul<T: MatrixScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
) -> Result<Matrix<T>, OperationError> {
    let (size, b_rows) = GemmSize::from_shapes(a.shape(), b.shape());
    size.check_inner(b_rows)?;
    Ok(Matrix::from_vec(a.mul_mat(b)?, size.m, size.n)?)
}

pub(crate) fn check_square((rows, cols): (usize, usize)) -> Result<(), LapackError> {
    if rows != cols {
        return Err(LapackError::NonSquare { rows, cols });
    }
    Ok(())
}

pub(crate) fn check_rhs_rows(expected: usize, actual: usize) -> Result<(), LapackError> {
    if expected != actual {
        return Err(LapackError::RhsRowMismatch { expected, actual });
    }
    Ok(())
}

pub(crate) fn check_solve_inputs(a: (usize, usize), b_rows: usize) -> Result<(), LapackError> {
    check_square(a)?;
    check_rhs_rows(a.0, b_rows)
}

/// Solves `A × X = B` for square A using LU with partial pivoting.
///
/// Each column of B is a right-hand side. The solution has B's shape.
/// The function copies A and B into owned storage and returns
/// [`LapackError::Singular`] if A has a zero pivot.
pub fn solve<T: LapackScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
) -> Result<Matrix<T>, LapackError> {
    solve_with(a, b, lapack::gesv)
}

fn solve_with<T: LapackScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    run: impl FnOnce(MatrixMut<'_, T>, &mut [usize], MatrixMut<'_, T>) -> Result<(), LapackError>,
) -> Result<Matrix<T>, LapackError> {
    check_solve_inputs(a.shape(), b.rows())?;
    solve_owned(
        Matrix::copy_from(a, a.rows())?,
        Matrix::copy_from(b, b.rows())?,
        run,
    )
}

pub(crate) fn solve_owned<T: LapackScalar>(
    mut a: Matrix<T>,
    mut b: Matrix<T>,
    run: impl FnOnce(MatrixMut<'_, T>, &mut [usize], MatrixMut<'_, T>) -> Result<(), LapackError>,
) -> Result<Matrix<T>, LapackError> {
    let mut pivots = filled_workspace(a.rows, 0)?;
    run(a.as_mut(), &mut pivots, b.as_mut())?;
    Ok(b)
}

impl LinearAlgebraWorkspace {
    /// Solves a square system with owned output using this workspace's scratch and backend.
    pub fn solve<T: LapackScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
    ) -> Result<Matrix<T>, LapackError> {
        solve_with(a, b, |a, pivots, b| self.gesv(a, pivots, b))
    }
}

/// Owned LU factors and row pivots of a square matrix.
#[derive(Debug, Clone)]
pub struct Lu<T> {
    factors: Matrix<T>,
    pivots: Vec<usize>,
}

/// Copies and factors a square matrix for repeated solves with [`Lu::solve`].
/// Returns [`LapackError::Singular`] if the factorization encounters a zero pivot.
pub fn lu_factor<T: LapackScalar>(a: MatrixRef<'_, T>) -> Result<Lu<T>, LapackError> {
    check_square(a.shape())?;
    let mut factors = Matrix::copy_from(a, a.rows())?;
    let mut pivots = filled_workspace(a.rows(), 0)?;
    lapack::getrf(factors.as_mut(), &mut pivots)?;
    Ok(Lu { factors, pivots })
}

impl<T: LapackScalar> Lu<T> {
    /// Copies B and solves with these factors. The solution has B's shape.
    pub fn solve(&self, b: MatrixRef<'_, T>) -> Result<Matrix<T>, LapackError> {
        check_rhs_rows(self.factors.rows, b.rows())?;
        let mut solution = Matrix::copy_from(b, b.rows())?;
        self.solve_in_place(solution.as_mut())?;
        Ok(solution)
    }

    /// Overwrites B with the solution. Each column holds one right-hand side.
    pub fn solve_in_place(&self, b: MatrixMut<'_, T>) -> Result<(), LapackError> {
        check_rhs_rows(self.factors.rows, b.rows())?;
        lapack::getrs(Transpose::None, self.factors.as_ref(), &self.pivots, b)
    }
}

/// A minimum-norm least-squares solution and its estimated rank.
#[derive(Debug, Clone)]
pub struct LeastSquares<T> {
    /// Solution with one row per column of A and one column per right-hand side.
    pub solution: Matrix<T>,
    /// Number of singular values above the solver's cutoff.
    pub rank: usize,
}

/// Finds the minimum-norm solution of `A × X ≈ B` using SVD.
///
/// A and B have the same number of rows. The function copies B into its
/// work buffer and returns a solution of shape `(A.cols(), B.cols())`.
/// Rank counts singular values greater than the largest singular value times
/// machine epsilon for the input precision. Use [`lapack::gelss`] to set a cutoff.
pub fn least_squares<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
) -> Result<LeastSquares<T>, LapackError> {
    let (rows, cols) = a.shape();
    check_rhs_rows(rows, b.rows())?;
    let k = rows.min(cols);
    if k == 0 && (rows == 0 || b.cols() == 0) {
        return Ok(LeastSquares {
            solution: Matrix::zeros(cols, b.cols())?,
            rank: 0,
        });
    }
    let mut solution = Matrix::copy_from(b, rows.max(cols))?;
    let mut singular_values = filled_workspace(k, T::Real::zero())?;
    let rank = lapack::gelss(a, solution.as_mut(), &mut singular_values, -T::Real::one())?;
    // The leading rows of the LAPACK work buffer hold X.
    solution.rows = cols;
    solution.data.truncate(cols * b.cols());
    Ok(LeastSquares { solution, rank })
}

/// Thin singular value decomposition `A = U Σ Vᴴ`.
#[derive(Debug, Clone)]
pub struct Svd<T: MatrixScalar> {
    /// Left singular vectors as columns of U.
    pub u: Matrix<T>,
    /// Singular values in descending order.
    pub singular_values: Vec<T::Real>,
    /// Conjugate transpose of the right singular vectors.
    pub vh: Matrix<T>,
}

/// Computes a thin SVD from a read-only `m × n` matrix.
///
/// With `k = min(m, n)`, the result has `k` singular values, U of shape
/// `(m, k)`, and Vᴴ of shape `(k, n)`. Use [`lapack::gesvd`] for values only
/// or full singular vectors.
pub fn svd<T: SvdScalar>(a: MatrixRef<'_, T>) -> Result<Svd<T>, LapackError> {
    let (rows, cols) = a.shape();
    let k = rows.min(cols);
    let mut u = Matrix::zeros(rows, k)?;
    let mut vh = Matrix::zeros(k, cols)?;
    let mut singular_values = filled_workspace(k, T::Real::zero())?;
    if k != 0 {
        lapack::gesvd(a, &mut singular_values, Some(u.as_mut()), Some(vh.as_mut()))?;
    }
    Ok(Svd {
        u,
        singular_values,
        vh,
    })
}
