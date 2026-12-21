use crate::lapack::{self, filled_workspace, LapackError, LapackScalar, SvdScalar};
use crate::{
    level3, ops::GemmSize, GemmOptions, MatrixError, MatrixMut, MatrixRef, MatrixScalar,
    OperationError, Transpose,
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
    matmul_with(a, b, |size, a, b, out| {
        level3::gemm_checked(size, a, b, out, GemmOptions::default());
    })
}

fn matmul_with<T: MatrixScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    run: impl FnOnce(GemmSize, MatrixRef<'_, T>, MatrixRef<'_, T>, MatrixMut<'_, T>),
) -> Result<Matrix<T>, OperationError> {
    let (size, b_rows) = GemmSize::from_shapes(a.shape(), b.shape());
    size.check_inner(b_rows)?;
    let mut out = Matrix {
        rows: size.m,
        cols: size.n,
        data: level3::product_buffer(size.m, size.n)?,
    };
    run(size, a, b, out.as_mut());
    Ok(out)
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
    /// Multiplies two matrices into owned row-major storage using this workspace.
    pub fn matmul<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
    ) -> Result<Matrix<T>, OperationError> {
        matmul_with(a, b, |size, a, b, out| {
            self.gemm_workspace()
                .mul_mat_checked(size, a, b, out, GemmOptions::default());
        })
    }

    /// Solves a square system with owned output using this workspace's scratch and backend.
    pub fn solve<T: LapackScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
    ) -> Result<Matrix<T>, LapackError> {
        solve_with(a, b, |a, pivots, b| self.gesv(a, pivots, b))
    }

    /// Copies and factors a square matrix using this workspace's scratch and CPU backend.
    /// The factors own their storage and can be used with another workspace.
    /// A zero pivot returns [`LapackError::Singular`].
    pub fn lu_factor<T: LapackScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
    ) -> Result<Lu<T>, LapackError> {
        check_square(a.shape())?;
        self.lu_factor_owned(Matrix::copy_from(a, a.rows())?)
    }

    pub(crate) fn lu_factor_owned<T: LapackScalar + 'static>(
        &mut self,
        a: Matrix<T>,
    ) -> Result<Lu<T>, LapackError> {
        factor_owned(a, |a, pivots| self.getrf(a, pivots))
    }

    /// Overwrites the supplied right-hand sides using an existing [`Lu`] factorization.
    /// Each column of `rhs` holds one right-hand side.
    pub fn solve_factored_in_place<T: LapackScalar>(
        &mut self,
        lu: &Lu<T>,
        rhs: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        lu.solve_in_place_with(rhs, |factors, pivots, rhs| {
            self.getrs(Transpose::None, factors, pivots, rhs)
        })
    }

    /// Returns an owned minimum-norm least-squares solution using this workspace.
    /// See [`least_squares`] for shapes and the rank cutoff.
    pub fn least_squares<T: SvdScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
    ) -> Result<LeastSquares<T>, LapackError> {
        least_squares_with(a, b, |a, b, singular, rcond| {
            self.gelss(a, b, singular, rcond)
        })
    }

    /// Returns an owned thin SVD using this workspace. See [`svd`] for output shapes.
    pub fn svd<T: SvdScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
    ) -> Result<Svd<T>, LapackError> {
        svd_with(a, |a, singular, u, vh| self.gesvd(a, singular, u, vh))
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
    factor_owned(Matrix::copy_from(a, a.rows())?, lapack::getrf)
}

fn factor_owned<T: LapackScalar>(
    mut factors: Matrix<T>,
    run: impl FnOnce(MatrixMut<'_, T>, &mut [usize]) -> Result<(), LapackError>,
) -> Result<Lu<T>, LapackError> {
    let mut pivots = filled_workspace(factors.rows, 0)?;
    run(factors.as_mut(), &mut pivots)?;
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
        self.solve_in_place_with(b, |factors, pivots, b| {
            lapack::getrs(Transpose::None, factors, pivots, b)
        })
    }

    fn solve_in_place_with(
        &self,
        b: MatrixMut<'_, T>,
        run: impl FnOnce(MatrixRef<'_, T>, &[usize], MatrixMut<'_, T>) -> Result<(), LapackError>,
    ) -> Result<(), LapackError> {
        check_rhs_rows(self.factors.rows, b.rows())?;
        run(self.factors.as_ref(), &self.pivots, b)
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
    least_squares_with(a, b, lapack::gelss)
}

fn least_squares_with<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    run: impl FnOnce(
        MatrixRef<'_, T>,
        MatrixMut<'_, T>,
        &mut [T::Real],
        T::Real,
    ) -> Result<usize, LapackError>,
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
    let rank = run(a, solution.as_mut(), &mut singular_values, -T::Real::one())?;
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
    svd_with(a, lapack::gesvd)
}

fn svd_with<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    run: impl FnOnce(
        MatrixRef<'_, T>,
        &mut [T::Real],
        Option<MatrixMut<'_, T>>,
        Option<MatrixMut<'_, T>>,
    ) -> Result<(), LapackError>,
) -> Result<Svd<T>, LapackError> {
    let (rows, cols) = a.shape();
    let k = rows.min(cols);
    let mut u = Matrix::zeros(rows, k)?;
    let mut vh = Matrix::zeros(k, cols)?;
    let mut singular_values = filled_workspace(k, T::Real::zero())?;
    if k != 0 {
        run(a, &mut singular_values, Some(u.as_mut()), Some(vh.as_mut()))?;
    }
    Ok(Svd {
        u,
        singular_values,
        vh,
    })
}
