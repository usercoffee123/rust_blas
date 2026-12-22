use crate::{
    lapack::{self, LapackError, LapackScalar},
    MatrixMut, MatrixRef, Triangle,
};

use super::{
    dense::{check_rhs_rows, check_square, Matrix},
    LinearAlgebraWorkspace,
};

/// Owned Cholesky factors of a symmetric or Hermitian positive-definite matrix.
#[derive(Debug, Clone)]
pub struct Cholesky<T> {
    factors: Matrix<T>,
    triangle: Triangle,
}

/// Copies and factors a square matrix for repeated solves with [`Cholesky::solve`].
/// The factorization uses the selected triangle and returns
/// [`LapackError::NotPositiveDefinite`] if a pivot is nonpositive or nonfinite.
pub fn cholesky_factor<T: LapackScalar>(
    triangle: Triangle,
    a: MatrixRef<'_, T>,
) -> Result<Cholesky<T>, LapackError> {
    check_square(a.shape())?;
    let mut factors = Matrix::copy_from(a, a.rows())?;
    lapack::potrf(triangle, factors.as_mut())?;
    Ok(Cholesky { factors, triangle })
}

impl<T: LapackScalar> Cholesky<T> {
    /// Copies B and solves using these factors. Each column holds a right-hand side.
    pub fn solve(&self, b: MatrixRef<'_, T>) -> Result<Matrix<T>, LapackError> {
        check_rhs_rows(self.factors.shape().0, b.rows())?;
        let mut solution = Matrix::copy_from(b, b.rows())?;
        self.solve_in_place(solution.as_mut())?;
        Ok(solution)
    }

    /// Overwrites B with the solution. Each column holds a right-hand side.
    pub fn solve_in_place(&self, b: MatrixMut<'_, T>) -> Result<(), LapackError> {
        check_rhs_rows(self.factors.shape().0, b.rows())?;
        lapack::potrs(self.triangle, self.factors.as_ref(), b)
    }
}

impl LinearAlgebraWorkspace {
    /// Copies and factors a positive-definite matrix using this workspace.
    /// The resulting factors own their storage and can be used with another workspace.
    pub fn cholesky_factor<T: LapackScalar + 'static>(
        &mut self,
        triangle: Triangle,
        a: MatrixRef<'_, T>,
    ) -> Result<Cholesky<T>, LapackError> {
        check_square(a.shape())?;
        self.cholesky_factor_owned(triangle, Matrix::copy_from(a, a.rows())?)
    }

    pub(crate) fn cholesky_factor_owned<T: LapackScalar + 'static>(
        &mut self,
        triangle: Triangle,
        mut factors: Matrix<T>,
    ) -> Result<Cholesky<T>, LapackError> {
        self.potrf(triangle, factors.as_mut())?;
        Ok(Cholesky { factors, triangle })
    }

    /// Overwrites the supplied right-hand sides using an existing [`Cholesky`] factor.
    pub fn solve_cholesky_in_place<T: LapackScalar>(
        &mut self,
        factor: &Cholesky<T>,
        rhs: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        check_rhs_rows(factor.factors.shape().0, rhs.rows())?;
        self.potrs(factor.triangle, factor.factors.as_ref(), rhs)
    }
}
