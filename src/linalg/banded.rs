use crate::{
    lapack::{self, filled_workspace, LapackError, LapackScalar},
    matrix::{band_bounds, band_index},
    BandedMatrixRef, MatrixMut, MatrixRef, Transpose,
};

use super::dense::{check_rhs_rows, check_square, Matrix};

/// Reusable LU factors of a square banded matrix.
#[derive(Debug, Clone)]
pub struct BandedLu<T> {
    factors: Matrix<T>,
    pivots: Vec<usize>,
    lower: usize,
    upper: usize,
}

/// Converts a square banded view to the solver's storage format and factors it.
///
/// ```
/// use blas_rust::{linalg, BandedMatrixRef, MatrixRef};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let storage = MatrixRef::new(&[2.0_f64, 1., 3., 0.], 2, 2)?;
/// let a = BandedMatrixRef::new(storage, 2, 0, 1)?;
/// let mut b = [0.; 2];
/// a.mul_vec_into(&[1., 2.], &mut b)?;
/// let factors = linalg::banded_lu_factor(a)?;
/// assert_eq!(factors.solve(MatrixRef::new(&b, 2, 1)?)?.as_slice(), [1., 2.]);
/// # Ok(())
/// # }
/// ```
pub fn banded_lu_factor<T: LapackScalar>(
    a: BandedMatrixRef<'_, T>,
) -> Result<BandedLu<T>, LapackError> {
    check_square(a.shape())?;
    let (source, n, lower, upper) = a.into_parts();
    let diagonal = lower + upper;
    let width = diagonal
        .checked_add(lower)
        .and_then(|slots| slots.checked_add(1))
        .ok_or(LapackError::WorkspaceAllocation)?;
    let mut factors = Matrix::zeros(n, width)?;
    let mut pivots = filled_workspace(n, 0)?;
    let mut packed = factors.as_mut();
    for i in 0..n {
        for j in band_bounds(i, lower, upper, n) {
            packed[(j, band_index(j, i, diagonal))] = source[(i, band_index(i, j, lower))];
        }
    }
    lapack::gbtrf(lower, upper, packed, &mut pivots)?;
    Ok(BandedLu {
        factors,
        pivots,
        lower,
        upper,
    })
}

impl<T: LapackScalar> BandedLu<T> {
    /// Copies B and solves with these factors. Each column holds one right-hand side.
    pub fn solve(&self, b: MatrixRef<'_, T>) -> Result<Matrix<T>, LapackError> {
        check_rhs_rows(self.factors.shape().0, b.rows())?;
        let mut solution = Matrix::copy_from(b, b.rows())?;
        self.solve_in_place(solution.as_mut())?;
        Ok(solution)
    }

    /// Overwrites B with the solution.
    pub fn solve_in_place(&self, b: MatrixMut<'_, T>) -> Result<(), LapackError> {
        check_rhs_rows(self.factors.shape().0, b.rows())?;
        lapack::gbtrs(
            Transpose::None,
            self.lower,
            self.upper,
            self.factors.as_ref(),
            &self.pivots,
            b,
        )
    }
}
