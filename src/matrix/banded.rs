use crate::{level2, GemvOptions, MatrixError, MatrixRef, MatrixScalar};

/// A banded matrix stored with one compact band per logical row.
///
/// Row `i` stores `A[i, j]` in slot `lower + j - i`. The diagonal is
/// at slot `lower`. Use [`crate::linalg::banded_lu_factor`] to factor this
/// view for solving.
#[derive(Debug, Clone, Copy)]
pub struct BandedMatrixRef<'a, T> {
    storage: MatrixRef<'a, T>,
    cols: usize,
    lower: usize,
    upper: usize,
}

impl<'a, T> BandedMatrixRef<'a, T> {
    /// Checks that each storage row has at least `lower + upper + 1` slots.
    pub fn new(
        storage: MatrixRef<'a, T>,
        cols: usize,
        lower: usize,
        upper: usize,
    ) -> Result<Self, MatrixError> {
        let width = lower
            .checked_add(upper)
            .and_then(|width| width.checked_add(1))
            .ok_or(MatrixError::SizeOverflow)?;
        if storage.cols() < width {
            return Err(MatrixError::InvalidLayout);
        }
        Ok(Self {
            storage,
            cols,
            lower,
            upper,
        })
    }

    /// Returns the logical `(rows, columns)` of the coefficient matrix.
    pub fn shape(&self) -> (usize, usize) {
        (self.storage.rows(), self.cols)
    }

    pub(crate) fn into_parts(self) -> (MatrixRef<'a, T>, usize, usize, usize) {
        (self.storage, self.cols, self.lower, self.upper)
    }
}

impl<T: MatrixScalar> BandedMatrixRef<'_, T> {
    /// Multiplies by `x` and writes the product into `y` using BLAS rules.
    pub fn mul_vec_into(self, x: &[T], y: &mut [T]) -> Result<(), MatrixError> {
        self.mul_vec_into_with(x, y, GemvOptions::default())
    }

    /// Computes `y = alpha × op(A) × x + beta × y` using BLAS band storage.
    /// An empty matrix leaves `y` unchanged under BLAS rules.
    pub fn mul_vec_into_with(
        self,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> Result<(), MatrixError> {
        level2::gbmv_checked(self, x, y, options)
    }
}

#[inline]
pub(crate) fn band_bounds(
    i: usize,
    lower: usize,
    upper: usize,
    n: usize,
) -> std::ops::Range<usize> {
    i.saturating_sub(lower).min(n)..i.saturating_add(upper).saturating_add(1).min(n)
}

#[inline]
pub(crate) fn band_index(i: usize, j: usize, lower: usize) -> usize {
    if j >= i {
        lower + (j - i)
    } else {
        lower - (i - j)
    }
}
