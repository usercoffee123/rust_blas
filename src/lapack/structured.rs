//! Compact linear system factorizations and solves.

use super::{check_pivot_length, swap_rows, LapackError, LapackScalar};
mod expert;
pub use expert::{gecon, gerfs, ConditionNorm};

mod indefinite;
pub use indefinite::{hesv, hetrf, hetrs, sysv, sytrf, sytrs, SymmetricPivot};

use crate::{MatrixMut, MatrixRef, Transpose};

fn filled_vec<T: Copy>(len: usize, value: T) -> Result<Vec<T>, LapackError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| LapackError::WorkspaceAllocation)?;
    values.resize(len, value);
    Ok(values)
}

#[inline]
fn subtract_row<T: LapackScalar>(b: &mut MatrixMut<'_, T>, dst: usize, src: usize, scale: T) {
    let (output, input) = b.row_update(dst, src);
    for (y, &x) in output.iter_mut().zip(input) {
        *y = *y - scale * x;
    }
}

#[inline]
fn divide_row<T: LapackScalar>(b: &mut MatrixMut<'_, T>, row: usize, diagonal: T) {
    for value in b.row_mut(row) {
        *value = *value / diagonal;
    }
}

fn conjugate<T: LapackScalar>(value: T, op: Transpose) -> T {
    if op == Transpose::ConjugateTranspose {
        value.conj()
    } else {
        value
    }
}

fn check_band_pivots(pivots: &[usize], lower: usize) -> Result<(), LapackError> {
    let n = pivots.len();
    for (index, &pivot) in pivots.iter().enumerate() {
        if pivot < index || pivot >= n || pivot - index > lower {
            return Err(LapackError::InvalidPivot { index, pivot });
        }
    }
    Ok(())
}

fn check_tridiagonal(n: usize, dl: usize, du: usize, du2: usize) -> Result<(), LapackError> {
    if dl != n.saturating_sub(1) || du != dl || du2 != n.saturating_sub(2) {
        return Err(LapackError::ShapeMismatch);
    }
    Ok(())
}

/// Factors a tridiagonal matrix with partial row pivoting.
///
/// For order n, supply a diagonal of length n, two neighboring diagonals
/// of length `n.saturating_sub(1)`, and a second-superdiagonal buffer of
/// length `n.saturating_sub(2)`. On return `dl` contains the elimination
/// multipliers and `d`, `du`, and `du2` contain the diagonals of U.
/// The n pivots record zero-based adjacent row swaps.
pub fn gttrf<T: LapackScalar>(
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    du2: &mut [T],
    pivots: &mut [usize],
) -> Result<(), LapackError> {
    let n = d.len();
    check_tridiagonal(n, dl.len(), du.len(), du2.len())?;
    check_pivot_length(n, pivots.len())?;
    for (i, pivot) in pivots.iter_mut().enumerate() {
        *pivot = i;
    }
    du2.fill(T::zero());

    for i in 0..dl.len() {
        if d[i].pivot_magnitude() >= dl[i].pivot_magnitude() {
            if d[i] != T::zero() {
                let factor = dl[i] / d[i];
                dl[i] = factor;
                d[i + 1] = d[i + 1] - factor * du[i];
            }
        } else {
            let factor = d[i] / dl[i];
            d[i] = dl[i];
            dl[i] = factor;
            let upper = du[i];
            du[i] = d[i + 1];
            d[i + 1] = upper - factor * du[i];
            if i < du2.len() {
                du2[i] = du[i + 1];
                du[i + 1] = -factor * du[i + 1];
            }
            pivots[i] = i + 1;
        }
    }
    if let Some(index) = d.iter().position(|&value| value == T::zero()) {
        return Err(LapackError::Singular { index });
    }
    Ok(())
}

/// Solves a tridiagonal system with reusable factors from [`gttrf`].
///
/// Every column of B is an independent RHS. The selected operation can
/// be the original matrix, its transpose, or its conjugate transpose.
/// A singular factor or invalid pivot leaves B unchanged.
#[allow(clippy::too_many_arguments)]
pub fn gttrs<T: LapackScalar>(
    op: Transpose,
    dl: &[T],
    d: &[T],
    du: &[T],
    du2: &[T],
    pivots: &[usize],
    mut b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    let n = d.len();
    check_tridiagonal(n, dl.len(), du.len(), du2.len())?;
    check_pivot_length(n, pivots.len())?;
    if b.rows() != n {
        return Err(LapackError::ShapeMismatch);
    }
    check_band_pivots(pivots, 1)?;
    if b.cols() == 0 {
        return Ok(());
    }
    if let Some(index) = d.iter().position(|&value| value == T::zero()) {
        return Err(LapackError::Singular { index });
    }

    if op == Transpose::None {
        for (i, &value) in dl.iter().enumerate() {
            swap_rows(&mut b, i, pivots[i]);
            subtract_row(&mut b, i + 1, i, value);
        }
        for (i, &value) in d.iter().enumerate().rev() {
            if i < du2.len() {
                subtract_row(&mut b, i, i + 2, du2[i]);
            }
            if i < du.len() {
                subtract_row(&mut b, i, i + 1, du[i]);
            }
            divide_row(&mut b, i, value);
        }
    } else {
        for (i, &value) in d.iter().enumerate() {
            if i >= 1 {
                subtract_row(&mut b, i, i - 1, conjugate(du[i - 1], op));
            }
            if i >= 2 {
                subtract_row(&mut b, i, i - 2, conjugate(du2[i - 2], op));
            }
            divide_row(&mut b, i, conjugate(value, op));
        }
        for (i, &value) in dl.iter().enumerate().rev() {
            subtract_row(&mut b, i, i + 1, conjugate(value, op));
            swap_rows(&mut b, i, pivots[i]);
        }
    }
    Ok(())
}

/// Factors a tridiagonal matrix and solves A × X = B.
///
/// The diagonal lengths follow [`gttrf`]. B is unchanged when the
/// factorization is singular. On success `d` and `du` contain the main
/// and first upper diagonals of U. The first n−2 entries of `dl` hold
/// the second upper diagonal. Use [`gttrf`] followed by [`gttrs`] to
/// solve more right-hand sides from reusable factors.
pub fn gtsv<T: LapackScalar>(
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    let n = d.len();
    let second_len = n.saturating_sub(2);
    check_tridiagonal(n, dl.len(), du.len(), second_len)?;
    if b.rows() != n {
        return Err(LapackError::ShapeMismatch);
    }
    let mut du2 = filled_vec(second_len, T::zero())?;
    let mut pivots = filled_vec(n, 0)?;
    gttrf(dl, d, du, &mut du2, &mut pivots)?;
    gttrs(Transpose::None, dl, d, du, &du2, &pivots, b)?;
    dl[..second_len].copy_from_slice(&du2);
    Ok(())
}

fn check_band_shape(lower: usize, upper: usize, slots: usize) -> Result<usize, LapackError> {
    let diagonal = lower.checked_add(upper).ok_or(LapackError::ShapeMismatch)?;
    let width = diagonal
        .checked_add(lower)
        .and_then(|w| w.checked_add(1))
        .ok_or(LapackError::ShapeMismatch)?;
    if slots != width {
        return Err(LapackError::ShapeMismatch);
    }
    Ok(diagonal)
}

/// Factors a square banded matrix with partial row pivoting.
///
/// In the expanded band view AB, each logical row j stores original matrix
/// column j. Use n rows and `2 * lower + upper + 1` slots per row. Store
/// A[i,j] at `AB[(j, lower + upper + i - j)]` for entries inside the
/// original band. The first `lower` slots of each row are workspace for
/// fill, so their incoming values are ignored. Matrix row padding is
/// allowed. The n output pivots contain zero-based row indices.
///
/// After factorization, the slots up through the diagonal contain U.
/// Slots after the diagonal contain the multipliers of the permuted
/// elimination steps. [`gbtrs`] consumes this layout.
pub fn gbtrf<T: LapackScalar>(
    lower: usize,
    upper: usize,
    mut ab: MatrixMut<'_, T>,
    pivots: &mut [usize],
) -> Result<(), LapackError> {
    let diagonal = check_band_shape(lower, upper, ab.cols())?;
    let n = ab.rows();
    check_pivot_length(n, pivots.len())?;
    for j in 0..n {
        ab.row_mut(j)[..lower].fill(T::zero());
    }

    let mut last = 0;
    let mut first_zero = None;
    for (j, pivot) in pivots.iter_mut().enumerate() {
        let count = lower.min(n - j - 1);
        let mut offset = 0;
        let mut largest = ab[(j, diagonal)].pivot_magnitude();
        for i in 1..=count {
            let magnitude = ab[(j, diagonal + i)].pivot_magnitude();
            if magnitude > largest {
                offset = i;
                largest = magnitude;
            }
        }
        *pivot = j + offset;
        if ab[(j, diagonal + offset)] == T::zero() {
            first_zero.get_or_insert(j);
            continue;
        }
        last = last.max(j + (upper + offset).min(n - 1 - j));
        if offset != 0 {
            for column in j..=last {
                let slot = diagonal - (column - j);
                ab.row_mut(column).swap(slot, slot + offset);
            }
        }
        let pivot_value = ab[(j, diagonal)];
        for value in &mut ab.row_mut(j)[diagonal + 1..][..count] {
            *value = *value / pivot_value;
        }
        for column in j + 1..=last {
            let slot = diagonal - (column - j);
            let (output, factors) = ab.row_update(column, j);
            let upper = output[slot];
            for (value, &factor) in output[slot + 1..][..count]
                .iter_mut()
                .zip(&factors[diagonal + 1..][..count])
            {
                *value = *value - factor * upper;
            }
        }
    }
    match first_zero {
        Some(index) => Err(LapackError::Singular { index }),
        None => Ok(()),
    }
}

/// Solves with band factors from [`gbtrf`], overwriting B with X.
///
/// B has n rows and one column per RHS. Invalid pivots and singular
/// factors are checked before any RHS is changed.
pub fn gbtrs<T: LapackScalar>(
    op: Transpose,
    lower: usize,
    upper: usize,
    ab: MatrixRef<'_, T>,
    pivots: &[usize],
    mut b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    let diagonal = check_band_shape(lower, upper, ab.cols())?;
    let n = ab.rows();
    check_pivot_length(n, pivots.len())?;
    if b.rows() != n {
        return Err(LapackError::ShapeMismatch);
    }
    check_band_pivots(pivots, lower)?;
    if b.cols() == 0 {
        return Ok(());
    }
    for j in 0..n {
        if ab[(j, diagonal)] == T::zero() {
            return Err(LapackError::Singular { index: j });
        }
    }

    if op == Transpose::None {
        for (j, &pivot) in pivots.iter().enumerate() {
            swap_rows(&mut b, j, pivot);
            for i in 1..=lower.min(n - j - 1) {
                subtract_row(&mut b, j + i, j, ab[(j, diagonal + i)]);
            }
        }
        for j in (0..n).rev() {
            divide_row(&mut b, j, ab[(j, diagonal)]);
            for i in j.saturating_sub(diagonal)..j {
                subtract_row(&mut b, i, j, ab[(j, diagonal - (j - i))]);
            }
        }
    } else {
        for j in 0..n {
            for i in j.saturating_sub(diagonal)..j {
                subtract_row(&mut b, j, i, conjugate(ab[(j, diagonal - (j - i))], op));
            }
            divide_row(&mut b, j, conjugate(ab[(j, diagonal)], op));
        }
        for (j, &pivot) in pivots.iter().enumerate().rev() {
            for i in 1..=lower.min(n - j - 1) {
                subtract_row(&mut b, j, j + i, conjugate(ab[(j, diagonal + i)], op));
            }
            swap_rows(&mut b, j, pivot);
        }
    }
    Ok(())
}

/// Factors an expanded band matrix and solves A × X = B.
///
/// See [`gbtrf`] for the band layout. AB and the pivot buffer retain
/// the factors. A failed factorization leaves B unchanged.
pub fn gbsv<T: LapackScalar>(
    lower: usize,
    upper: usize,
    mut ab: MatrixMut<'_, T>,
    pivots: &mut [usize],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    if ab.rows() != b.rows() {
        return Err(LapackError::ShapeMismatch);
    }
    gbtrf(lower, upper, ab.reborrow(), pivots)?;
    gbtrs(Transpose::None, lower, upper, ab.as_ref(), pivots, b)
}
