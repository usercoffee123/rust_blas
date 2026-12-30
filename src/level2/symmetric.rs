//! Matrix-vector products with symmetric and Hermitian storage.

use super::{lengths, packed_len, packed_row, scale_y, square, upper, Result};
use crate::{MatrixError, MatrixRef, MatrixScalar, Triangle};

// Each row supplies a slice and the logical column of its first element.
// Dense and packed storage share the same four-row tiles.
#[inline]
fn mirrored_rows<'a, T: MatrixScalar + 'a, const HERMITIAN: bool>(
    triangle: Triangle,
    alpha: T,
    row: impl Fn(usize) -> (&'a [T], usize),
    x: &[T],
    y: &mut [T],
) {
    if upper(triangle) {
        mirrored_triangle::<T, HERMITIAN, true>(alpha, row, x, y);
    } else {
        mirrored_triangle::<T, HERMITIAN, false>(alpha, row, x, y);
    }
}

fn mirrored_triangle<'a, T: MatrixScalar + 'a, const HERMITIAN: bool, const UPPER: bool>(
    alpha: T,
    row: impl Fn(usize) -> (&'a [T], usize),
    x: &[T],
    y: &mut [T],
) {
    let n = x.len();
    let mut first = 0;
    if (T::FUSED_SYMV && !HERMITIAN && n >= 16) || (HERMITIAN && n >= 64) {
        for tile in (0..n / 4 * 4).step_by(4) {
            let rows = [row(tile), row(tile + 1), row(tile + 2), row(tile + 3)];
            // The common strip contributes to both sides of the diagonal.
            let shared = if UPPER { tile + 4..n } else { 0..tile };
            let weights = std::array::from_fn(|r| alpha * x[tile + r]);
            let shared_row = |r: usize| {
                let (data, start) = rows[r];
                &data[shared.start - start..shared.end - start]
            };
            let slices = [shared_row(0), shared_row(1), shared_row(2), shared_row(3)];
            let sums = if HERMITIAN {
                let Some(sums) =
                    T::hermitian_off_diagonal(slices, weights, &x[shared.clone()], &mut y[shared])
                else {
                    break;
                };
                sums
            } else {
                T::symv_off_diagonal(slices, weights, &x[shared.clone()], &mut y[shared])
            };
            for r in 0..4 {
                let (data, start) = rows[r];
                let i = tile + r;
                let diagonal = data[i - start];
                let diag = if HERMITIAN {
                    T::from_real(diagonal.real())
                } else {
                    diagonal
                };
                let mut sum = diag * x[i];
                let local = if UPPER { r + 1..4 } else { 0..r };
                for column in local {
                    let j = tile + column;
                    let aij = data[j - start];
                    sum = sum + aij * x[j];
                    let aji = if HERMITIAN { aij.conj() } else { aij };
                    y[j] = y[j] + weights[r] * aji;
                }
                y[i] = y[i] + alpha * (sum + sums[r]);
            }
            first += 4;
        }
    }
    for (i, &xi) in x.iter().enumerate().skip(first) {
        let (data, start) = row(i);
        let diagonal = data[i - start];
        let diag = if HERMITIAN {
            T::from_real(diagonal.real())
        } else {
            diagonal
        };
        let range = if UPPER { i + 1..n } else { 0..i };
        let stored = &data[range.start - start..range.end - start];
        let sum = diag * xi + crate::matrix::matrix_dot(stored, &x[range.clone()]);
        let ax = alpha * xi;
        for (yj, &aij) in y[range].iter_mut().zip(stored) {
            let aji = if HERMITIAN { aij.conj() } else { aij };
            *yj = *yj + ax * aji;
        }
        y[i] = y[i] + alpha * sum;
    }
}

fn mirrored_band<T: MatrixScalar>(
    triangle: Triangle,
    alpha: T,
    data: MatrixRef<'_, T>,
    k: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
    hermitian: bool,
) -> Result<()> {
    let n = data.rows();
    let width = k.checked_add(1).ok_or(MatrixError::SizeOverflow)?;
    if data.cols() < width {
        return Err(MatrixError::InvalidLayout);
    }
    lengths(x.len(), y.len(), n, n)?;
    scale_y(y, beta);
    if alpha == T::zero() {
        return Ok(());
    }
    let is_upper = upper(triangle);
    let diagonal = if is_upper { 0 } else { k };
    for (i, &xi) in x.iter().enumerate() {
        let row = data.row(i);
        let diag = if hermitian {
            T::from_real(row[diagonal].real())
        } else {
            row[diagonal]
        };
        // Slice the active band once, skipping the padding at both ends.
        let (start, stored) = if is_upper {
            let count = k.min(n - i - 1);
            (i + 1, &row[1..1 + count])
        } else {
            let count = k.min(i);
            (i - count, &row[k - count..k])
        };
        let range = start..start + stored.len();
        let mut sum = diag * xi;
        for ((&aij, &xj), yj) in stored.iter().zip(&x[range.clone()]).zip(&mut y[range]) {
            let aji = if hermitian { aij.conj() } else { aij };
            sum = sum + aij * xj;
            *yj = *yj + alpha * aji * xi;
        }
        y[i] = y[i] + alpha * sum;
    }
    Ok(())
}

fn mirrored_packed<T: MatrixScalar, const HERMITIAN: bool>(
    triangle: Triangle,
    alpha: T,
    packed: &[T],
    n: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
) -> Result<()> {
    let total = packed_len(n)?;
    if packed.len() < total {
        return Err(MatrixError::InvalidLayout);
    }
    lengths(x.len(), y.len(), n, n)?;
    scale_y(y, beta);
    if alpha == T::zero() {
        return Ok(());
    }
    mirrored_rows::<T, HERMITIAN>(
        triangle,
        alpha,
        |i| packed_row(packed, n, total, triangle, i),
        x,
        y,
    );
    Ok(())
}

macro_rules! mirror_mv {
    ($dense:ident, $band:ident, $packed:ident, $hermitian:literal, $kind:literal) => {
        #[doc = concat!("Computes `y = alpha * A * x + beta * y` for a dense ", $kind, " matrix.")]
        ///
        /// Only the specified triangle is read. Hermitian diagonal entries are real.
        pub fn $dense<T: MatrixScalar>(
            triangle: Triangle,
            alpha: T,
            a: MatrixRef<'_, T>,
            x: &[T],
            beta: T,
            y: &mut [T],
        ) -> Result<()> {
            let n = square(&a)?;
            lengths(x.len(), y.len(), n, n)?;
            scale_y(y, beta);
            if alpha != T::zero() {
                mirrored_rows::<T, $hermitian>(triangle, alpha, |i| (a.row(i), 0), x, y);
            }
            Ok(())
        }

        #[doc = concat!("Multiplies by a banded ", $kind, " matrix.")]
        ///
        /// Each storage row has at least `bandwidth + 1` columns. The diagonal
        /// is at column 0 for upper storage and at column `bandwidth` for lower storage.
        pub fn $band<T: MatrixScalar>(
            triangle: Triangle,
            alpha: T,
            a: MatrixRef<'_, T>,
            bandwidth: usize,
            x: &[T],
            beta: T,
            y: &mut [T],
        ) -> Result<()> {
            mirrored_band(triangle, alpha, a, bandwidth, x, beta, y, $hermitian)
        }

        #[doc = concat!("Multiplies by a packed ", $kind, " matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $packed<T: MatrixScalar>(
            triangle: Triangle,
            alpha: T,
            packed: &[T],
            n: usize,
            x: &[T],
            beta: T,
            y: &mut [T],
        ) -> Result<()> {
            mirrored_packed::<T, $hermitian>(triangle, alpha, packed, n, x, beta, y)
        }
    };
}

mirror_mv!(symv, sbmv, spmv, false, "symmetric");
mirror_mv!(hemv, hbmv, hpmv, true, "Hermitian");
