//! Matrix-vector products with symmetric and Hermitian storage.

use super::{lengths, packed_len, packed_row, scale_y, upper, Result, Stored};
use crate::{MatrixError, MatrixRef, MatrixScalar, Triangle};

fn mirrored_dense<T: MatrixScalar>(
    triangle: Triangle,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: &[T],
    y: &mut [T],
    hermitian: bool,
) {
    let n = x.len();
    let mut first = 0;
    if T::FUSED_SYMV && !hermitian && n >= 16 {
        let is_upper = upper(triangle);
        for tile in (0..n / 4 * 4).step_by(4) {
            let rows: [_; 4] = std::array::from_fn(|r| a.row(tile + r));
            // All four rows share this rectangular part of the stored
            // triangle. Load its coefficients once for both contributions.
            let shared = if is_upper { tile + 4..n } else { 0..tile };
            let weights = std::array::from_fn(|r| alpha * x[tile + r]);
            let sums = T::symv_off_diagonal(
                rows.map(|row| &row[shared.clone()]),
                weights,
                &x[shared.clone()],
                &mut y[shared],
            );
            for r in 0..4 {
                let i = tile + r;
                let mut sum = rows[r][i] * x[i];
                let local = if is_upper { i + 1..tile + 4 } else { tile..i };
                for j in local {
                    let aij = rows[r][j];
                    sum = sum + aij * x[j];
                    y[j] = y[j] + weights[r] * aij;
                }
                y[i] = y[i] + alpha * (sum + sums[r]);
            }
            first += 4;
        }
    }
    for (i, &xi) in x.iter().enumerate().skip(first) {
        let row = a.row(i);
        let diag = if hermitian {
            T::from_real(row[i].real())
        } else {
            row[i]
        };
        let range = if upper(triangle) { i + 1..n } else { 0..i };
        let stored = &row[range.clone()];
        let sum = diag * xi + crate::matrix::matrix_dot(stored, &x[range.clone()]);
        let ax = alpha * xi;
        for (yj, &aij) in y[range].iter_mut().zip(stored) {
            let aji = if hermitian { aij.conj() } else { aij };
            *yj = *yj + ax * aji;
        }
        y[i] = y[i] + alpha * sum;
    }
}

fn mirrored_mv<T: MatrixScalar>(
    triangle: Triangle,
    alpha: T,
    a: Stored<'_, T>,
    x: &[T],
    beta: T,
    y: &mut [T],
    hermitian: bool,
) -> Result<()> {
    let n = a.n();
    lengths(x.len(), y.len(), n, n)?;
    if alpha == T::zero() {
        scale_y(y, beta);
        return Ok(());
    }
    scale_y(y, beta);
    if let Stored::Dense(dense) = a {
        mirrored_dense(triangle, alpha, dense, x, y, hermitian);
        return Ok(());
    }
    let k = a.bandwidth();
    for i in 0..n {
        let stored = a.at(i, i, triangle);
        let diag = if hermitian {
            T::from_real(stored.real())
        } else {
            stored
        };
        let mut sum = diag * x[i];
        let bounds = if upper(triangle) {
            i + 1..i.saturating_add(k).saturating_add(1).min(n)
        } else {
            i.saturating_sub(k)..i
        };
        for j in bounds {
            let aij = a.at(i, j, triangle);
            let aji = if hermitian { aij.conj() } else { aij };
            sum = sum + aij * x[j];
            y[j] = y[j] + alpha * aji * x[i];
        }
        y[i] = y[i] + alpha * sum;
    }
    Ok(())
}

fn mirrored_packed<T: MatrixScalar>(
    triangle: Triangle,
    alpha: T,
    packed: &[T],
    n: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
    hermitian: bool,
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
    let row = |i| packed_row(packed, n, total, triangle, i);
    let is_upper = upper(triangle);
    let mut first = 0;
    if T::FUSED_SYMV && !hermitian && n >= 16 {
        for tile in (0..n / 4 * 4).step_by(4) {
            let rows = [row(tile), row(tile + 1), row(tile + 2), row(tile + 3)];
            // All four rows share this rectangular part of the stored
            // triangle. Load its coefficients once for both contributions.
            let shared = if is_upper { tile + 4..n } else { 0..tile };
            let weights = std::array::from_fn(|r| alpha * x[tile + r]);
            let shared_row = |r: usize| {
                let (data, start) = rows[r];
                &data[shared.start - start..shared.end - start]
            };
            let sums = T::symv_off_diagonal(
                [shared_row(0), shared_row(1), shared_row(2), shared_row(3)],
                weights,
                &x[shared.clone()],
                &mut y[shared],
            );
            for r in 0..4 {
                let (data, start) = rows[r];
                let i = tile + r;
                let mut sum = data[i - start] * x[i];
                let local = if is_upper { i + 1..tile + 4 } else { tile..i };
                for j in local {
                    let aij = data[j - start];
                    sum = sum + aij * x[j];
                    y[j] = y[j] + weights[r] * aij;
                }
                y[i] = y[i] + alpha * (sum + sums[r]);
            }
            first += 4;
        }
    }
    for (i, &xi) in x.iter().enumerate().skip(first) {
        let (data, start) = row(i);
        let diagonal = data[i - start];
        let diag = if hermitian {
            T::from_real(diagonal.real())
        } else {
            diagonal
        };
        let range = if is_upper { i + 1..n } else { 0..i };
        let stored = &data[range.start - start..range.end - start];
        let sum = diag * xi + crate::matrix::matrix_dot(stored, &x[range.clone()]);
        let ax = alpha * xi;
        for (yj, &aij) in y[range].iter_mut().zip(stored) {
            let aji = if hermitian { aij.conj() } else { aij };
            *yj = *yj + ax * aji;
        }
        y[i] = y[i] + alpha * sum;
    }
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
            mirrored_mv(triangle, alpha, Stored::dense(a)?, x, beta, y, $hermitian)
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
            mirrored_mv(
                triangle,
                alpha,
                Stored::banded(a, bandwidth)?,
                x,
                beta,
                y,
                $hermitian,
            )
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
            mirrored_packed(triangle, alpha, packed, n, x, beta, y, $hermitian)
        }
    };
}

mirror_mv!(symv, sbmv, spmv, false, "symmetric");
mirror_mv!(hemv, hbmv, hpmv, true, "Hermitian");
