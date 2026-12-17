//! Matrix–vector operations and rank updates (BLAS Level 2).
//!
//! Dense matrices are row-major borrowed views. Compact banded and packed
//! routines take row-major BLAS storage, as described on each routine.

use crate::{
    Diagonal, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Strided, StridedMut, Transpose,
    Triangle,
};

type Result<T> = std::result::Result<T, MatrixError>;

fn lengths(x: usize, y: usize, want_x: usize, want_y: usize) -> Result<()> {
    if (x, y) == (want_x, want_y) {
        Ok(())
    } else {
        Err(MatrixError::LengthMismatch)
    }
}

fn square<T>(a: &MatrixRef<'_, T>) -> Result<usize> {
    if a.rows() == a.cols() {
        Ok(a.rows())
    } else {
        Err(MatrixError::ShapeMismatch)
    }
}

#[inline]
fn upper(t: Triangle) -> bool {
    matches!(t, Triangle::Upper)
}

#[inline]
fn transposed(t: Transpose) -> bool {
    !matches!(t, Transpose::None)
}

#[inline]
fn op<T: MatrixScalar>(value: T, trans: Transpose) -> T {
    if matches!(trans, Transpose::ConjugateTranspose) {
        value.conj()
    } else {
        value
    }
}

#[inline]
fn update_y<T: MatrixScalar>(y: &mut T, value: T, beta: T) {
    *y = if beta == T::zero() {
        value
    } else if beta == T::one() {
        *y + value
    } else {
        beta * *y + value
    };
}

#[inline]
fn scale_y<T: MatrixScalar>(y: &mut [T], beta: T) {
    if beta == T::zero() {
        y.fill(T::zero());
    } else if beta != T::one() {
        for value in y {
            *value = beta * *value;
        }
    }
}

#[inline]
fn add_four_rows<T: MatrixScalar>(
    trans: Transpose,
    [a, b, c, d]: [&[T]; 4],
    [wa, wb, wc, wd]: [T; 4],
    y: &mut [T],
) {
    for ((((out, &a), &b), &c), &d) in y.iter_mut().zip(a).zip(b).zip(c).zip(d) {
        let sum = *out + op(a, trans) * wa;
        let sum = sum + op(b, trans) * wb;
        let sum = sum + op(c, trans) * wc;
        *out = sum + op(d, trans) * wd;
    }
}

impl<T: MatrixScalar> MatrixRef<'_, T> {
    /// Multiplies this matrix by `x`, returning a new vector.
    pub fn mul_vec(self, x: &[T]) -> Result<Vec<T>> {
        if x.len() != self.cols() {
            return Err(MatrixError::LengthMismatch);
        }
        let mut y = Vec::new();
        y.try_reserve_exact(self.rows())
            .map_err(|_| MatrixError::SizeOverflow)?;
        y.resize(self.rows(), T::zero());
        self.mul_vec_into(x, &mut y)?;
        Ok(y)
    }

    /// Writes `self * x` into an existing output vector.
    pub fn mul_vec_into(self, x: &[T], y: &mut [T]) -> Result<()> {
        lengths(x.len(), y.len(), self.cols(), self.rows())?;
        if self.cols() == 0 {
            y.fill(T::zero());
            return Ok(());
        }
        gemv_checked(Transpose::None, T::one(), self, x, T::zero(), y);
        Ok(())
    }
}

/// Computes `y = alpha * op(a) * x + beta * y`.
///
/// Like BLAS, a matrix with either dimension zero leaves `y` unchanged.
/// If `beta` is zero, the original values in `y` are not read.
pub fn gemv<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: &[T],
    beta: T,
    y: &mut [T],
) -> Result<()> {
    let (rows, cols) = a.op_shape(trans);
    lengths(x.len(), y.len(), cols, rows)?;
    gemv_checked(trans, alpha, a, x, beta, y);
    Ok(())
}

/// Computes a product whose vector lengths have already been checked.
pub(crate) fn gemv_checked<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: &[T],
    beta: T,
    y: &mut [T],
) {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return;
    }
    if alpha == T::zero() {
        scale_y(y, beta);
        return;
    }

    const TILED_BYTES: usize = 16 * 1024 * 1024;
    let tiled = n >= 32
        && m.saturating_mul(n).saturating_mul(std::mem::size_of::<T>()) <= TILED_BYTES;
    if transposed(trans) {
        scale_y(y, beta);
        if crate::matrix::try_gemv_transposed(alpha, a, x, y) {
            return;
        }
        let mut first = 0;
        if tiled {
            let (groups, _) = x.as_chunks::<4>();
            for weights in groups {
                let rows = std::array::from_fn(|r| a.row(first + r));
                add_four_rows(trans, rows, weights.map(|xi| alpha * xi), y);
                first += 4;
            }
        }
        for (i, &xi) in x.iter().enumerate().skip(first) {
            let ax = alpha * xi;
            for (yi, &aij) in y.iter_mut().zip(a.row(i)) {
                *yi = *yi + op(aij, trans) * ax;
            }
        }
    } else {
        let mut first = 0;
        // The four-row kernel reuses x well while the matrix is cache
        // resident. Stream one row at a time on larger working sets.
        if tiled {
            for block in y.chunks_exact_mut(4) {
                let rows = std::array::from_fn(|r| a.row(first + r));
                let Some(sums) = crate::matrix::four_row_dot(rows, x) else {
                    break;
                };
                for (yi, sum) in block.iter_mut().zip(sums) {
                    update_y(yi, alpha * sum, beta);
                }
                first += 4;
            }
        }
        for (i, yi) in y[first..].iter_mut().enumerate() {
            let sum = crate::matrix::matrix_dot(a.row(first + i), x);
            update_y(yi, alpha * sum, beta);
        }
    }
}

/// Strided version of [`gemv`] for checked positive or negative vector strides.
///
/// Matrix storage is still row-major, and no temporary vector is allocated.
pub fn gemv_strided<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: Strided<'_, T>,
    beta: T,
    mut y: StridedMut<'_, T>,
) -> Result<()> {
    let (rows, cols) = a.op_shape(trans);
    lengths(x.len(), y.len(), cols, rows)?;
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if alpha == T::zero() || transposed(trans) {
        if beta != T::one() {
            for yi in y.iter_mut() {
                *yi = if beta == T::zero() {
                    T::zero()
                } else {
                    beta * *yi
                };
            }
        }
        if alpha == T::zero() {
            return Ok(());
        }
    }

    if transposed(trans) {
        for (i, &xi) in x.iter().enumerate() {
            let ax = alpha * xi;
            for (yi, &aij) in y.iter_mut().zip(a.row(i)) {
                *yi = *yi + op(aij, trans) * ax;
            }
        }
    } else {
        for (i, yi) in y.iter_mut().enumerate() {
            let mut sum = T::zero();
            for (&aij, &xj) in a.row(i).iter().zip(x.iter()) {
                sum = sum + aij * xj;
            }
            update_y(yi, alpha * sum, beta);
        }
    }
    Ok(())
}

#[inline]
fn band_bounds(i: usize, lower: usize, upper: usize, n: usize) -> std::ops::Range<usize> {
    i.saturating_sub(lower).min(n)..i.saturating_add(upper).saturating_add(1).min(n)
}

#[inline]
fn band_index(i: usize, j: usize, lower: usize) -> usize {
    if j >= i {
        lower + (j - i)
    } else {
        lower - (i - j)
    }
}

/// General banded counterpart of [`gemv`].
///
/// The storage view has at least `lower + upper + 1` columns.
/// The entry at logical column `j` in row `i` is stored at column
/// `lower + j - i` in storage row `i`; `cols` is the logical column count.
#[allow(clippy::too_many_arguments)]
pub fn gbmv<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    band: MatrixRef<'_, T>,
    cols: usize,
    lower: usize,
    upper: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
) -> Result<()> {
    let width = lower
        .checked_add(upper)
        .and_then(|n| n.checked_add(1))
        .ok_or(MatrixError::SizeOverflow)?;
    if band.cols() < width {
        return Err(MatrixError::InvalidLayout);
    }
    let rows = band.rows();
    if transposed(trans) {
        lengths(x.len(), y.len(), rows, cols)?;
    } else {
        lengths(x.len(), y.len(), cols, rows)?;
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if alpha == T::zero() {
        scale_y(y, beta);
        return Ok(());
    }
    if !transposed(trans) && lower == 1 && upper == 1 && rows == cols && rows >= 3 {
        // The first and last rows have two entries. In the interior all
        // three stored columns are valid, even when the rows are padded.
        let sum = crate::matrix::matrix_dot(&band.row(0)[1..3], &x[..2]);
        update_y(&mut y[0], alpha * sum, beta);
        let (mut left, mut center) = (x[0], x[1]);
        for (i, (yi, &right)) in y[1..rows - 1].iter_mut().zip(&x[2..]).enumerate() {
            let a = band.row(i + 1);
            let sum = ((T::zero() + a[0] * left) + a[1] * center) + a[2] * right;
            update_y(yi, alpha * sum, beta);
            (left, center) = (center, right);
        }
        let sum = crate::matrix::matrix_dot(&band.row(rows - 1)[..2], &x[rows - 2..]);
        update_y(&mut y[rows - 1], alpha * sum, beta);
        return Ok(());
    }
    if transposed(trans) {
        scale_y(y, beta);
        for (i, &xi) in x.iter().enumerate() {
            let columns = band_bounds(i, lower, upper, cols);
            if columns.is_empty() {
                continue;
            }
            let start = band_index(i, columns.start, lower);
            let values = &band.row(i)[start..start + columns.len()];
            let ax = alpha * xi;
            for (yj, &aij) in y[columns].iter_mut().zip(values) {
                *yj = *yj + ax * op(aij, trans);
            }
        }
    } else {
        for (i, yi) in y.iter_mut().enumerate() {
            let columns = band_bounds(i, lower, upper, cols);
            let sum = if columns.is_empty() {
                T::zero()
            } else {
                let start = band_index(i, columns.start, lower);
                let values = &band.row(i)[start..start + columns.len()];
                crate::matrix::matrix_dot(values, &x[columns])
            };
            update_y(yi, alpha * sum, beta);
        }
    }
    Ok(())
}

fn packed_len(n: usize) -> Result<usize> {
    let after = n.checked_add(1).ok_or(MatrixError::SizeOverflow)?;
    if n % 2 == 0 {
        (n / 2).checked_mul(after)
    } else {
        n.checked_mul(after / 2)
    }
    .ok_or(MatrixError::SizeOverflow)
}

#[inline]
fn packed_index(i: usize, j: usize, n: usize, total: usize, triangle: Triangle) -> usize {
    if upper(triangle) {
        total - packed_len(n - i).expect("validated compact layout") + (j - i)
    } else {
        packed_len(i).expect("validated compact layout") + j
    }
}

enum Stored<'a, T> {
    Dense(MatrixRef<'a, T>),
    Banded {
        data: MatrixRef<'a, T>,
        bandwidth: usize,
    },
    Packed {
        data: &'a [T],
        n: usize,
        total: usize,
    },
}

impl<'a, T> Stored<'a, T> {
    fn dense(data: MatrixRef<'a, T>) -> Result<Self> {
        square(&data)?;
        Ok(Self::Dense(data))
    }

    fn banded(data: MatrixRef<'a, T>, bandwidth: usize) -> Result<Self> {
        let width = bandwidth.checked_add(1).ok_or(MatrixError::SizeOverflow)?;
        if data.cols() < width {
            return Err(MatrixError::InvalidLayout);
        }
        Ok(Self::Banded { data, bandwidth })
    }

    fn packed(data: &'a [T], n: usize) -> Result<Self> {
        let total = packed_len(n)?;
        if data.len() < total {
            return Err(MatrixError::InvalidLayout);
        }
        Ok(Self::Packed { data, n, total })
    }

    #[inline]
    fn n(&self) -> usize {
        match self {
            Self::Dense(data) | Self::Banded { data, .. } => data.rows(),
            Self::Packed { n, .. } => *n,
        }
    }

    #[inline]
    fn bandwidth(&self) -> usize {
        match self {
            Self::Banded { bandwidth, .. } => *bandwidth,
            _ => self.n().saturating_sub(1),
        }
    }

    #[inline]
    fn at(&self, i: usize, j: usize, triangle: Triangle) -> T
    where
        T: Copy,
    {
        match self {
            Self::Dense(data) => data[(i, j)],
            Self::Banded { data, bandwidth } => {
                let lower = if upper(triangle) { 0 } else { *bandwidth };
                data[(i, band_index(i, j, lower))]
            }
            Self::Packed { data, n, total } => data[packed_index(i, j, *n, *total, triangle)],
        }
    }
}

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
            mirrored_mv(
                triangle,
                alpha,
                Stored::packed(packed, n)?,
                x,
                beta,
                y,
                $hermitian,
            )
        }
    };
}

mirror_mv!(symv, sbmv, spmv, false, "symmetric");
mirror_mv!(hemv, hbmv, hpmv, true, "Hermitian");

fn triangular_rows<'a, T: MatrixScalar + 'a>(
    triangle: Triangle,
    trans: Transpose,
    unit: bool,
    stored_row: impl Fn(usize) -> (&'a [T], usize, usize),
    x: &mut [T],
    solve: bool,
) {
    let n = x.len();
    let flipped = transposed(trans);
    let forward = upper(triangle) ^ flipped ^ solve;
    for index in 0..n {
        let i = if forward { index } else { n - 1 - index };
        let (row, start, diagonal) = stored_row(i);
        let (coefficients, range) = if upper(triangle) {
            (&row[diagonal + 1..], i + 1..start + row.len())
        } else {
            (&row[..diagonal], start..i)
        };
        if flipped {
            // A transposed matrix row contributes to the matching output column range.
            // The loop direction ensures multiplication uses the original xi, while
            // a solve uses xi after contributions from already solved entries.
            let xi = x[i];
            let mut update = xi;
            if solve {
                if !unit {
                    update = update / op(row[diagonal], trans);
                }
                x[i] = update;
                update = -update;
            } else if !unit {
                x[i] = op(row[diagonal], trans) * xi;
            }
            for (xj, &aij) in x[range].iter_mut().zip(coefficients) {
                *xj = *xj + op(aij, trans) * update;
            }
        } else {
            let sum = crate::matrix::matrix_dot(coefficients, &x[range]);
            x[i] = if solve {
                let residual = x[i] - sum;
                if unit {
                    residual
                } else {
                    residual / row[diagonal]
                }
            } else {
                let diag = if unit { x[i] } else { row[diagonal] * x[i] };
                diag + sum
            };
        }
    }
}

fn triangular_transposed_dense<T: MatrixScalar>(
    triangle: Triangle,
    trans: Transpose,
    unit: bool,
    a: MatrixRef<'_, T>,
    x: &mut [T],
    solve: bool,
) {
    let n = x.len();
    let upper = upper(triangle);
    let forward = upper == solve;
    let row_index = |index| if forward { index } else { n - 1 - index };
    for offset in (0..n).step_by(4) {
        let count = (n - offset).min(4);
        let start = if forward { offset } else { n - offset - count };
        let end = start + count;
        let shared = if upper { end..n } else { 0..start };
        let mut weights = [T::zero(); 4];
        // Finish the dependencies inside the tile before streaming the
        // shared rectangle. Its outputs are outside the active tile.
        for (local, weight) in weights[..count].iter_mut().enumerate() {
            let i = row_index(offset + local);
            let row = a.row(i);
            let xi = x[i];
            *weight = if solve {
                let value = if unit { xi } else { xi / op(row[i], trans) };
                x[i] = value;
                -value
            } else {
                if !unit {
                    x[i] = op(row[i], trans) * xi;
                }
                xi
            };
            let local_columns = if upper { i + 1..end } else { start..i };
            for (out, &value) in x[local_columns.clone()].iter_mut().zip(&row[local_columns]) {
                *out = *out + op(value, trans) * *weight;
            }
        }
        if count == 4 {
            let rows = std::array::from_fn(|r| &a.row(row_index(offset + r))[shared.clone()]);
            add_four_rows(trans, rows, weights, &mut x[shared]);
        } else {
            for (local, weight) in weights[..count].iter().copied().enumerate() {
                let row = &a.row(row_index(offset + local))[shared.clone()];
                for (out, &value) in x[shared.clone()].iter_mut().zip(row) {
                    *out = *out + op(value, trans) * weight;
                }
            }
        }
    }
}

fn triangular_solve_blocked<T: MatrixScalar>(
    triangle: Triangle,
    unit: bool,
    a: MatrixRef<'_, T>,
    x: &mut [T],
) {
    const BLOCK: usize = 32;
    let n = x.len();
    let is_upper = upper(triangle);
    for offset in (0..n).step_by(BLOCK) {
        let width = (n - offset).min(BLOCK);
        let start = if is_upper { n - offset - width } else { offset };
        let end = start + width;
        // Apply the already solved part as a rectangular matrix-vector
        // update. The remaining dependencies are within this diagonal block.
        if offset != 0 {
            let columns = if is_upper { end..n } else { 0..start };
            let (pending, known) = if is_upper {
                let (pending, known) = x.split_at_mut(end);
                (&mut pending[start..], known)
            } else {
                let (known, pending) = x.split_at_mut(start);
                (&mut pending[..width], known)
            };
            gemv_checked(
                Transpose::None,
                -T::one(),
                a.submatrix(start..end, columns),
                known,
                T::one(),
                pending,
            );
        }
        triangular_rows(
            triangle,
            Transpose::None,
            unit,
            |i| (&a.row(start + i)[start..end], 0, i),
            &mut x[start..end],
            true,
        );
    }
}

fn triangular<T: MatrixScalar>(
    triangle: Triangle,
    trans: Transpose,
    diag: Diagonal,
    a: Stored<'_, T>,
    x: &mut [T],
    solve: bool,
) -> Result<()> {
    let n = a.n();
    if x.len() != n {
        return Err(MatrixError::LengthMismatch);
    }
    let unit = matches!(diag, Diagonal::Unit);
    if solve && !unit {
        for i in 0..n {
            if a.at(i, i, triangle) == T::zero() {
                return Err(MatrixError::Singular { index: i });
            }
        }
    }
    match a {
        Stored::Dense(data) => {
            if transposed(trans) && n >= 64 {
                triangular_transposed_dense(triangle, trans, unit, data, x, solve);
            } else if solve && T::TILED_TRIANGULAR_LEFT && n >= 512 {
                triangular_solve_blocked(triangle, unit, data, x);
            } else {
                triangular_rows(triangle, trans, unit, |i| (data.row(i), 0, i), x, solve);
            }
            return Ok(());
        }
        Stored::Banded { data, bandwidth } => {
            triangular_rows(
                triangle,
                trans,
                unit,
                |i| {
                    let row = data.row(i);
                    if upper(triangle) {
                        (&row[..(n - i).min(bandwidth + 1)], i, 0)
                    } else {
                        let count = i.min(bandwidth);
                        (&row[bandwidth - count..=bandwidth], i - count, count)
                    }
                },
                x,
                solve,
            );
            return Ok(());
        }
        Stored::Packed { .. } => {}
    }
    let flipped = transposed(trans);
    let op_upper = upper(triangle) ^ flipped;
    let forward = op_upper ^ solve;
    let k = a.bandwidth();
    for index in 0..n {
        let i = if forward { index } else { n - 1 - index };
        let mut result = x[i];
        let bounds = if op_upper {
            i + 1..i.saturating_add(k).saturating_add(1).min(n)
        } else {
            i.saturating_sub(k)..i
        };
        if !solve && !unit {
            result = op(a.at(i, i, triangle), trans) * result;
        }
        for j in bounds {
            let entry = if flipped {
                a.at(j, i, triangle)
            } else {
                a.at(i, j, triangle)
            };
            let term = op(entry, trans) * x[j];
            result = if solve { result - term } else { result + term };
        }
        if solve && !unit {
            result = result / op(a.at(i, i, triangle), trans);
        }
        x[i] = result;
    }
    Ok(())
}

macro_rules! triangles {
    ($dense:ident, $band:ident, $packed:ident, $solve:literal, $operation:literal) => {
        #[doc = concat!($operation, " using a dense triangular matrix.")]
        ///
        /// The output overwrites `x`. A unit diagonal is not read from storage.
        /// Solves reject an exactly zero non-unit diagonal before writing.
        pub fn $dense<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            a: MatrixRef<'_, T>,
            x: &mut [T],
        ) -> Result<()> {
            triangular(triangle, trans, diag, Stored::dense(a)?, x, $solve)
        }

        #[doc = concat!($operation, " using a banded triangular matrix.")]
        ///
        /// Each row has at least `bandwidth + 1` columns. The diagonal is at
        /// column 0 for upper storage and at column `bandwidth` for lower storage.
        pub fn $band<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            a: MatrixRef<'_, T>,
            bandwidth: usize,
            x: &mut [T],
        ) -> Result<()> {
            triangular(
                triangle,
                trans,
                diag,
                Stored::banded(a, bandwidth)?,
                x,
                $solve,
            )
        }

        #[doc = concat!($operation, " using a packed triangular matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $packed<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            packed: &[T],
            n: usize,
            x: &mut [T],
        ) -> Result<()> {
            triangular(triangle, trans, diag, Stored::packed(packed, n)?, x, $solve)
        }
    };
}

triangles!(trmv, tbmv, tpmv, false, "Multiplies a vector in place");
triangles!(trsv, tbsv, tpsv, true, "Solves a system in place");

fn ger_impl<T: MatrixScalar>(
    alpha: T,
    x: &[T],
    y: &[T],
    mut a: MatrixMut<'_, T>,
    conjugate: bool,
) -> Result<()> {
    lengths(x.len(), y.len(), a.rows(), a.cols())?;
    if alpha != T::zero() {
        if conjugate
            && std::mem::size_of::<T>() != std::mem::size_of::<T::Real>()
            && x.len() >= 32
            && y.len() >= 64
        {
            let mut rhs = Vec::new();
            if rhs.try_reserve_exact(y.len()).is_ok() {
                rhs.extend(y.iter().map(|value| value.conj()));
                for (i, &xi) in x.iter().enumerate() {
                    T::add_scaled_row(alpha * xi, &rhs, a.row_mut(i));
                }
                return Ok(());
            }
        }
        for (i, &xi) in x.iter().enumerate() {
            let ax = alpha * xi;
            for (aij, &yj) in a.row_mut(i).iter_mut().zip(y) {
                *aij = *aij + ax * if conjugate { yj.conj() } else { yj };
            }
        }
    }
    Ok(())
}

/// Adds the outer product `alpha * x * yᵀ` to a dense matrix.
pub fn ger<T: MatrixScalar>(alpha: T, x: &[T], y: &[T], a: MatrixMut<'_, T>) -> Result<()> {
    ger_impl(alpha, x, y, a, false)
}

/// Adds `alpha * x * yᵀ` without conjugation, the complex BLAS name for [`ger`].
pub use ger as geru;

/// Adds the conjugated outer product `alpha * x * yᴴ` to a dense matrix.
pub fn gerc<T: MatrixScalar>(alpha: T, x: &[T], y: &[T], a: MatrixMut<'_, T>) -> Result<()> {
    ger_impl(alpha, x, y, a, true)
}

enum Update<'a, T> {
    Dense(MatrixMut<'a, T>),
    Packed {
        data: &'a mut [T],
        n: usize,
        total: usize,
    },
}

impl<'a, T> Update<'a, T> {
    fn dense(data: MatrixMut<'a, T>) -> Result<Self> {
        square(&data.as_ref())?;
        Ok(Self::Dense(data))
    }

    fn packed(data: &'a mut [T], n: usize) -> Result<Self> {
        let total = packed_len(n)?;
        if data.len() < total {
            return Err(MatrixError::InvalidLayout);
        }
        Ok(Self::Packed { data, n, total })
    }

    fn n(&self) -> usize {
        match self {
            Self::Dense(data) => data.rows(),
            Self::Packed { n, .. } => *n,
        }
    }

    #[inline]
    fn at_mut(&mut self, i: usize, j: usize, triangle: Triangle) -> &mut T {
        match self {
            Self::Dense(data) => &mut data[(i, j)],
            Self::Packed { data, n, total } => &mut data[packed_index(i, j, *n, *total, triangle)],
        }
    }
}

fn rank_update<T: MatrixScalar>(
    triangle: Triangle,
    alpha: T,
    x: &[T],
    y: Option<&[T]>,
    mut a: Update<'_, T>,
    hermitian: bool,
) -> Result<()> {
    let n = a.n();
    if x.len() != n || y.is_some_and(|vec| vec.len() != n) {
        return Err(MatrixError::LengthMismatch);
    }
    if alpha == T::zero() {
        return Ok(());
    }
    for i in 0..n {
        let bounds = if upper(triangle) { i..n } else { 0..i + 1 };
        for j in bounds {
            let conj = |v: T| if hermitian { v.conj() } else { v };
            let update = if let Some(y) = y {
                alpha * x[i] * conj(y[j]) + conj(alpha) * y[i] * conj(x[j])
            } else {
                alpha * x[i] * conj(x[j])
            };
            let aij = a.at_mut(i, j, triangle);
            *aij = if hermitian && i == j {
                T::from_real(aij.real() + update.real())
            } else {
                *aij + update
            };
        }
    }
    Ok(())
}

macro_rules! symmetric_updates {
    ($r1:ident, $p1:ident, $r2:ident, $p2:ident, $herm:literal, $kind:literal, $alpha:ty, $convert:expr) => {
        #[doc = concat!("Applies a rank-one update to the selected triangle of a dense ", $kind, " matrix.")]
        pub fn $r1<T: MatrixScalar>(
            triangle: Triangle, alpha: $alpha, x: &[T], a: MatrixMut<'_, T>,
        ) -> Result<()> {
            rank_update(triangle, ($convert)(alpha), x, None, Update::dense(a)?, $herm)
        }

        #[doc = concat!("Applies a rank-one update to a packed ", $kind, " matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $p1<T: MatrixScalar>(
            triangle: Triangle, alpha: $alpha, x: &[T], packed: &mut [T], n: usize,
        ) -> Result<()> {
            rank_update(triangle, ($convert)(alpha), x, None, Update::packed(packed, n)?, $herm)
        }

        #[doc = concat!("Applies a rank-two update to the selected triangle of a dense ", $kind, " matrix.")]
        pub fn $r2<T: MatrixScalar>(
            triangle: Triangle, alpha: T, x: &[T], y: &[T], a: MatrixMut<'_, T>,
        ) -> Result<()> {
            rank_update(triangle, alpha, x, Some(y), Update::dense(a)?, $herm)
        }

        #[doc = concat!("Applies a rank-two update to a packed ", $kind, " matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $p2<T: MatrixScalar>(
            triangle: Triangle, alpha: T, x: &[T], y: &[T], packed: &mut [T], n: usize,
        ) -> Result<()> {
            rank_update(triangle, alpha, x, Some(y), Update::packed(packed, n)?, $herm)
        }
    }
}

symmetric_updates!(syr, spr, syr2, spr2, false, "symmetric", T, |x| x);
symmetric_updates!(
    her,
    hpr,
    her2,
    hpr2,
    true,
    "Hermitian",
    T::Real,
    T::from_real
);
