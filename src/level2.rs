//! Matrix–vector operations and rank updates (BLAS Level 2).
//!
//! Dense matrices are row-major borrowed views. Compact banded and packed
//! routines take row-major BLAS storage, as described on each routine.

mod symmetric;
mod triangular;

pub use symmetric::{hbmv, hemv, hpmv, sbmv, spmv, symv};
pub use triangular::{tbmv, tbsv, tpmv, tpsv, trmv, trsv};

use crate::{
    matrix::{band_bounds, band_index},
    BandedMatrixRef, GemvOptions, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Strided,
    StridedMut, Transpose, Triangle,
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
    let tiled =
        n >= 32 && m.saturating_mul(n).saturating_mul(std::mem::size_of::<T>()) <= TILED_BYTES;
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
/// Matrix storage is still row-major. The x86 path may pack vectors on the stack.
pub fn gemv_strided<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: Strided<'_, T>,
    beta: T,
    y: StridedMut<'_, T>,
) -> Result<()> {
    gemv_strided_impl(trans, alpha, a, x, beta, y).map(|_| ())
}

#[cfg(all(feature = "x86", target_arch = "x86_64"))]
const GEMV_SCRATCH: usize = 2048;

// Keep the fixed-size scratch off the stack of small and scalar calls.
#[cfg(all(feature = "x86", target_arch = "x86_64"))]
#[inline(never)]
fn packed_gemv<T: MatrixScalar>(
    cpu: crate::backend::x86::Cpu,
    options: GemvOptions<T>,
    a: MatrixRef<'_, T>,
    x: &Strided<'_, T>,
    y: &mut StridedMut<'_, T>,
) -> bool {
    let mut scratch = [T::zero(); GEMV_SCRATCH];
    let (input, rest) = scratch.split_at_mut(x.len());
    let output = &mut rest[..y.len()];
    for (dst, src) in input.iter_mut().zip(x.iter()) {
        *dst = *src;
    }
    if options.beta != T::zero() {
        for (dst, src) in output.iter_mut().zip(y.iter_mut()) {
            *dst = *src;
        }
    }
    let mut backend = crate::backend::x86::X86::new(cpu);
    if !crate::backend::try_gemv(&mut backend, a, input, output, options) {
        return false;
    }
    for (dst, src) in y.iter_mut().zip(output) {
        *dst = *src;
    }
    true
}

#[cfg(feature = "openblas-bench")]
#[doc(hidden)]
pub fn gemv_strided_dispatch<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: Strided<'_, T>,
    beta: T,
    y: StridedMut<'_, T>,
) -> Result<bool> {
    gemv_strided_impl(trans, alpha, a, x, beta, y)
}

fn gemv_strided_impl<T: MatrixScalar>(
    trans: Transpose,
    alpha: T,
    a: MatrixRef<'_, T>,
    x: Strided<'_, T>,
    beta: T,
    mut y: StridedMut<'_, T>,
) -> Result<bool> {
    let (rows, cols) = a.op_shape(trans);
    lengths(x.len(), y.len(), cols, rows)?;
    if rows == 0 || cols == 0 {
        return Ok(false);
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if alpha != T::zero() && rows >= 16 && cols >= 16 && rows.saturating_add(cols) <= GEMV_SCRATCH {
        if let Some(cpu) = crate::backend::x86::detect() {
            let options = GemvOptions {
                op: trans,
                alpha,
                beta,
            };
            if packed_gemv(cpu, options, a, &x, &mut y) {
                return Ok(true);
            }
        }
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
            return Ok(false);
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
    Ok(false)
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
    let band = BandedMatrixRef::new(band, cols, lower, upper)?;
    gbmv_checked(
        band,
        x,
        y,
        GemvOptions {
            alpha,
            beta,
            op: trans,
        },
    )
}

pub(crate) fn gbmv_checked<T: MatrixScalar>(
    band: BandedMatrixRef<'_, T>,
    x: &[T],
    y: &mut [T],
    GemvOptions {
        alpha,
        beta,
        op: trans,
    }: GemvOptions<T>,
) -> Result<()> {
    let (band, cols, lower, upper) = band.into_parts();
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

#[inline]
fn packed_row<T>(
    data: &[T],
    n: usize,
    total: usize,
    triangle: Triangle,
    i: usize,
) -> (&[T], usize) {
    let first_column = if upper(triangle) { i } else { 0 };
    let width = if upper(triangle) { n - i } else { i + 1 };
    let offset = packed_index(i, first_column, n, total, triangle);
    (&data[offset..offset + width], first_column)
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
    fn row_mut(
        &mut self,
        i: usize,
        columns: std::ops::Range<usize>,
        triangle: Triangle,
    ) -> &mut [T] {
        match self {
            Self::Dense(data) => &mut data.row_mut(i)[columns],
            Self::Packed { data, n, total } => {
                let start = packed_index(i, columns.start, *n, *total, triangle);
                &mut data[start..start + columns.len()]
            }
        }
    }
}

fn rank_update<T: MatrixScalar, const HERMITIAN: bool>(
    triangle: Triangle,
    alpha: T,
    x: &[T],
    y: Option<&[T]>,
    mut a: Update<'_, T>,
) -> Result<()> {
    let n = a.n();
    if x.len() != n || y.is_some_and(|vec| vec.len() != n) {
        return Err(MatrixError::LengthMismatch);
    }
    if alpha == T::zero() {
        return Ok(());
    }
    let conj = |v: T| if HERMITIAN { v.conj() } else { v };
    for i in 0..n {
        // Dense and packed triangles both store the selected part of a row
        // contiguously. Resolve its offset once and stream the update.
        let columns = if upper(triangle) { i..n } else { 0..i + 1 };
        let row = a.row_mut(i, columns.clone(), triangle);
        let ax = alpha * x[i];
        let xs = &x[columns.clone()];
        if let Some(y) = y {
            let ay = conj(alpha) * y[i];
            for ((dst, &xj), &yj) in row.iter_mut().zip(xs).zip(&y[columns.clone()]) {
                *dst = *dst + (ax * conj(yj) + ay * conj(xj));
            }
        } else if HERMITIAN {
            for (dst, &xj) in row.iter_mut().zip(xs) {
                *dst = *dst + ax * xj.conj();
            }
        } else {
            T::add_scaled_row(ax, xs, row);
        }
        if HERMITIAN {
            let diagonal = &mut row[i - columns.start];
            *diagonal = T::from_real(diagonal.real());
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
            rank_update::<T, $herm>(triangle, ($convert)(alpha), x, None, Update::dense(a)?)
        }

        #[doc = concat!("Applies a rank-one update to a packed ", $kind, " matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $p1<T: MatrixScalar>(
            triangle: Triangle, alpha: $alpha, x: &[T], packed: &mut [T], n: usize,
        ) -> Result<()> {
            rank_update::<T, $herm>(triangle, ($convert)(alpha), x, None, Update::packed(packed, n)?)
        }

        #[doc = concat!("Applies a rank-two update to the selected triangle of a dense ", $kind, " matrix.")]
        pub fn $r2<T: MatrixScalar>(
            triangle: Triangle, alpha: T, x: &[T], y: &[T], a: MatrixMut<'_, T>,
        ) -> Result<()> {
            rank_update::<T, $herm>(triangle, alpha, x, Some(y), Update::dense(a)?)
        }

        #[doc = concat!("Applies a rank-two update to a packed ", $kind, " matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $p2<T: MatrixScalar>(
            triangle: Triangle, alpha: T, x: &[T], y: &[T], packed: &mut [T], n: usize,
        ) -> Result<()> {
            rank_update::<T, $herm>(triangle, alpha, x, Some(y), Update::packed(packed, n)?)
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
