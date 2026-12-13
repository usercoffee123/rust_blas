//! BLAS Level 3, operating on checked row-major matrix views.
//!
//! All operations have safe Rust kernels. Matrix operations check dimensions
//! before writing. For rank updates, only the requested output triangle is
//! written. Matrix views may use padded rows.

mod triangular;
pub use triangular::{trmm, trsm};

use crate::matrix::{matrix_dot, matrix_dot_adjoint, try_packed_gemm, try_packed_symm};
use crate::ops::GemmSize;
use crate::{
    GemmOptions, MatrixError, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, Side, Transpose,
    Triangle,
};

impl<T: MatrixScalar> MatrixRef<'_, T> {
    /// Computes `self * rhs` into a new row-major vector.
    ///
    /// The output has `self.rows()` rows and `rhs.cols()` columns.
    pub fn mul_mat(self, rhs: MatrixRef<'_, T>) -> Result<Vec<T>, MatrixError> {
        if self.cols() != rhs.rows() {
            return Err(MatrixError::ShapeMismatch);
        }
        let len = self
            .rows()
            .checked_mul(rhs.cols())
            .ok_or(MatrixError::SizeOverflow)?;
        // Reserve separately so unrepresentable capacities are reported, not panics.
        let mut result = Vec::new();
        result
            .try_reserve_exact(len)
            .map_err(|_| MatrixError::SizeOverflow)?;
        result.resize(len, T::zero());
        self.mul_mat_into(rhs, &mut result)?;
        Ok(result)
    }

    /// Overwrites a row-major buffer with `self * rhs`. Pass a [`MatrixMut`]
    /// if the output rows have padding.
    #[inline]
    pub fn mul_mat_into<'out>(
        self,
        rhs: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
    ) -> Result<(), MatrixError>
    where
        T: 'out,
    {
        let out = out.into().into_view(self.rows(), rhs.cols())?;
        gemm(
            T::one(),
            self,
            Transpose::None,
            rhs,
            Transpose::None,
            T::zero(),
            out,
        )
    }
}

#[inline]
fn read<T: MatrixScalar>(a: &MatrixRef<'_, T>, op: Transpose, i: usize, j: usize) -> T {
    match op {
        Transpose::None => a[(i, j)],
        Transpose::Transpose => a[(j, i)],
        Transpose::ConjugateTranspose => a[(j, i)].conj(),
    }
}

#[inline]
fn combine<T: MatrixScalar>(value: T, out: &mut T, beta: T) {
    *out = if beta == T::zero() {
        value
    } else {
        value + beta * *out
    };
}

#[inline]
fn scale<T: MatrixScalar>(out: &mut MatrixMut<'_, T>, beta: T) {
    if beta == T::one() || out.cols() == 0 {
        return;
    }
    for i in 0..out.rows() {
        let row = out.row_mut(i);
        if beta == T::zero() {
            row.fill(T::zero());
        } else {
            for value in row {
                *value = beta * *value;
            }
        }
    }
}

/// Computes `C = alpha * op(A) * op(B) + beta * C`.
///
/// If `alpha` is zero or the product has an empty inner dimension, only
/// the scaling of `C` is performed. A zero `beta` overwrites `C` without
/// reading its existing elements.
pub fn gemm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    op_a: Transpose,
    b: MatrixRef<'_, T>,
    op_b: Transpose,
    beta: T,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    let (size, b_rows) = GemmSize::from_inputs(a, b, op_a, op_b);
    if size.k != b_rows || (size.m, size.n) != c.shape() {
        return Err(MatrixError::ShapeMismatch);
    }
    gemm_checked(
        size,
        a,
        b,
        c,
        GemmOptions {
            alpha,
            beta,
            op_a,
            op_b,
        },
    );
    Ok(())
}

/// Computes a product whose input and output shapes have already been checked.
pub(crate) fn gemm_checked<T: MatrixScalar>(
    GemmSize { m, n, k }: GemmSize,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    mut c: MatrixMut<'_, T>,
    GemmOptions {
        alpha,
        beta,
        op_a,
        op_b,
    }: GemmOptions<T>,
) {
    if m == 0 || n == 0 {
        return;
    }
    if alpha == T::zero() || k == 0 {
        scale(&mut c, beta);
        return;
    }

    if try_packed_gemm(alpha, a, op_a, b, op_b, beta, &mut c) {
        return;
    }

    if matches!(op_b, Transpose::None) {
        // Form each product tile into stack scratch storage first. This keeps
        // alpha outside the dot product (avoiding premature overflow) and
        // lets the hot loop stream adjacent elements of B and the accumulator.
        const ROW_TILE: usize = 8;
        const COL_TILE: usize = 64;
        for i0 in (0..m).step_by(ROW_TILE) {
            let rows = (m - i0).min(ROW_TILE);
            for j0 in (0..n).step_by(COL_TILE) {
                let cols = (n - j0).min(COL_TILE);
                let mut product = [[T::zero(); COL_TILE]; ROW_TILE];
                for p in 0..k {
                    let b_segment = &b.row(p)[j0..j0 + cols];
                    for (i, accumulated) in product[..rows].iter_mut().enumerate() {
                        let a_ip = read(&a, op_a, i0 + i, p);
                        for (acc, &b_pj) in accumulated.iter_mut().zip(b_segment) {
                            *acc = *acc + a_ip * b_pj;
                        }
                    }
                }
                for (i, accumulated) in product[..rows].iter().enumerate() {
                    let c_segment = &mut c.row_mut(i0 + i)[j0..j0 + cols];
                    for (out, &acc) in c_segment.iter_mut().zip(accumulated) {
                        combine(alpha * acc, out, beta);
                    }
                }
            }
        }
    } else if matches!(op_a, Transpose::None) {
        // Both operands of each inner product are contiguous when only B
        // is transposed. Reuse the same SIMD dot kernels as Level 1.
        if matches!(op_b, Transpose::Transpose) {
            for i in 0..m {
                let x = a.row(i);
                for (j, out) in c.row_mut(i).iter_mut().enumerate() {
                    combine(alpha * matrix_dot(x, b.row(j)), out, beta);
                }
            }
        } else {
            // Pack each conjugated RHS row in fixed-size blocks, once for
            // all output rows in the tile. No scratch allocation required.
            const ROW_TILE: usize = 16;
            const K_TILE: usize = 128;
            for j in 0..n {
                let rhs = b.row(j);
                for i0 in (0..m).step_by(ROW_TILE) {
                    let rows = (m - i0).min(ROW_TILE);
                    let mut sums = [T::zero(); ROW_TILE];
                    let mut packed = [T::zero(); K_TILE];
                    for p in (0..k).step_by(K_TILE) {
                        let len = (k - p).min(K_TILE);
                        for (dst, &src) in packed.iter_mut().zip(&rhs[p..p + len]) {
                            *dst = src.conj();
                        }
                        for (i, sum) in sums[..rows].iter_mut().enumerate() {
                            *sum = *sum + matrix_dot(&a.row(i0 + i)[p..p + len], &packed[..len]);
                        }
                    }
                    for (i, &sum) in sums[..rows].iter().enumerate() {
                        combine(alpha * sum, &mut c[(i0 + i, j)], beta);
                    }
                }
            }
        }
    } else {
        // (op(A) * op(B))^T is the product of the original row-major
        // operands in reverse order, with conjugation as needed. Accumulate
        // in that order to stream contiguous sections of A, then transpose
        // only the small output tile when writing C.
        const ROW_TILE: usize = 64;
        const COL_TILE: usize = 8;
        let conj_a = op_a == Transpose::ConjugateTranspose;
        let conj_b = op_b == Transpose::ConjugateTranspose;
        for i0 in (0..m).step_by(ROW_TILE) {
            let rows = (m - i0).min(ROW_TILE);
            for j0 in (0..n).step_by(COL_TILE) {
                let cols = (n - j0).min(COL_TILE);
                let mut product = [[T::zero(); ROW_TILE]; COL_TILE];
                for p in 0..k {
                    let a_segment = &a.row(p)[i0..i0 + rows];
                    for (j, accumulated) in product[..cols].iter_mut().enumerate() {
                        let b_jp = b[(j0 + j, p)];
                        let b_jp = if conj_b { b_jp.conj() } else { b_jp };
                        for (acc, &a_pi) in accumulated.iter_mut().zip(a_segment) {
                            let a_pi = if conj_a { a_pi.conj() } else { a_pi };
                            *acc = *acc + a_pi * b_jp;
                        }
                    }
                }
                for i in 0..rows {
                    let c_segment = &mut c.row_mut(i0 + i)[j0..j0 + cols];
                    for (out, column) in c_segment.iter_mut().zip(&product) {
                        combine(alpha * column[i], out, beta);
                    }
                }
            }
        }
    }
}

#[inline]
fn in_triangle(triangle: Triangle, row: usize, col: usize) -> bool {
    match triangle {
        Triangle::Upper => row <= col,
        Triangle::Lower => row >= col,
    }
}

#[inline]
fn triangle_columns(triangle: Triangle, row: usize, n: usize) -> std::ops::Range<usize> {
    match triangle {
        Triangle::Upper => row..n,
        Triangle::Lower => 0..row + 1,
    }
}

#[inline]
fn reflected<T: MatrixScalar>(
    a: &MatrixRef<'_, T>,
    triangle: Triangle,
    hermitian: bool,
    i: usize,
    j: usize,
) -> T {
    if hermitian && i == j {
        T::from_real(a[(i, j)].real())
    } else if in_triangle(triangle, i, j) {
        a[(i, j)]
    } else if hermitian {
        a[(j, i)].conj()
    } else {
        a[(j, i)]
    }
}

// Resolve symmetry once, instead of looking up the stored triangle for every
// multiply. Keep the common small square case on the stack and cap the
// workspace for larger cases. The packed f64 SYMM path needs no dense copy.
#[allow(clippy::too_many_arguments)]
fn materialized_product<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
    hermitian: bool,
    storage: &mut [T],
) -> Result<(), MatrixError> {
    let dim = a.rows();
    for i in 0..dim {
        let row = a.row(i);
        for j in triangle_columns(triangle, i, dim) {
            let value = row[j];
            if i == j {
                storage[i * dim + i] = if hermitian {
                    T::from_real(value.real())
                } else {
                    value
                };
            } else {
                storage[i * dim + j] = value;
                storage[j * dim + i] = if hermitian { value.conj() } else { value };
            }
        }
    }
    let dense = MatrixRef::new(storage, dim, dim)?;
    let (left, right) = match side {
        Side::Left => (dense, b),
        Side::Right => (b, dense),
    };
    gemm(
        alpha,
        left,
        Transpose::None,
        right,
        Transpose::None,
        beta,
        c,
    )
}

#[allow(clippy::too_many_arguments)]
fn structured_product<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    mut c: MatrixMut<'_, T>,
    hermitian: bool,
) -> Result<(), MatrixError> {
    let (m, n) = (b.rows(), b.cols());
    let dim = match side {
        Side::Left => m,
        Side::Right => n,
    };
    if (dim, dim) != (a.rows(), a.cols()) || (m, n) != (c.rows(), c.cols()) {
        return Err(MatrixError::ShapeMismatch);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == T::zero() {
        scale(&mut c, beta);
        return Ok(());
    }
    if !hermitian && try_packed_symm(alpha, a, b, side, triangle, beta, &mut c) {
        return Ok(());
    }
    // Materializing a whole triangle can cost more than it saves when only
    // a handful of rows or columns reuse it.
    if dim >= 16 && m.min(n) >= 16 {
        const STACK_ELEMENTS: usize = 32 * 32;
        const MAX_BYTES: usize = 4 * 1024 * 1024;
        if let Some(elements) = dim.checked_mul(dim) {
            if elements <= STACK_ELEMENTS {
                let mut storage = [T::zero(); STACK_ELEMENTS];
                return materialized_product(
                    alpha,
                    a,
                    b,
                    side,
                    triangle,
                    beta,
                    c,
                    hermitian,
                    &mut storage[..elements],
                );
            }
            if elements <= MAX_BYTES / std::mem::size_of::<T>().max(1) {
                let mut storage = Vec::new();
                if storage.try_reserve_exact(elements).is_ok() {
                    storage.resize(elements, T::zero());
                    return materialized_product(
                        alpha,
                        a,
                        b,
                        side,
                        triangle,
                        beta,
                        c,
                        hermitian,
                        &mut storage,
                    );
                }
            }
        }
    }
    for i in 0..m {
        for j in 0..n {
            let mut sum = T::zero();
            for p in 0..dim {
                let v = match side {
                    Side::Left => reflected(&a, triangle, hermitian, i, p) * b[(p, j)],
                    Side::Right => b[(i, p)] * reflected(&a, triangle, hermitian, p, j),
                };
                sum = sum + v;
            }
            combine(alpha * sum, &mut c[(i, j)], beta);
        }
    }
    Ok(())
}

/// Multiplies a symmetric matrix on the selected side of a general matrix.
///
/// Computes `C = alpha * A * B + beta * C` for the left side or
/// `C = alpha * B * A + beta * C` for the right side. Reads only the
/// selected triangle of `A`.
pub fn symm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    structured_product(alpha, a, b, side, triangle, beta, c, false)
}

/// Like [`symm`] with a Hermitian matrix: the other triangle is obtained
/// by conjugation and the diagonal is treated as real.
pub fn hemm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    structured_product(alpha, a, b, side, triangle, beta, c, true)
}

#[allow(clippy::too_many_arguments)]
fn rank_update<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: Option<MatrixRef<'_, T>>,
    op: Transpose,
    triangle: Triangle,
    beta: T,
    mut c: MatrixMut<'_, T>,
    hermitian: bool,
) -> Result<(), MatrixError> {
    let (n, k) = a.op_shape(op);
    if (n, n) != c.shape() || b.is_some_and(|b| b.op_shape(op) != (n, k)) {
        return Err(MatrixError::ShapeMismatch);
    }
    if (alpha == T::zero() || k == 0) && beta == T::one() {
        return Ok(());
    }
    let adjoint = |v: T| if hermitian { v.conj() } else { v };
    let row_dot = if hermitian {
        matrix_dot_adjoint::<T>
    } else {
        matrix_dot::<T>
    };
    let contiguous = op == Transpose::None;
    const RANK_TILE: usize = 64;
    let tiled = b.is_none() && contiguous && n >= 2 * RANK_TILE && k >= 64 && alpha != T::zero();
    if tiled {
        let right = if hermitian {
            Transpose::ConjugateTranspose
        } else {
            Transpose::Transpose
        };
        let stride = c.row_stride();
        for row in (0..n).step_by(RANK_TILE) {
            let row_end = (row + RANK_TILE).min(n);
            let left = a.submatrix(row..row_end, 0..k);
            let columns = match triangle {
                Triangle::Upper => row_end..n,
                Triangle::Lower => 0..row,
            };
            for col in columns.step_by(RANK_TILE) {
                let col_end = (col + RANK_TILE).min(n);
                let rhs = a.submatrix(col..col_end, 0..k);
                let begin = row * stride + col;
                let end = (row_end - 1) * stride + col_end;
                let out = MatrixMut::with_stride(
                    &mut c.backing_slice_mut()[begin..end],
                    row_end - row,
                    col_end - col,
                    stride,
                )?;
                gemm(alpha, left, Transpose::None, rhs, right, beta, out)?;
            }
        }
    }
    for i in 0..n {
        let mut columns = triangle_columns(triangle, i, n);
        if tiled {
            let first = i / RANK_TILE * RANK_TILE;
            columns.start = columns.start.max(first);
            columns.end = columns.end.min(first + RANK_TILE);
        }
        for j in columns {
            let mut value = T::zero();
            if k != 0 && alpha != T::zero() && contiguous {
                value = if let Some(ref b) = b {
                    alpha * row_dot(a.row(i), b.row(j))
                        + adjoint(alpha) * row_dot(b.row(i), a.row(j))
                } else {
                    alpha * row_dot(a.row(i), a.row(j))
                };
            } else if k != 0 && alpha != T::zero() {
                let mut ab = T::zero();
                if let Some(ref b) = b {
                    let mut ba = T::zero();
                    for p in 0..k {
                        ab = ab + read(&a, op, i, p) * adjoint(read(b, op, j, p));
                        ba = ba + read(b, op, i, p) * adjoint(read(&a, op, j, p));
                    }
                    value = alpha * ab + adjoint(alpha) * ba;
                } else {
                    for p in 0..k {
                        ab = ab + read(&a, op, i, p) * adjoint(read(&a, op, j, p));
                    }
                    value = alpha * ab;
                }
            }
            let out = &mut c[(i, j)];
            if hermitian && i == j {
                let value = value.real();
                let beta = beta.real();
                *out = T::from_real(if beta == T::Real::zero() {
                    value
                } else {
                    value + beta * out.real()
                });
            } else {
                combine(value, out, beta);
            }
        }
    }
    Ok(())
}

/// Symmetric rank-k update, `C = alpha * op(A) * op(A)^T + beta * C`.
pub fn syrk<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    rank_update(alpha, a, None, op, triangle, beta, c, false)
}

/// Symmetric rank-2k update,
/// `C = alpha * (op(A) * op(B)^T + op(B) * op(A)^T) + beta * C`.
pub fn syr2k<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    rank_update(alpha, a, Some(b), op, triangle, beta, c, false)
}

/// Hermitian rank-k update, `C = alpha * op(A) * op(A)^H + beta * C`.
///
/// The selected diagonal is treated as real and written with zero imaginary
/// part, except for the no-op when the product is zero and `beta` is one.
/// The multipliers are real.
pub fn herk<T: MatrixScalar>(
    alpha: T::Real,
    a: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    beta: T::Real,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    rank_update(
        T::from_real(alpha),
        a,
        None,
        op,
        triangle,
        T::from_real(beta),
        c,
        true,
    )
}

/// Hermitian rank-2k update, with multipliers `alpha`, `conj(alpha)`, and
/// real `beta` for `op(A) * op(B)^H`, `op(B) * op(A)^H`, and `C`.
pub fn her2k<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    beta: T::Real,
    c: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    rank_update(alpha, a, Some(b), op, triangle, T::from_real(beta), c, true)
}
