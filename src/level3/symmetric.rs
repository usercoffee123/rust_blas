//! Matrix products with symmetric and Hermitian storage.

use super::{combine, scale, BlockGemm};
use crate::{
    matrix::try_packed_symm, GemmWorkspace, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Side,
    Transpose, Triangle,
};

#[inline]
fn in_triangle(triangle: Triangle, row: usize, col: usize) -> bool {
    match triangle {
        Triangle::Upper => row <= col,
        Triangle::Lower => row >= col,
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

// Copy the stored part of each row and reflect the rest in cache-sized tiles.
fn copy_structured_panel<T: MatrixScalar>(
    a: MatrixRef<'_, T>,
    triangle: Triangle,
    hermitian: bool,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    storage: &mut [T],
) {
    const TILE: usize = 32;
    let width = cols.len();
    let stored_end = |i: usize| match triangle {
        Triangle::Upper => i.clamp(cols.start, cols.end),
        Triangle::Lower => (i + 1).clamp(cols.start, cols.end),
    };
    for (i, out) in rows.clone().zip(storage.chunks_exact_mut(width)) {
        let split = stored_end(i);
        let stored = match triangle {
            Triangle::Upper => split..cols.end,
            Triangle::Lower => cols.start..split,
        };
        out[stored.start - cols.start..stored.end - cols.start].copy_from_slice(&a.row(i)[stored]);
        if hermitian && cols.contains(&i) {
            out[i - cols.start] = T::from_real(out[i - cols.start].real());
        }
    }
    for first in (cols.start..cols.end).step_by(TILE) {
        let end = (first + TILE).min(cols.end);
        for (i, out) in rows.clone().zip(storage.chunks_exact_mut(width)) {
            let split = stored_end(i);
            let reflected = match triangle {
                Triangle::Upper => first..end.min(split),
                Triangle::Lower => first.max(split)..end,
            };
            for j in reflected {
                let value = a.row(j)[i];
                out[j - cols.start] = if hermitian { value.conj() } else { value };
            }
        }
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
    blocks: &mut BlockGemm<'_>,
) -> Result<(), MatrixError> {
    let dim = a.rows();
    copy_structured_panel(a, triangle, hermitian, 0..dim, 0..dim, storage);
    let dense = MatrixRef::new(storage, dim, dim)?;
    let (left, right) = match side {
        Side::Left => (dense, b),
        Side::Right => (b, dense),
    };
    blocks.multiply(alpha, left, right, Transpose::None, beta, c);
    Ok(())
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
    blocks: &mut BlockGemm<'_>,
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
    if !hermitian && !blocks.native() && try_packed_symm(alpha, a, b, side, triangle, beta, &mut c)
    {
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
                    blocks,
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
                        blocks,
                    );
                }
            }
        }
    }
    if dim >= 64 && m.min(n) >= 16 {
        let panel = 64.min(dim);
        let elements = panel * dim;
        let mut storage = Vec::new();
        if storage.try_reserve_exact(elements).is_ok() {
            storage.resize(elements, T::zero());
            for start in (0..dim).step_by(panel) {
                let end = (start + panel).min(dim);
                let width = end - start;
                match side {
                    Side::Left => {
                        copy_structured_panel(
                            a,
                            triangle,
                            hermitian,
                            start..end,
                            0..dim,
                            &mut storage[..width * dim],
                        );
                        let packed = MatrixRef::new(&storage[..width * dim], width, dim)?;
                        let (_, mut tail) = c.split_rows(start);
                        let (out, _) = tail.split_rows(width);
                        blocks.multiply(alpha, packed, b, Transpose::None, beta, out);
                    }
                    Side::Right => {
                        copy_structured_panel(
                            a,
                            triangle,
                            hermitian,
                            0..dim,
                            start..end,
                            &mut storage[..dim * width],
                        );
                        let packed = MatrixRef::new(&storage[..dim * width], dim, width)?;
                        let stride = c.row_stride();
                        let out = MatrixMut::with_stride(
                            &mut c.backing_slice_mut()[start..],
                            m,
                            width,
                            stride,
                        )?;
                        blocks.multiply(alpha, b, packed, Transpose::None, beta, out);
                    }
                }
            }
            return Ok(());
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
    structured_product(
        alpha,
        a,
        b,
        side,
        triangle,
        beta,
        c,
        false,
        &mut BlockGemm::new(None),
    )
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
    structured_product(
        alpha,
        a,
        b,
        side,
        triangle,
        beta,
        c,
        true,
        &mut BlockGemm::new(None),
    )
}

impl GemmWorkspace {
    /// Computes a symmetric matrix product with the workspace's GEMM backend.
    /// Returns true if an accelerated tile ran.
    pub fn symm<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        side: Side,
        triangle: Triangle,
        beta: T,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        structured_product(alpha, a, b, side, triangle, beta, c, false, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }

    /// Computes a Hermitian matrix product with the workspace's GEMM backend.
    /// Returns true if an accelerated tile ran.
    pub fn hemm<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        side: Side,
        triangle: Triangle,
        beta: T,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        structured_product(alpha, a, b, side, triangle, beta, c, true, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }
}
