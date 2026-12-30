//! Symmetric and Hermitian rank-k and rank-2k updates.

use super::{combine, read, BlockGemm};
#[cfg(feature = "sme2-gemm")]
use crate::ops::RankKOptions;
use crate::{
    matrix::{matrix_dot, matrix_dot_adjoint},
    ops::GemmSize,
    GemmBackend, GemmOptions, GemmWorkspace, MatrixError, MatrixMut, MatrixRef, MatrixScalar,
    Transpose, Triangle,
};

#[inline]
pub(crate) fn triangle_columns(triangle: Triangle, row: usize, n: usize) -> std::ops::Range<usize> {
    match triangle {
        Triangle::Upper => row..n,
        Triangle::Lower => 0..row + 1,
    }
}

fn rank_rows<T: MatrixScalar>(a: MatrixRef<'_, T>, op: Transpose) -> Option<Vec<T>> {
    let (n, k) = a.op_shape(op);
    let count = n.checked_mul(k)?;
    if count > 32 * 1024 * 1024 / std::mem::size_of::<T>().max(1) {
        return None;
    }
    let mut storage = Vec::new();
    storage.try_reserve_exact(count).ok()?;
    storage.resize(count, T::zero());
    const TILE: usize = 32;
    let conjugate = op == Transpose::ConjugateTranspose;
    for first in (0..n).step_by(TILE) {
        for p in (0..k).step_by(TILE) {
            let end = (first + TILE).min(n);
            for j in p..(p + TILE).min(k) {
                for (i, &value) in a.row(j)[first..end].iter().enumerate() {
                    storage[(first + i) * k + j] = if conjugate { value.conj() } else { value };
                }
            }
        }
    }
    Some(storage)
}

/// The second rank-2k product is the adjoint of the first. Compute one
/// full product in scratch, then update only the selected triangle.
#[allow(clippy::too_many_arguments)]
fn native_rank_2k<T: MatrixScalar>(
    blocks: &mut BlockGemm<'_>,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    alpha: T,
    beta: T,
    triangle: Triangle,
    hermitian: bool,
    c: &mut MatrixMut<'_, T>,
) -> Result<bool, MatrixError> {
    let (n, k) = a.shape();
    let zero = T::zero();
    if !(64..=256).contains(&n)
        || !(64..=256).contains(&k)
        || alpha * zero != zero
        || beta * zero != zero
    {
        return Ok(false);
    }
    let right = if hermitian {
        Transpose::ConjugateTranspose
    } else {
        Transpose::Transpose
    };
    let mut product = Vec::new();
    if product.try_reserve_exact(n * n).is_err() {
        return Ok(false);
    }
    product.resize(n * n, T::zero());
    let workspace = blocks.workspace.as_deref_mut().expect("native workspace");
    let backend = workspace.mul_mat_checked(
        GemmSize { m: n, n, k },
        a,
        b,
        MatrixMut::new(&mut product, n, n)?,
        GemmOptions {
            op_b: right,
            ..GemmOptions::default()
        },
    );
    if backend == GemmBackend::Portable {
        return Ok(false);
    }
    blocks.record_backend(backend);
    let alpha_adjoint = if hermitian { alpha.conj() } else { alpha };
    for (i, products) in product.chunks_exact(n).enumerate() {
        let row = c.row_mut(i);
        for j in triangle_columns(triangle, i, n) {
            let other = product[j * n + i];
            let value =
                alpha * products[j] + alpha_adjoint * if hermitian { other.conj() } else { other };
            combine_rank(value, &mut row[j], beta, hermitian && i == j);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_update<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: Option<MatrixRef<'_, T>>,
    op: Transpose,
    triangle: Triangle,
    beta: T,
    mut c: MatrixMut<'_, T>,
    hermitian: bool,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), MatrixError> {
    let (n, k) = a.op_shape(op);
    if (n, n) != c.shape() || b.is_some_and(|b| b.op_shape(op) != (n, k)) {
        return Err(MatrixError::ShapeMismatch);
    }
    if (alpha == T::zero() || k == 0) && beta == T::one() {
        return Ok(());
    }
    #[cfg(feature = "sme2-gemm")]
    if b.is_none()
        && blocks.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_rank_k(
                workspace,
                a,
                &mut c,
                RankKOptions {
                    alpha,
                    beta,
                    op,
                    triangle,
                    hermitian,
                },
            )
        })
    {
        blocks.used_sme = true;
        return Ok(());
    }
    let adjoint = |v: T| if hermitian { v.conj() } else { v };
    let row_dot = |x: &[T], y: &[T]| {
        if hermitian {
            matrix_dot_adjoint::<T>(x, y)
        } else {
            matrix_dot::<T>(x, y)
        }
    };
    // A tall real transpose can go directly into GEMM without constructing
    // a full transposed copy. Discard the unused half before touching C.
    if blocks.x86()
        && b.is_none()
        && op != Transpose::None
        && alpha != T::zero()
        && size_of::<T>() == size_of::<T::Real>()
        && (32..=512).contains(&n)
        && k >= 2 * n
    {
        let mut scratch = Vec::new();
        if scratch.try_reserve_exact(n * n).is_ok() {
            scratch.resize(n * n, T::zero());
            blocks.product(
                a,
                a,
                MatrixMut::new(&mut scratch, n, n)?,
                GemmOptions {
                    alpha,
                    beta: T::zero(),
                    op_a: op,
                    op_b: Transpose::None,
                },
            );
            for (i, row) in scratch.chunks_exact(n).enumerate() {
                let output = c.row_mut(i);
                for j in triangle_columns(triangle, i, n) {
                    combine(row[j], &mut output[j], beta);
                }
            }
            return Ok(());
        }
    }
    let staged_a = (op != Transpose::None && alpha != T::zero() && n >= 24 && k >= 48)
        .then(|| rank_rows(a, op))
        .flatten();
    let staged_b = if staged_a.is_some() {
        b.and_then(|b| rank_rows(b, op))
    } else {
        None
    };
    let (a, b, op) = if let Some(data) = staged_a
        .as_ref()
        .filter(|_| b.is_none() || staged_b.is_some())
    {
        (
            MatrixRef::new(data, n, k)?,
            staged_b
                .as_ref()
                .map(|data| MatrixRef::new(data, n, k).expect("packed rank input")),
            Transpose::None,
        )
    } else {
        (a, b, op)
    };
    let contiguous = op == Transpose::None;
    let native = blocks.native();
    #[cfg(feature = "threading")]
    let parallel = blocks
        .workspace
        .as_deref()
        .is_some_and(|workspace| workspace.num_threads().get() > 1);
    #[cfg(not(feature = "threading"))]
    let parallel = false;
    // Keep the narrow Cholesky updates in large rectangles so the portable
    // GEMM can reuse its packed panels even when the workspace is serial.
    let narrow_lower = crate::backend::portable::NEON
        && triangle == Triangle::Lower
        && k <= 128
        && blocks.workspace.is_some();
    if size_of::<T>() == size_of::<f64>()
        && size_of::<T::Real>() == size_of::<f64>()
        && (!native || blocks.x86())
        && b.is_none()
        && contiguous
        && alpha != T::zero()
        && n >= if narrow_lower { 256 } else { 512 }
        && k >= 64
        && (parallel || narrow_lower || blocks.x86())
    {
        return split_rank_k(alpha, a, triangle, beta, c, hermitian, blocks);
    }
    if native && contiguous && alpha != T::zero() {
        if let Some(b) = b {
            if native_rank_2k(blocks, a, b, alpha, beta, triangle, hermitian, &mut c)? {
                return Ok(());
            }
        }
    }
    let tile = if native && n >= 256 && k >= 128 {
        128
    } else {
        64
    };
    // A small complex HERK fits in one diagonal tile. Packing a full
    // product on x86 is cheaper than computing a triangle of row dots.
    let small_herk = hermitian
        && b.is_none()
        && size_of::<T>() != size_of::<T::Real>()
        && (64..128).contains(&n)
        && blocks.x86();
    let tiled = contiguous && (n >= 2 * tile || small_herk) && k >= 64 && alpha != T::zero();
    let mut diagonal = Vec::new();
    // Combine a short trailing tile with its neighbor so it can still use
    // the native kernel. Only the diagonal scratch needs the larger size.
    let max_tile = tile + n % tile;
    let tile_diagonal = tiled
        && native
        && (small_herk || k >= 128 || (b.is_none() && k == 64 && n >= 256))
        && diagonal.try_reserve_exact(max_tile * max_tile).is_ok();
    if tiled {
        let right = if hermitian {
            Transpose::ConjugateTranspose
        } else {
            Transpose::Transpose
        };
        diagonal.resize(
            if tile_diagonal {
                max_tile * max_tile
            } else {
                0
            },
            T::zero(),
        );
        let stride = c.row_stride();
        let mut row = 0;
        while row < n {
            let row_end = if tile_diagonal && n - row < 2 * tile {
                n
            } else {
                (row + tile).min(n)
            };
            let left = a.submatrix(row..row_end, 0..k);
            let columns = match triangle {
                Triangle::Upper => row_end..n,
                Triangle::Lower => 0..row,
            };
            let column_end = columns.end;
            let width = if native {
                columns.len().max(tile)
            } else {
                tile
            };
            for col in columns.step_by(width) {
                let col_end = (col + width).min(column_end);
                let begin = row * stride + col;
                let end = (row_end - 1) * stride + col_end;
                let mut out = MatrixMut::with_stride(
                    &mut c.backing_slice_mut()[begin..end],
                    row_end - row,
                    col_end - col,
                    stride,
                )?;
                if let Some(b) = b {
                    blocks.multiply(
                        alpha,
                        left,
                        b.submatrix(col..col_end, 0..k),
                        right,
                        beta,
                        out.reborrow(),
                    );
                    blocks.multiply(
                        adjoint(alpha),
                        b.submatrix(row..row_end, 0..k),
                        a.submatrix(col..col_end, 0..k),
                        right,
                        T::one(),
                        out,
                    );
                } else {
                    blocks.multiply(
                        alpha,
                        left,
                        a.submatrix(col..col_end, 0..k),
                        right,
                        beta,
                        out,
                    );
                }
            }
            if tile_diagonal {
                let width = row_end - row;
                let mut out = MatrixMut::new(&mut diagonal[..width * width], width, width)?;
                if let Some(b) = b {
                    let partner = b.submatrix(row..row_end, 0..k);
                    blocks.multiply(alpha, left, partner, right, T::zero(), out.reborrow());
                    blocks.multiply(adjoint(alpha), partner, left, right, T::one(), out);
                } else {
                    blocks.multiply(alpha, left, left, right, T::zero(), out);
                }
                for i in 0..width {
                    let out = c.row_mut(row + i);
                    for j in triangle_columns(triangle, i, width) {
                        combine_rank(
                            diagonal[i * width + j],
                            &mut out[row + j],
                            beta,
                            hermitian && i == j,
                        );
                    }
                }
            }
            row = row_end;
        }
    }
    if tile_diagonal {
        return Ok(());
    }
    for i in 0..n {
        let mut columns = triangle_columns(triangle, i, n);
        if tiled {
            let first = i / tile * tile;
            columns.start = columns.start.max(first);
            columns.end = columns.end.min(first + tile);
        }
        let out = c.row_mut(i);
        if k != 0 && alpha != T::zero() && contiguous {
            let left = a.row(i);
            for j in columns {
                let right = a.row(j);
                let value = if let Some(b) = b {
                    alpha * row_dot(left, b.row(j)) + adjoint(alpha) * row_dot(b.row(i), right)
                } else {
                    alpha * row_dot(left, right)
                };
                combine_rank(value, &mut out[j], beta, hermitian && i == j);
            }
            continue;
        }
        for j in columns {
            let mut value = T::zero();
            if k != 0 && alpha != T::zero() {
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
            combine_rank(value, &mut out[j], beta, hermitian && i == j);
        }
    }
    Ok(())
}

fn split_rank_k<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    triangle: Triangle,
    beta: T,
    c: MatrixMut<'_, T>,
    hermitian: bool,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), MatrixError> {
    let (n, k) = a.shape();
    // Update the off-diagonal rectangle with one GEMM. Recurse on the two
    // diagonal blocks until the usual cache-sized tiles take over.
    let middle = (n / 2).next_multiple_of(64);
    let remainder = n - middle;
    let top = a.submatrix(0..middle, 0..k);
    let bottom = a.submatrix(middle..n, 0..k);
    let stride = c.row_stride();
    let (mut c_top, mut c_bottom) = c.into_split_rows(middle);
    let (left, right, out) = match triangle {
        Triangle::Lower => (
            bottom,
            top,
            MatrixMut::with_stride(c_bottom.backing_slice_mut(), remainder, middle, stride)?,
        ),
        Triangle::Upper => (
            top,
            bottom,
            MatrixMut::with_stride(
                &mut c_top.backing_slice_mut()[middle..],
                middle,
                remainder,
                stride,
            )?,
        ),
    };
    let adjoint = if hermitian {
        Transpose::ConjugateTranspose
    } else {
        Transpose::Transpose
    };
    blocks.multiply(alpha, left, right, adjoint, beta, out);
    for (factor, diagonal) in [
        (
            top,
            MatrixMut::with_stride(c_top.backing_slice_mut(), middle, middle, stride)?,
        ),
        (
            bottom,
            MatrixMut::with_stride(
                &mut c_bottom.backing_slice_mut()[middle..],
                remainder,
                remainder,
                stride,
            )?,
        ),
    ] {
        rank_update(
            alpha,
            factor,
            None,
            Transpose::None,
            triangle,
            beta,
            diagonal,
            hermitian,
            blocks,
        )?;
    }
    Ok(())
}

pub(crate) fn combine_rank<T: MatrixScalar>(value: T, out: &mut T, beta: T, real_diagonal: bool) {
    if real_diagonal {
        let beta = beta.real();
        *out = T::from_real(if beta == T::Real::zero() {
            value.real()
        } else {
            value.real() + beta * out.real()
        });
    } else {
        combine(value, out, beta);
    }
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
    rank_update(
        alpha,
        a,
        None,
        op,
        triangle,
        beta,
        c,
        false,
        &mut BlockGemm::new(None),
    )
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
    rank_update(
        alpha,
        a,
        Some(b),
        op,
        triangle,
        beta,
        c,
        false,
        &mut BlockGemm::new(None),
    )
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
        &mut BlockGemm::new(None),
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
    rank_update(
        alpha,
        a,
        Some(b),
        op,
        triangle,
        T::from_real(beta),
        c,
        true,
        &mut BlockGemm::new(None),
    )
}

impl GemmWorkspace {
    /// Performs a symmetric rank-k update using this workspace for rectangular tiles.
    /// Returns true if an accelerated tile ran.
    pub fn syrk<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        op: Transpose,
        triangle: Triangle,
        beta: T,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        rank_update(alpha, a, None, op, triangle, beta, c, false, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }

    /// Performs a Hermitian rank-k update using this workspace for rectangular tiles.
    /// Returns true if an accelerated tile ran.
    pub fn herk<T: MatrixScalar>(
        &mut self,
        alpha: T::Real,
        a: MatrixRef<'_, T>,
        op: Transpose,
        triangle: Triangle,
        beta: T::Real,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        rank_update(
            T::from_real(alpha),
            a,
            None,
            op,
            triangle,
            T::from_real(beta),
            c,
            true,
            &mut blocks,
        )?;
        Ok(blocks.used_acceleration())
    }

    /// Performs a symmetric rank-2k update using this workspace for rectangular tiles.
    /// Returns true if an accelerated tile ran.
    pub fn syr2k<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        op: Transpose,
        triangle: Triangle,
        beta: T,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        rank_update(alpha, a, Some(b), op, triangle, beta, c, false, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }

    /// Performs a Hermitian rank-2k update using this workspace for rectangular tiles.
    /// Returns true if an accelerated tile ran.
    pub fn her2k<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        op: Transpose,
        triangle: Triangle,
        beta: T::Real,
        c: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        rank_update(
            alpha,
            a,
            Some(b),
            op,
            triangle,
            T::from_real(beta),
            c,
            true,
            &mut blocks,
        )?;
        Ok(blocks.used_acceleration())
    }
}
