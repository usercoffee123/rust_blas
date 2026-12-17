//! BLAS Level 3, operating on checked row-major matrix views.
//!
//! All operations have safe Rust kernels. Matrix operations check dimensions
//! before writing. For rank updates, only the requested output triangle is
//! written. Matrix views may use padded rows.

mod triangular;
pub use triangular::{trmm, trsm};

use crate::matrix::{matrix_dot, matrix_dot_adjoint, try_packed_gemm, try_packed_symm};
use crate::ops::GemmSize;
#[cfg(feature = "sme2-gemm")]
use crate::ops::RankKOptions;
use crate::{
    GemmBackend, GemmOptions, GemmWorkspace, MatrixError, MatrixMut, MatrixOutput, MatrixRef,
    MatrixScalar, Side, Transpose, Triangle,
};

// Blocked BLAS and LAPACK operations can share one backend and its packing space.
pub(crate) struct BlockGemm<'a> {
    workspace: Option<&'a mut GemmWorkspace>,
    used_sme: bool,
}

impl<'a> BlockGemm<'a> {
    pub(crate) fn new(workspace: Option<&'a mut GemmWorkspace>) -> Self {
        Self {
            workspace,
            used_sme: false,
        }
    }

    pub(crate) fn used_sme(&self) -> bool {
        self.used_sme
    }

    fn native(&self) -> bool {
        self.workspace
            .as_deref()
            .is_some_and(GemmWorkspace::has_sme)
    }

    pub(crate) fn multiply<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        op_b: Transpose,
        beta: T,
        out: MatrixMut<'_, T>,
    ) {
        let size = GemmSize {
            m: a.rows(),
            n: out.cols(),
            k: a.cols(),
        };
        let options = GemmOptions {
            alpha,
            beta,
            op_a: Transpose::None,
            op_b,
        };
        if let Some(workspace) = &mut self.workspace {
            if workspace.mul_mat_checked(size, a, b, out, options) == GemmBackend::Sme {
                self.used_sme = true;
            }
        } else {
            gemm_checked(size, a, b, out, options);
        }
    }
}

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

    if n == 1 && op_a == Transpose::None {
        let x = match op_b {
            Transpose::None => b.contiguous_data(),
            Transpose::Transpose => Some(b.row(0)),
            Transpose::ConjugateTranspose => None,
        };
        if let Some(x) = x {
            if let Some(y) = c.contiguous_data_mut() {
                crate::level2::gemv_checked(op_a, alpha, a, x, beta, y);
            } else {
                for i in 0..m {
                    combine(alpha * matrix_dot(a.row(i), x), &mut c[(i, 0)], beta);
                }
            }
            return;
        }
    }
    if m == 1
        && (op_b == Transpose::Transpose
            || (op_b == Transpose::None && alpha == T::one() && beta == T::zero()))
    {
        let x = match op_a {
            Transpose::None => Some(a.row(0)),
            Transpose::Transpose => a.contiguous_data(),
            Transpose::ConjugateTranspose => None,
        };
        if let Some(x) = x {
            let trans = if op_b == Transpose::None {
                Transpose::Transpose
            } else {
                Transpose::None
            };
            crate::level2::gemv_checked(trans, alpha, b, x, beta, c.row_mut(0));
            return;
        }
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
pub(crate) fn triangle_columns(triangle: Triangle, row: usize, n: usize) -> std::ops::Range<usize> {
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
    if backend != GemmBackend::Sme {
        return Ok(false);
    }
    blocks.used_sme = true;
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
    let tiled = contiguous && n >= 2 * tile && k >= 64 && alpha != T::zero();
    let mut diagonal = Vec::new();
    // Combine a short trailing tile with its neighbor so it can still use
    // the native kernel. Only the diagonal scratch needs the larger size.
    let max_tile = tile + n % tile;
    let tile_diagonal = tiled
        && native
        && (k >= 128 || (b.is_none() && k == 64 && n >= 256))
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
        Ok(blocks.used_sme())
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
        Ok(blocks.used_sme())
    }

    /// Performs a symmetric rank-k update using this workspace for rectangular tiles.
    /// The returned backend indicates whether an accelerated tile ran.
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
        Ok(blocks.used_sme())
    }

    /// Performs a Hermitian rank-k update using this workspace for rectangular tiles.
    /// The returned backend indicates whether an accelerated tile ran.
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
        Ok(blocks.used_sme())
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
        Ok(blocks.used_sme())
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
        Ok(blocks.used_sme())
    }
}
