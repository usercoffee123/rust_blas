//! BLAS Level 3, operating on checked row-major matrix views.
//!
//! All operations have safe Rust kernels. Matrix operations check dimensions
//! before writing. For rank updates, only the requested output triangle is
//! written. Matrix views may use padded rows.

mod rank_update;
mod symmetric;
mod triangular;

pub(crate) use rank_update::rank_update;
#[cfg(feature = "sme2-gemm")]
pub(crate) use rank_update::{combine_rank, triangle_columns};
pub use rank_update::{her2k, herk, syr2k, syrk};
pub use symmetric::{hemm, symm};
pub use triangular::{trmm, trsm};

use crate::matrix::{matrix_dot, try_packed_gemm};
use crate::ops::GemmSize;
use crate::{
    GemmBackend, GemmOptions, GemmWorkspace, MatrixError, MatrixMut, MatrixOutput, MatrixRef,
    MatrixScalar, Transpose,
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

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_columns<T: MatrixScalar>(
        &mut self,
        a: &mut MatrixMut<'_, T>,
        pivots: &mut [usize],
        panel: &mut [T],
    ) -> Option<usize> {
        T::workspace_lu_columns(self.workspace.as_deref_mut()?, a, pivots, panel)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_packed<T: MatrixScalar>(
        &mut self,
        diagonal: MatrixRef<'_, T>,
        left: MatrixRef<'_, T>,
        upper: &mut MatrixMut<'_, T>,
        trailing: &mut MatrixMut<'_, T>,
    ) -> bool {
        let used = self.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_lu_packed(workspace, diagonal, left, upper, trailing)
        });
        self.used_sme |= used;
        used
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
        let mut result = product_buffer(self.rows(), rhs.cols())?;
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

pub(crate) fn product_buffer<T: MatrixScalar>(
    rows: usize,
    cols: usize,
) -> Result<Vec<T>, MatrixError> {
    let len = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| MatrixError::SizeOverflow)?;
    result.resize(len, T::zero());
    Ok(result)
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
    size.check_output(b_rows, c.shape())
        .map_err(|_| MatrixError::ShapeMismatch)?;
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
