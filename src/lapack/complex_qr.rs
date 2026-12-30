//! Householder QR and least squares for complex row-major matrices.

use super::qr_views::{fill_zero, form_q, identity_permutation, read_reflector, subview};
use super::{
    filled_workspace, gemm_or_default, resize_workspace, solve_triangle,
    solve_triangle_with_workspace, swap_rows, LapackError, LapackReal, LapackScalar, QrWork,
    ReflectorWork as Scratch,
};
use crate::{
    level2::{gemv, gerc},
    matrix::matrix_dot_adjoint,
    Complex32, Complex64, ComplexVectorMut, Diagonal, GemmOptions, GemmWorkspace, MatrixMut,
    MatrixRef, MatrixScalar, Side, Transpose, Triangle, Vector, VectorMut,
};

/// Complex scalar supported by the complex QR and least-squares routines.
pub trait LapackComplex: LapackScalar<Real: LapackReal> {
    #[doc(hidden)]
    fn imaginary(self) -> Self::Real;
    #[doc(hidden)]
    fn from_parts(re: Self::Real, im: Self::Real) -> Self;
    #[doc(hidden)]
    fn vector_norm(values: &[Self]) -> Self::Real;
    #[doc(hidden)]
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn try_apply_reflector(
        _side: Side,
        _v: &[Self],
        _tau: Self,
        _c: &mut MatrixMut<'_, Self>,
        _work: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    fn scale_vector(values: &mut [Self], factor: Self);
    #[doc(hidden)]
    fn scale_vector_real(values: &mut [Self], factor: Self::Real);
}

macro_rules! complex_scalar {
    ($scalar:ty, $real:ty) => {
        impl LapackComplex for $scalar {
            fn imaginary(self) -> $real {
                self.im
            }

            fn from_parts(re: $real, im: $real) -> Self {
                Self::new(re, im)
            }

            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            fn try_apply_reflector(
                side: Side,
                v: &[Self],
                tau: Self,
                c: &mut MatrixMut<'_, Self>,
                work: &mut [Self],
            ) -> bool {
                use blas_rust_x86::Real;
                let Some(cpu) = super::qr::reflector_cpu() else {
                    return false;
                };
                use bytemuck::{cast_slice, cast_slice_mut};
                match side {
                    Side::Left => {
                        // Accumulate vᴴ C directly so both passes stream contiguous rows.
                        let w = &mut work[..c.cols()];
                        w.fill(Self::zero());
                        for (i, &x) in v.iter().enumerate() {
                            <$real>::complex_update(
                                cpu,
                                [x.re, -x.im],
                                cast_slice(c.row(i)),
                                cast_slice_mut(w),
                                false,
                            );
                        }
                        for (i, &x) in v.iter().enumerate() {
                            let a = -tau * x;
                            <$real>::complex_update(
                                cpu,
                                [a.re, a.im],
                                cast_slice(w),
                                cast_slice_mut(c.row_mut(i)),
                                false,
                            );
                        }
                    }
                    Side::Right => {
                        // Reuse each row immediately after projecting it onto v.
                        for i in 0..c.rows() {
                            let row = cast_slice_mut(c.row_mut(i));
                            let [re, im] = <$real>::complex_dot(cpu, row, cast_slice(v), false);
                            let a = -tau * Self::new(re, im);
                            <$real>::complex_update(cpu, [a.re, a.im], cast_slice(v), row, true);
                        }
                    }
                }
                true
            }

            fn vector_norm(values: &[Self]) -> $real {
                values.norm()
            }

            fn scale_vector(values: &mut [Self], factor: Self) {
                values.scale(factor)
            }

            fn scale_vector_real(values: &mut [Self], factor: $real) {
                values.scale_real(factor)
            }
        }
    };
}

complex_scalar!(Complex32, f32);
complex_scalar!(Complex64, f64);

/// Factors A in place as `Q × R`. Pass `min(m, n)` tau entries.
/// R occupies the upper triangle and Q's Householder vector tails
/// occupy the strict lower triangle.
pub fn geqrf<T: LapackComplex>(a: MatrixMut<'_, T>, tau: &mut [T]) -> Result<(), LapackError> {
    geqrf_with_workspace(a, tau, &mut QrWork::default(), None)
}

pub(crate) fn geqrf_with_workspace<T: LapackComplex>(
    mut a: MatrixMut<'_, T>,
    tau: &mut [T],
    scratch: &mut QrWork<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    if tau.len() != m.min(n) {
        return Err(LapackError::ShapeMismatch);
    }
    if !tau.is_empty() {
        scratch.reflector.prepare(m, n)?;
        factor_with_workspace(
            &mut a,
            tau,
            &mut scratch.reflector,
            &mut scratch.panels,
            gemm,
        );
    }
    Ok(())
}

/// Factors `A × P = Q × R` with column pivoting. The compact
/// factors use the [`geqrf`] layout. Every column is eligible for
/// pivoting. On return `permutation[j]` is column j's original
/// zero-based index. Pass n permutation entries and `min(m, n)` tau
/// entries.
pub fn geqp3<T: LapackComplex>(
    mut a: MatrixMut<'_, T>,
    tau: &mut [T],
    permutation: &mut [usize],
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    if tau.len() != m.min(n) || permutation.len() != n {
        return Err(LapackError::ShapeMismatch);
    }
    if tau.is_empty() {
        identity_permutation(permutation);
        return Ok(());
    }
    let mut scratch = Scratch::new(m, n)?;
    let mut norms = filled_workspace(n, Norm::default())?;
    factor_pivoted(&mut a, tau, permutation, &mut scratch, &mut norms);
    Ok(())
}

/// Replaces A with the first n columns of Q. A's reflectors occupy
/// the first `tau.len()` columns. The dimensions satisfy
/// `tau.len() ≤ n ≤ m`.
pub fn ungqr<T: LapackComplex>(a: MatrixMut<'_, T>, tau: &[T]) -> Result<(), LapackError> {
    form_q_with_workspace(a, tau, &mut QrWork::default())
}

pub(crate) fn form_q_with_workspace<T: LapackComplex>(
    a: MatrixMut<'_, T>,
    tau: &[T],
    scratch: &mut QrWork<T>,
) -> Result<(), LapackError> {
    form_q(a, tau, &mut scratch.reflector, apply_one, T::scale_vector)
}

/// Applies Q, Qᵀ, or Qᴴ from either side using factors from
/// [`geqrf`] or [`geqp3`]. A shorter tau slice applies only that
/// prefix of the reflectors.
pub fn unmqr<T: LapackComplex>(
    side: Side,
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    c: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    apply_q_with_workspace(side, op, factors, tau, c, &mut QrWork::default())
}

pub(crate) fn apply_q_with_workspace<T: LapackComplex>(
    side: Side,
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    mut c: MatrixMut<'_, T>,
    scratch: &mut QrWork<T>,
) -> Result<(), LapackError> {
    let (order, work) = match side {
        Side::Left => c.shape(),
        Side::Right => (c.cols(), c.rows()),
    };
    if factors.rows() != order || tau.len() > order.min(factors.cols()) {
        return Err(LapackError::ShapeMismatch);
    }
    if !tau.is_empty() && work != 0 {
        scratch.reflector.prepare(order, work)?;
        apply(side, op, factors, tau, &mut c, &mut scratch.reflector);
    }
    Ok(())
}

/// Solves a full-rank least-squares problem or returns the minimum-norm
/// solution of an underdetermined system. B has `max(m, n)` rows. Its
/// first `op(A).rows()` rows contain the input and its first
/// `op(A).cols()` rows receive the solution.
///
/// A stores a compact QR factorization for tall matrices or a compact
/// LQ factorization for wide matrices. An exactly zero triangular
/// diagonal returns [`LapackError::RankDeficient`] and preserves B.
pub fn gels<T: LapackComplex>(
    op: Transpose,
    a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    gels_with_workspace(op, a, b, &mut QrWork::default(), None)
}

pub(crate) fn gels_with_workspace<T: LapackComplex>(
    op: Transpose,
    mut a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
    scratch: &mut QrWork<T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    let order = m.max(n);
    let depth = m.min(n);
    if b.rows() != order {
        return Err(LapackError::ShapeMismatch);
    }
    if depth == 0 || b.cols() == 0 {
        fill_zero(b);
        return Ok(());
    }

    let tall = m >= n;
    let direct = tall == (op == Transpose::None);
    let conjugate_rhs = op == Transpose::Transpose;
    resize_workspace(&mut scratch.tau, depth, T::zero())?;
    scratch.reflector.prepare(order, depth.max(b.cols()))?;
    let tau = &mut scratch.tau;
    let reflector = &mut scratch.reflector;

    if tall {
        let scale = scale_for_solve(a.reborrow());
        factor_with_workspace(
            &mut a,
            tau,
            reflector,
            &mut scratch.panels,
            gemm.as_deref_mut(),
        );
        let result = least_squares(
            direct,
            conjugate_rhs,
            a.as_ref(),
            tau,
            scale,
            b,
            reflector,
            gemm,
        );
        restore_upper(&mut a, depth, scale);
        result
    } else {
        // Aᴴ = Qᵣ R means A = Rᴴ Qᵣᴴ; solve using the same QR path.
        let count = m.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)?;
        resize_workspace(&mut scratch.transposed, count, T::zero())?;
        let mut qr =
            MatrixMut::new(&mut scratch.transposed, n, m).expect("allocated transposed factor");
        for i in 0..n {
            for (j, value) in qr.row_mut(i).iter_mut().enumerate() {
                *value = a[(j, i)].conj();
            }
        }
        let scale = scale_for_solve(qr.reborrow());
        factor_with_workspace(
            &mut qr,
            tau,
            reflector,
            &mut scratch.panels,
            gemm.as_deref_mut(),
        );
        let result = least_squares(
            direct,
            conjugate_rhs,
            qr.as_ref(),
            tau,
            scale,
            b,
            reflector,
            gemm,
        );
        restore_upper(&mut qr, depth, scale);
        for i in 0..n {
            for (j, &value) in qr.row(i).iter().enumerate() {
                a[(j, i)] = value.conj();
            }
        }
        result
    }
}

/// Solves a potentially rank-deficient least-squares problem and returns
/// its effective rank. B has `max(m, n)` rows, and its first n rows
/// receive the minimum-norm solution in original column order. A stores
/// column-pivoted QR factors, and `permutation` stores the original
/// indices of all n pivoted columns.
///
/// `rcond` is finite and in `[0, 1]`. A zero cutoff accepts every
/// leading nonzero diagonal. Otherwise the implementation selects a
/// leading triangular block by estimating its reciprocal condition
/// number.
pub fn gelsy<T: LapackComplex>(
    mut a: MatrixMut<'_, T>,
    mut b: MatrixMut<'_, T>,
    permutation: &mut [usize],
    rcond: T::Real,
) -> Result<usize, LapackError> {
    let (m, n) = a.shape();
    if b.rows() != m.max(n) || permutation.len() != n {
        return Err(LapackError::ShapeMismatch);
    }
    if !rcond.is_finite() || rcond < T::Real::zero() || rcond > T::Real::one() {
        return Err(LapackError::InvalidRcond);
    }
    let depth = m.min(n);
    if depth == 0 || b.cols() == 0 {
        identity_permutation(permutation);
        fill_zero(b);
        return Ok(0);
    }

    let mut tau = workspace(depth)?;
    let mut scratch = Scratch::new(m.max(n), n.max(b.cols()))?;
    let mut norms = filled_workspace(n, Norm::default())?;
    let mut estimate_vectors = matrix_workspace(2, depth)?;
    let mut swaps = filled_workspace(n, 0)?;
    let scale = scale_for_solve(a.reborrow());
    factor_pivoted(&mut a, &mut tau, permutation, &mut scratch, &mut norms);
    let rank = estimate_rank(
        a.as_ref(),
        rcond.into(),
        &mut estimate_vectors,
        &mut scratch.vector,
    );
    let result = if rank == 0 {
        fill_zero(b);
        Ok(())
    } else {
        swaps.copy_from_slice(permutation);
        minimum_norm(
            a.as_ref(),
            &tau[..rank],
            scale,
            &mut b,
            &mut swaps,
            &mut scratch,
        )
    };
    restore_upper(&mut a, depth, scale);
    result.map(|()| rank)
}

fn workspace<T: MatrixScalar>(len: usize) -> Result<Vec<T>, LapackError> {
    filled_workspace(len, T::zero())
}

fn matrix_workspace<T: MatrixScalar>(rows: usize, cols: usize) -> Result<Vec<T>, LapackError> {
    workspace(
        rows.checked_mul(cols)
            .ok_or(LapackError::WorkspaceAllocation)?,
    )
}

fn maximum<R: LapackReal>(a: R, b: R) -> R {
    if b > a {
        b
    } else {
        a
    }
}

fn max_component<T: LapackComplex>(x: T) -> T::Real {
    maximum(x.real().abs(), x.imaginary().abs())
}

pub(super) fn reflector<T: LapackComplex>(v: &mut [T]) -> (T, T) {
    let (first, tail) = v.split_first_mut().expect("nonempty reflector");
    if first.imaginary() == T::Real::zero() && tail.iter().all(|&x| x == T::zero()) {
        return (*first, T::zero());
    }
    let scale = tail
        .iter()
        .copied()
        .fold(max_component(*first), |largest, x| {
            maximum(largest, max_component(x))
        });
    let re = first.real() / scale;
    let im = first.imaginary() / scale;
    let reciprocal = T::Real::one() / scale;
    if reciprocal >= T::Real::minimum_normal() && reciprocal.is_finite() {
        T::scale_vector_real(tail, reciprocal);
    } else {
        // Divide directly when the reciprocal would overflow or lose precision.
        for entry in tail.iter_mut() {
            *entry = T::from_parts(entry.real() / scale, entry.imaginary() / scale);
        }
    }
    let tail_norm = T::vector_norm(tail);
    let length = (re * re + im * im + tail_norm * tail_norm).sqrt();
    let beta = if re < T::Real::zero() {
        length
    } else {
        -length
    };
    let tau = T::from_parts(T::Real::one() - re / beta, -im / beta);
    T::scale_vector(tail, T::one() / T::from_parts(re - beta, im));
    *first = T::one();
    (T::from_real(beta * scale), tau)
}

pub(super) fn apply_one<T: LapackComplex>(
    side: Side,
    v: &[T],
    tau: T,
    c: MatrixMut<'_, T>,
    work: &mut [T],
) {
    if tau == T::zero() || c.rows() == 0 || c.cols() == 0 {
        return;
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    let mut c = c;
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if match side {
        Side::Right => c.cols() >= 16,
        Side::Left => c.cols() >= 64 && c.rows() >= 16,
    } && T::try_apply_reflector(side, v, tau, &mut c, work)
    {
        return;
    }
    match side {
        Side::Left => {
            let w = &mut work[..c.cols()];
            gemv(
                Transpose::ConjugateTranspose,
                T::one(),
                c.as_ref(),
                v,
                T::zero(),
                w,
            )
            .expect("left reflector projection");
            gerc(-tau, v, w, c).expect("left reflector update");
        }
        Side::Right => {
            let w = &mut work[..c.rows()];
            gemv(Transpose::None, T::one(), c.as_ref(), v, T::zero(), w)
                .expect("right reflector projection");
            gerc(-tau, w, v, c).expect("right reflector update");
        }
    }
}

fn apply<T: LapackComplex>(
    side: Side,
    op: Transpose,
    a: MatrixRef<'_, T>,
    tau: &[T],
    c: &mut MatrixMut<'_, T>,
    scratch: &mut Scratch<T>,
) {
    let (m, n) = c.shape();
    let Scratch { vector, work } = scratch;
    // Amortize packing over multiple reflectors and at least 512 bytes
    // per column. Short FP32 columns are faster in row-major storage.
    if side == Side::Left && size_of_val(&vector[..m]) >= 512 && n < 32 && tau.len() >= 8 {
        // Apply the adjoint product from the right so projections and
        // updates traverse contiguous columns. For plain transpose use
        // (Qᵀ C)ᵀ = Cᵀ Q instead.
        let len = m.checked_mul(n).and_then(|len| len.checked_add(n));
        if len.is_some_and(|len| resize_workspace(work, len, T::zero()).is_ok()) {
            let (temp, data) = work.split_at_mut(n);
            let mut rows = MatrixMut::new(data, n, m).expect("packed right-hand sides");
            let adjoint = |x: T| {
                if op == Transpose::Transpose {
                    x
                } else {
                    x.conj()
                }
            };
            for i in 0..m {
                for (j, &x) in c.row(i).iter().enumerate() {
                    rows[(j, i)] = adjoint(x);
                }
            }
            let right_op = if op == Transpose::None {
                Transpose::ConjugateTranspose
            } else {
                Transpose::None
            };
            apply_reflectors(Side::Right, right_op, a, tau, &mut rows, vector, temp);
            for i in 0..m {
                for (j, x) in c.row_mut(i).iter_mut().enumerate() {
                    *x = adjoint(rows[(j, i)]);
                }
            }
            return;
        }
    }
    apply_reflectors(side, op, a, tau, c, vector, work);
}

fn apply_reflectors<T: LapackComplex>(
    side: Side,
    op: Transpose,
    a: MatrixRef<'_, T>,
    tau: &[T],
    c: &mut MatrixMut<'_, T>,
    vector: &mut [T],
    work: &mut [T],
) {
    let (m, n) = c.shape();
    let forward = (side == Side::Left) == (op != Transpose::None);
    for index in 0..tau.len() {
        let k = if forward {
            index
        } else {
            tau.len() - 1 - index
        };
        let scalar = tau[k];
        if scalar == T::zero() {
            continue;
        }
        let v = &mut vector[..a.rows() - k];
        read_reflector(a, k, v);
        if op == Transpose::Transpose {
            for entry in v.iter_mut() {
                *entry = entry.conj();
            }
        }
        let scalar = if op == Transpose::ConjugateTranspose {
            scalar.conj()
        } else {
            scalar
        };
        let output = match side {
            Side::Left => subview(c, k, 0, m - k, n),
            Side::Right => subview(c, 0, k, m, n - k),
        };
        apply_one(side, v, scalar, output, work);
    }
}

fn factor_one<T: LapackComplex>(
    a: &mut MatrixMut<'_, T>,
    k: usize,
    end: usize,
    scratch: &mut Scratch<T>,
) -> T {
    let rows = a.rows() - k;
    let v = &mut scratch.vector[..rows];
    for (i, entry) in v.iter_mut().enumerate() {
        *entry = a[(k + i, k)];
    }
    let (beta, scalar) = reflector(v);
    a[(k, k)] = beta;
    for (i, &value) in v.iter().enumerate().skip(1) {
        a[(k + i, k)] = value;
    }
    apply_one(
        Side::Left,
        v,
        scalar.conj(),
        subview(a, k, k + 1, rows, end - k - 1),
        &mut scratch.work,
    );
    scalar
}

fn factor<T: LapackComplex>(a: &mut MatrixMut<'_, T>, tau: &mut [T], scratch: &mut Scratch<T>) {
    factor_with_workspace(a, tau, scratch, &mut Default::default(), None);
}

fn factor_with_workspace<T: LapackComplex>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    scratch: &mut Scratch<T>,
    panels: &mut [Vec<T>; 3],
    gemm: Option<&mut GemmWorkspace>,
) {
    const BLOCK: usize = 64;
    let (m, n) = a.shape();
    if tau.len() >= 2 * BLOCK && n >= 3 * BLOCK {
        let [vectors, weights, product] = panels;
        let sizes = m.checked_mul(BLOCK).zip(n.checked_mul(BLOCK));
        if sizes.is_some_and(|(vectors_len, product_len)| {
            resize_workspace(vectors, vectors_len, T::zero()).is_ok()
                && resize_workspace(weights, vectors_len, T::zero()).is_ok()
                && resize_workspace(product, product_len, T::zero()).is_ok()
        }) {
            let mut fallback = None;
            let gemm = gemm_or_default(gemm, &mut fallback);
            let mut start = 0;
            while start + BLOCK < tau.len() && n - (start + BLOCK) >= BLOCK {
                let end = start + BLOCK;
                for (k, entry) in tau.iter_mut().enumerate().take(end).skip(start) {
                    *entry = factor_one(a, k, end, scratch);
                }
                let (rows, cols) = (m - start, n - end);
                let mut panel = MatrixMut::new(vectors, rows, BLOCK).expect("allocated panel");
                let mut weight = MatrixMut::new(weights, rows, BLOCK).expect("allocated weights");
                form_panel(
                    a.as_ref(),
                    start,
                    &tau[start..end],
                    &mut panel,
                    &mut weight,
                    scratch,
                );
                let mut product =
                    MatrixMut::new(product, BLOCK, cols).expect("allocated projection");
                let trailing = subview(a, start, end, rows, cols);
                // The panel's forward transform is I − W Vᴴ. Apply
                // its adjoint to the trailing matrix.
                super::report_gemm_backend(
                    gemm.mul_mat_into_with(
                        weight.as_ref(),
                        trailing.as_ref(),
                        product.reborrow(),
                        GemmOptions {
                            op_a: Transpose::ConjugateTranspose,
                            ..Default::default()
                        },
                    )
                    .expect("panel projection shapes agree"),
                );
                super::report_gemm_backend(
                    gemm.mul_mat_into_with(
                        panel.as_ref(),
                        product.as_ref(),
                        trailing,
                        GemmOptions {
                            alpha: -T::one(),
                            beta: T::one(),
                            ..Default::default()
                        },
                    )
                    .expect("panel update shapes agree"),
                );
                start = end;
            }
            for (k, entry) in tau.iter_mut().enumerate().skip(start) {
                *entry = factor_one(a, k, n, scratch);
            }
            return;
        }
    }
    for (k, entry) in tau.iter_mut().enumerate() {
        *entry = factor_one(a, k, n, scratch);
    }
}

fn form_panel<T: LapackComplex>(
    a: MatrixRef<'_, T>,
    start: usize,
    tau: &[T],
    panel: &mut MatrixMut<'_, T>,
    weight: &mut MatrixMut<'_, T>,
    scratch: &mut Scratch<T>,
) {
    let rows = panel.rows();
    let v = &mut scratch.vector[..rows];
    for (j, &scalar) in tau.iter().enumerate() {
        v.fill(T::zero());
        if scalar != T::zero() {
            read_reflector(a, start + j, &mut v[j..]);
        }
        for (i, &x) in v.iter().enumerate() {
            panel[(i, j)] = x;
        }
        if j != 0 && scalar != T::zero() {
            let work = &mut scratch.work[..j];
            gemv(
                Transpose::ConjugateTranspose,
                T::one(),
                panel.as_ref().submatrix(0..rows, 0..j),
                v,
                T::zero(),
                work,
            )
            .expect("weight projection");
            gemv(
                Transpose::None,
                -T::one(),
                weight.as_ref().submatrix(0..rows, 0..j),
                work,
                T::one(),
                v,
            )
            .expect("weight recurrence");
        }
        for (i, &x) in v.iter().enumerate() {
            weight[(i, j)] = scalar * x;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Norm {
    current: f64,
    exact: f64,
}

fn column_norm<T: LapackComplex>(a: MatrixRef<'_, T>, start: usize, j: usize, v: &mut [T]) -> f64 {
    let v = &mut v[..a.rows() - start];
    for (i, x) in v.iter_mut().enumerate() {
        *x = a[(start + i, j)];
    }
    T::vector_norm(v).into()
}

fn abs_complex<T: LapackComplex>(x: T) -> f64 {
    x.real().into().hypot(x.imaginary().into())
}

fn factor_pivoted<T: LapackComplex>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    permutation: &mut [usize],
    scratch: &mut Scratch<T>,
    norms: &mut [Norm],
) {
    let (m, n) = a.shape();
    let depth = tau.len();
    let tolerance = T::Real::epsilon().into().sqrt();
    identity_permutation(permutation);
    for (j, norm) in norms.iter_mut().enumerate() {
        let value = column_norm(a.as_ref(), 0, j, &mut scratch.vector);
        *norm = Norm {
            current: value,
            exact: value,
        };
    }
    for (k, entry) in tau.iter_mut().enumerate() {
        let mut pivot = k;
        for j in k + 1..n {
            if norms[j].current > norms[pivot].current {
                pivot = j;
            }
        }
        if pivot != k {
            for i in 0..m {
                a.row_mut(i).swap(k, pivot);
            }
            norms.swap(k, pivot);
            permutation.swap(k, pivot);
        }
        *entry = factor_one(a, k, n, scratch);
        if k + 1 == depth {
            break;
        }
        for (j, norm) in norms.iter_mut().enumerate().skip(k + 1) {
            if norm.current == 0. {
                continue;
            }
            let removed = abs_complex(a[(k, j)]) / norm.current;
            let remainder = ((1. - removed) * (1. + removed)).max(0.);
            if remainder * (norm.current / norm.exact).powi(2) <= tolerance {
                let exact = column_norm(a.as_ref(), k + 1, j, &mut scratch.vector);
                *norm = Norm {
                    current: exact,
                    exact,
                };
            } else {
                norm.current *= remainder.sqrt();
            }
        }
    }
}

fn scale_for_solve<T: LapackComplex>(mut a: MatrixMut<'_, T>) -> T::Real {
    let largest = (0..a.rows())
        .flat_map(|i| a.row(i))
        .copied()
        .fold(T::Real::zero(), |largest, x| {
            maximum(largest, max_component(x))
        });
    let one = T::Real::one();
    let low = T::Real::minimum_normal().sqrt();
    let high = one / low;
    let scale = if largest > T::Real::zero() && largest < low {
        low / largest
    } else if largest.is_finite() && largest > high {
        high / largest
    } else {
        return one;
    };
    for i in 0..a.rows() {
        T::scale_vector_real(a.row_mut(i), scale);
    }
    scale
}

fn restore_upper<T: LapackComplex>(a: &mut MatrixMut<'_, T>, depth: usize, scale: T::Real) {
    let one = T::Real::one();
    if scale != one {
        for i in 0..depth {
            T::scale_vector_real(&mut a.row_mut(i)[i..], one / scale);
        }
    }
}

fn rescale_solution<T: LapackComplex>(
    b: &mut MatrixMut<'_, T>,
    rows: usize,
    a_scale: T::Real,
    b_scale: T::Real,
) {
    let one = T::Real::one();
    let same_direction = (a_scale > one && b_scale < one) || (a_scale < one && b_scale > one);
    for i in 0..b.rows() {
        let row = b.row_mut(i);
        if i >= rows {
            if b_scale != one {
                T::scale_vector_real(row, one / b_scale);
            }
        } else if same_direction {
            T::scale_vector_real(row, a_scale);
            T::scale_vector_real(row, one / b_scale);
        } else if a_scale != b_scale {
            T::scale_vector_real(row, a_scale / b_scale);
        }
    }
}

fn least_squares<T: LapackComplex>(
    direct: bool,
    conjugate_rhs: bool,
    qr: MatrixRef<'_, T>,
    tau: &[T],
    coefficient_scale: T::Real,
    mut b: MatrixMut<'_, T>,
    scratch: &mut Scratch<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let order = b.rows();
    let nrhs = b.cols();
    let k = tau.len();
    let r = qr.submatrix(0..k, 0..k);
    for i in 0..k {
        if r[(i, i)] == T::zero() {
            return Err(LapackError::RankDeficient { index: i });
        }
    }
    let (rhs_rows, result_rows) = if direct { (order, k) } else { (k, order) };
    // Aᵀ X = B is equivalent to Aᴴ conj(X) = conj(B).
    if conjugate_rhs {
        conjugate(&mut b, rhs_rows);
    }
    let b_scale = scale_for_solve(subview(&mut b, 0, 0, rhs_rows, nrhs));
    if direct {
        apply(
            Side::Left,
            Transpose::ConjugateTranspose,
            qr,
            tau,
            &mut b,
            scratch,
        );
    }
    let orientation = if direct {
        Transpose::None
    } else {
        Transpose::ConjugateTranspose
    };
    solve_triangle_with_workspace(
        r,
        orientation,
        Triangle::Upper,
        Diagonal::NonUnit,
        subview(&mut b, 0, 0, k, nrhs),
        gemm,
    )?;
    if !direct {
        fill_zero(subview(&mut b, k, 0, order - k, nrhs));
        apply(Side::Left, Transpose::None, qr, tau, &mut b, scratch);
    }
    rescale_solution(&mut b, result_rows, coefficient_scale, b_scale);
    if conjugate_rhs {
        conjugate(&mut b, order);
    }
    Ok(())
}

fn conjugate<T: MatrixScalar>(b: &mut MatrixMut<'_, T>, rows: usize) {
    for i in 0..rows {
        for value in b.row_mut(i) {
            *value = value.conj();
        }
    }
}

fn estimate_rank<T: LapackComplex>(
    qr: MatrixRef<'_, T>,
    rcond: f64,
    vectors: &mut [T],
    work: &mut [T],
) -> usize {
    let n = vectors.len() / 2;
    let exact_rank = (0..n).take_while(|&i| qr[(i, i)] != T::zero()).count();
    if exact_rank == 0 || rcond == 0. {
        return exact_rank;
    }
    let (small, large) = vectors.split_at_mut(n);
    small[0] = T::one();
    large[0] = T::one();
    let mut smin = abs_complex(qr[(0, 0)]);
    let mut smax = smin;
    for j in 1..exact_rank {
        for (i, value) in work[..j].iter_mut().enumerate() {
            *value = qr[(i, j)];
        }
        let diagonal = qr[(j, j)].real().into();
        let (next_min, min_s, min_c) = extend_estimate(
            smin,
            matrix_dot_adjoint(&small[..j], &work[..j]),
            diagonal,
            true,
        );
        let (next_max, max_s, max_c) = extend_estimate(
            smax,
            matrix_dot_adjoint(&large[..j], &work[..j]),
            diagonal,
            false,
        );
        if next_min == 0. || next_min / next_max < rcond {
            return j;
        }
        T::scale_vector(&mut small[..j], min_s);
        T::scale_vector(&mut large[..j], max_s);
        small[j] = min_c;
        large[j] = max_c;
        smin = next_min;
        smax = next_max;
    }
    exact_rank
}

fn extend_estimate<T: LapackComplex>(
    estimate: f64,
    projection: T,
    diagonal: f64,
    smallest: bool,
) -> (f64, T, T) {
    // Restrict the enlarged triangular block's adjoint to the previous
    // singular-vector estimate and the coordinate being appended.
    // For [[estimate, 0], [projection, diagonal]], diagonal is real.
    let (re, im): (f64, f64) = (projection.real().into(), projection.imaginary().into());
    let scale = estimate
        .abs()
        .max(re.abs())
        .max(im.abs())
        .max(diagonal.abs());
    let x = estimate / scale;
    let yr = re / scale;
    let yi = im / scale;
    let z = diagonal / scale;
    let a = x * x + yr * yr + yi * yi;
    let d = z * z;
    let (br, bi) = (yr * z, -yi * z);
    let gap = (a - d) * 0.5;
    let radius = gap.hypot(br.hypot(bi));
    let root = ((a + d) * 0.5 + radius).sqrt();
    let (sr, si, cr, ci) = if gap >= 0. {
        (gap + radius, 0., br, -bi)
    } else {
        (br, bi, radius - gap, 0.)
    };
    let norm = sr.hypot(si).hypot(cr.hypot(ci));
    let (s, c) = if norm == 0. {
        (T::one(), T::zero())
    } else {
        let pack = |re: f64, im: f64| {
            T::from_parts(T::Real::from_f64(re / norm), T::Real::from_f64(im / norm))
        };
        (pack(sr, si), pack(cr, ci))
    };
    if smallest {
        (estimate * (z.abs() / root), -c.conj(), s.conj())
    } else {
        (scale * root, s, c)
    }
}

fn minimum_norm<T: LapackComplex>(
    qr: MatrixRef<'_, T>,
    tau: &[T],
    coefficient_scale: T::Real,
    b: &mut MatrixMut<'_, T>,
    swaps: &mut [usize],
    scratch: &mut Scratch<T>,
) -> Result<(), LapackError> {
    let (m, n) = qr.shape();
    let rank = tau.len();
    let nrhs = b.cols();
    let adjoint = Transpose::ConjugateTranspose;
    let complete = if rank < n {
        // H is the independent row block of R. Hᴴ = Z U gives
        // the minimum-norm solution Z [U⁻ᴴ c; 0] of H x = c.
        let mut z = matrix_workspace(n, rank)?;
        let mut scalars = workspace(rank)?;
        let mut factors = MatrixMut::new(&mut z, n, rank).expect("allocated row-space factor");
        for i in 0..n {
            for (j, x) in factors
                .row_mut(i)
                .iter_mut()
                .enumerate()
                .take((i + 1).min(rank))
            {
                *x = qr[(j, i)].conj();
            }
        }
        factor(&mut factors, &mut scalars, scratch);
        Some((z, scalars))
    } else {
        None
    };
    let b_scale = scale_for_solve(subview(b, 0, 0, m, nrhs));
    apply(
        Side::Left,
        adjoint,
        qr,
        tau,
        &mut subview(b, 0, 0, m, nrhs),
        scratch,
    );
    if let Some((z, scalars)) = complete {
        let factors = MatrixRef::new(&z, n, rank).expect("allocated row-space factor");
        solve_triangle(
            factors.submatrix(0..rank, 0..rank),
            adjoint,
            Triangle::Upper,
            Diagonal::NonUnit,
            subview(b, 0, 0, rank, nrhs),
        )?;
        fill_zero(subview(b, rank, 0, n - rank, nrhs));
        apply(
            Side::Left,
            Transpose::None,
            factors,
            &scalars,
            &mut subview(b, 0, 0, n, nrhs),
            scratch,
        );
    } else {
        solve_triangle(
            qr.submatrix(0..rank, 0..rank),
            Transpose::None,
            Triangle::Upper,
            Diagonal::NonUnit,
            subview(b, 0, 0, rank, nrhs),
        )?;
    }
    for i in 0..n {
        while swaps[i] != i {
            let destination = swaps[i];
            swap_rows(b, i, destination);
            swaps.swap(i, destination);
        }
    }
    rescale_solution(b, n, coefficient_scale, b_scale);
    Ok(())
}
