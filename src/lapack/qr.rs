//! Real Householder QR and least squares.

mod pivoted;

pub use pivoted::{gelsy, geqp3};

use super::qr_views::{fill_zero, form_q, read_reflector, subview};
use super::{
    filled_workspace, gemm_or_default, resize_workspace, solve_triangle,
    solve_triangle_with_workspace, LapackError, LapackReal, QrWork, ReflectorWork,
};
use crate::{
    level2::{gemv, ger},
    level3::trmm,
    matrix::{four_row_dot, matrix_dot},
    Diagonal, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};

/// Factors A in place as `Q × R`. A stores R on and above the diagonal
/// and the Householder vector tails below it. Provide exactly
/// `min(A.rows(), A.cols())` entries in `tau` for the scalar factors.
pub fn geqrf<T: LapackReal>(a: MatrixMut<'_, T>, tau: &mut [T]) -> Result<(), LapackError> {
    geqrf_with_workspace(a, tau, &mut QrWork::default(), None)
}

pub(crate) fn geqrf_with_workspace<T: LapackReal>(
    mut a: MatrixMut<'_, T>,
    tau: &mut [T],
    scratch: &mut QrWork<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    if tau.len() != a.rows().min(a.cols()) {
        return Err(LapackError::ShapeMismatch);
    }
    if tau.is_empty() {
        return Ok(());
    }
    scratch.reflector.prepare(a.rows(), a.cols())?;
    factor_with_workspace(
        &mut a,
        tau,
        &mut scratch.reflector.vector,
        &mut scratch.reflector.work,
        &mut scratch.panels,
        gemm,
    );
    Ok(())
}

/// Replaces A with the first `A.cols()` columns of Q. Its first
/// `tau.len()` columns must store reflectors from [`geqrf`].
/// The shape must satisfy `tau.len() ≤ A.cols() ≤ A.rows()`.
pub fn orgqr<T: LapackReal>(a: MatrixMut<'_, T>, tau: &[T]) -> Result<(), LapackError> {
    form_q_with_workspace(a, tau, &mut QrWork::default())
}

pub(crate) fn form_q_with_workspace<T: LapackReal>(
    a: MatrixMut<'_, T>,
    tau: &[T],
    scratch: &mut QrWork<T>,
) -> Result<(), LapackError> {
    form_q(a, tau, &mut scratch.reflector, apply_one, T::scale_vector)
}

/// Applies Q or its transpose to C from the left or right using reflectors
/// from [`geqrf`]. To apply only a prefix, pass the corresponding prefix of
/// tau. For real inputs conjugate transpose is equivalent to transpose.
pub fn ormqr<T: LapackReal>(
    side: Side,
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    c: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    apply_q_with_workspace(side, op, factors, tau, c, &mut QrWork::default())
}

pub(crate) fn apply_q_with_workspace<T: LapackReal>(
    side: Side,
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    mut c: MatrixMut<'_, T>,
    scratch: &mut QrWork<T>,
) -> Result<(), LapackError> {
    let (order, other) = match side {
        Side::Left => c.shape(),
        Side::Right => (c.cols(), c.rows()),
    };
    if factors.rows() != order || tau.len() > order.min(factors.cols()) {
        return Err(LapackError::ShapeMismatch);
    }
    if tau.is_empty() || other == 0 {
        return Ok(());
    }
    scratch.reflector.prepare(order, other)?;
    let ReflectorWork { vector, work } = &mut scratch.reflector;
    if side != Side::Left
        || !apply_left_optimized(
            op,
            factors,
            tau,
            &mut c,
            vector,
            work,
            &mut scratch.panels,
            None,
        )
    {
        apply(side, op, factors, tau, &mut c, vector, work);
    }
    Ok(())
}

/// Solves `op(A) × X ≈ B` for full-rank real A. For an underdetermined
/// system it returns the minimum-norm solution.
///
/// B has exactly `max(m, n)` rows. Supply the right-hand side in its first
/// `op(A).rows()` rows. On success the first `op(A).cols()` rows contain X.
/// For an overdetermined problem, the remaining rows hold transformed
/// residuals whose column norms equal those of the original residuals.
///
/// A is overwritten with QR factors for tall matrices or transposed QR
/// factors (LQ storage) for wide matrices. An exact zero diagonal in the
/// triangular factor returns [`LapackError::RankDeficient`] and preserves B.
/// This routine does not estimate numerical rank.
pub fn gels<T: LapackReal>(
    op: Transpose,
    a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    gels_with_workspace(op, a, b, &mut QrWork::default(), None)
}

pub(crate) fn gels_with_workspace<T: LapackReal>(
    op: Transpose,
    mut a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
    scratch: &mut QrWork<T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    let depth = m.min(n);
    let order = m.max(n);
    let nrhs = b.cols();
    if b.rows() != order {
        return Err(LapackError::ShapeMismatch);
    }
    if depth == 0 || nrhs == 0 {
        fill_zero(b);
        return Ok(());
    }
    resize_workspace(&mut scratch.tau, depth, T::zero())?;
    scratch.reflector.prepare(order, depth.max(nrhs))?;
    let tau = &mut scratch.tau;
    let ReflectorWork { vector: v, work } = &mut scratch.reflector;
    let tall = m >= n;
    let direct = tall == (op == Transpose::None);

    if tall {
        let scale = scale_for_solve(a.reborrow());
        factor_with_workspace(
            &mut a,
            tau,
            v,
            work,
            &mut scratch.panels,
            gemm.as_deref_mut(),
        );
        let result = least_squares(
            direct,
            a.as_ref(),
            tau,
            scale,
            b,
            v,
            work,
            &mut scratch.panels,
            gemm,
        );
        restore_r(&mut a, depth, scale);
        result
    } else {
        let count = m.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)?;
        resize_workspace(&mut scratch.transposed, count, T::zero())?;
        let mut qr = MatrixMut::new(&mut scratch.transposed, n, m)
            .expect("transpose storage has been allocated");
        for i in 0..n {
            for (j, value) in qr.row_mut(i).iter_mut().enumerate() {
                *value = a[(j, i)];
            }
        }
        let scale = scale_for_solve(qr.reborrow());
        factor_with_workspace(
            &mut qr,
            tau,
            v,
            work,
            &mut scratch.panels,
            gemm.as_deref_mut(),
        );
        let result = least_squares(
            direct,
            qr.as_ref(),
            tau,
            scale,
            b,
            v,
            work,
            &mut scratch.panels,
            gemm,
        );
        restore_r(&mut qr, depth, scale);
        for i in 0..n {
            for (j, &value) in qr.row(i).iter().enumerate() {
                a[(j, i)] = value;
            }
        }
        result
    }
}

fn least_squares<T: LapackReal>(
    direct: bool,
    qr: MatrixRef<'_, T>,
    tau: &[T],
    coefficient_scale: T,
    mut b: MatrixMut<'_, T>,
    v: &mut [T],
    work: &mut [T],
    panels: &mut [Vec<T>; 3],
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let k = tau.len();
    let nrhs = b.cols();
    let (rhs_rows, result_rows) = if direct { (b.rows(), k) } else { (k, b.rows()) };
    let r = qr.submatrix(0..k, 0..k);
    for index in 0..k {
        if r[(index, index)] == T::zero() {
            return Err(LapackError::RankDeficient { index });
        }
    }
    let rhs_scale = scale_for_solve(subview(&mut b, 0, 0, rhs_rows, nrhs));
    if direct {
        if !apply_left_optimized(
            Transpose::Transpose,
            qr,
            tau,
            &mut b,
            v,
            work,
            panels,
            gemm.as_deref_mut(),
        ) {
            apply(Side::Left, Transpose::Transpose, qr, tau, &mut b, v, work);
        }
        solve_triangle_with_workspace(
            r,
            Transpose::None,
            Triangle::Upper,
            Diagonal::NonUnit,
            subview(&mut b, 0, 0, k, nrhs),
            gemm.as_deref_mut(),
        )?;
    } else {
        solve_triangle_with_workspace(
            r,
            Transpose::Transpose,
            Triangle::Upper,
            Diagonal::NonUnit,
            subview(&mut b, 0, 0, k, nrhs),
            gemm.as_deref_mut(),
        )?;
        for i in k..b.rows() {
            b.row_mut(i).fill(T::zero());
        }
        if !apply_left_optimized(Transpose::None, qr, tau, &mut b, v, work, panels, gemm) {
            apply(Side::Left, Transpose::None, qr, tau, &mut b, v, work);
        }
    }
    rescale_solution(&mut b, result_rows, coefficient_scale, rhs_scale);
    Ok(())
}

fn rescale_solution<T: LapackReal>(
    b: &mut MatrixMut<'_, T>,
    result_rows: usize,
    coefficient_scale: T,
    rhs_scale: T,
) {
    for i in 0..b.rows() {
        let row = b.row_mut(i);
        if i < result_rows {
            if (coefficient_scale > T::one() && rhs_scale < T::one())
                || (coefficient_scale < T::one() && rhs_scale > T::one())
            {
                T::scale_vector(row, coefficient_scale);
                T::scale_vector(row, T::one() / rhs_scale);
            } else if coefficient_scale != rhs_scale {
                T::scale_vector(row, coefficient_scale / rhs_scale);
            }
        } else if rhs_scale != T::one() {
            T::scale_vector(row, T::one() / rhs_scale);
        }
    }
}

fn scale_for_solve<T: LapackReal>(mut a: MatrixMut<'_, T>) -> T {
    let largest = max_abs((0..a.rows()).flat_map(|i| a.row(i)));
    let low = T::minimum_normal().sqrt();
    let high = T::one() / low;
    let scale = if largest > T::zero() && largest < low {
        low / largest
    } else if largest.is_finite() && largest > high {
        high / largest
    } else {
        return T::one();
    };
    for i in 0..a.rows() {
        T::scale_vector(a.row_mut(i), scale);
    }
    scale
}

fn restore_r<T: LapackReal>(a: &mut MatrixMut<'_, T>, depth: usize, scale: T) {
    if scale != T::one() {
        let inverse = T::one() / scale;
        for i in 0..depth {
            T::scale_vector(&mut a.row_mut(i)[i..], inverse);
        }
    }
}

fn workspace<T: LapackReal>(len: usize) -> Result<Vec<T>, LapackError> {
    filled_workspace(len, T::zero())
}

fn max_abs<'a, T: LapackReal + 'a>(values: impl IntoIterator<Item = &'a T>) -> T {
    let mut largest = T::zero();
    for &entry in values {
        let value = entry.abs();
        if value > largest {
            largest = value;
        }
    }
    largest
}

fn make_reflector<T: LapackReal>(v: &mut [T]) -> (T, T) {
    let (alpha, tail) = v.split_first_mut().expect("reflector has a leading entry");
    let tail_squared = matrix_dot(tail, tail);
    let length_squared = *alpha * *alpha + tail_squared;
    if tail_squared >= T::minimum_normal() && length_squared.is_finite() {
        // The normal squared norm guarantees a representable reciprocal.
        // Choose beta with the opposite sign to avoid cancellation.
        let length = length_squared.sqrt();
        let beta = if *alpha < T::zero() { length } else { -length };
        let tau = T::one() - *alpha / beta;
        T::scale_vector(tail, T::one() / (*alpha - beta));
        *alpha = T::one();
        return (beta, tau);
    }
    let largest = max_abs(tail.iter());
    if largest == T::zero() && tail.iter().all(|&x| x == T::zero()) {
        return (*alpha, T::zero());
    }
    let magnitude = if alpha.abs() > largest {
        alpha.abs()
    } else {
        largest
    };
    // Normalize before computing beta and v. This avoids both overflowing
    // alpha - beta and taking the reciprocal of a subnormal denominator.
    let leading = *alpha / magnitude;
    let reciprocal = T::one() / magnitude;
    if magnitude.is_finite() && reciprocal.is_finite() && reciprocal >= T::minimum_normal() {
        T::scale_vector(tail, reciprocal);
    } else {
        for entry in tail.iter_mut() {
            *entry = *entry / magnitude;
        }
    }
    let norm = T::vector_norm(tail);
    let length = (leading * leading + norm * norm).sqrt();
    let beta = if leading < T::zero() { length } else { -length };
    let tau = T::one() - leading / beta;
    T::scale_vector(tail, T::one() / (leading - beta));
    *alpha = T::one();
    (magnitude * beta, tau)
}

fn factor<T: LapackReal>(a: &mut MatrixMut<'_, T>, tau: &mut [T], v: &mut [T], work: &mut [T]) {
    factor_with_workspace(a, tau, v, work, &mut Default::default(), None);
}

fn factor_with_workspace<T: LapackReal>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    v: &mut [T],
    work: &mut [T],
    panels: &mut [Vec<T>; 3],
    gemm: Option<&mut GemmWorkspace>,
) {
    const BLOCK: usize = 64;
    let (m, n) = a.shape();
    if m >= 64 && (8..=32).contains(&n) {
        if let Some(mut columns) = pack_columns(a, &mut panels[0]) {
            for (k, scalar) in tau.iter_mut().enumerate() {
                *scalar = factor_column(&mut columns, k, v);
            }
            unpack_columns(a, columns.as_ref());
            return;
        }
    }
    // On the M4, FP32 tall panels are faster with rank-one updates.
    let fp32_tall = std::mem::size_of::<T>() == 4 && m > n;
    if fp32_tall || tau.len() < 2 * BLOCK || (n < 3 * BLOCK && m / 2 < n) {
        factor_panel(a, tau, 0, n, v, work);
        return;
    }
    let mut fallback = None;
    let gemm = gemm_or_default(gemm, &mut fallback);
    let fp64 = std::mem::size_of::<T>() == std::mem::size_of::<f64>();
    let native = gemm.prefers_wide_f64_panels();
    #[cfg(feature = "threading")]
    let transpose_projection = fp64 && (!native || gemm.uses_x86()) && gemm.num_threads().get() > 1;
    #[cfg(not(feature = "threading"))]
    let transpose_projection = false;
    let order = m.min(n);
    let compact_portable =
        transpose_projection && (1024..3072).contains(&order) && crate::backend::portable::NEON;
    let tall_x86 = m / 4 >= n && gemm.uses_x86();
    if fp64 && (tall_x86 || (order >= 1024 && (native || compact_portable))) {
        let factored = if transpose_projection {
            factor_compact_blocks::<T, true>(a, tau, v, work, panels, gemm)
        } else {
            factor_compact_blocks::<T, false>(a, tau, v, work, panels, gemm)
        };
        if factored {
            return;
        }
    }
    let [vectors, weights, product] = panels;
    let sizes = (m.checked_mul(BLOCK), n.checked_mul(BLOCK));
    let Some((vectors_len, product_len)) = sizes.0.zip(sizes.1) else {
        factor_panel(a, tau, 0, n, v, work);
        return;
    };
    if resize_workspace(vectors, vectors_len, T::zero()).is_err()
        || resize_workspace(weights, vectors_len, T::zero()).is_err()
        || resize_workspace(product, product_len, T::zero()).is_err()
    {
        factor_panel(a, tau, 0, n, v, work);
        return;
    }
    for start in (0..tau.len()).step_by(BLOCK) {
        let end = start + BLOCK;
        if end >= tau.len() || n - end < BLOCK {
            factor_panel(a, &mut tau[start..], start, n, v, work);
            break;
        }
        let scalars = &mut tau[start..end];
        factor_panel(a, scalars, start, end, v, work);
        let rows = m - start;
        let cols = n - end;
        let mut panel = MatrixMut::new(vectors, rows, BLOCK).expect("allocated QR panel");
        let mut transform = MatrixMut::new(weights, rows, BLOCK).expect("allocated QR transform");
        form_block(
            a.as_ref(),
            start,
            scalars,
            &mut panel,
            &mut transform,
            v,
            work,
        );
        // The forward product of reflectors is I - W Vᵀ. Factorizing
        // applies its transpose, so the trailing update is C - V(Wᵀ C).
        let trailing = subview(a, start, end, rows, cols);
        // A transposed projection lets portable GEMM distribute the trailing
        // columns among workers even though the reflector panel is narrow.
        let (left, right, mut product, product_op) = if transpose_projection {
            (
                trailing.as_ref(),
                transform.as_ref(),
                MatrixMut::new(product, cols, BLOCK).expect("allocated QR product"),
                Transpose::Transpose,
            )
        } else {
            (
                transform.as_ref(),
                trailing.as_ref(),
                MatrixMut::new(product, BLOCK, cols).expect("allocated QR product"),
                Transpose::None,
            )
        };
        super::report_gemm_backend(
            gemm.mul_mat_into_with(
                left,
                right,
                product.reborrow(),
                GemmOptions {
                    op_a: Transpose::Transpose,
                    ..Default::default()
                },
            )
            .expect("QR block projection shapes agree"),
        );
        super::report_gemm_backend(
            gemm.mul_mat_into_with(
                panel.as_ref(),
                product.as_ref(),
                trailing,
                GemmOptions {
                    alpha: -T::one(),
                    beta: T::one(),
                    op_b: product_op,
                    ..Default::default()
                },
            )
            .expect("QR block update shapes agree"),
        );
    }
}

fn factor_compact_blocks<T: LapackReal, const TRANSPOSE_PROJECTION: bool>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    v: &mut [T],
    work: &mut [T],
    panels: &mut [Vec<T>; 3],
    gemm: &mut GemmWorkspace,
) -> bool {
    let (m, n) = a.shape();
    // Tall x86 panels benefit from contiguous reflector columns and a
    // narrower block to reduce bandwidth spent on rank-one updates.
    let tall_x86 = m / 4 >= n && gemm.uses_x86();
    let block = if tall_x86 {
        32
    } else if m.min(n) >= 3072 && !(TRANSPOSE_PROJECTION && gemm.uses_x86()) {
        128
    } else {
        64
    };
    // With the transposed projection, give the row scheduler enough of
    // the trailing columns to distribute the work across the pool.
    let trailing_cols = if TRANSPOSE_PROJECTION && gemm.uses_x86() {
        1536
    } else if TRANSPOSE_PROJECTION {
        768
    } else {
        384
    };
    let [vectors, transform, products] = panels;
    let scratch_cols = n.min(trailing_cols + block - 1);
    let Some((vectors_len, products_len)) = m
        .checked_mul(block)
        .zip(scratch_cols.checked_mul(2 * block))
    else {
        return false;
    };
    if resize_workspace(vectors, vectors_len, T::zero()).is_err()
        || resize_workspace(transform, block * block, T::zero()).is_err()
        || resize_workspace(products, products_len, T::zero()).is_err()
    {
        return false;
    }

    for start in (0..tau.len()).step_by(block) {
        let end = (start + block).min(tau.len());
        if !tall_x86 && (end == tau.len() || n - end < block) {
            factor_panel(a, &mut tau[start..], start, n, v, work);
            break;
        }
        let (rows, cols) = (m - start, n - end);
        let scalars = &mut tau[start..end];
        let mut input = subview(a, start, start, rows, end - start);
        let mut panel = pack_columns(&input, vectors).expect("allocated packed QR panel");
        for (j, scalar) in scalars.iter_mut().enumerate() {
            *scalar = factor_column(&mut panel, j, v);
        }
        unpack_columns(&mut input, panel.as_ref());
        if cols == 0 {
            break;
        }
        // Reuse the packed columns as Vᵀ after writing back the factors.
        for (j, &scalar) in scalars.iter().enumerate() {
            let column = panel.row_mut(j);
            if scalar == T::zero() {
                column.fill(T::zero());
            } else {
                column[..j].fill(T::zero());
                column[j] = T::one();
            }
        }

        let panel = panel.as_ref();
        let mut gram = MatrixMut::new(products, block, block).expect("allocated QR Gram matrix");
        super::report_gemm_backend(
            gemm.mul_mat_into_with(
                panel,
                panel,
                gram.reborrow(),
                GemmOptions {
                    op_b: Transpose::Transpose,
                    ..Default::default()
                },
            )
            .expect("QR block Gram shapes agree"),
        );
        let mut transform =
            MatrixMut::new(transform, block, block).expect("allocated QR transform");
        form_triangular_transform(gram.as_ref(), scalars, &mut transform, work);

        // Project and update the same trailing columns while they remain in
        // cache. Merge a short final batch so it can use the native kernel.
        let mut column = 0;
        while column < cols {
            let remaining = cols - column;
            let width = if remaining >= trailing_cols + block {
                trailing_cols
            } else {
                remaining
            };
            let trailing = subview(a, start, end + column, rows, width);
            let (projected, transformed) = products.split_at_mut(block * width);
            let (product_rows, product_cols) = if TRANSPOSE_PROJECTION {
                (width, block)
            } else {
                (block, width)
            };
            let mut projected = MatrixMut::new(projected, product_rows, product_cols).unwrap();
            let mut transformed = MatrixMut::new(transformed, product_rows, product_cols).unwrap();

            // Apply C ← C − V(Tᵀ(VᵀC)). For a row-partitioned worker pool,
            // store the projection as CᵀV so its row jobs split the
            // trailing columns. The transform then multiplies on the right.
            let (left, right, projection_op) = if TRANSPOSE_PROJECTION {
                (trailing.as_ref(), panel, Transpose::Transpose)
            } else {
                (panel, trailing.as_ref(), Transpose::None)
            };
            super::report_gemm_backend(
                gemm.mul_mat_into_with(
                    left,
                    right,
                    projected.reborrow(),
                    GemmOptions {
                        op_a: projection_op,
                        op_b: projection_op,
                        ..Default::default()
                    },
                )
                .expect("QR block projection shapes agree"),
            );
            let (left, right, transform_op) = if TRANSPOSE_PROJECTION {
                (projected.as_ref(), transform.as_ref(), Transpose::None)
            } else {
                (transform.as_ref(), projected.as_ref(), Transpose::Transpose)
            };
            super::report_gemm_backend(
                gemm.mul_mat_into_with(
                    left,
                    right,
                    transformed.reborrow(),
                    GemmOptions {
                        op_a: transform_op,
                        ..Default::default()
                    },
                )
                .expect("QR block transform shapes agree"),
            );
            super::report_gemm_backend(
                gemm.mul_mat_into_with(
                    panel,
                    transformed.as_ref(),
                    trailing,
                    GemmOptions {
                        alpha: -T::one(),
                        beta: T::one(),
                        op_a: Transpose::Transpose,
                        op_b: projection_op,
                        ..Default::default()
                    },
                )
                .expect("QR block update shapes agree"),
            );
            column += width;
        }
    }
    true
}

fn form_triangular_transform<T: LapackReal>(
    gram: MatrixRef<'_, T>,
    tau: &[T],
    transform: &mut MatrixMut<'_, T>,
    work: &mut [T],
) {
    // The product of the reflectors is I − V T Vᵀ. Form each column of T
    // using the already-computed triangular part and the Gram matrix.
    for (j, &scalar) in tau.iter().enumerate() {
        transform.row_mut(j)[..j].fill(T::zero());
        transform[(j, j)] = scalar;
        for i in 0..j {
            work[i] = -scalar * gram[(i, j)];
        }
        for i in 0..j {
            transform[(i, j)] = matrix_dot(&transform.row(i)[i..j], &work[i..j]);
        }
    }
}

fn block_workspace<T: LapackReal>(rows: usize, cols: usize) -> Result<Vec<T>, LapackError> {
    workspace(
        rows.checked_mul(cols)
            .ok_or(LapackError::WorkspaceAllocation)?,
    )
}

fn form_block<T: LapackReal>(
    factors: MatrixRef<'_, T>,
    start: usize,
    tau: &[T],
    panel: &mut MatrixMut<'_, T>,
    transform: &mut MatrixMut<'_, T>,
    v: &mut [T],
    work: &mut [T],
) {
    let rows = panel.rows();
    let v = &mut v[..rows];
    for (j, &t) in tau.iter().enumerate() {
        v.fill(T::zero());
        if t != T::zero() {
            read_reflector(factors, start + j, &mut v[j..]);
        }
        for (i, &value) in v.iter().enumerate() {
            panel[(i, j)] = value;
        }
        if t != T::zero() && j != 0 {
            gemv(
                Transpose::Transpose,
                T::one(),
                panel.as_ref().submatrix(0..rows, 0..j),
                v,
                T::zero(),
                &mut work[..j],
            )
            .expect("QR panel projection shapes agree");
            gemv(
                Transpose::None,
                -T::one(),
                transform.as_ref().submatrix(0..rows, 0..j),
                &work[..j],
                T::one(),
                v,
            )
            .expect("QR panel recursion shapes agree");
        }
        for (i, &value) in v.iter().enumerate() {
            transform[(i, j)] = t * value;
        }
    }
}

fn factor_panel<T: LapackReal>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    start: usize,
    end: usize,
    v: &mut [T],
    work: &mut [T],
) {
    for (offset, t) in tau.iter_mut().enumerate() {
        *t = factor_step(a, start + offset, end, v, work);
    }
}

fn factor_step<T: LapackReal>(
    a: &mut MatrixMut<'_, T>,
    k: usize,
    end: usize,
    v: &mut [T],
    work: &mut [T],
) -> T {
    let rows = a.rows() - k;
    let active = &mut v[..rows];
    for (i, entry) in active.iter_mut().enumerate() {
        *entry = a[(k + i, k)];
    }
    let (beta, scalar) = make_reflector(active);
    a[(k, k)] = beta;
    for (i, &entry) in active.iter().enumerate().skip(1) {
        a[(k + i, k)] = entry;
    }
    apply_one(
        Side::Left,
        active,
        scalar,
        subview(a, k, k + 1, rows, end - k - 1),
        work,
    );
    scalar
}

fn pack_columns<'a, T: LapackReal>(
    a: &MatrixMut<'_, T>,
    storage: &'a mut Vec<T>,
) -> Option<MatrixMut<'a, T>> {
    let (m, n) = a.shape();
    resize_workspace(storage, m.checked_mul(n)?, T::zero()).ok()?;
    let mut columns = MatrixMut::new(storage, n, m).expect("allocated packed columns");
    for i in 0..m {
        for (j, &value) in a.row(i).iter().enumerate() {
            columns[(j, i)] = value;
        }
    }
    Some(columns)
}

fn unpack_columns<T: LapackReal>(a: &mut MatrixMut<'_, T>, columns: MatrixRef<'_, T>) {
    for i in 0..a.rows() {
        for (j, value) in a.row_mut(i).iter_mut().enumerate() {
            *value = columns[(j, i)];
        }
    }
}

#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub(super) fn reflector_cpu() -> Option<crate::backend::x86::Cpu> {
    #[cfg(feature = "openblas-bench")]
    if super::benchmark::force_portable() {
        return None;
    }
    let cpu = crate::backend::x86::detect()?;
    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
    Some(cpu)
}

fn factor_column<T: LapackReal>(columns: &mut MatrixMut<'_, T>, k: usize, scratch: &mut [T]) -> T {
    let (mut leading, mut trailing) = columns.split_rows(k + 1);
    let reflector = &mut leading.row_mut(k)[k..];
    let (beta, scalar) = make_reflector(reflector);
    if scalar != T::zero() {
        let scaled = &mut scratch[..reflector.len()];
        for (value, &v) in scaled.iter_mut().zip(reflector.iter()) {
            *value = scalar * v;
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        // For long columns the four-row kernel reuses each reflector load
        // across four projections and reduces memory traffic.
        if (128..=2048).contains(&reflector.len()) && trailing.rows() > 0 {
            let rows = trailing.rows();
            let columns = subview(&mut trailing, 0, k, rows, scaled.len());
            if T::try_update_qr_columns(reflector, scaled, columns) {
                reflector[0] = beta;
                return scalar;
            }
        }
        let width = trailing.rows() / 4 * 4;
        for first in (0..width).step_by(4) {
            let rows = std::array::from_fn(|i| &trailing.row(first + i)[k..]);
            let projected = four_row_dot(rows, reflector)
                .unwrap_or_else(|| rows.map(|row| matrix_dot(reflector, row)));
            for (i, projection) in projected.into_iter().enumerate() {
                let target = &mut trailing.row_mut(first + i)[k..];
                for (value, &v) in target.iter_mut().zip(scaled.iter()) {
                    *value = *value - v * projection;
                }
            }
        }
        for j in width..trailing.rows() {
            let target = &mut trailing.row_mut(j)[k..];
            let projection = matrix_dot(reflector, target);
            for (value, &v) in target.iter_mut().zip(scaled.iter()) {
                *value = *value - v * projection;
            }
        }
    }
    reflector[0] = beta;
    scalar
}

// Keep each right-hand side contiguous across successive reflectors.
// Complete all fallible allocations before modifying the caller's matrix.
fn apply_narrow<T: LapackReal>(
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    c: &mut MatrixMut<'_, T>,
    _scratch: &mut [T],
    panels: &mut [Vec<T>; 3],
) -> bool {
    let (m, n) = c.shape();
    let [packed, reflectors, _] = panels;
    let Some(mut columns) = pack_columns(c, packed) else {
        return false;
    };
    const WIDTH: usize = 4;
    let Some(size) = m.checked_mul(WIDTH) else {
        return false;
    };
    if resize_workspace(reflectors, size, T::zero()).is_err() {
        return false;
    }
    let forward = op != Transpose::None;
    let count = tau.len().div_ceil(WIDTH);
    for block in 0..count {
        let start = WIDTH * if forward { block } else { count - 1 - block };
        let width = WIDTH.min(tau.len() - start);
        // Read adjacent reflector tails together, especially when the
        // factor stride would otherwise revisit the same cache sets.
        if width == WIDTH {
            let (a, rest) = reflectors.split_at_mut(m);
            let (b, rest) = rest.split_at_mut(m);
            let (third, fourth) = rest.split_at_mut(m);
            for i in start + 1..m {
                let row = &factors.row(i)[start..start + WIDTH];
                a[i] = row[0];
                b[i] = row[1];
                third[i] = row[2];
                fourth[i] = row[3];
            }
        } else {
            for j in 0..width {
                let k = start + j;
                read_reflector(factors, k, &mut reflectors[j * m + k..(j + 1) * m]);
            }
        }
        for index in 0..width {
            let j = if forward { index } else { width - 1 - index };
            let k = start + j;
            if tau[k] == T::zero() {
                continue;
            }
            let active = &mut reflectors[j * m + k..(j + 1) * m];
            active[0] = T::one();
            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            {
                let scaled = &mut _scratch[..m - k];
                for (dst, &x) in scaled.iter_mut().zip(active.iter()) {
                    *dst = tau[k] * x;
                }
                if T::try_update_qr_columns(active, scaled, subview(&mut columns, 0, k, n, m - k)) {
                    continue;
                }
            }
            for j in 0..n {
                let column = &mut columns.row_mut(j)[k..];
                let scale = -tau[k] * matrix_dot(active, column);
                T::add_scaled_row(scale, active, column);
            }
        }
    }
    unpack_columns(c, columns.as_ref());
    true
}

fn apply_left_optimized<T: LapackReal>(
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    c: &mut MatrixMut<'_, T>,
    v: &mut [T],
    work: &mut [T],
    panels: &mut [Vec<T>; 3],
    gemm: Option<&mut GemmWorkspace>,
) -> bool {
    let (m, n) = c.shape();
    if n < 32 {
        return n > 0
            && m >= 128
            && tau.len() >= 32
            && apply_narrow(op, factors, tau, c, v, panels);
    }
    if m < 256 || tau.len() < 64 {
        return false;
    }
    let block = 32;
    if work.len() < block {
        return false;
    }
    let [vectors, weights, product] = panels;
    let Some((vector_len, product_len)) = m.checked_mul(block).zip(n.checked_mul(block)) else {
        return false;
    };
    if resize_workspace(vectors, vector_len, T::zero()).is_err()
        || resize_workspace(weights, block * block, T::zero()).is_err()
        || resize_workspace(product, product_len, T::zero()).is_err()
    {
        return false;
    }
    let mut fallback = None;
    let gemm = gemm_or_default(gemm, &mut fallback);
    let transposed = op != Transpose::None;
    let blocks = tau.len().div_ceil(block);
    for index in 0..blocks {
        let start = (if transposed {
            index
        } else {
            blocks - 1 - index
        }) * block;
        let tail = &tau[start..(start + block).min(tau.len())];
        let height = m - start;
        let width = tail.len();
        let mut panel = MatrixMut::new(&mut vectors[..height * width], width, height).unwrap();
        let mut transform = MatrixMut::new(&mut weights[..width * width], width, width).unwrap();
        for (j, &tau) in tail.iter().enumerate() {
            let row = panel.row_mut(j);
            row[..j].fill(T::zero());
            if tau == T::zero() {
                row[j..].fill(T::zero());
            } else {
                read_reflector(factors, start + j, &mut row[j..]);
            }
            transform[(j, j)] = tau;
            for i in 0..j {
                work[i] = -tau * matrix_dot(&panel.row(i)[j..], &panel.row(j)[j..]);
            }
            for i in 0..j {
                transform[(i, j)] = matrix_dot(&transform.row(i)[i..j], &work[i..j]);
            }
        }
        // The forward product of these reflectors is I - V T Vᵀ.
        let output = subview(c, start, 0, height, n);
        let mut projection = MatrixMut::new(&mut product[..width * n], width, n).unwrap();
        super::report_gemm_backend(
            gemm.mul_mat_into(panel.as_ref(), output.as_ref(), projection.reborrow())
                .expect("QR block projection shapes agree"),
        );
        trmm(
            T::one(),
            transform.as_ref(),
            op,
            Side::Left,
            Triangle::Upper,
            Diagonal::NonUnit,
            projection.reborrow(),
        )
        .expect("QR block transform shapes agree");
        super::report_gemm_backend(
            gemm.mul_mat_into_with(
                panel.as_ref(),
                projection.as_ref(),
                output,
                GemmOptions {
                    alpha: -T::one(),
                    beta: T::one(),
                    op_a: Transpose::Transpose,
                    ..Default::default()
                },
            )
            .expect("QR block update shapes agree"),
        );
    }
    true
}

fn apply<T: LapackReal>(
    side: Side,
    op: Transpose,
    factors: MatrixRef<'_, T>,
    tau: &[T],
    c: &mut MatrixMut<'_, T>,
    v: &mut [T],
    work: &mut [T],
) {
    let (m, n) = c.shape();
    let forward = (side == Side::Left) != (op == Transpose::None);
    for index in 0..tau.len() {
        let k = if forward {
            index
        } else {
            tau.len() - 1 - index
        };
        if tau[k] == T::zero() {
            continue;
        }
        let active = &mut v[..factors.rows() - k];
        read_reflector(factors, k, active);
        let output = match side {
            Side::Left => subview(c, k, 0, m - k, n),
            Side::Right => subview(c, 0, k, m, n - k),
        };
        apply_one(side, active, tau[k], output, work);
    }
}

fn apply_one<T: LapackReal>(side: Side, v: &[T], t: T, mut c: MatrixMut<'_, T>, work: &mut [T]) {
    if t == T::zero() || c.rows() == 0 || c.cols() == 0 {
        return;
    }
    if side == Side::Left && c.cols() == 1 && c.row_stride() == 1 {
        let rows = c.rows();
        let target = &mut c.backing_slice_mut()[..rows];
        let projection = matrix_dot(v, target);
        for (value, &coefficient) in target.iter_mut().zip(v) {
            *value = *value - (t * coefficient) * projection;
        }
        return;
    }
    let (op, len) = match side {
        Side::Left => (Transpose::Transpose, c.cols()),
        Side::Right => (Transpose::None, c.rows()),
    };
    let work = &mut work[..len];
    gemv(op, T::one(), c.as_ref(), v, T::zero(), work).expect("reflector GEMV shapes agree");
    let (x, y) = match side {
        Side::Left => (v, &*work),
        Side::Right => (&*work, v),
    };
    ger(-t, x, y, c).expect("reflector GER shapes agree");
}

#[cfg(all(test, feature = "x86", target_arch = "x86_64"))]
#[test]
fn tall_least_squares_handles_padded_and_partial_compact_panels() {
    for n in [128, 129, 133] {
        let m = 4 * n + 3;
        let stride = n + 3;
        let mut a = vec![99.; m * stride];
        let mut b = vec![0.; m];
        for (i, row) in a.chunks_exact_mut(stride).enumerate() {
            for (j, value) in row[..n].iter_mut().enumerate() {
                *value = f64::from(i == j) + ((19 * i + 13 * j) % 17) as f64 / 256.;
                b[i] += *value * (j % 7) as f64;
            }
        }
        gels(
            Transpose::None,
            MatrixMut::with_stride(&mut a, m, n, stride).unwrap(),
            MatrixMut::new(&mut b, m, 1).unwrap(),
        )
        .unwrap();
        for (j, &x) in b[..n].iter().enumerate() {
            assert!((x - (j % 7) as f64).abs() < 1e-10);
        }
        assert!(a.chunks_exact(stride).all(|row| row[n..] == [99.; 3]));
    }
}
