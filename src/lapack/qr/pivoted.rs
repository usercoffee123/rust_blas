//! Column-pivoted QR and minimum-norm least squares.

use super::{
    apply, block_workspace, factor, factor_column, factor_step, fill_zero, pack_columns,
    rescale_solution, restore_r, scale_for_solve, solve_triangle, subview, unpack_columns,
    workspace, LapackError, LapackReal, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};
use crate::{
    lapack::{qr_views::identity_permutation, swap_rows},
    matrix::matrix_dot,
    Diagonal,
};

/// Factors `A × P = Q × R` with column pivoting. The compact factor
/// layout matches [`super::geqrf`]. On output, `permutation[j]` is the
/// original zero-based index of column j. All columns are eligible for
/// pivoting. Supply `n` permutation entries and `min(m, n)` tau entries.
pub fn geqp3<T: LapackReal>(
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
    let mut v = workspace(m)?;
    let mut work = workspace(n)?;
    let mut norms = block_workspace(2, n)?;
    pivot_factor(&mut a, tau, permutation, &mut v, &mut work, &mut norms);
    Ok(())
}

/// Computes the minimum-norm least-squares solution of `A × X ≈ B`
/// and returns the effective rank, which can be less than `min(m, n)`.
///
/// B must have `max(m, n)` rows. The input is in its first m rows and
/// the solution replaces its first n rows. On return A contains the
/// pivoted QR factors used to compute the solution, and `permutation`
/// contains the n original column indices in pivoted order.
///
/// `rcond` lies in `[0, 1]`. It bounds the estimated reciprocal condition
/// number of the leading triangular block used for the solve. A zero
/// threshold accepts every leading nonzero pivot. Rank near the cutoff
/// depends on rounding and on the incremental condition estimate.
pub fn gelsy<T: LapackReal>(
    mut a: MatrixMut<'_, T>,
    mut b: MatrixMut<'_, T>,
    permutation: &mut [usize],
    rcond: T,
) -> Result<usize, LapackError> {
    let (m, n) = a.shape();
    if b.rows() != m.max(n) || permutation.len() != n {
        return Err(LapackError::ShapeMismatch);
    }
    if !rcond.is_finite() || rcond < T::zero() || rcond > T::one() {
        return Err(LapackError::InvalidRcond);
    }
    let depth = m.min(n);
    if depth == 0 || b.cols() == 0 {
        identity_permutation(permutation);
        fill_zero(b);
        return Ok(0);
    }

    let mut tau = workspace(depth)?;
    let mut v = workspace(m.max(n))?;
    let mut work = workspace(n.max(b.cols()))?;
    let mut norms = block_workspace(2, n)?;
    let mut min_vector = workspace(depth)?;
    let mut max_vector = workspace(depth)?;
    let mut swaps = Vec::new();
    swaps
        .try_reserve_exact(n)
        .map_err(|_| LapackError::WorkspaceAllocation)?;

    let scale = scale_for_solve(a.reborrow());
    pivot_factor(&mut a, &mut tau, permutation, &mut v, &mut work, &mut norms);
    let rank = estimate_rank(
        a.as_ref(),
        rcond.into(),
        &mut min_vector,
        &mut max_vector,
        &mut v,
    );
    if rank == 0 {
        restore_r(&mut a, depth, scale);
        fill_zero(b);
        return Ok(0);
    }
    swaps.extend_from_slice(permutation);
    let result = minimum_norm(
        a.as_ref(),
        &tau[..rank],
        scale,
        &mut b,
        &mut swaps,
        &mut v,
        &mut work,
    );
    restore_r(&mut a, depth, scale);
    result.map(|()| rank)
}

fn column_norm<T: LapackReal>(
    a: MatrixRef<'_, T>,
    start: usize,
    column: usize,
    scratch: &mut [T],
) -> f64 {
    let tail = &mut scratch[..a.rows() - start];
    for (i, value) in tail.iter_mut().enumerate() {
        *value = a[(start + i, column)];
    }
    T::vector_norm(tail).into()
}

fn pivot_factor<T: LapackReal>(
    a: &mut MatrixMut<'_, T>,
    tau: &mut [T],
    permutation: &mut [usize],
    v: &mut [T],
    work: &mut [T],
    norms: &mut [f64],
) {
    let (m, n) = a.shape();
    let mut storage = Vec::new();
    // Bound the temporary column copy to 16 MiB for double precision.
    let mut packed = (m >= 64 && n >= 8 && m.checked_mul(n).is_some_and(|len| len <= 1 << 21))
        .then(|| pack_columns(a, &mut storage))
        .flatten();
    let (current, original) = norms.split_at_mut(n);
    let threshold = T::epsilon().into().sqrt();
    identity_permutation(permutation);
    for (j, norm) in current.iter_mut().enumerate() {
        *norm = if let Some(columns) = &packed {
            T::vector_norm(columns.row(j)).into()
        } else {
            column_norm(a.as_ref(), 0, j, v)
        };
    }
    original.copy_from_slice(current);

    let depth = tau.len();
    for (k, t) in tau.iter_mut().enumerate() {
        let mut pivot = k;
        for j in k + 1..n {
            if current[j] > current[pivot] {
                pivot = j;
            }
        }
        if pivot != k {
            if let Some(columns) = &mut packed {
                swap_rows(columns, k, pivot);
            } else {
                for i in 0..m {
                    a.row_mut(i).swap(k, pivot);
                }
            }
            permutation.swap(k, pivot);
            original.swap(k, pivot);
            current.swap(k, pivot);
        }
        *t = if let Some(columns) = &mut packed {
            factor_column(columns, k, v)
        } else {
            factor_step(a, k, n, v, work)
        };
        if k + 1 == depth {
            break;
        }
        for j in k + 1..n {
            if current[j] == 0. {
                continue;
            }
            let entry = packed.as_ref().map_or_else(|| a[(k, j)], |p| p[(j, k)]);
            let removed = entry.abs().into() / current[j];
            let remainder = ((1. - removed) * (1. + removed)).max(0.);
            // Recover norms from the live tail when the downdate loses
            // significant digits relative to the last exact norm.
            if remainder * (current[j] / original[j]).powi(2) <= threshold {
                current[j] = if let Some(columns) = &packed {
                    T::vector_norm(&columns.row(j)[k + 1..]).into()
                } else {
                    column_norm(a.as_ref(), k + 1, j, v)
                };
                original[j] = current[j];
            } else {
                current[j] *= remainder.sqrt();
            }
        }
    }
    if let Some(columns) = packed {
        unpack_columns(a, columns.as_ref());
    }
}

fn estimate_rank<T: LapackReal>(
    qr: MatrixRef<'_, T>,
    rcond: f64,
    small: &mut [T],
    large: &mut [T],
    scratch: &mut [T],
) -> usize {
    let n = small.len();
    let exact_rank = (0..n).take_while(|&i| qr[(i, i)] != T::zero()).count();
    if exact_rank == 0 || rcond == 0. {
        return exact_rank;
    }
    small[0] = T::one();
    large[0] = T::one();
    let mut smin = qr[(0, 0)].abs().into();
    let mut smax = smin;
    for j in 1..exact_rank {
        for (i, value) in scratch[..j].iter_mut().enumerate() {
            *value = qr[(i, j)];
        }
        let diagonal = qr[(j, j)].into();
        let (next_min, min_s, min_c) = extend_singular_estimate(
            smin,
            matrix_dot(&small[..j], &scratch[..j]).into(),
            diagonal,
            true,
        );
        let (next_max, max_s, max_c) = extend_singular_estimate(
            smax,
            matrix_dot(&large[..j], &scratch[..j]).into(),
            diagonal,
            false,
        );
        if next_min == 0. || next_min / next_max < rcond {
            return j;
        }
        // The coefficients are bounded by one. Converting them through the
        // scalar-specific method keeps the f64 estimate arithmetic independent
        // of the precision of the original QR factors.
        T::scale_vector(&mut small[..j], T::from_f64(min_s));
        T::scale_vector(&mut large[..j], T::from_f64(max_s));
        small[j] = T::from_f64(min_c);
        large[j] = T::from_f64(max_c);
        smin = next_min;
        smax = next_max;
    }
    exact_rank
}

fn extend_singular_estimate(
    estimate: f64,
    projection: f64,
    diagonal: f64,
    smallest: bool,
) -> (f64, f64, f64) {
    // Restrict the next triangular block's transpose to the old
    // singular-vector estimate and the new coordinate. The resulting
    // lower triangular 2×2 matrix has rows [estimate, 0] and
    // [projection, diagonal].
    let scale = estimate.abs().max(projection.abs()).max(diagonal.abs());
    let x = estimate / scale;
    let y = projection / scale;
    let z = diagonal / scale;
    let a = x * x + y * y;
    let b = y * z;
    let d = z * z;
    let half_gap = (a - d) * 0.5;
    let radius = half_gap.hypot(b);
    let root = ((a + d) * 0.5 + radius).sqrt();
    let (s, c) = if half_gap >= 0. {
        (half_gap + radius, b)
    } else {
        (b, radius - half_gap)
    };
    let length = s.hypot(c);
    let (s, c) = if length == 0. {
        (1., 0.)
    } else {
        (s / length, c / length)
    };
    if smallest {
        // Use the product of singular values to avoid cancellation.
        (estimate * (z.abs() / root), -c, s)
    } else {
        (scale * root, s, c)
    }
}

fn minimum_norm<T: LapackReal>(
    qr: MatrixRef<'_, T>,
    tau: &[T],
    scale: T,
    b: &mut MatrixMut<'_, T>,
    swaps: &mut [usize],
    v: &mut [T],
    work: &mut [T],
) -> Result<(), LapackError> {
    let (m, n) = qr.shape();
    let rank = tau.len();
    let nrhs = b.cols();
    let complete = if rank < n {
        // If the leading rows of R are H, factor Hᵀ = Z U. Then
        // the shortest solution of H x = c is Z [U⁻ᵀ c; 0].
        let mut z = block_workspace(n, rank)?;
        let mut scalars = workspace(rank)?;
        let mut z_view = MatrixMut::new(&mut z, n, rank).expect("allocated complete factor");
        for i in 0..n {
            for (j, entry) in z_view
                .row_mut(i)
                .iter_mut()
                .enumerate()
                .take((i + 1).min(rank))
            {
                *entry = qr[(j, i)];
            }
        }
        factor(&mut z_view, &mut scalars, v, work);
        Some((z, scalars))
    } else {
        None
    };

    let rhs_scale = scale_for_solve(subview(b, 0, 0, m, nrhs));
    apply(
        Side::Left,
        Transpose::Transpose,
        qr,
        tau,
        &mut subview(b, 0, 0, m, nrhs),
        v,
        work,
    );
    if let Some((z, scalars)) = complete {
        let factors = MatrixRef::new(&z, n, rank).expect("allocated complete factor");
        solve_triangle(
            factors.submatrix(0..rank, 0..rank),
            Transpose::Transpose,
            Triangle::Upper,
            Diagonal::NonUnit,
            subview(b, 0, 0, rank, nrhs),
        )?;
        for i in rank..n {
            b.row_mut(i).fill(T::zero());
        }
        apply(
            Side::Left,
            Transpose::None,
            factors,
            &scalars,
            &mut subview(b, 0, 0, n, nrhs),
            v,
            work,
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
    rescale_solution(b, n, scale, rhs_scale);
    Ok(())
}
