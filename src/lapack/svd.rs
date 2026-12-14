//! One-sided Jacobi singular value decomposition and least squares.

use super::{filled_workspace, LapackError, LapackReal, LapackScalar};
use crate::{
    level3::gemm, matrix::matrix_dot_adjoint, Complex32, Complex64, MatrixMut, MatrixRef,
    MatrixScalar, Side, Transpose, Vector,
};

/// A real or complex scalar supported by the singular value routines.
pub trait SvdScalar: LapackScalar<Real: LapackReal> {
    #[doc(hidden)]
    fn svd_norm(column: &[Self]) -> Self::Real;
    #[doc(hidden)]
    fn svd_abs(self) -> Self::Real;
    #[doc(hidden)]
    fn svd_component_max(self) -> Option<f64>;
    #[doc(hidden)]
    fn svd_scale(self, factor: Self::Real) -> Self;
    #[doc(hidden)]
    fn svd_divide(self, divisor: Self::Real) -> Self;

    #[doc(hidden)]
    const SVD_TALL_QR: bool = false;

    #[doc(hidden)]
    fn svd_qr(_a: MatrixMut<'_, Self>, _tau: &mut [Self]) -> Result<(), LapackError> {
        unreachable!("tall QR is only called for supported scalar types")
    }

    #[doc(hidden)]
    fn svd_apply_q(
        _a: MatrixRef<'_, Self>,
        _tau: &[Self],
        _u: MatrixMut<'_, Self>,
    ) -> Result<(), LapackError> {
        unreachable!("tall QR is only called for supported scalar types")
    }
}

macro_rules! real {
    ($ty:ty) => {
        impl SvdScalar for $ty {
            const SVD_TALL_QR: bool = true;

            fn svd_qr(a: MatrixMut<'_, Self>, tau: &mut [Self]) -> Result<(), LapackError> {
                super::geqrf(a, tau)
            }

            fn svd_apply_q(
                a: MatrixRef<'_, Self>,
                tau: &[Self],
                u: MatrixMut<'_, Self>,
            ) -> Result<(), LapackError> {
                super::ormqr(Side::Left, Transpose::None, a, tau, u)
            }

            fn svd_norm(column: &[Self]) -> Self {
                column.norm()
            }
            fn svd_abs(self) -> Self {
                self.abs()
            }
            fn svd_component_max(self) -> Option<f64> {
                self.is_finite().then(|| self.abs().into())
            }
            fn svd_scale(self, factor: Self) -> Self {
                self * factor
            }
            fn svd_divide(self, divisor: Self) -> Self {
                self / divisor
            }
        }
    };
}
real!(f32);
real!(f64);

macro_rules! complex {
    ($ty:ty, $real:ty) => {
        impl SvdScalar for $ty {
            fn svd_norm(column: &[Self]) -> $real {
                column.norm()
            }
            fn svd_abs(self) -> $real {
                self.re.hypot(self.im)
            }
            fn svd_component_max(self) -> Option<f64> {
                (self.re.is_finite() && self.im.is_finite())
                    .then(|| self.re.abs().max(self.im.abs()).into())
            }
            fn svd_scale(self, factor: $real) -> Self {
                Self::new(self.re * factor, self.im * factor)
            }
            fn svd_divide(self, divisor: $real) -> Self {
                Self::new(self.re / divisor, self.im / divisor)
            }
        }
    };
}
complex!(Complex32, f32);
complex!(Complex64, f64);

/// Computes a singular value decomposition `A = U Σ Vᴴ`.
///
/// With `k = min(m, n)`, provide k singular-value slots. The routine
/// writes them in descending order. Optional U has shape `m × k` or
/// `m × m`. Optional Vᴴ has shape `k × n` or `n × n`. A is borrowed
/// read-only. A wide matrix is factored through its adjoint.
pub fn gesvd<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
) -> Result<(), LapackError> {
    svd_with_magnitudes(a, singular, u, vh, &mut [], true)
}

fn svd_with_magnitudes<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
    magnitudes: &mut [ColumnNorm],
    allow_tall_qr: bool,
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    let k = m.min(n);
    if singular.len() != k
        || u.as_ref()
            .is_some_and(|q| q.rows() != m || (q.cols() != k && q.cols() != m))
        || vh
            .as_ref()
            .is_some_and(|q| q.cols() != n || (q.rows() != k && q.rows() != n))
    {
        return Err(LapackError::ShapeMismatch);
    }

    if allow_tall_qr && T::SVD_TALL_QR && n >= 32 && m / 2 >= n {
        // Keep the scale-aware Jacobi path for inputs whose range would
        // compromise an unscaled QR reduction.
        let lower = Into::<f64>::into(T::Real::minimum_normal()).sqrt();
        let upper = lower.recip() / (m as f64);
        let mut safe_range = true;
        for i in 0..m {
            for &value in a.row(i) {
                let max = value
                    .svd_component_max()
                    .ok_or(LapackError::NonFiniteInput)?;
                safe_range &= max == 0. || (max >= lower && max <= upper);
            }
        }
        if safe_range {
            return svd_tall_qr(a, singular, u, vh, magnitudes);
        }
    }

    let wide = n > m;
    let rows = m.max(n);
    let need_rotations = if wide { u.is_some() } else { vh.is_some() };
    let need_left = if wide { vh.is_some() } else { u.is_some() };
    let mut basis = if need_left {
        filled_workspace(rows, T::zero())?
    } else {
        Vec::new()
    };
    let mut columns = buffer(rows, k, T::zero())?;
    let mut rotations = if need_rotations {
        buffer(k, k, T::zero())?
    } else {
        Vec::new()
    };
    for j in 0..k {
        for i in 0..rows {
            let value = if wide { a[(j, i)].conj() } else { a[(i, j)] };
            if value.svd_component_max().is_none() {
                return Err(LapackError::NonFiniteInput);
            }
            columns[j * rows + i] = value;
        }
        if need_rotations {
            rotations[j * k + j] = T::one();
        }
    }
    let mut norms = filled_workspace(k, ColumnNorm::ZERO)?;
    let mut order = filled_workspace(k, 0_usize)?;
    let min_subnormal = ColumnNorm::new((T::Real::minimum_normal() * T::Real::epsilon()).into());
    let deflation_limit = min_subnormal.multiply(ColumnNorm::new(0.5));
    diagonalize(
        &mut columns,
        rows,
        &mut rotations,
        &mut norms,
        deflation_limit,
    )?;
    for (j, index) in order.iter_mut().enumerate() {
        *index = j;
    }
    order.sort_unstable_by(|&i, &j| norms[j].compare(norms[i]));
    for (j, &index) in order.iter().enumerate() {
        singular[j] = T::Real::from_f64(norms[index].to_f64());
        if let Some(value) = magnitudes.get_mut(j) {
            *value = norms[index];
        }
    }

    if let Some(out) = u {
        if wide {
            write_rotations(out, &rotations, &order, false);
        } else {
            write_left(out, &columns, &norms, &order, &mut basis, false)?;
        }
    }
    if let Some(out) = vh {
        if wide {
            write_left(out, &columns, &norms, &order, &mut basis, true)?;
        } else {
            write_rotations(out, &rotations, &order, true);
        }
    }
    Ok(())
}

fn svd_tall_qr<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
    magnitudes: &mut [ColumnNorm],
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    let mut factors = buffer(m, n, T::zero())?;
    for (i, row) in factors.chunks_exact_mut(n).enumerate() {
        row.copy_from_slice(a.row(i));
    }
    let mut tau = filled_workspace(n, T::zero())?;
    T::svd_qr(
        MatrixMut::new(&mut factors, m, n).expect("allocated QR factors"),
        &mut tau,
    )?;
    let mut r = buffer(n, n, T::zero())?;
    for i in 0..n {
        r[i * n + i..(i + 1) * n].copy_from_slice(&factors[i * n + i..(i + 1) * n]);
    }
    let mut square_u = if u.is_some() {
        buffer(n, n, T::zero())?
    } else {
        Vec::new()
    };
    let reduced_u = u
        .as_ref()
        .map(|_| MatrixMut::new(&mut square_u, n, n).expect("square left vectors"));
    svd_with_magnitudes(
        MatrixRef::new(&r, n, n).expect("allocated R"),
        singular,
        reduced_u,
        vh,
        magnitudes,
        false,
    )?;
    if let Some(mut u) = u {
        let cols = u.cols();
        for i in 0..m {
            let row = u.row_mut(i);
            row.fill(T::zero());
            if i < n {
                row[..n].copy_from_slice(&square_u[i * n..(i + 1) * n]);
            } else if i < cols {
                row[i] = T::one();
            }
        }
        T::svd_apply_q(
            MatrixRef::new(&factors, m, n).expect("allocated QR factors"),
            &tau,
            u,
        )?;
    }
    Ok(())
}

/// Computes the minimum-norm least-squares solution using an SVD of A.
/// B must have `max(m, n)` rows. Its first m rows are the right-hand sides
/// on entry and its first n rows hold the solution on success.
///
/// The returned rank counts singular values greater than `rcond × σ₀`.
/// A negative `rcond` requests the scalar precision's machine epsilon.
/// Supply `min(m, n)` slots for the singular values.
pub fn gelss<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    mut b: MatrixMut<'_, T>,
    singular: &mut [T::Real],
    rcond: T::Real,
) -> Result<usize, LapackError> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let nrhs = b.cols();
    if b.rows() != m.max(n) || singular.len() != k {
        return Err(LapackError::ShapeMismatch);
    }
    if !rcond.is_finite() {
        return Err(LapackError::NonFiniteInput);
    }
    let mut u = buffer(m, k, T::zero())?;
    let mut vh = buffer(k, n, T::zero())?;
    let mut b_scaled = buffer(m, nrhs, T::zero())?;
    let mut projected = buffer(k, nrhs, T::zero())?;
    let mut solution = buffer(n, nrhs, T::zero())?;
    let mut magnitudes = filled_workspace(k, ColumnNorm::ZERO)?;
    for (i, row) in b_scaled.chunks_mut(nrhs.max(1)).enumerate() {
        row.copy_from_slice(b.row(i));
    }
    let b_scale = T::Real::from_f64(rhs_scaling_factor::<T>(&b_scaled, m)?);
    if b_scale != T::Real::one() {
        for value in &mut b_scaled {
            *value = value.svd_scale(b_scale);
        }
    }
    svd_with_magnitudes(
        a,
        singular,
        Some(MatrixMut::new(&mut u, m, k).expect("allocated U")),
        Some(MatrixMut::new(&mut vh, k, n).expect("allocated V adjoint")),
        &mut magnitudes,
        // A zero cutoff keeps the direct method's handling of exact
        // dependencies instead of counting roundoff from the QR reduction.
        rcond != T::Real::zero(),
    )?;
    let cutoff = if rcond < T::Real::zero() {
        T::Real::epsilon()
    } else {
        rcond
    };
    let rank = magnitudes.first().map_or(0, |&first| {
        // The output precision may round a singular value to infinity
        // or lose relative accuracy at the bottom of the subnormal range.
        let threshold = first.multiply(ColumnNorm::new(cutoff.into()));
        magnitudes
            .iter()
            .take_while(|&&norm| norm.compare(threshold).is_gt())
            .count()
    });
    if nrhs != 0 && rank != 0 {
        gemm(
            T::one(),
            MatrixRef::new(&u, m, k)
                .expect("allocated U")
                .submatrix(0..m, 0..rank),
            Transpose::ConjugateTranspose,
            MatrixRef::new(&b_scaled, m, nrhs).expect("allocated RHS"),
            Transpose::None,
            T::zero(),
            MatrixMut::new(&mut projected, rank, nrhs).expect("allocated projection"),
        )
        .expect("least-squares projection dimensions agree");

        let rhs_scale = ColumnNorm::new(b_scale.into());
        for (i, row) in projected[..rank * nrhs].chunks_exact_mut(nrhs).enumerate() {
            magnitudes[i].multiply(rhs_scale).divide_row(row);
        }
        gemm(
            T::one(),
            MatrixRef::new(&vh, rank, n).expect("allocated right singular vectors"),
            Transpose::ConjugateTranspose,
            MatrixRef::new(&projected, rank, nrhs).expect("allocated projection"),
            Transpose::None,
            T::zero(),
            MatrixMut::new(&mut solution, n, nrhs).expect("allocated solution"),
        )
        .expect("least-squares solution dimensions agree");
    }
    for i in 0..n {
        b.row_mut(i)
            .copy_from_slice(&solution[i * nrhs..(i + 1) * nrhs]);
    }
    Ok(rank)
}

fn buffer<T: Copy>(m: usize, n: usize, zero: T) -> Result<Vec<T>, LapackError> {
    filled_workspace(
        m.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)?,
        zero,
    )
}

fn rhs_scaling_factor<T: SvdScalar>(buffer: &[T], rows: usize) -> Result<f64, LapackError> {
    let mut largest: f64 = 0.;
    for &value in buffer {
        largest = largest.max(
            value
                .svd_component_max()
                .ok_or(LapackError::NonFiniteInput)?,
        );
    }
    let min: f64 = T::Real::minimum_normal().into();
    // Leave headroom for the projection onto the left singular vectors.
    let high = (0.0625 / min) / (rows.max(1) as f64).sqrt();
    Ok(if largest > high {
        high / largest
    } else if largest > 0. && largest < min {
        min / largest
    } else {
        1.
    })
}

// Track the magnitude independently from each normalized column. This
// gives rotations room to work when the magnitudes reach the subnormal
// grid, as happens when rank-deficient columns cancel. Keep exponents in
// integer form so convergence does not depend on rounding tiny weights.
#[derive(Clone, Copy)]
struct ColumnNorm {
    fraction: f64,
    exponent: i32,
}

impl ColumnNorm {
    const ZERO: Self = Self {
        fraction: 0.,
        exponent: i32::MIN,
    };

    fn new(value: f64) -> Self {
        debug_assert!(value.is_finite() && value >= 0.);
        if value == 0. {
            return Self::ZERO;
        }
        if value < f64::MIN_POSITIVE {
            let mut norm = Self::new(value * (1_u64 << 54) as f64);
            norm.exponent -= 54;
            return norm;
        }
        let bits = value.to_bits();
        Self {
            fraction: f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1023_u64 << 52)),
            exponent: ((bits >> 52) as i32) - 1023,
        }
    }

    fn compare(self, rhs: Self) -> std::cmp::Ordering {
        self.exponent
            .cmp(&rhs.exponent)
            .then_with(|| self.fraction.total_cmp(&rhs.fraction))
    }

    fn multiply(self, rhs: Self) -> Self {
        if self.fraction == 0. || rhs.fraction == 0. {
            return Self::ZERO;
        }
        let mut fraction = self.fraction * rhs.fraction;
        let mut exponent = self.exponent + rhs.exponent;
        if fraction >= 2. {
            fraction *= 0.5;
            exponent += 1;
        }
        Self { fraction, exponent }
    }

    fn deflate(self, limit: Self) -> Self {
        // Stop rotating dependent columns once their magnitude rounds to
        // zero in the original units. Representable tiny values remain.
        if self.compare(limit).is_gt() {
            self
        } else {
            Self::ZERO
        }
    }

    fn ratio(self, divisor: Self) -> f64 {
        Self {
            fraction: self.fraction / divisor.fraction,
            exponent: self.exponent - divisor.exponent,
        }
        .to_f64()
    }

    fn to_f64(self) -> f64 {
        match self.exponent {
            ..=-1076 => 0.,
            -1075..=-1023 => {
                (self.fraction * power_of_two(self.exponent + 1022)) * f64::MIN_POSITIVE
            }
            -1022..=1023 => self.fraction * power_of_two(self.exponent),
            _ => f64::INFINITY,
        }
    }

    fn divide_row<T: SvdScalar>(self, row: &mut [T]) {
        let divisor = T::Real::from_f64(self.to_f64());
        if divisor.is_finite() && divisor >= T::Real::minimum_normal() {
            for value in row {
                *value = value.svd_divide(divisor);
            }
        } else {
            // Split a divisor outside the normal range into two
            // representable factors with exponents of the same sign.
            let half = self.exponent / 2;
            let first = T::Real::from_f64(self.fraction * power_of_two(half));
            let second = T::Real::from_f64(power_of_two(self.exponent - half));
            for value in row {
                *value = value.svd_divide(first).svd_divide(second);
            }
        }
    }
}

fn power_of_two(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn normalize<T: SvdScalar>(column: &mut [T]) -> ColumnNorm {
    let mut norm = T::svd_norm(column);
    if norm == T::Real::zero() {
        return ColumnNorm::ZERO;
    }
    let mut scale = ColumnNorm::new(1.);
    // Scale this column locally when its norm overflows or approaches the
    // subnormal range. Other columns retain their own exponent ranges.
    if !norm.is_finite() || norm < T::Real::minimum_normal().sqrt() {
        let largest = column
            .iter()
            .map(|&value| {
                value
                    .svd_component_max()
                    .expect("Jacobi column remains finite")
            })
            .fold(0., f64::max);
        let divisor = T::Real::from_f64(largest);
        for value in column.iter_mut() {
            *value = value.svd_divide(divisor);
        }
        norm = T::svd_norm(column);
        scale = ColumnNorm::new(largest);
    }
    let inverse = T::Real::one() / norm;
    for value in column {
        *value = if inverse < T::Real::minimum_normal() {
            value.svd_divide(norm)
        } else {
            value.svd_scale(inverse)
        };
    }
    scale.multiply(ColumnNorm::new(norm.into()))
}

fn diagonalize<T: SvdScalar>(
    columns: &mut [T],
    rows: usize,
    rotations: &mut [T],
    norms: &mut [ColumnNorm],
    deflation_limit: ColumnNorm,
) -> Result<(), LapackError> {
    let k = norms.len();
    if k == 0 {
        return Ok(());
    }
    let epsilon: f64 = T::Real::epsilon().into();
    for (norm, column) in norms.iter_mut().zip(columns.chunks_exact_mut(rows)) {
        *norm = normalize(column);
    }
    for _ in 0..(32 + 4 * k.ilog2()) {
        let mut changed = false;
        for q in 1..k {
            for p in 0..q {
                let (np, nq) = (norms[p], norms[q]);
                if np.fraction == 0. || nq.fraction == 0. {
                    continue;
                }
                let (left, right) = pair(columns, rows, p, q);
                let correlation = matrix_dot_adjoint(right, left);
                let gamma: f64 = correlation.svd_abs().into();
                if gamma <= 8. * epsilon {
                    continue;
                }
                let (a, b) = if np.compare(nq).is_lt() {
                    (np.ratio(nq), 1.)
                } else {
                    (1., nq.ratio(np))
                };
                let gap = (b - a) * (b + a);
                let coupling = 2. * gamma * a * b;
                let denom = gap.abs() + gap.hypot(coupling);
                let t = (coupling / denom).copysign(gap);
                let cosine = t.hypot(1.).recip();
                let c = T::Real::from_f64(cosine);
                let phase = correlation.svd_divide(T::Real::from_f64(gamma));

                // Factoring out each column's magnitude changes the two
                // sine coefficients by reciprocal norm ratios. Cancel
                // those ratios algebraically before evaluating them.
                let root = (2. * gamma * cosine / denom).copysign(gap);
                let left_sine = phase.svd_scale(T::Real::from_f64(root * b * b));
                let right_sine = phase.svd_scale(T::Real::from_f64(root * a * a));
                rotate_columns(left, right, c, left_sine, right_sine);
                norms[p] = np.multiply(normalize(left)).deflate(deflation_limit);
                norms[q] = nq.multiply(normalize(right)).deflate(deflation_limit);
                if !rotations.is_empty() {
                    let sine = phase.svd_scale(T::Real::from_f64(cosine * t));
                    let (left, right) = pair(rotations, k, p, q);
                    rotate_columns(left, right, c, sine, sine);
                }
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }
    }
    Err(LapackError::NoConvergence)
}

fn pair<T>(buffer: &mut [T], rows: usize, p: usize, q: usize) -> (&mut [T], &mut [T]) {
    let (left, right) = buffer.split_at_mut(q * rows);
    (&mut left[p * rows..(p + 1) * rows], &mut right[..rows])
}

fn rotate_columns<T: SvdScalar>(
    x: &mut [T],
    y: &mut [T],
    cosine: T::Real,
    left_sine: T,
    right_sine: T,
) {
    let conjugate = left_sine.conj();
    for (x, y) in x.iter_mut().zip(y) {
        let old = *x;
        *x = old.svd_scale(cosine) - *y * conjugate;
        *y = old * right_sine + y.svd_scale(cosine);
    }
}

fn write_rotations<T: SvdScalar>(
    mut out: MatrixMut<'_, T>,
    rotations: &[T],
    order: &[usize],
    adjoint: bool,
) {
    let k = order.len();
    for (j, &index) in order.iter().enumerate() {
        for i in 0..k {
            store(&mut out, i, j, rotations[index * k + i], adjoint);
        }
    }
}

fn write_left<T: SvdScalar>(
    mut out: MatrixMut<'_, T>,
    columns: &[T],
    norms: &[ColumnNorm],
    order: &[usize],
    basis: &mut [T],
    adjoint: bool,
) -> Result<(), LapackError> {
    let (m, n) = if adjoint {
        (out.cols(), out.rows())
    } else {
        out.shape()
    };
    let mut candidate = 0;
    for j in 0..n {
        if let Some(&index) = order.get(j) {
            if norms[index].fraction != 0. {
                for i in 0..m {
                    store(&mut out, i, j, columns[index * m + i], adjoint);
                }
                continue;
            }
        }
        // Complete the null space by projecting coordinate vectors
        // against the columns already written, using two passes.
        let mut accepted = false;
        while candidate < m {
            basis.fill(T::zero());
            basis[candidate] = T::one();
            candidate += 1;
            for _ in 0..2 {
                for k in 0..j {
                    let dot = (0..m).fold(T::zero(), |sum, i| {
                        sum + read(out.as_ref(), i, k, adjoint).conj() * basis[i]
                    });
                    for (i, value) in basis.iter_mut().enumerate() {
                        *value = *value - dot * read(out.as_ref(), i, k, adjoint);
                    }
                }
            }
            let norm = T::svd_norm(basis);
            if norm > T::Real::epsilon().sqrt() {
                for (i, &value) in basis.iter().enumerate() {
                    store(&mut out, i, j, value.svd_divide(norm), adjoint);
                }
                accepted = true;
                break;
            }
        }
        if !accepted {
            return Err(LapackError::NoConvergence);
        }
    }
    Ok(())
}

fn store<T: SvdScalar>(out: &mut MatrixMut<'_, T>, i: usize, j: usize, value: T, adjoint: bool) {
    if adjoint {
        out[(j, i)] = value.conj();
    } else {
        out[(i, j)] = value;
    }
}

fn read<T: SvdScalar>(out: MatrixRef<'_, T>, i: usize, j: usize, adjoint: bool) -> T {
    if adjoint {
        out[(j, i)].conj()
    } else {
        out[(i, j)]
    }
}
